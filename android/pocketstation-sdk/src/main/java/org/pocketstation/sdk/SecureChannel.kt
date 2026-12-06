package org.pocketstation.sdk

import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.EOFException
import java.io.IOException
import java.net.Socket
import java.nio.ByteBuffer
import java.security.PublicKey
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Authenticated, encrypted byte channel over one TCP connection.
 *
 * Handshake:
 * 1. Client sends CLIENT_HELLO with a fresh ECDH P-256 public key, a 32-byte
 *    nonce, its 16-byte device id and the mode (connect or pair).
 * 2. Server answers SERVER_HELLO with its own fresh key, nonce, id and name.
 * 3. Both derive the shared secret and `transcript = SHA-256(client || server)`.
 * 4. Connect: client proves possession of the pre-shared key with
 *    HMAC(PSK, "PS1 client auth" || transcript); server answers with the
 *    complementary MAC. Pairing: both display a six-digit SAS derived from
 *    `HMAC(shared, "PS1 sas" || transcript)` and the user compares them.
 * 5. Session keys are HKDF(shared, transcript, "PS1 session v1", 64), split
 *    into one key per direction.
 *
 * Data frames are AES-256-GCM with a per-direction counter and the ciphertext
 * length as AAD, so a reordered, replayed or truncated frame is rejected.
 * Closing the socket is the only end-of-stream signal; empty frames are never
 * produced and are rejected.
 */
internal object Wire {
    const val MAX_HANDSHAKE_BYTES = 8 * 1024
    const val MAX_FRAME_BYTES = 64 * 1024
    const val GCM_TAG_BYTES = 16

    const val TYPE_CLIENT_HELLO = 1
    const val TYPE_SERVER_HELLO = 2
    const val TYPE_AUTH = 3
    const val TYPE_AUTH_ACK = 4
    const val TYPE_PAIR_CONFIRM = 5
    const val TYPE_PAIR_ACCEPT = 6
    const val TYPE_REJECT = 7

    const val STATUS_OK = 0
    const val STATUS_BAD_VERSION = 1
    const val STATUS_BAD_REQUEST = 2

    const val MODE_CONNECT = 0
    const val MODE_PAIR = 1

    const val DIRECTION_CLIENT_TO_SERVER = 1
    const val DIRECTION_SERVER_TO_CLIENT = 2

    fun writeFrame(output: DataOutputStream, type: Int, payload: ByteArray) {
        require(payload.size <= MAX_HANDSHAKE_BYTES) { "handshake frame too large" }
        output.writeByte(type)
        output.writeInt(payload.size)
        output.write(payload)
        output.flush()
    }

    fun readFrame(input: DataInputStream): Pair<Int, ByteArray> {
        val type = input.read()
        if (type < 0) {
            throw EOFException("connection closed during handshake")
        }
        val length = input.readInt()
        if (length < 0 || length > MAX_HANDSHAKE_BYTES) {
            throw IOException("handshake frame length $length is out of bounds")
        }
        val payload = ByteArray(length)
        input.readFully(payload)
        return type to payload
    }
}

internal class RejectedException(val reason: String) : IOException(reason)

/** One established channel. Thread-safe for a single writer and a single reader. */
internal class SecureSession(
    private val socket: Socket,
    private val input: DataInputStream,
    private val output: DataOutputStream,
    private val sendKey: ByteArray,
    private val receiveKey: ByteArray,
    private val sendDirection: Int,
    private val receiveDirection: Int,
    val peerId: String,
    val peerName: String,
) : Closeable {
    private val closed = AtomicBoolean(false)

    // One lock per direction. A single lock would deadlock the relay: the
    // reader blocks inside input.read() while holding it, so the writer in the
    // other pump could never send the frame the peer is waiting for.
    private val readLock = Any()
    private val writeLock = Any()
    private var sendCounter = 0L
    private var receiveCounter = 0L
    private var pending = ByteArray(0)
    private var pendingOffset = 0

    fun write(data: ByteArray, offset: Int = 0, length: Int = data.size) = synchronized(writeLock) {
        if (closed.get()) {
            throw IOException("channel is closed")
        }
        var position = offset
        val end = offset + length
        while (position < end) {
            val chunk = minOf(Wire.MAX_FRAME_BYTES - Wire.GCM_TAG_BYTES, end - position)
            val plaintext = data.copyOfRange(position, position + chunk)
            val cipherLength = chunk + Wire.GCM_TAG_BYTES
            val header = ByteBuffer.allocate(4).putInt(cipherLength).array()
            val counter = sendCounter
            sendCounter = Math.addExact(sendCounter, 1L)
            val ciphertext = Crypto.encrypt(sendKey, sendDirection, counter, plaintext, header)
            output.write(header)
            output.write(ciphertext)
            output.flush()
            position += chunk
        }
    }

    fun read(buffer: ByteArray): Int = synchronized(readLock) {
        if (buffer.isEmpty()) {
            return 0
        }
        if (pendingOffset >= pending.size) {
            if (!readFrame()) {
                return -1
            }
        }
        val count = minOf(buffer.size, pending.size - pendingOffset)
        System.arraycopy(pending, pendingOffset, buffer, 0, count)
        pendingOffset += count
        count
    }

    /** Returns false on a clean EOF between frames. */
    private fun readFrame(): Boolean {
        val first = input.read()
        if (first < 0) {
            return false
        }
        val rest = ByteArray(3)
        input.readFully(rest)
        val length = ((first and 0xFF) shl 24) or
            ((rest[0].toInt() and 0xFF) shl 16) or
            ((rest[1].toInt() and 0xFF) shl 8) or
            (rest[2].toInt() and 0xFF)
        if (length <= Wire.GCM_TAG_BYTES || length > Wire.MAX_FRAME_BYTES) {
            throw IOException("encrypted frame length $length is out of bounds")
        }
        val ciphertext = ByteArray(length)
        input.readFully(ciphertext)
        val header = ByteBuffer.allocate(4).putInt(length).array()
        val counter = receiveCounter
        receiveCounter = Math.addExact(receiveCounter, 1L)
        val plaintext = Crypto.decrypt(receiveKey, receiveDirection, counter, ciphertext, header)
            ?: throw IOException("frame authentication failed")
        pending = plaintext
        pendingOffset = 0
        return true
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            runCatching { socket.close() }
        }
    }
}

/** Client half of a pairing handshake, paused so the user can compare the SAS. */
internal class ClientPairing internal constructor(
    private val socket: Socket,
    private val input: DataInputStream,
    private val output: DataOutputStream,
    private val shared: ByteArray,
    private val transcript: ByteArray,
    val peerId: String,
    val peerName: String,
    val code: String,
) : Closeable {
    private val closed = AtomicBoolean(false)

    /** Send the confirmation and return the derived PSK, or throw. */
    fun confirm(timeoutMs: Int = 60_000): ByteArray {
        try {
            socket.soTimeout = timeoutMs
            Wire.writeFrame(output, Wire.TYPE_PAIR_CONFIRM, Crypto.pairConfirm(shared, transcript))
            val (type, payload) = Wire.readFrame(input)
            if (type == Wire.TYPE_REJECT) {
                throw RejectedException(String(payload, Charsets.UTF_8))
            }
            if (type != Wire.TYPE_PAIR_ACCEPT) {
                throw IOException("unexpected pairing frame $type")
            }
            val expected = Crypto.pairAccept(shared, transcript)
            if (!Crypto.constantTimeEquals(expected, payload)) {
                throw IOException("pairing acceptance did not verify")
            }
            return Crypto.pairingKey(shared, transcript)
        } finally {
            close()
        }
    }

    fun reject(reason: String = "user rejected pairing") {
        runCatching { Wire.writeFrame(output, Wire.TYPE_REJECT, reason.toByteArray()) }
        close()
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            runCatching { socket.close() }
        }
    }
}

/** Server half of a pairing handshake, waiting for the local user's decision. */
internal class ServerPairing internal constructor(
    private val socket: Socket,
    private val input: DataInputStream,
    private val output: DataOutputStream,
    private val shared: ByteArray,
    private val transcript: ByteArray,
    val clientId: String,
    val clientName: String,
    val code: String,
) : Closeable {
    private val closed = AtomicBoolean(false)

    /**
     * Complete the pairing. Returns the PSK to store when accepted and the
     * client proved it saw the same code; null when rejected.
     */
    fun decide(accept: Boolean, timeoutMs: Int = 60_000): ByteArray? {
        try {
            if (!accept) {
                runCatching {
                    Wire.writeFrame(output, Wire.TYPE_REJECT, "pairing rejected".toByteArray())
                }
                return null
            }
            socket.soTimeout = timeoutMs
            val (type, payload) = Wire.readFrame(input)
            if (type != Wire.TYPE_PAIR_CONFIRM) {
                throw IOException("unexpected pairing frame $type")
            }
            if (!Crypto.constantTimeEquals(Crypto.pairConfirm(shared, transcript), payload)) {
                throw IOException("pairing confirmation did not verify")
            }
            Wire.writeFrame(output, Wire.TYPE_PAIR_ACCEPT, Crypto.pairAccept(shared, transcript))
            return Crypto.pairingKey(shared, transcript)
        } finally {
            close()
        }
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            runCatching { socket.close() }
        }
    }
}

internal sealed class ServerOutcome {
    class Connected(val session: SecureSession) : ServerOutcome()

    class Pairing(val pending: ServerPairing) : ServerOutcome()

    class Rejected(val reason: String) : ServerOutcome()
}

internal object Handshake {
    private data class Hello(
        val id: ByteArray,
        val name: String,
        val nonce: ByteArray,
        val publicKey: PublicKey,
        val mode: Int,
        val raw: ByteArray,
    )

    fun connect(socket: Socket, clientId: ByteArray, psk: ByteArray, timeoutMs: Int): SecureSession {
        socket.soTimeout = timeoutMs
        val input = DataInputStream(socket.getInputStream().buffered())
        val output = DataOutputStream(socket.getOutputStream().buffered())
        val (hello, keys, transcript) = exchange(input, output, clientId, Wire.MODE_CONNECT)
        Wire.writeFrame(output, Wire.TYPE_AUTH, Crypto.clientAuth(psk, transcript))
        val (type, payload) = Wire.readFrame(input)
        if (type == Wire.TYPE_REJECT) {
            throw RejectedException(String(payload, Charsets.UTF_8))
        }
        if (type != Wire.TYPE_AUTH_ACK) {
            throw IOException("unexpected authentication frame $type")
        }
        if (!Crypto.constantTimeEquals(Crypto.serverAuth(psk, transcript), payload)) {
            throw IOException("worker authentication failed")
        }
        socket.soTimeout = 0
        return SecureSession(
            socket, input, output,
            sendKey = keys.first,
            receiveKey = keys.second,
            sendDirection = Wire.DIRECTION_CLIENT_TO_SERVER,
            receiveDirection = Wire.DIRECTION_SERVER_TO_CLIENT,
            peerId = Crypto.hex(hello.id),
            peerName = hello.name,
        )
    }

    fun beginPairing(socket: Socket, clientId: ByteArray, timeoutMs: Int): ClientPairing {
        socket.soTimeout = timeoutMs
        val input = DataInputStream(socket.getInputStream().buffered())
        val output = DataOutputStream(socket.getOutputStream().buffered())
        val result = exchange(input, output, clientId, Wire.MODE_PAIR)
        val shared = Crypto.sharedSecret(result.privateKey, result.hello.publicKey)
        return ClientPairing(
            socket, input, output, shared, result.transcript,
            peerId = Crypto.hex(result.hello.id),
            peerName = result.hello.name,
            code = Crypto.shortAuthenticationString(shared, result.transcript),
        )
    }

    fun accept(
        socket: Socket,
        localId: ByteArray,
        localName: String,
        lookupPsk: (String) -> ByteArray?,
        allowPairing: Boolean,
        timeoutMs: Int,
    ): ServerOutcome {
        socket.soTimeout = timeoutMs
        val input = DataInputStream(socket.getInputStream().buffered())
        val output = DataOutputStream(socket.getOutputStream().buffered())
        val (type, payload) = Wire.readFrame(input)
        if (type != Wire.TYPE_CLIENT_HELLO) {
            return reject(output, "expected a client hello")
        }
        val hello = parseClientHello(payload) ?: return reject(output, "malformed client hello")
        // Refuse a pairing attempt before sending a server hello: the client
        // must learn the window is closed at beginPairing, not after the user
        // has compared a SAS.
        if (hello.mode == Wire.MODE_PAIR && !allowPairing) {
            return reject(output, "pairing is not open on this worker")
        }
        val keyPair = Crypto.keyPair()
        val serverHello = buildServerHello(localId, localName, keyPair.public)
        Wire.writeFrame(output, Wire.TYPE_SERVER_HELLO, serverHello)
        val transcript = Crypto.sha256(payload, serverHello)
        val shared = Crypto.sharedSecret(keyPair.private, hello.publicKey)

        if (hello.mode == Wire.MODE_PAIR) {
            return ServerOutcome.Pairing(
                ServerPairing(
                    socket, input, output, shared, transcript,
                    clientId = Crypto.hex(hello.id),
                    clientName = hello.name,
                    code = Crypto.shortAuthenticationString(shared, transcript),
                )
            )
        }
        val psk = lookupPsk(Crypto.hex(hello.id))
        if (psk == null) {
            return reject(output, "this device is not paired with the worker")
        }
        val (authType, authPayload) = Wire.readFrame(input)
        if (authType != Wire.TYPE_AUTH) {
            return reject(output, "expected an authentication frame")
        }
        if (!Crypto.constantTimeEquals(Crypto.clientAuth(psk, transcript), authPayload)) {
            return reject(output, "authentication failed")
        }
        Wire.writeFrame(output, Wire.TYPE_AUTH_ACK, Crypto.serverAuth(psk, transcript))
        val keys = Crypto.sessionKeys(shared, transcript)
        socket.soTimeout = 0
        return ServerOutcome.Connected(
            SecureSession(
                socket, input, output,
                sendKey = keys.second,
                receiveKey = keys.first,
                sendDirection = Wire.DIRECTION_SERVER_TO_CLIENT,
                receiveDirection = Wire.DIRECTION_CLIENT_TO_SERVER,
                peerId = Crypto.hex(hello.id),
                peerName = hello.name,
            )
        )
    }

    private data class ExchangeResult(
        val hello: Hello,
        val keys: Pair<ByteArray, ByteArray>,
        val transcript: ByteArray,
        val privateKey: java.security.PrivateKey,
    )

    private fun exchange(
        input: DataInputStream,
        output: DataOutputStream,
        clientId: ByteArray,
        mode: Int,
    ): ExchangeResult {
        val keyPair = Crypto.keyPair()
        val nonce = Crypto.randomBytes(Crypto.NONCE_BYTES)
        val publicBytes = Crypto.encodePublic(keyPair.public)
        val payload = ByteBuffer.allocate(2 + Crypto.ID_BYTES + Crypto.NONCE_BYTES + 2 + publicBytes.size)
            .put(Crypto.VERSION)
            .put(mode.toByte())
            .put(clientId)
            .put(nonce)
            .putShort(publicBytes.size.toShort())
            .put(publicBytes)
            .array()
        Wire.writeFrame(output, Wire.TYPE_CLIENT_HELLO, payload)
        val (type, serverPayload) = Wire.readFrame(input)
        if (type == Wire.TYPE_REJECT) {
            throw RejectedException(String(serverPayload, Charsets.UTF_8))
        }
        if (type != Wire.TYPE_SERVER_HELLO) {
            throw IOException("unexpected handshake frame $type")
        }
        val hello = parseServerHello(serverPayload)
            ?: throw IOException("malformed server hello")
        val transcript = Crypto.sha256(payload, serverPayload)
        val shared = Crypto.sharedSecret(keyPair.private, hello.publicKey)
        return ExchangeResult(
            hello, Crypto.sessionKeys(shared, transcript), transcript, keyPair.private,
        )
    }

    private fun buildServerHello(localId: ByteArray, localName: String, publicKey: PublicKey): ByteArray {
        val publicBytes = Crypto.encodePublic(publicKey)
        val nameBytes = localName.take(64).toByteArray(Charsets.UTF_8)
        val buffer = ByteBuffer.allocate(
            2 + Crypto.ID_BYTES + Crypto.NONCE_BYTES + 2 + publicBytes.size + 2 + nameBytes.size,
        )
        buffer.put(Crypto.VERSION).put(Wire.STATUS_OK.toByte())
        buffer.put(localId)
        buffer.put(Crypto.randomBytes(Crypto.NONCE_BYTES))
        buffer.putShort(publicBytes.size.toShort())
        buffer.put(publicBytes)
        buffer.putShort(nameBytes.size.toShort())
        buffer.put(nameBytes)
        return buffer.array()
    }

    private fun parseClientHello(payload: ByteArray): Hello? {
        if (payload.size < 2 + Crypto.ID_BYTES + Crypto.NONCE_BYTES + 2) return null
        val buffer = ByteBuffer.wrap(payload)
        if (buffer.get() != Crypto.VERSION) return null
        val mode = buffer.get().toInt()
        if (mode != Wire.MODE_CONNECT && mode != Wire.MODE_PAIR) return null
        val id = ByteArray(Crypto.ID_BYTES).also { buffer.get(it) }
        val nonce = ByteArray(Crypto.NONCE_BYTES).also { buffer.get(it) }
        val keyLength = buffer.short.toInt() and 0xFFFF
        if (keyLength <= 0 || keyLength > buffer.remaining()) return null
        val keyBytes = ByteArray(keyLength).also { buffer.get(it) }
        val publicKey = runCatching { Crypto.decodePublic(keyBytes) }.getOrNull() ?: return null
        return Hello(id, "", nonce, publicKey, mode, payload)
    }

    private fun parseServerHello(payload: ByteArray): Hello? {
        if (payload.size < 2 + Crypto.ID_BYTES + Crypto.NONCE_BYTES + 2) return null
        val buffer = ByteBuffer.wrap(payload)
        if (buffer.get() != Crypto.VERSION) return null
        val status = buffer.get().toInt()
        if (status != Wire.STATUS_OK) return null
        val id = ByteArray(Crypto.ID_BYTES).also { buffer.get(it) }
        val nonce = ByteArray(Crypto.NONCE_BYTES).also { buffer.get(it) }
        val keyLength = buffer.short.toInt() and 0xFFFF
        if (keyLength <= 0 || keyLength > buffer.remaining()) return null
        val keyBytes = ByteArray(keyLength).also { buffer.get(it) }
        val publicKey = runCatching { Crypto.decodePublic(keyBytes) }.getOrNull() ?: return null
        var name = ""
        if (buffer.remaining() >= 2) {
            val nameLength = buffer.short.toInt() and 0xFFFF
            if (nameLength in 1..buffer.remaining()) {
                val nameBytes = ByteArray(nameLength).also { buffer.get(it) }
                name = String(nameBytes, Charsets.UTF_8)
            }
        }
        return Hello(id, name, nonce, publicKey, Wire.MODE_CONNECT, payload)
    }

    private fun reject(output: DataOutputStream, reason: String): ServerOutcome.Rejected {
        runCatching { Wire.writeFrame(output, Wire.TYPE_REJECT, reason.toByteArray(Charsets.UTF_8)) }
        return ServerOutcome.Rejected(reason)
    }
}

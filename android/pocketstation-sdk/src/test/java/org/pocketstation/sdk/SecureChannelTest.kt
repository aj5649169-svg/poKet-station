package org.pocketstation.sdk

import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit

/**
 * End-to-end handshake tests over real loopback sockets. They exercise the same
 * code the device runs; only Android lifecycle is excluded.
 */
class SecureChannelTest {
    private val executor = Executors.newCachedThreadPool()
    private val clientId = Crypto.randomBytes(Crypto.ID_BYTES)
    private val serverId = Crypto.randomBytes(Crypto.ID_BYTES)
    private val psk = Crypto.randomBytes(Crypto.KEY_BYTES)
    private var server: ServerSocket? = null

    @After
    fun tearDown() {
        runCatching { server?.close() }
        executor.shutdownNow()
    }

    private fun serve(
        lookup: (String) -> ByteArray?,
        allowPairing: Boolean,
    ): Future<ServerOutcome> {
        val socket = ServerSocket(0, 2, InetAddress.getLoopbackAddress())
        server = socket
        return executor.submit<ServerOutcome> {
            Handshake.accept(
                socket.accept(),
                serverId,
                "worker",
                lookup,
                allowPairing,
                HANDSHAKE_MS,
            )
        }
    }

    private fun connect(): Socket {
        val socket = Socket()
        socket.connect(
            InetSocketAddress(InetAddress.getLoopbackAddress(), server!!.localPort),
            2_000,
        )
        return socket
    }

    private fun readFully(session: SecureSession, length: Int): ByteArray {
        val output = ByteArray(length)
        var offset = 0
        while (offset < length) {
            val chunk = ByteArray(length - offset)
            val count = session.read(chunk)
            assertTrue("unexpected end of stream at $offset", count > 0)
            System.arraycopy(chunk, 0, output, offset, count)
            offset += count
        }
        return output
    }

    @Test
    fun connect_mode_exchanges_authenticated_frames_both_ways() {
        val outcome = serve({ psk }, false)
        val socket = connect()
        val client = Handshake.connect(socket, clientId, psk, HANDSHAKE_MS)
        val accepted = outcome.get(5, TimeUnit.SECONDS)
        assertTrue(accepted is ServerOutcome.Connected)
        val serverSession = (accepted as ServerOutcome.Connected).session
        try {
            assertEquals(Crypto.hex(serverId), client.peerId)
            assertEquals("worker", client.peerName)

            client.write("ping".toByteArray())
            assertArrayEquals("ping".toByteArray(), readFully(serverSession, 4))

            serverSession.write("pong".toByteArray())
            assertArrayEquals("pong".toByteArray(), readFully(client, 4))
        } finally {
            client.close()
            serverSession.close()
        }
    }

    @Test
    fun large_payloads_are_split_into_independent_frames() {
        val outcome = serve({ psk }, false)
        val socket = connect()
        val client = Handshake.connect(socket, clientId, psk, HANDSHAKE_MS)
        val serverSession = (outcome.get(5, TimeUnit.SECONDS) as ServerOutcome.Connected).session
        val payload = ByteArray(200_000) { (it * 31 % 251).toByte() }
        try {
            val sender = executor.submit { client.write(payload) }
            val received = readFully(serverSession, payload.size)
            sender.get(10, TimeUnit.SECONDS)
            assertArrayEquals(payload, received)
            client.close()
            assertEquals(-1, serverSession.read(ByteArray(16)))
        } finally {
            serverSession.close()
        }
    }

    @Test
    fun a_wrong_pre_shared_key_is_rejected() {
        val outcome = serve({ psk }, false)
        val socket = connect()
        val error = runCatching {
            Handshake.connect(
                socket,
                clientId,
                Crypto.randomBytes(Crypto.KEY_BYTES),
                HANDSHAKE_MS,
            )
        }.exceptionOrNull()
        assertTrue("unexpected error $error", error is RejectedException)
        val accepted = outcome.get(5, TimeUnit.SECONDS)
        assertTrue(accepted is ServerOutcome.Rejected)
        assertEquals("authentication failed", (accepted as ServerOutcome.Rejected).reason)
        socket.close()
    }

    @Test
    fun an_unpaired_device_is_rejected() {
        var lookups = 0
        val outcome = serve({ lookups++; null }, false)
        val socket = connect()
        val error = runCatching { Handshake.connect(socket, clientId, psk, HANDSHAKE_MS) }
            .exceptionOrNull()
        assertTrue(error is RejectedException)
        assertEquals(1, lookups)
        val accepted = outcome.get(5, TimeUnit.SECONDS) as ServerOutcome.Rejected
        assertEquals("this device is not paired with the worker", accepted.reason)
        socket.close()
    }

    @Test
    fun pairing_shows_the_same_sas_and_derives_the_same_key() {
        val outcome = serve({ null }, true)
        val socket = connect()
        val client = Handshake.beginPairing(socket, clientId, HANDSHAKE_MS)
        val pending = (outcome.get(5, TimeUnit.SECONDS) as ServerOutcome.Pairing).pending
        assertEquals(client.code, pending.code)
        assertEquals(Crypto.hex(serverId), client.peerId)
        assertEquals(Crypto.hex(clientId), pending.clientId)

        val confirmed = executor.submit<ByteArray> { client.confirm(5_000) }
        val serverPsk = pending.decide(true, 5_000)
        assertNotNull(serverPsk)
        assertArrayEquals(serverPsk, confirmed.get(5, TimeUnit.SECONDS))
        assertEquals(Crypto.KEY_BYTES, serverPsk!!.size)
    }

    @Test
    fun pairing_is_refused_while_the_window_is_closed() {
        val outcome = serve({ null }, false)
        val socket = connect()
        val error = runCatching { Handshake.beginPairing(socket, clientId, HANDSHAKE_MS) }
            .exceptionOrNull()
        assertTrue(error is RejectedException)
        val accepted = outcome.get(5, TimeUnit.SECONDS) as ServerOutcome.Rejected
        assertEquals("pairing is not open on this worker", accepted.reason)
        socket.close()
    }

    private companion object {
        const val HANDSHAKE_MS = 5_000
    }
}

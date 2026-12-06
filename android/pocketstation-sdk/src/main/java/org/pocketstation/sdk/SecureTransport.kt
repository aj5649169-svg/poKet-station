package org.pocketstation.sdk

import java.io.Closeable
import java.io.IOException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.util.ArrayDeque
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.ThreadFactory
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread

internal object Transport {
    const val BUFFER_BYTES = 32 * 1024
    const val HANDSHAKE_TIMEOUT_MS = 20_000
    const val MAX_CONNECTIONS = 16

    val daemonThreads = ThreadFactory { runnable ->
        Thread(runnable, "ps-io").apply { isDaemon = true }
    }

    fun closeQuietly(closeable: Closeable?) {
        if (closeable != null) {
            runCatching { closeable.close() }
        }
    }

    /** Ask the OS for a free loopback port, then release it for the RPC server. */
    fun ephemeralLoopbackPort(): Int =
        ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { it.localPort }

    /** Best-effort LAN IPv4 address for manual pairing instructions. */
    fun localIpv4(): String? = runCatching {
        NetworkInterface.getNetworkInterfaces().toList()
            .asSequence()
            .filter { it.isUp && !it.isLoopback }
            .flatMap { it.inetAddresses.toList().asSequence() }
            .firstOrNull { !it.isLoopbackAddress && it is java.net.Inet4Address }
            ?.hostAddress
    }.getOrNull()
}

/** Sliding-window limiter for failed authentication attempts. */
internal class AttemptLimiter(
    private val maximum: Int = 8,
    private val windowMillis: Long = 60_000,
    private val clock: () -> Long = System::currentTimeMillis,
) {
    private val attempts = ArrayDeque<Long>()

    @Synchronized
    fun allow(): Boolean {
        val now = clock()
        while (attempts.isNotEmpty() && now - attempts.peekFirst() > windowMillis) {
            attempts.pollFirst()
        }
        return attempts.size < maximum
    }

    @Synchronized
    fun recordFailure() {
        attempts.addLast(clock())
    }
}

/**
 * Worker side: authenticated, encrypted listener in front of the loopback RPC
 * server. Raw RPC never leaves the device.
 */
internal class SecureTransportServer(
    private val requestedPort: Int,
    private val localId: ByteArray,
    private val localName: String,
    private val lookupPsk: (String) -> ByteArray?,
    private val pairingOpen: () -> Boolean,
    private val onPairing: (ServerPairing) -> Unit,
    private val targetHost: String,
    private val targetPort: Int,
    private val onError: (String) -> Unit,
    private val onPeerCount: (Int) -> Unit,
) : Closeable {
    private val server = ServerSocket()
    private val running = AtomicBoolean(true)
    private val sockets = ConcurrentHashMap.newKeySet<Socket>()
    private val pairings = ConcurrentHashMap.newKeySet<ServerPairing>()
    private val peers = AtomicInteger(0)
    private val limiter = AttemptLimiter()
    private val executor = Executors.newCachedThreadPool(Transport.daemonThreads)

    val port: Int get() = server.localPort

    fun start() {
        server.reuseAddress = true
        server.bind(InetSocketAddress(requestedPort))
        thread(name = "ps-worker-accept", isDaemon = true) { acceptLoop() }
    }

    private fun acceptLoop() {
        while (running.get()) {
            val socket = try {
                server.accept()
            } catch (_: IOException) {
                if (running.get()) {
                    onError("worker listener stopped unexpectedly")
                }
                return
            }
            if (!running.get()) {
                Transport.closeQuietly(socket)
                return
            }
            if (sockets.size >= Transport.MAX_CONNECTIONS) {
                Transport.closeQuietly(socket)
                continue
            }
            sockets += socket
            executor.execute { handle(socket) }
        }
    }

    private fun handle(socket: Socket) {
        try {
            socket.tcpNoDelay = true
            socket.soTimeout = Transport.HANDSHAKE_TIMEOUT_MS
            val outcome = Handshake.accept(
                socket, localId, localName, lookupPsk, pairingOpen(), Transport.HANDSHAKE_TIMEOUT_MS,
            )
            when (outcome) {
                is ServerOutcome.Connected -> bridge(socket, outcome.session)
                is ServerOutcome.Pairing -> {
                    if (!limiter.allow()) {
                        outcome.pending.decide(false)
                        Transport.closeQuietly(socket)
                        return
                    }
                    pairings += outcome.pending
                    onPairing(outcome.pending)
                }
                is ServerOutcome.Rejected -> {
                    limiter.recordFailure()
                    onError(outcome.reason)
                    sockets -= socket
                    Transport.closeQuietly(socket)
                }
            }
        } catch (error: Exception) {
            limiter.recordFailure()
            onError("worker connection failed: ${error.message ?: error.javaClass.simpleName}")
            sockets -= socket
            Transport.closeQuietly(socket)
        }
    }

    private fun bridge(secureSocket: Socket, session: SecureSession) {
        val target = Socket()
        try {
            target.tcpNoDelay = true
            target.connect(InetSocketAddress(targetHost, targetPort), 5_000)
        } catch (error: IOException) {
            onError("worker RPC is not reachable: ${error.message}")
            sockets -= secureSocket
            session.close()
            return
        }
        sockets += target
        peers.incrementAndGet()
        onPeerCount(peers.get())
        val finished = AtomicBoolean(false)
        fun finish() {
            if (finished.compareAndSet(false, true)) {
                session.close()
                Transport.closeQuietly(target)
                sockets -= target
                peers.decrementAndGet()
                onPeerCount(peers.get())
            }
        }
        executor.execute { pumpSecure(session, target, ::finish) }
        executor.execute { pumpTarget(target, session, ::finish) }
    }

    private fun pumpSecure(session: SecureSession, target: Socket, finish: () -> Unit) {
        val buffer = ByteArray(Transport.BUFFER_BYTES)
        try {
            while (running.get()) {
                val count = session.read(buffer)
                if (count < 0) break
                target.getOutputStream().write(buffer, 0, count)
                target.getOutputStream().flush()
            }
        } catch (_: IOException) {
            // A closed socket is the normal end of a relayed RPC connection.
        } finally {
            finish()
        }
    }

    private fun pumpTarget(target: Socket, session: SecureSession, finish: () -> Unit) {
        val buffer = ByteArray(Transport.BUFFER_BYTES)
        try {
            while (running.get()) {
                val count = target.getInputStream().read(buffer)
                if (count < 0) break
                session.write(buffer, 0, count)
            }
        } catch (_: IOException) {
            // Normal disconnect.
        } finally {
            finish()
        }
    }

    override fun close() {
        if (!running.compareAndSet(true, false)) {
            return
        }
        Transport.closeQuietly(server)
        sockets.forEach(Transport::closeQuietly)
        sockets.clear()
        pairings.forEach { it.close() }
        pairings.clear()
        executor.shutdownNow()
    }
}

/**
 * Controller side: a loopback listener the native engine connects to. Every
 * accepted connection is dialled to the worker and wrapped in the secure
 * channel, so the engine only ever sees local plaintext RPC.
 */
internal class SecureRelay(
    private val workerHost: String,
    private val workerPort: Int,
    private val localId: ByteArray,
    private val psk: ByteArray,
    private val onError: (String) -> Unit,
) : Closeable {
    private val server = ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))
    private val running = AtomicBoolean(true)
    private val sockets = ConcurrentHashMap.newKeySet<Socket>()
    private val executor = Executors.newCachedThreadPool(Transport.daemonThreads)

    val localPort: Int get() = server.localPort

    fun start() {
        thread(name = "ps-relay-accept", isDaemon = true) { acceptLoop() }
    }

    private fun acceptLoop() {
        while (running.get()) {
            val local = try {
                server.accept()
            } catch (_: IOException) {
                return
            }
            if (!running.get()) {
                Transport.closeQuietly(local)
                return
            }
            if (sockets.size >= Transport.MAX_CONNECTIONS) {
                Transport.closeQuietly(local)
                continue
            }
            sockets += local
            executor.execute { connect(local) }
        }
    }

    private fun connect(local: Socket) {
        val remote = Socket()
        try {
            remote.tcpNoDelay = true
            remote.connect(InetSocketAddress(workerHost, workerPort), 8_000)
            val session = Handshake.connect(remote, localId, psk, Transport.HANDSHAKE_TIMEOUT_MS)
            sockets += remote
            val finished = AtomicBoolean(false)
            fun finish() {
                if (finished.compareAndSet(false, true)) {
                    session.close()
                    Transport.closeQuietly(local)
                    sockets -= local
                    sockets -= remote
                }
            }
            executor.execute { pumpLocal(local, session, ::finish) }
            executor.execute { pumpSecure(session, local, ::finish) }
        } catch (error: RejectedException) {
            onError("worker rejected this device: ${error.reason}. Pair it again.")
            sockets -= local
            Transport.closeQuietly(local)
            Transport.closeQuietly(remote)
        } catch (error: Exception) {
            onError("cannot reach the worker: ${error.message ?: error.javaClass.simpleName}")
            sockets -= local
            Transport.closeQuietly(local)
            Transport.closeQuietly(remote)
        }
    }

    private fun pumpLocal(local: Socket, session: SecureSession, finish: () -> Unit) {
        val buffer = ByteArray(Transport.BUFFER_BYTES)
        try {
            while (running.get()) {
                val count = local.getInputStream().read(buffer)
                if (count < 0) break
                session.write(buffer, 0, count)
            }
        } catch (_: IOException) {
            // Normal disconnect.
        } finally {
            finish()
        }
    }

    private fun pumpSecure(session: SecureSession, local: Socket, finish: () -> Unit) {
        val buffer = ByteArray(Transport.BUFFER_BYTES)
        try {
            while (running.get()) {
                val count = session.read(buffer)
                if (count < 0) break
                local.getOutputStream().write(buffer, 0, count)
                local.getOutputStream().flush()
            }
        } catch (_: IOException) {
            // Normal disconnect.
        } finally {
            finish()
        }
    }

    override fun close() {
        if (!running.compareAndSet(true, false)) {
            return
        }
        Transport.closeQuietly(server)
        sockets.forEach(Transport::closeQuietly)
        sockets.clear()
        executor.shutdownNow()
    }
}

internal object PairingClient {
    fun begin(host: String, port: Int, localId: ByteArray, timeoutMs: Int = 15_000): ClientPairing {
        val socket = Socket()
        try {
            socket.tcpNoDelay = true
            socket.connect(InetSocketAddress(host, port), timeoutMs)
            return Handshake.beginPairing(socket, localId, timeoutMs)
        } catch (error: Exception) {
            Transport.closeQuietly(socket)
            throw error
        }
    }
}

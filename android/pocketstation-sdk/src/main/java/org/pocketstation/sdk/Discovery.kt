package org.pocketstation.sdk

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.util.concurrent.ConcurrentHashMap

/**
 * LAN discovery with an explicit manual-address fallback.
 *
 * Only the service name, a random device id and the transport port are
 * advertised. Discovery never carries prompts, keys or model metadata.
 */
internal class DiscoveryManager(context: Context) : Closeable {
    private val nsd: NsdManager? = context.getSystemService(NsdManager::class.java)
    private val registrations = mutableListOf<NsdManager.RegistrationListener>()
    private val discoveryLock = Mutex()

    private class Advertisement(
        private val manager: NsdManager?,
        private val listener: NsdManager.RegistrationListener,
        private val onClose: () -> Unit,
    ) : Closeable {
        override fun close() {
            runCatching { manager?.unregisterService(listener) }
            onClose()
        }
    }

    fun advertise(port: Int, workerId: String, name: String): Closeable? {
        val manager = nsd ?: return null
        val serviceInfo = NsdServiceInfo().apply {
            serviceName = "PocketStation-${name.take(24)}"
            serviceType = SERVICE_TYPE
            this.port = port
            setAttribute("v", "1")
            setAttribute("id", workerId)
            setAttribute("name", name.take(64))
        }
        val listener = object : NsdManager.RegistrationListener {
            override fun onServiceRegistered(info: NsdServiceInfo) = Unit
            override fun onRegistrationFailed(info: NsdServiceInfo, errorCode: Int) = Unit
            override fun onServiceUnregistered(info: NsdServiceInfo) = Unit
            override fun onUnregistrationFailed(info: NsdServiceInfo, errorCode: Int) = Unit
        }
        runCatching { manager.registerService(serviceInfo, NsdManager.PROTOCOL_DNS_SD, listener) }
            .onFailure { return null }
        synchronized(registrations) { registrations += listener }
        return Advertisement(manager, listener) {
            // Drop it from the close-all list as soon as this advertisement is
            // gone, so repeated start/stop does not accumulate stale listeners.
            synchronized(registrations) { registrations.remove(listener) }
        }
    }

    suspend fun discover(timeoutMs: Long): List<DiscoveredWorker> = discoveryLock.withLock {
        discoverLocked(timeoutMs)
    }

    private suspend fun discoverLocked(timeoutMs: Long): List<DiscoveredWorker> =
        withContext(Dispatchers.IO) {
            val manager = nsd ?: return@withContext emptyList()
            val found = ConcurrentHashMap<String, DiscoveredWorker>()
            val listener = object : NsdManager.DiscoveryListener {
                override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) = Unit
                override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) = Unit
                override fun onDiscoveryStarted(serviceType: String) = Unit
                override fun onDiscoveryStopped(serviceType: String) = Unit
                override fun onServiceLost(serviceInfo: NsdServiceInfo) = Unit

                override fun onServiceFound(serviceInfo: NsdServiceInfo) {
                    if (serviceInfo.serviceType != SERVICE_TYPE) return
                    runCatching {
                        manager.resolveService(
                            serviceInfo,
                            object : NsdManager.ResolveListener {
                                override fun onResolveFailed(info: NsdServiceInfo, errorCode: Int) = Unit

                                override fun onServiceResolved(info: NsdServiceInfo) {
                                    val id = info.attributes["id"]?.let { String(it, Charsets.UTF_8) }
                                        ?: return
                                    val host = info.host?.hostAddress ?: return
                                    if (info.port !in 1..65535) return
                                    found[id] = DiscoveredWorker(
                                        workerId = id,
                                        name = info.attributes["name"]
                                            ?.let { String(it, Charsets.UTF_8) }
                                            ?: info.serviceName.orEmpty(),
                                        host = host,
                                        port = info.port,
                                        paired = false,
                                    )
                                }
                            },
                        )
                    }
                }
            }
            runCatching {
                manager.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, listener)
            }.onFailure { return@withContext emptyList() }
            delay(timeoutMs.coerceIn(250, 10_000))
            runCatching { manager.stopServiceDiscovery(listener) }
            found.values.toList()
        }

    override fun close() {
        val copy = synchronized(registrations) {
            val result = registrations.toList()
            registrations.clear()
            result
        }
        copy.forEach { runCatching { nsd?.unregisterService(it) } }
    }

    companion object {
        const val SERVICE_TYPE = "_pocketstation._tcp."
    }
}

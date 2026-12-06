package org.pocketstation.sdk

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Embeddable Pocket Station client.
 *
 * One instance owns at most one worker listener and at most one loaded model.
 * Everything is disabled by default: [enable] only flips a flag, and no
 * service, discovery, socket or native inference starts until an explicit
 * operation asks for it.
 *
 * Threading: public suspend functions may be called from any dispatcher; the
 * blocking native and socket work runs on [Dispatchers.IO]. [close] and
 * [disable] block the calling thread while they release resources.
 */
class PocketStation internal constructor(
    private val appContext: Context,
    private val config: SdkConfig,
) : Closeable {
    private class WorkerRuntime(
        val endpoint: WorkerEndpoint,
        val server: SecureTransportServer,
        val advertisement: Closeable?,
        val rpcEndpoint: String,
    )

    private class Loaded(
        val handle: Long,
        val resolved: ResolvedModel,
        val relays: List<SecureRelay>,
        val model: ModelInfo,
        val engine: EngineInfo,
        val split: List<Float>,
        val endpoints: List<String>,
        val baseline: Boolean,
    )

    private val operationLock = Mutex()
    private val store: PairingStore = KeystorePairingStore(appContext)
    private val discovery = DiscoveryManager(appContext)
    private val pairingWindowUntil = AtomicLong(0L)

    private val _state = MutableStateFlow(State.DISABLED)
    val state: StateFlow<State> = _state.asStateFlow()

    private val _diagnostics = MutableStateFlow(Diagnostics())
    val diagnostics: StateFlow<Diagnostics> = _diagnostics.asStateFlow()

    private val _pairingCode = MutableStateFlow<String?>(null)
    val pairingCode: StateFlow<String?> = _pairingCode.asStateFlow()

    @Volatile
    private var enabled = false

    @Volatile
    private var closed = false

    @Volatile
    private var worker: WorkerRuntime? = null

    @Volatile
    private var loaded: Loaded? = null

    @Volatile
    private var rpcEndpoint: String? = null

    @Volatile
    private var pendingPairing: ServerPairing? = null

    @Volatile
    private var activeRequest = 0L

    /** Read-only view of the configuration this instance was created with. */
    val configuration: SdkConfig get() = config

    val role: Role get() = config.role

    /** Turn the SDK on. Idempotent; performs no I/O. */
    fun enable() {
        checkOpen()
        enabled = true
        if (_state.value == State.DISABLED || _state.value == State.CLOSED) {
            _state.value = State.IDLE
        }
        _diagnostics.update { it.copy(state = _state.value, lastError = null) }
    }

    /** Turn the SDK off and release the worker, model, service and sockets. */
    fun disable() {
        if (closed || !enabled) {
            return
        }
        enabled = false
        runBlocking {
            withContext(NonCancellable) {
                operationLock.withLock { releaseLocked() }
            }
        }
        _state.value = State.DISABLED
        _diagnostics.update { it.copy(state = State.DISABLED, activeGeneration = false) }
    }

    /**
     * Start serving on this device.
     *
     * Starts the in-process loopback RPC worker, the authenticated transport,
     * LAN discovery and the foreground service. The raw RPC listener stays on
     * 127.0.0.1; the pinned upstream API has no shutdown call, so it is
     * process-scoped and reused by later starts.
     */
    suspend fun startWorker(): WorkerEndpoint = withContext(Dispatchers.IO) {
        operationLock.withLock {
            checkEnabled()
            NativeBridge.requireAvailable()
            worker?.let { return@withLock it.endpoint }
            val rpc = ensureRpcEndpointLocked()
            val rpcPort = rpc.substringAfterLast(':').toIntOrNull()
                ?: throw PocketStationException("invalid loopback RPC endpoint")
            val localId = store.localId()
            val server = SecureTransportServer(
                requestedPort = config.securePort,
                localId = localId,
                localName = config.deviceName,
                lookupPsk = { id -> store.load(id) },
                pairingOpen = { System.currentTimeMillis() < pairingWindowUntil.get() },
                onPairing = ::onServerPairing,
                targetHost = "127.0.0.1",
                targetPort = rpcPort,
                onError = ::reportError,
                onPeerCount = { count ->
                    _diagnostics.update { it.copy(connectedWorkers = count) }
                },
            )
            try {
                server.start()
            } catch (error: Exception) {
                server.close()
                throw PocketStationException(
                    "cannot bind the worker transport on port ${config.securePort}: ${error.message}",
                    error,
                )
            }
            val advertisement = runCatching {
                discovery.advertise(server.port, Crypto.hex(localId), config.deviceName)
            }.getOrNull()
            if (advertisement == null) {
                _diagnostics.update {
                    it.copy(lastError = "LAN discovery is unavailable; use a manual address")
                }
            }
            val endpoint = WorkerEndpoint(
                workerId = Crypto.hex(localId),
                name = config.deviceName,
                host = Transport.localIpv4() ?: "127.0.0.1",
                port = server.port,
            )
            try {
                PocketStationService.start(appContext, "Serving on port ${server.port}")
            } catch (error: Exception) {
                // Android 12+ can refuse a background foreground-service start.
                // Do not leave a bound listener and a discovery record behind.
                runCatching { advertisement?.close() }
                server.close()
                throw error
            }
            worker = WorkerRuntime(endpoint, server, advertisement, rpc)
            if (loaded == null) {
                _state.value = State.SERVING
            }
            _diagnostics.update {
                it.copy(
                    state = _state.value,
                    workerEndpoint = "${endpoint.host}:${endpoint.port}",
                    connectedWorkers = 0,
                )
            }
            endpoint
        }
    }

    /** Stop serving. The model, if loaded, keeps running. */
    suspend fun stopWorker() = withContext(Dispatchers.IO) {
        operationLock.withLock { stopWorkerLocked() }
    }

    /**
     * Allow pairing for [durationMs]. Pairing requests are refused otherwise;
     * the remote code is shown through [pairingCode] and must be confirmed with
     * [confirmPairingCode].
     */
    suspend fun openPairingWindow(durationMs: Long = 120_000) = withContext(Dispatchers.IO) {
        checkEnabled()
        if (worker == null) {
            throw PocketStationException("start the worker before opening a pairing window")
        }
        pairingWindowUntil.set(
            System.currentTimeMillis() + durationMs.coerceIn(15_000L, 600_000L),
        )
    }

    /** Confirm or reject the waiting pairing after comparing the codes. */
    suspend fun confirmPairingCode(accept: Boolean): Boolean = withContext(Dispatchers.IO) {
        val pending = pendingPairing ?: throw PocketStationException("no pairing is waiting")
        pendingPairing = null
        _pairingCode.value = null
        val psk = try {
            pending.decide(accept)
        } catch (error: Exception) {
            reportError("pairing did not complete: ${error.message ?: "unknown error"}")
            null
        }
        if (psk != null) {
            store.save(pending.clientId, psk)
            true
        } else {
            false
        }
    }

    /** Discover workers on the current LAN. Manual addresses still work. */
    suspend fun discover(timeoutMs: Long = 3_000): List<DiscoveredWorker> {
        checkEnabled()
        return discovery.discover(timeoutMs).map { it.copy(paired = store.isPaired(it.workerId)) }
    }

    /** Start an interactive pairing. Compare `challenge.code` on both devices. */
    suspend fun pair(worker: DiscoveredWorker): PairingChallenge = withContext(Dispatchers.IO) {
        checkEnabled()
        NativeBridge.requireAvailable()
        val pending = try {
            PairingClient.begin(worker.host, worker.port, store.localId())
        } catch (error: Exception) {
            throw PocketStationException(
                "cannot start pairing with ${worker.name}: ${error.message ?: "connection failed"}",
                error,
            )
        }
        PairingChallenge(
            code = pending.code,
            workerId = pending.peerId,
            workerName = pending.peerName,
            host = worker.host,
            port = worker.port,
            continuation = pending,
        )
    }

    /** Complete signing the SDK's response and store the pairing key. */
    suspend fun confirmPairing(
        challenge: PairingChallenge,
        accept: Boolean = true,
    ): WorkerEndpoint? = withContext(Dispatchers.IO) {
        val pending = challenge.continuation as? ClientPairing
            ?: throw PocketStationException("pairing challenge is not usable")
        if (!accept) {
            pending.reject()
            return@withContext null
        }
        val psk = try {
            pending.confirm()
        } catch (error: Exception) {
            throw PocketStationException(
                "pairing did not complete: ${error.message ?: "rejected"}",
                error,
            )
        }
        store.save(challenge.workerId, psk)
        WorkerEndpoint(challenge.workerId, challenge.workerName, challenge.host, challenge.port)
    }

    /**
     * Load a model on this device and place it across [workers] (empty runs a
     * local CPU baseline).
     *
     * The controller probes every worker through its encrypted relay, plans
     * contiguous layer ranges from probed capacity and the explicit per-worker
     * budget, and refuses a plan that does not fit. Effective allocation after
     * loading is read back from the backend log; the plan is only a request.
     */
    suspend fun loadModel(
        source: ModelSource,
        workers: List<WorkerEndpoint> = emptyList(),
        ctx: Int = 512,
        reusePrefix: Boolean = true,
    ): LoadedModel = withContext(Dispatchers.IO) {
        operationLock.withLock {
            checkEnabled()
            NativeBridge.requireAvailable()
            if (loaded != null) {
                throw PocketStationException("a model is already loaded; unload it first")
            }
            if (workers.size > MAX_WORKERS) {
                throw PocketStationException("at most $MAX_WORKERS workers are supported by this SDK")
            }
            if (ctx !in 1..MAX_CONTEXT) {
                throw PocketStationException("ctx must be 1..$MAX_CONTEXT")
            }
            val resolved = resolveSource(source)
            val relays = mutableListOf<SecureRelay>()
            var handle = 0L
            try {
                val free = LongArray(workers.size)
                val caps = LongArray(workers.size) { config.workerMemoryBudgetBytes }
                for ((index, endpoint) in workers.withIndex()) {
                    val psk = store.load(endpoint.workerId)
                        ?: throw PocketStationException(
                            "${endpoint.name} is not paired with this device",
                        )
                    val relay = SecureRelay(
                        endpoint.host, endpoint.port, store.localId(), psk, ::reportError,
                    )
                    relay.start()
                    relays += relay
                    val capacity = NativeBridge.probeWorker("127.0.0.1:${relay.localPort}", 3_000)
                    if (capacity.devices <= 0) {
                        throw PocketStationException("${endpoint.name} reports no RPC device")
                    }
                    free[index] = capacity.freeBytes
                    _diagnostics.update { it.copy(workerLatencyMs = capacity.probeMs) }
                }
                val model = NativeBridge.inspectModel(resolved.path, ctx)
                if (ctx.toLong() > model.contextLength) {
                    throw PocketStationException(
                        "ctx $ctx exceeds the model's trained context ${model.contextLength}",
                    )
                }
                val baseline = workers.isEmpty()
                val plan = if (baseline) {
                    null
                } else {
                    NativeBridge.planModel(resolved.path, ctx, 0L, free, caps)
                }
                val split = plan?.split?.toFloatArray() ?: FloatArray(0)
                _state.value = State.LOADING
                _diagnostics.update { it.copy(state = State.LOADING, lastError = null) }
                PocketStationService.start(
                    appContext,
                    if (baseline) "Loading a model locally" else "Loading a distributed model",
                )
                handle = NativeBridge.sessionCreate(
                    resolved.path,
                    ctx,
                    config.workerThreads,
                    relays.map { "127.0.0.1:${it.localPort}" }.toTypedArray(),
                    split,
                    baseline,
                    reusePrefix,
                )
                val ready = awaitReady(handle)
                val endpoints = relays.map { "127.0.0.1:${it.localPort}" }
                val state = Loaded(
                    handle = handle,
                    resolved = resolved,
                    relays = relays.toList(),
                    model = model,
                    engine = ready.info,
                    split = plan?.split ?: emptyList(),
                    endpoints = endpoints,
                    baseline = baseline,
                )
                loaded = state
                _state.value = if (worker != null) State.SERVING else State.READY
                if (worker != null) {
                    PocketStationService.update(appContext, "Serving and running a model")
                }
                _diagnostics.update {
                    it.copy(
                        state = _state.value,
                        modelPlacement = ready.info.placement,
                        controllerFreeBytes = plan?.controllerAvailableBytes ?: 0L,
                        lastError = null,
                    )
                }
                LoadedModel(
                    source = source,
                    info = model,
                    engine = ready.info,
                    split = state.split,
                    workerEndpoints = endpoints,
                    baseline = baseline,
                )
            } catch (error: Exception) {
                if (handle != 0L) {
                    runCatching { NativeBridge.sessionDestroy(handle) }
                }
                relays.forEach { runCatching { it.close() } }
                runCatching { resolved.descriptor?.close() }
                _state.value = if (worker != null) State.SERVING else State.IDLE
                _diagnostics.update {
                    it.copy(state = _state.value, lastError = error.message?.take(300))
                }
                throw if (error is PocketStationException) error
                else PocketStationException(error.message ?: "model load failed", error)
            }
        }
    }

    /** Unload the model, release the descriptor and close the worker relays. */
    suspend fun unloadModel() = withContext(Dispatchers.IO) {
        operationLock.withLock { unloadLocked() }
    }

    /** Clear KV memory and the reused prefix while keeping weights resident. */
    suspend fun resetConversation() = withContext(Dispatchers.IO) {
        val session = loaded ?: throw PocketStationException("no model is loaded")
        if (_state.value == State.GENERATING) {
            throw PocketStationException("cancel the running generation first")
        }
        NativeBridge.sessionReset(session.handle)
    }

    /**
     * Generate text as a genuinely incremental stream: each [GenerationEvent.Token]
     * carries bytes the backend produced for the tokens delivered so far. A
     * multi-byte character split across tokens is joined instead of corrupted.
     * The stream always ends with Completed, Cancelled or Failed.
     */
    fun generate(prompt: String, maxTokens: Int = 64): Flow<GenerationEvent> = flow {
        val session = loaded ?: throw PocketStationException("load a model before generating")
        if (prompt.isEmpty()) throw PocketStationException("prompt is empty")
        if (maxTokens !in 1..MAX_TOKENS) {
            throw PocketStationException("maxTokens must be 1..$MAX_TOKENS")
        }
        if (_state.value == State.GENERATING) {
            throw PocketStationException("a generation is already running")
        }
        val request = NativeBridge.sessionGenerate(
            session.handle,
            prompt.toByteArray(Charsets.UTF_8),
            maxTokens,
        )
        activeRequest = request
        _state.value = State.GENERATING
        _diagnostics.update { it.copy(state = State.GENERATING, activeGeneration = true) }
        val decoder = Utf8StreamDecoder()
        var index = 0
        var finished = false
        try {
            while (!finished) {
                // unloadModel()/close() remove the native handle. Without this
                // check the poll would return an empty event forever and the
                // collecting coroutine would spin until it was cancelled.
                if (loaded?.handle != session.handle) {
                    emit(GenerationEvent.Failed(-1, "the model was unloaded during generation"))
                    finished = true
                    break
                }
                when (val event = NativeBridge.sessionPoll(session.handle, POLL_TIMEOUT_MS)) {
                    is NativeEvent.Token -> if (event.requestId == request) {
                        val text = decoder.push(event.bytes)
                        if (text.isNotEmpty()) {
                            emit(GenerationEvent.Token(text, index++))
                        }
                    }
                    is NativeEvent.Done -> if (event.requestId == request) {
                        val tail = decoder.flush()
                        if (tail.isNotEmpty()) {
                            emit(GenerationEvent.Token(tail, index++))
                        }
                        emit(GenerationEvent.Completed(event.metrics))
                        publishMetrics(event.metrics)
                        finished = true
                    }
                    is NativeEvent.Cancelled -> if (event.requestId == request) {
                        val tail = decoder.flush()
                        if (tail.isNotEmpty()) {
                            emit(GenerationEvent.Token(tail, index++))
                        }
                        emit(GenerationEvent.Cancelled(event.metrics))
                        publishMetrics(event.metrics)
                        finished = true
                    }
                    is NativeEvent.Error -> if (event.requestId == request) {
                        emit(GenerationEvent.Failed(event.code, event.message))
                        _diagnostics.update { it.copy(lastError = event.message.take(300)) }
                        finished = true
                    }
                    NativeEvent.Closed -> throw PocketStationException(
                        "the native session closed during generation",
                    )
                    else -> Unit
                }
            }
        } finally {
            activeRequest = 0L
            if (!finished && loaded?.handle == session.handle) {
                NativeBridge.sessionCancel(session.handle, request)
                awaitTerminal(session.handle, request)
            }
            if (_state.value == State.GENERATING) {
                _state.value = if (worker != null) State.SERVING else State.READY
            }
            if (_state.value != State.CLOSED) {
                _diagnostics.update { it.copy(state = _state.value, activeGeneration = false) }
            }
        }
    }.flowOn(Dispatchers.IO)

    /** Stop the request that is currently streaming, if any. */
    suspend fun cancelGeneration() {
        val session = loaded ?: return
        val request = activeRequest
        if (request != 0L) {
            NativeBridge.sessionCancel(session.handle, request)
        }
    }

    override fun close() {
        if (closed) {
            return
        }
        closed = true
        enabled = false
        runBlocking {
            withContext(NonCancellable) {
                operationLock.withLock { releaseLocked() }
            }
        }
        discovery.close()
        _state.value = State.CLOSED
        _diagnostics.update { it.copy(state = State.CLOSED, activeGeneration = false) }
        synchronized(Companion) {
            if (instance === this) {
                instance = null
            }
        }
    }

    private fun releaseLocked() {
        unloadLocked()
        stopWorkerLocked()
        pendingPairing?.close()
        pendingPairing = null
        _pairingCode.value = null
    }

    private fun stopWorkerLocked() {
        val runtime = worker ?: return
        worker = null
        runCatching { runtime.advertisement?.close() }
        runtime.server.close()
        pendingPairing?.close()
        pendingPairing = null
        _pairingCode.value = null
        _diagnostics.update {
            it.copy(workerEndpoint = null, connectedWorkers = 0)
        }
        _state.value = if (loaded != null) State.READY else State.IDLE
        if (loaded == null) {
            PocketStationService.stop(appContext)
        }
    }

    private fun unloadLocked() {
        val session = loaded ?: return
        loaded = null
        runCatching { NativeBridge.sessionDestroy(session.handle) }
        session.relays.forEach { runCatching { it.close() } }
        runCatching { session.resolved.descriptor?.close() }
        activeRequest = 0L
        _state.value = if (worker != null) State.SERVING else State.IDLE
        _diagnostics.update {
            it.copy(state = _state.value, modelPlacement = emptyList(), activeGeneration = false)
        }
        if (worker == null) {
            PocketStationService.stop(appContext)
        }
    }

    private fun ensureRpcEndpointLocked(): String {
        rpcEndpoint?.let { return it }
        val cacheRoot = File(appContext.filesDir, "worker-cache")
        if (!cacheRoot.exists() && !cacheRoot.mkdirs()) {
            throw PocketStationException("cannot create the worker cache directory")
        }
        runCatching { NativeBridge.cachePrune(cacheRoot.absolutePath, cacheBudgetBytes()) }
        runCatching { NativeBridge.cacheStats(cacheRoot.absolutePath) }.getOrNull()?.let { stats ->
            _diagnostics.update { it.copy(cacheBytes = stats["bytes"]?.toLongOrNull() ?: 0L) }
        }
        var lastError: String? = null
        repeat(3) {
            val endpoint = "127.0.0.1:${Transport.ephemeralLoopbackPort()}"
            try {
                val code = NativeBridge.workerStart(
                    endpoint,
                    cacheRoot.absolutePath,
                    config.workerThreads,
                    WORKER_START_TIMEOUT_MS,
                )
                if (code == NATIVE_WORKER_OK || code == NATIVE_WORKER_ALREADY_STARTED) {
                    rpcEndpoint = endpoint
                    return endpoint
                }
            } catch (error: PocketStationException) {
                lastError = error.message
            }
        }
        throw PocketStationException(lastError ?: "cannot start the in-process RPC worker")
    }

    private fun cacheBudgetBytes(): Long =
        (config.workerMemoryBudgetBytes / 4).coerceIn(64L * 1024L * 1024L, 2L * 1024L * 1024L * 1024L)

    private fun resolveSource(source: ModelSource): ResolvedModel = when (source) {
        is ModelSource.Path -> {
            val file = File(source.path)
            if (!file.isFile || !file.canRead()) {
                throw PocketStationException("model path is not a readable file: ${source.path}")
            }
            ResolvedModel(source.path, null, source)
        }
        is ModelSource.Descriptor -> {
            val descriptor = source.descriptor
            val fd = runCatching { descriptor.fd }.getOrDefault(-1)
            if (fd < 0) {
                throw PocketStationException("model descriptor is closed")
            }
            ResolvedModel("/proc/self/fd/$fd", descriptor, source)
        }
        is ModelSource.Uri -> {
            val descriptor = appContext.contentResolver.openFileDescriptor(source.uri, "r")
                ?: throw PocketStationException("cannot open the model URI")
            val fd = runCatching { descriptor.fd }.getOrDefault(-1)
            if (fd < 0) {
                runCatching { descriptor.close() }
                throw PocketStationException("the model URI did not provide a usable descriptor")
            }
            ResolvedModel("/proc/self/fd/$fd", descriptor, source)
        }
    }

    private fun awaitReady(handle: Long): NativeEvent.Ready {
        val deadline = System.currentTimeMillis() + LOAD_TIMEOUT_MS
        while (System.currentTimeMillis() < deadline) {
            when (val event = NativeBridge.sessionPoll(handle, POLL_TIMEOUT_MS)) {
                is NativeEvent.Ready -> return event
                is NativeEvent.LoadFailed -> throw PocketStationException(event.message)
                NativeEvent.Closed -> throw PocketStationException(
                    "native session closed during model load",
                )
                else -> Unit
            }
            when (NativeBridge.sessionState(handle)) {
                NATIVE_FAILED -> throw PocketStationException("model load failed")
                NATIVE_CLOSED -> throw PocketStationException(
                    "native session closed during model load",
                )
            }
        }
        throw PocketStationException("model load timed out after ${LOAD_TIMEOUT_MS / 1000}s")
    }

    private fun awaitTerminal(handle: Long, request: Long) {
        val deadline = System.currentTimeMillis() + CANCEL_DRAIN_MS
        while (System.currentTimeMillis() < deadline) {
            when (val event = NativeBridge.sessionPoll(handle, 100)) {
                is NativeEvent.Token -> Unit
                is NativeEvent.Done -> if (event.requestId == request) return
                is NativeEvent.Cancelled -> if (event.requestId == request) return
                is NativeEvent.Error -> if (event.requestId == request) return
                NativeEvent.Closed -> return
                else -> Unit
            }
        }
    }

    private fun publishMetrics(metrics: GenerationMetrics) {
        _diagnostics.update { it.copy(lastMetrics = metrics) }
    }

    private fun onServerPairing(pending: ServerPairing) {
        val current = pendingPairing
        if (current != null && current !== pending) {
            runCatching { pending.decide(false) }
            return
        }
        pendingPairing = pending
        _pairingCode.value = pending.code
    }

    private fun reportError(message: String) {
        if (message.isBlank()) return
        _diagnostics.update { it.copy(lastError = message.take(300)) }
    }

    private fun checkOpen() {
        if (closed) {
            throw PocketStationException("this PocketStation instance is closed")
        }
    }

    private fun checkEnabled() {
        checkOpen()
        if (!enabled) {
            throw PocketStationException("call enable() before using the SDK")
        }
    }

    companion object {
        const val MAX_WORKERS = 8
        const val MAX_CONTEXT = 32_768
        const val MAX_TOKENS = 4096

        private const val POLL_TIMEOUT_MS = 250
        private const val LOAD_TIMEOUT_MS = 180_000L
        private const val CANCEL_DRAIN_MS = 5_000L
        private const val WORKER_START_TIMEOUT_MS = 8_000

        private const val NATIVE_WORKER_OK = 0
        private const val NATIVE_WORKER_ALREADY_STARTED = 1
        private const val NATIVE_FAILED = 4
        private const val NATIVE_CLOSED = 5

        @Volatile
        private var instance: PocketStation? = null

        /** True when the arm64-v8a native library can be loaded on this device. */
        fun isNativeAvailable(): Boolean = NativeBridge.available

        /** Process-wide instance; a changed configuration replaces the old one. */
        fun get(context: Context, config: SdkConfig): PocketStation = synchronized(Companion) {
            val existing = instance
            if (existing != null && existing.config == config) {
                return existing
            }
            existing?.close()
            PocketStation(context.applicationContext, config).also { instance = it }
        }
    }
}

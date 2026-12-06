package org.pocketstation.sdk

/**
 * Declarations for the JNI library. Never call these directly from an app;
 * [PocketStation] wraps them with validation, error mapping and lifecycle.
 *
 * The library is arm64-v8a only. Loading is guarded so an x86_64 emulator or a
 * build without the AAR reports a clear error instead of crashing the process.
 */
internal object NativeBridge {
    private val loadResult: Result<Unit> = runCatching {
        System.loadLibrary("pocketstation_android")
    }

    val available: Boolean get() = loadResult.isSuccess

    fun requireAvailable() {
        if (!available) {
            throw PocketStationException(
                "Pocket Station native library (arm64-v8a) is not available on this device. " +
                    "Physical devices are supported; 32-bit and x86 emulators are not.",
                loadResult.exceptionOrNull(),
            )
        }
    }

    private fun checkOutput(text: String): String {
        val error = Protocol.errorOf(text)
        if (error != null) {
            throw PocketStationException(error)
        }
        return text
    }

    fun version(): String {
        requireAvailable()
        return nativeVersion()
    }

    fun inspectModel(path: String, ctx: Int): ModelInfo =
        Protocol.parseModel(checkOutput(nativeInspectModel(path, ctx)))

    fun planModel(
        path: String,
        ctx: Int,
        controllerAvailable: Long,
        workerFree: LongArray,
        workerCaps: LongArray,
    ): PlanInfo = Protocol.parsePlan(
        checkOutput(nativePlanModel(path, ctx, controllerAvailable, workerFree, workerCaps)),
    )

    fun probeWorker(endpoint: String, timeoutMs: Int): WorkerCapacity {
        val fields = Protocol.parseStringMap(checkOutput(nativeProbeWorker(endpoint, timeoutMs)))
        return WorkerCapacity(
            freeBytes = fields["free"]?.toLongOrNull() ?: 0L,
            totalBytes = fields["total"]?.toLongOrNull() ?: 0L,
            protocol = fields["protocol"].orEmpty(),
            devices = fields["devices"]?.toIntOrNull() ?: 0,
            probeMs = fields["probe_ms"]?.toDoubleOrNull()?.toLong() ?: 0L,
        )
    }

    fun sessionCreate(
        path: String,
        ctx: Int,
        threads: Int,
        endpoints: Array<String>,
        split: FloatArray,
        baseline: Boolean,
        reusePrefix: Boolean,
    ): Long {
        requireAvailable()
        return nativeCall("cannot create the native session") {
            nativeSessionCreate(path, ctx, threads, endpoints, split, baseline, reusePrefix)
        }
    }

    fun sessionGenerate(handle: Long, prompt: ByteArray, maxTokens: Int): Long {
        requireAvailable()
        return nativeCall("cannot start generation") {
            nativeSessionGenerate(handle, prompt, maxTokens)
        }
    }

    private inline fun nativeCall(context: String, body: () -> Long): Long = try {
        body()
    } catch (error: IllegalStateException) {
        throw PocketStationException(error.message ?: context, error)
    }

    fun sessionPoll(handle: Long, timeoutMs: Int): NativeEvent =
        Protocol.parseEvent(nativeSessionPoll(handle, timeoutMs))

    fun sessionState(handle: Long): Int = nativeSessionState(handle)

    fun sessionInfo(handle: Long): Map<String, String> =
        Protocol.parseStringMap(nativeSessionInfo(handle))

    fun sessionPlacement(handle: Long): List<PlacementEntry> {
        val fields = sessionInfo(handle)
        return Protocol.parsePlacement(fields["alloc"].orEmpty())
    }

    fun sessionCancel(handle: Long, requestId: Long) = nativeSessionCancel(handle, requestId)

    fun sessionReset(handle: Long) = nativeSessionReset(handle)

    fun sessionDestroy(handle: Long) = nativeSessionDestroy(handle)

    fun workerStart(endpoint: String, cacheRoot: String, threads: Int, timeoutMs: Int): Int {
        requireAvailable()
        return try {
            nativeWorkerStart(endpoint, cacheRoot, threads, timeoutMs)
        } catch (error: IllegalStateException) {
            throw PocketStationException(
                error.message ?: "cannot start the in-process RPC worker",
                error,
            )
        }
    }

    fun workerEndpoint(): String {
        requireAvailable()
        return nativeWorkerEndpoint()
    }

    fun cacheStats(root: String): Map<String, String> =
        Protocol.parseStringMap(checkOutput(nativeCacheStats(root)))

    fun cachePrune(root: String, maxBytes: Long): Map<String, String> =
        Protocol.parseStringMap(checkOutput(nativeCachePrune(root, maxBytes)))

    fun cacheClear(root: String): Map<String, String> =
        Protocol.parseStringMap(checkOutput(nativeCacheClear(root)))

    // @JvmName keeps the JVM symbol exact: Kotlin mangles internal member
    // names, and a mangled name would not match the C++ JNI exports.
    @JvmName("nativeAbiVersion")
    external fun nativeAbiVersion(): Int

    @JvmName("nativeVersion")
    external fun nativeVersion(): String

    @JvmName("nativeMachine")
    external fun nativeMachine(): String

    @JvmName("nativeInspectModel")
    external fun nativeInspectModel(path: String, ctx: Int): String

    @JvmName("nativePlanModel")
    external fun nativePlanModel(
        path: String,
        ctx: Int,
        controllerAvailable: Long,
        workerFree: LongArray,
        workerCaps: LongArray,
    ): String

    @JvmName("nativeProbeWorker")
    external fun nativeProbeWorker(endpoint: String, timeoutMs: Int): String

    @JvmName("nativeSessionCreate")
    external fun nativeSessionCreate(
        model: String,
        ctx: Int,
        threads: Int,
        endpoints: Array<String>,
        split: FloatArray,
        baseline: Boolean,
        reusePrefix: Boolean,
    ): Long

    @JvmName("nativeSessionGenerate")
    external fun nativeSessionGenerate(handle: Long, prompt: ByteArray, maxTokens: Int): Long

    @JvmName("nativeSessionPoll")
    external fun nativeSessionPoll(handle: Long, timeoutMs: Int): String

    @JvmName("nativeSessionState")
    external fun nativeSessionState(handle: Long): Int

    @JvmName("nativeSessionInfo")
    external fun nativeSessionInfo(handle: Long): String

    @JvmName("nativeSessionCancel")
    external fun nativeSessionCancel(handle: Long, requestId: Long)

    @JvmName("nativeSessionReset")
    external fun nativeSessionReset(handle: Long)

    @JvmName("nativeSessionDestroy")
    external fun nativeSessionDestroy(handle: Long)

    @JvmName("nativeWorkerStart")
    external fun nativeWorkerStart(
        endpoint: String,
        cacheRoot: String,
        threads: Int,
        timeoutMs: Int,
    ): Int

    @JvmName("nativeWorkerEndpoint")
    external fun nativeWorkerEndpoint(): String

    @JvmName("nativeCacheStats")
    external fun nativeCacheStats(root: String): String

    @JvmName("nativeCachePrune")
    external fun nativeCachePrune(root: String, maxBytes: Long): String

    @JvmName("nativeCacheClear")
    external fun nativeCacheClear(root: String): String
}

internal data class WorkerCapacity(
    val freeBytes: Long,
    val totalBytes: Long,
    val protocol: String,
    val devices: Int,
    val probeMs: Long,
)

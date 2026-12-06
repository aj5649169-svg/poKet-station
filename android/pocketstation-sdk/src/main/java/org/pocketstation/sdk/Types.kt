package org.pocketstation.sdk

import android.os.ParcelFileDescriptor

/** Which half of the system this app uses by default. Either role may serve. */
enum class Role {
    CONTROLLER,
    WORKER,
}

enum class State {
    DISABLED,
    IDLE,
    LOADING,
    READY,
    GENERATING,
    SERVING,
    FAILED,
    CLOSED,
}

/**
 * Immutable SDK configuration.
 *
 * Nothing starts until [PocketStation.enable] is called and an explicit
 * operation begins: no service, no discovery, no socket and no native load.
 */
data class SdkConfig(
    val role: Role,
    val deviceName: String,
    /** Worker secure transport port. 0 asks the OS for an ephemeral port. */
    val securePort: Int = 0,
    /** llama.cpp threads on this device (worker graphs and local baseline). */
    val workerThreads: Int = 2,
    /** Explicit per-worker model memory budget; never inferred from installed RAM. */
    val workerMemoryBudgetBytes: Long = 2L * 1024L * 1024L * 1024L,
) {
    init {
        require(deviceName.isNotBlank() && deviceName.length <= 64) {
            "deviceName must be 1..64 characters"
        }
        require(securePort == 0 || securePort in 1024..65535) {
            "securePort must be 0 or 1024..65535"
        }
        require(workerThreads in 1..16) { "workerThreads must be 1..16" }
        require(workerMemoryBudgetBytes in MIN_BUDGET..MAX_BUDGET) {
            "workerMemoryBudgetBytes must be ${MIN_BUDGET}..${MAX_BUDGET}"
        }
    }

    companion object {
        const val MIN_BUDGET: Long = 128L * 1024L * 1024L
        const val MAX_BUDGET: Long = 64L * 1024L * 1024L * 1024L
    }
}

data class WorkerEndpoint(
    val workerId: String,
    val name: String,
    val host: String,
    val port: Int,
)

data class DiscoveredWorker(
    val workerId: String,
    val name: String,
    val host: String,
    val port: Int,
    val paired: Boolean,
)

/** The user compares [code] on both devices before either side confirms. */
class PairingChallenge internal constructor(
    val code: String,
    val workerId: String,
    val workerName: String,
    val host: String,
    val port: Int,
    internal val continuation: Any,
) {
    override fun toString(): String =
        "PairingChallenge(code=$code, workerId=$workerId, workerName=$workerName)"
}

data class PlacementEntry(
    val label: String,
    val bytes: Long,
    val layers: Int,
)

data class ModelInfo(
    val fileBytes: Long,
    val weightBytes: Long,
    val blockCount: Int,
    val contextLength: Long,
    val kvBytesPerLayer: Long,
    val precision: String,
    val architecture: String,
)

data class PlanInfo(
    val split: List<Float>,
    val requiredBytes: Long,
    val usableBytes: Long,
    val controllerAvailableBytes: Long,
    val nodes: List<String>,
)

data class EngineInfo(
    val modelBytes: Long,
    val params: Long,
    val context: Int,
    val reuseActive: Boolean,
    val loadMs: Double,
    val placement: List<PlacementEntry>,
)

data class LoadedModel(
    val source: ModelSource,
    val info: ModelInfo,
    val engine: EngineInfo,
    val split: List<Float>,
    val workerEndpoints: List<String>,
    val baseline: Boolean,
)

data class GenerationMetrics(
    val promptTokens: Int,
    val outputTokens: Int,
    val ttftMs: Double,
    val totalMs: Double,
    val prefillMs: Double,
    val matchedPrefix: Int,
    val reusedPrefix: Int,
    val evaluatedPrompt: Int,
    val reuseReason: String,
) {
    val decodeTokensPerSecond: Double
        get() {
            val decodeSeconds = (totalMs - ttftMs) / 1000.0
            val decoded = outputTokens - 1
            return if (decoded > 0 && decodeSeconds > 0.0) decoded / decodeSeconds else 0.0
        }
}

sealed interface GenerationEvent {
    /** Incremental text produced by the backend since the previous event. */
    data class Token(val text: String, val index: Int) : GenerationEvent

    data class Completed(val metrics: GenerationMetrics) : GenerationEvent

    data class Cancelled(val metrics: GenerationMetrics) : GenerationEvent

    data class Failed(val code: Int, val message: String) : GenerationEvent
}

data class Diagnostics(
    val state: State = State.DISABLED,
    val workerEndpoint: String? = null,
    val connectedWorkers: Int = 0,
    val modelPlacement: List<PlacementEntry> = emptyList(),
    val lastMetrics: GenerationMetrics? = null,
    val lastError: String? = null,
    val cacheBytes: Long = 0,
    /** Last successful RPC probe, a coarse LAN round-trip observation. */
    val workerLatencyMs: Long? = null,
    /** Controller memory the planner observed; 0 when no plan was requested. */
    val controllerFreeBytes: Long = 0,
    val activeGeneration: Boolean = false,
)

/**
 * Where the GGUF comes from.
 *
 * [Path] is a real file (for example copied into app storage).
 * [Uri] and [Descriptor] avoid copying: the SDK keeps the descriptor open and
 * gives llama.cpp `/proc/self/fd/<fd>`, so the file is mmapped in place. The SDK
 * owns the descriptor once passed and closes it on unload.
 */
sealed class ModelSource {
    data class Path(val path: String) : ModelSource()

    class Uri(val uri: android.net.Uri) : ModelSource()

    class Descriptor(val descriptor: ParcelFileDescriptor, val label: String = "content") :
        ModelSource()

}

/** A model path plus the descriptor that must stay open while it is mmapped. */
internal class ResolvedModel(
    val path: String,
    val descriptor: ParcelFileDescriptor?,
    val source: ModelSource,
)

internal fun Long.toMiB(): String =
    String.format(java.util.Locale.US, "%.1f MiB", this.toDouble() / (1024.0 * 1024.0))

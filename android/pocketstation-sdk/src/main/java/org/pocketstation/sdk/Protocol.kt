package org.pocketstation.sdk

import java.util.Base64

/**
 * Parsers for the native event and diagnostic strings.
 *
 * The wire format is one line of `|`-separated fields with base64 payloads, so
 * arbitrary token bytes and error text cannot break framing. Kept free of
 * Android types so it is covered by JVM unit tests.
 */
internal sealed interface NativeEvent {
    data class Ready(val info: EngineInfo) : NativeEvent

    data class LoadFailed(val message: String) : NativeEvent

    data class Token(val requestId: Long, val bytes: ByteArray) : NativeEvent

    data class Done(val requestId: Long, val metrics: GenerationMetrics) : NativeEvent

    data class Cancelled(val requestId: Long, val metrics: GenerationMetrics) : NativeEvent

    data class Error(val requestId: Long, val code: Int, val message: String) : NativeEvent

    data object Empty : NativeEvent

    data object Closed : NativeEvent
}

internal object Protocol {
    fun parseEvent(line: String): NativeEvent {
        if (line.isEmpty()) {
            return NativeEvent.Empty
        }
        val parts = line.split('|')
        return when (parts.first()) {
            "READY" -> NativeEvent.Ready(parseReady(parts))
            "LOAD_FAILED" -> NativeEvent.LoadFailed(decodeText(parts.getOrNull(1).orEmpty()))
            "TOKEN" -> {
                val request = parts.getOrNull(1)?.toLongOrNull() ?: return NativeEvent.Empty
                NativeEvent.Token(request, decodeBytes(parts.getOrNull(2).orEmpty()))
            }
            "DONE" -> {
                val request = parts.getOrNull(1)?.toLongOrNull() ?: return NativeEvent.Empty
                NativeEvent.Done(request, parseMetrics(parts, 2))
            }
            "CANCELLED" -> {
                val request = parts.getOrNull(1)?.toLongOrNull() ?: return NativeEvent.Empty
                NativeEvent.Cancelled(request, parseMetrics(parts, 2))
            }
            "ERROR" -> {
                val request = parts.getOrNull(1)?.toLongOrNull() ?: return NativeEvent.Empty
                NativeEvent.Error(
                    request,
                    parts.getOrNull(2)?.toIntOrNull() ?: -1,
                    decodeText(parts.getOrNull(3).orEmpty()),
                )
            }
            else -> NativeEvent.Empty
        }
    }

    private fun parseReady(parts: List<String>): EngineInfo {
        val allocation = parsePairs(parts.getOrNull(6).orEmpty())
        val layers = parsePairs(parts.getOrNull(7).orEmpty())
        val layerByName = layers.associate { it.first to it.second }
        return EngineInfo(
            modelBytes = parts.getOrNull(1)?.toLongOrNull() ?: 0L,
            params = parts.getOrNull(2)?.toLongOrNull() ?: 0L,
            context = parts.getOrNull(3)?.toIntOrNull() ?: 0,
            reuseActive = parts.getOrNull(4) == "1",
            loadMs = parts.getOrNull(5)?.toDoubleOrNull() ?: 0.0,
            placement = allocation.map { (label, bytes) ->
                PlacementEntry(label, bytes, (layerByName[label] ?: 0L).toInt())
            },
        )
    }

    private fun parseMetrics(parts: List<String>, offset: Int): GenerationMetrics {
        fun value(index: Int): Long = parts.getOrNull(offset + index)?.toLongOrNull() ?: 0L
        return GenerationMetrics(
            promptTokens = value(0).toInt(),
            outputTokens = value(1).toInt(),
            ttftMs = value(2) / 1000.0,
            totalMs = value(3) / 1000.0,
            prefillMs = value(4) / 1000.0,
            matchedPrefix = value(5).toInt(),
            reusedPrefix = value(6).toInt(),
            evaluatedPrompt = value(7).toInt(),
            reuseReason = parts.getOrNull(offset + 8).orEmpty(),
        )
    }

    fun parseModel(text: String): ModelInfo {
        val fields = parseStringMap(text)
        fun number(key: String): Long = fields[key]?.toLongOrNull() ?: 0L
        return ModelInfo(
            fileBytes = number("bytes"),
            weightBytes = number("weight_bytes"),
            blockCount = number("blocks").toInt(),
            contextLength = number("ctx_train"),
            kvBytesPerLayer = number("kv_per_layer"),
            precision = fields["precision"].orEmpty(),
            architecture = fields["arch"].orEmpty(),
        )
    }

    fun parsePlan(text: String): PlanInfo {
        val fields = parseStringMap(text)
        fun number(key: String): Long = fields[key]?.toLongOrNull() ?: 0L
        val split = fields["split"].orEmpty()
            .split(',')
            .filter { it.isNotEmpty() }
            .mapNotNull { it.toFloatOrNull() }
        val nodes = fields["nodes"].orEmpty()
            .split(',')
            .filter { it.isNotEmpty() }
        return PlanInfo(
            split = split,
            requiredBytes = number("required"),
            usableBytes = number("usable"),
            controllerAvailableBytes = number("controller_available"),
            nodes = nodes,
        )
    }

    /** Parse `key=value;...` diagnostic strings. */
    fun parseMap(text: String): Map<String, Long> {
        val result = LinkedHashMap<String, Long>()
        for (field in text.split(';')) {
            val index = field.indexOf('=')
            if (index <= 0) continue
            val value = field.substring(index + 1).toLongOrNull() ?: continue
            result[field.substring(0, index)] = value
        }
        return result
    }

    fun parseStringMap(text: String): Map<String, String> {
        val result = LinkedHashMap<String, String>()
        for (field in text.split(';')) {
            val index = field.indexOf('=')
            if (index <= 0) continue
            result[field.substring(0, index)] = field.substring(index + 1)
        }
        return result
    }

    fun parsePlacement(text: String): List<PlacementEntry> {
        val allocation = parsePairs(text)
        return allocation.map { (label, bytes) -> PlacementEntry(label, bytes, 0) }
    }

    fun parsePairs(text: String): List<Pair<String, Long>> =
        text.split(',')
            .filter { it.isNotEmpty() }
            .mapNotNull { entry ->
                val index = entry.lastIndexOf('=')
                if (index <= 0) null
                else entry.substring(index + 1).toLongOrNull()?.let { entry.substring(0, index) to it }
            }

    fun decodeBytes(text: String): ByteArray = try {
        Base64.getDecoder().decode(text)
    } catch (_: IllegalArgumentException) {
        ByteArray(0)
    }

    fun decodeText(text: String): String =
        if (text.isEmpty()) "" else String(decodeBytes(text), Charsets.UTF_8)

    /** Native results prefix failures with `error=`; everything else is data. */
    fun errorOf(text: String): String? =
        if (text.startsWith("error=")) text.removePrefix("error=") else null
}

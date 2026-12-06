package org.pocketstation.sdk

import java.io.ByteArrayOutputStream

/**
 * Incremental UTF-8 decoder for token streams.
 *
 * A llama.cpp token is a byte piece, not a character: a multi-byte UTF-8
 * character can span two tokens. Emitting each piece as a separate `String`
 * would corrupt such text, so an incomplete trailing sequence is held until the
 * next token completes it. Invalid bytes are replaced, never thrown.
 */
internal class Utf8StreamDecoder {
    private val pending = ByteArrayOutputStream(8)

    /** Decode every complete sequence; keep an incomplete tail buffered. */
    fun push(bytes: ByteArray): String {
        if (bytes.isNotEmpty()) {
            pending.write(bytes, 0, bytes.size)
        }
        val data = pending.toByteArray()
        if (data.isEmpty()) {
            return ""
        }
        val complete = completePrefixLength(data)
        pending.reset()
        if (complete < data.size) {
            pending.write(data, complete, data.size - complete)
        }
        return String(data, 0, complete, Charsets.UTF_8)
    }

    /** Decode whatever remains, replacing any truncated sequence. */
    fun flush(): String {
        val data = pending.toByteArray()
        pending.reset()
        return if (data.isEmpty()) "" else String(data, Charsets.UTF_8)
    }

    private fun completePrefixLength(data: ByteArray): Int {
        var index = data.size - 1
        var continuation = 0
        while (index >= 0 && (data[index].toInt() and 0xC0) == 0x80) {
            continuation++
            index--
        }
        if (index < 0) {
            // The buffer starts in the middle of a sequence; let the decoder
            // replace the orphaned continuation bytes instead of holding them.
            return data.size
        }
        val lead = data[index].toInt() and 0xFF
        val needed = when {
            lead < 0x80 -> 1
            lead and 0xE0 == 0xC0 -> 2
            lead and 0xF0 == 0xE0 -> 3
            lead and 0xF8 == 0xF0 -> 4
            else -> 1 // Invalid lead byte; decode it as a replacement character.
        }
        val available = data.size - index
        return if (available < needed) index else data.size
    }
}

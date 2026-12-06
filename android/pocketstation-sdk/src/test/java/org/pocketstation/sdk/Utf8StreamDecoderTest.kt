package org.pocketstation.sdk

import org.junit.Assert.assertEquals
import org.junit.Test

class Utf8StreamDecoderTest {
    @Test
    fun holds_a_multibyte_character_split_across_tokens() {
        val decoder = Utf8StreamDecoder()
        val bytes = "é".toByteArray(Charsets.UTF_8)
        assertEquals("", decoder.push(bytes.copyOfRange(0, 1)))
        assertEquals("é", decoder.push(bytes.copyOfRange(1, 2)))
        assertEquals("", decoder.flush())
    }

    @Test
    fun holds_an_emoji_split_into_four_tokens() {
        val decoder = Utf8StreamDecoder()
        val bytes = "🦀".toByteArray(Charsets.UTF_8)
        var output = ""
        for (index in bytes.indices) {
            output += decoder.push(byteArrayOf(bytes[index]))
        }
        assertEquals("🦀", output)
    }

    @Test
    fun decodes_ascii_and_complete_text_immediately() {
        val decoder = Utf8StreamDecoder()
        assertEquals("hello", decoder.push("hello".toByteArray()))
        assertEquals("", decoder.push(ByteArray(0)))
    }

    @Test
    fun replaces_invalid_bytes_instead_of_throwing() {
        val decoder = Utf8StreamDecoder()
        val text = decoder.push(byteArrayOf(0xFF.toByte(), 0x41))
        assertEquals("\uFFFDA", text)
    }

    @Test
    fun flush_decodes_a_truncated_tail() {
        val decoder = Utf8StreamDecoder()
        val bytes = "é".toByteArray(Charsets.UTF_8)
        assertEquals("", decoder.push(byteArrayOf(bytes[0])))
        assertEquals("\uFFFD", decoder.flush())
    }

    @Test
    fun orphaned_continuation_bytes_are_not_held_forever() {
        val decoder = Utf8StreamDecoder()
        assertEquals("\uFFFDA", decoder.push(byteArrayOf(0x80.toByte(), 0x41)))
    }
}

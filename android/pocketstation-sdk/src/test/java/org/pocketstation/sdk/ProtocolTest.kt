package org.pocketstation.sdk

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Base64

class ProtocolTest {
    private fun b64(text: String): String =
        Base64.getEncoder().encodeToString(text.toByteArray(Charsets.UTF_8))

    @Test
    fun token_event_keeps_arbitrary_bytes_intact() {
        val bytes = byteArrayOf(0x66, 0x6F, 0x6F, 0x7C, 0x00, 0xFF.toByte())
        val line = "TOKEN|42|${Base64.getEncoder().encodeToString(bytes)}"
        val event = Protocol.parseEvent(line)
        assertTrue(event is NativeEvent.Token)
        event as NativeEvent.Token
        assertEquals(42L, event.requestId)
        assertArrayEquals(bytes, event.bytes)
    }

    @Test
    fun done_event_parses_metrics_in_microseconds() {
        val event = Protocol.parseEvent("DONE|7|12|34|150000|900000|50000|8|4|4|reused")
        assertTrue(event is NativeEvent.Done)
        event as NativeEvent.Done
        assertEquals(7L, event.requestId)
        assertEquals(12, event.metrics.promptTokens)
        assertEquals(34, event.metrics.outputTokens)
        assertEquals(150.0, event.metrics.ttftMs, 0.0001)
        assertEquals(900.0, event.metrics.totalMs, 0.0001)
        assertEquals(4, event.metrics.reusedPrefix)
        assertEquals("reused", event.metrics.reuseReason)
    }

    @Test
    fun error_event_decodes_base64_text() {
        val event = Protocol.parseEvent("ERROR|3|17|${b64("worker vanished")}")
        assertTrue(event is NativeEvent.Error)
        event as NativeEvent.Error
        assertEquals(3L, event.requestId)
        assertEquals(17, event.code)
        assertEquals("worker vanished", event.message)
    }

    @Test
    fun ready_event_joins_allocation_with_layer_counts() {
        val event = Protocol.parseEvent(
            "READY|100|200|512|1|12.500|cpu=100,worker0=200|cpu=4,worker0=8",
        )
        assertTrue(event is NativeEvent.Ready)
        event as NativeEvent.Ready
        assertEquals(100L, event.info.modelBytes)
        assertEquals(512, event.info.context)
        assertTrue(event.info.reuseActive)
        assertEquals(2, event.info.placement.size)
        assertEquals(8L, event.info.placement[1].layers)
    }

    @Test
    fun malformed_and_unknown_events_are_empty_not_exceptions() {
        assertEquals(NativeEvent.Empty, Protocol.parseEvent(""))
        assertEquals(NativeEvent.Empty, Protocol.parseEvent("TOKEN|not-a-number|x"))
        assertEquals(NativeEvent.Empty, Protocol.parseEvent("SOMETHING_NEW|1"))
    }

    @Test
    fun model_and_plan_are_parsed_from_the_native_key_value_format() {
        val model = Protocol.parseModel(
            "ok=1;bytes=10;weight_bytes=9;tensors=2;blocks=4;ctx_train=2048;" +
                "kv_per_layer=4096;input_bytes=1;output_bytes=1;precision=f16;arch=llama",
        )
        assertEquals(10L, model.fileBytes)
        assertEquals(4, model.blockCount)
        assertEquals(2048L, model.contextLength)
        assertEquals("f16", model.precision)
        assertEquals("llama", model.architecture)

        val plan = Protocol.parsePlan(
            "ok=1;split=0.500000,0.500000;required=100;usable=200;" +
                "controller_available=300;controller_required=40;nodes=worker0:0..4:60/100,worker1:4..8:40/100",
        )
        assertEquals(listOf(0.5f, 0.5f), plan.split)
        assertEquals(100L, plan.requiredBytes)
        assertEquals(2, plan.nodes.size)
    }

    @Test
    fun native_errors_are_detected_without_being_mistaken_for_data() {
        assertNull(Protocol.errorOf("ok=1;bytes=1"))
        assertEquals("model missing", Protocol.errorOf("error=model missing"))
        assertEquals("900", Protocol.parseStringMap("files=1;bytes=900")["bytes"])
    }
}

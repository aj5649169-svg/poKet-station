package org.pocketstation.sdk

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CryptoTest {
    private fun hex(text: String): ByteArray =
        text.chunked(2).map { it.toInt(16).toByte() }.toByteArray()

    @Test
    fun hkdf_matches_rfc_5869_test_case_1() {
        val ikm = ByteArray(22) { 0x0b }
        val salt = hex("000102030405060708090a0b0c")
        val info = hex("f0f1f2f3f4f5f6f7f8f9")
        val expected =
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf" +
                "34007208d5b887185865"
        assertEquals(expected, Crypto.hex(Crypto.hkdf(ikm, salt, info, 42)))
    }

    @Test
    fun session_keys_are_directional_and_deterministic() {
        val shared = ByteArray(32) { it.toByte() }
        val transcript = Crypto.sha256("transcript".toByteArray())
        val first = Crypto.sessionKeys(shared, transcript)
        val second = Crypto.sessionKeys(shared, transcript)
        assertArrayEquals(first.first, second.first)
        assertArrayEquals(first.second, second.second)
        assertFalse(Crypto.constantTimeEquals(first.first, first.second))
    }

    @Test
    fun authentication_macs_are_distinct_per_role() {
        val psk = ByteArray(32) { 7 }
        val transcript = Crypto.sha256("t".toByteArray())
        assertFalse(
            Crypto.constantTimeEquals(
                Crypto.clientAuth(psk, transcript),
                Crypto.serverAuth(psk, transcript),
            ),
        )
    }

    @Test
    fun aes_gcm_rejects_tampering_replay_and_aad_changes() {
        val key = Crypto.randomBytes(Crypto.KEY_BYTES)
        val aad = byteArrayOf(0, 0, 0, 5)
        val ciphertext = Crypto.encrypt(key, 1, 0, "hello".toByteArray(), aad)
        assertArrayEquals(
            "hello".toByteArray(),
            Crypto.decrypt(key, 1, 0, ciphertext, aad),
        )
        // Wrong counter (replay).
        assertNull(Crypto.decrypt(key, 1, 1, ciphertext, aad))
        // Wrong direction.
        assertNull(Crypto.decrypt(key, 2, 0, ciphertext, aad))
        // Modified ciphertext.
        val tampered = ciphertext.copyOf()
        tampered[0] = (tampered[0].toInt() xor 1).toByte()
        assertNull(Crypto.decrypt(key, 1, 0, tampered, aad))
        // Modified length header (AAD).
        assertNull(Crypto.decrypt(key, 1, 0, ciphertext, byteArrayOf(0, 0, 0, 6)))
        // Wrong key.
        assertNull(Crypto.decrypt(Crypto.randomBytes(Crypto.KEY_BYTES), 1, 0, ciphertext, aad))
    }

    @Test
    fun sas_is_six_stable_digits() {
        val shared = Crypto.randomBytes(32)
        val transcript = Crypto.sha256("x".toByteArray())
        val code = Crypto.shortAuthenticationString(shared, transcript)
        assertTrue(Regex("^[0-9]{6}$").matches(code))
        assertEquals(code, Crypto.shortAuthenticationString(shared, transcript))
    }

    @Test
    fun hex_round_trips_and_rejects_garbage() {
        val bytes = Crypto.randomBytes(16)
        assertArrayEquals(bytes, Crypto.unhex(Crypto.hex(bytes)))
        assertNull(Crypto.unhex("zz"))
        assertNull(Crypto.unhex("abc"))
    }
}

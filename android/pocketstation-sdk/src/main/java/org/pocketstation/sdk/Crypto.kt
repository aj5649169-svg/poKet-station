package org.pocketstation.sdk

import java.io.ByteArrayOutputStream
import java.security.KeyFactory
import java.security.KeyPair
import java.security.KeyPairGenerator
import java.security.MessageDigest
import java.security.PrivateKey
import java.security.PublicKey
import java.security.SecureRandom
import java.security.spec.ECGenParameterSpec
import java.security.spec.X509EncodedKeySpec
import javax.crypto.Cipher
import javax.crypto.KeyAgreement
import javax.crypto.Mac
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec

/**
 * Session cryptography built only from JCA primitives available on API 28.
 *
 * Design (documented in `docs/android-sdk.md`): ephemeral ECDH P-256 per
 * connection, SHA-256 transcript, HMAC-SHA256 authentication with a per-peer
 * pre-shared key, HKDF-SHA256 key separation, AES-256-GCM data frames with
 * per-direction counters and the frame length as additional authenticated data.
 *
 * This is deliberately not a general-purpose protocol and has not had an
 * external cryptographic review. It exists so the unauthenticated llama.cpp RPC
 * data plane never leaves the device unencrypted. Do not reuse it elsewhere.
 */
internal object Crypto {
    const val VERSION: Byte = 1
    const val KEY_BYTES = 32
    const val MAC_BYTES = 32
    const val NONCE_BYTES = 32
    const val ID_BYTES = 16
    const val GCM_TAG_BITS = 128
    private const val CURVE = "secp256r1"
    private val random = SecureRandom()

    fun randomBytes(count: Int): ByteArray = ByteArray(count).also { random.nextBytes(it) }

    fun keyPair(): KeyPair =
        KeyPairGenerator.getInstance("EC").apply {
            initialize(ECGenParameterSpec(CURVE), random)
        }.generateKeyPair()

    fun encodePublic(key: PublicKey): ByteArray = key.encoded

    fun decodePublic(bytes: ByteArray): PublicKey =
        KeyFactory.getInstance("EC").generatePublic(X509EncodedKeySpec(bytes))

    fun sharedSecret(privateKey: PrivateKey, peer: PublicKey): ByteArray =
        KeyAgreement.getInstance("ECDH").run {
            init(privateKey)
            doPhase(peer, true)
            generateSecret()
        }

    fun sha256(vararg parts: ByteArray): ByteArray {
        val digest = MessageDigest.getInstance("SHA-256")
        for (part in parts) {
            digest.update(part)
        }
        return digest.digest()
    }

    fun hmacSha256(key: ByteArray, data: ByteArray): ByteArray {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(key, "HmacSHA256"))
        return mac.doFinal(data)
    }

    /** RFC 5869 HKDF with SHA-256. */
    fun hkdf(ikm: ByteArray, salt: ByteArray, info: ByteArray, length: Int): ByteArray {
        require(length in 1..(255 * KEY_BYTES)) { "invalid HKDF length" }
        val prk = hmacSha256(if (salt.isEmpty()) ByteArray(KEY_BYTES) else salt, ikm)
        val output = ByteArrayOutputStream(length)
        var previous = ByteArray(0)
        var counter = 1
        while (output.size() < length) {
            previous = hmacSha256(prk, previous + info + byteArrayOf(counter.toByte()))
            output.write(previous)
            counter++
        }
        return output.toByteArray().copyOf(length)
    }

    fun constantTimeEquals(left: ByteArray, right: ByteArray): Boolean {
        if (left.size != right.size) {
            return false
        }
        var difference = 0
        for (index in left.indices) {
            difference = difference or (left[index].toInt() xor right[index].toInt())
        }
        return difference == 0
    }

    /** Six decimal digits derived from the pairing transcript. */
    fun shortAuthenticationString(shared: ByteArray, transcript: ByteArray): String {
        val digest = hmacSha256(shared, "PS1 sas".toByteArray() + transcript)
        var value = 0L
        for (index in 0 until 4) {
            value = (value shl 8) or (digest[index].toLong() and 0xFF)
        }
        return String.format(java.util.Locale.US, "%06d", value % 1_000_000L)
    }

    fun sessionKeys(shared: ByteArray, transcript: ByteArray): Pair<ByteArray, ByteArray> {
        val material = hkdf(shared, transcript, "PS1 session v1".toByteArray(), 2 * KEY_BYTES)
        return material.copyOfRange(0, KEY_BYTES) to material.copyOfRange(KEY_BYTES, 2 * KEY_BYTES)
    }

    fun pairingKey(shared: ByteArray, transcript: ByteArray): ByteArray =
        hkdf(shared, transcript, "PS1 pairing psk v1".toByteArray(), KEY_BYTES)

    fun clientAuth(psk: ByteArray, transcript: ByteArray): ByteArray =
        hmacSha256(psk, "PS1 client auth".toByteArray() + transcript)

    fun serverAuth(psk: ByteArray, transcript: ByteArray): ByteArray =
        hmacSha256(psk, "PS1 server auth".toByteArray() + transcript)

    fun pairConfirm(shared: ByteArray, transcript: ByteArray): ByteArray =
        hmacSha256(shared, "PS1 pair confirm".toByteArray() + transcript)

    fun pairAccept(shared: ByteArray, transcript: ByteArray): ByteArray =
        hmacSha256(shared, "PS1 pair accept".toByteArray() + transcript)

    fun nonce(direction: Int, counter: Long): ByteArray {
        val nonce = ByteArray(12)
        nonce[3] = direction.toByte()
        for (index in 0 until 8) {
            nonce[4 + index] = ((counter ushr (56 - 8 * index)) and 0xFF).toByte()
        }
        return nonce
    }

    fun encrypt(key: ByteArray, direction: Int, counter: Long, plaintext: ByteArray, aad: ByteArray): ByteArray {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(
            Cipher.ENCRYPT_MODE,
            SecretKeySpec(key, "AES"),
            GCMParameterSpec(GCM_TAG_BITS, nonce(direction, counter)),
        )
        cipher.updateAAD(aad)
        return cipher.doFinal(plaintext)
    }

    /** Returns null when authentication fails; callers must close the channel. */
    fun decrypt(key: ByteArray, direction: Int, counter: Long, ciphertext: ByteArray, aad: ByteArray): ByteArray? =
        try {
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(
                Cipher.DECRYPT_MODE,
                SecretKeySpec(key, "AES"),
                GCMParameterSpec(GCM_TAG_BITS, nonce(direction, counter)),
            )
            cipher.updateAAD(aad)
            cipher.doFinal(ciphertext)
        } catch (_: java.security.GeneralSecurityException) {
            null
        }

    fun hex(bytes: ByteArray): String {
        val builder = StringBuilder(bytes.size * 2)
        for (byte in bytes) {
            builder.append(String.format(java.util.Locale.US, "%02x", byte.toInt() and 0xFF))
        }
        return builder.toString()
    }

    fun unhex(text: String): ByteArray? {
        if (text.length % 2 != 0) return null
        val output = ByteArray(text.length / 2)
        for (index in output.indices) {
            val high = Character.digit(text[index * 2], 16)
            val low = Character.digit(text[index * 2 + 1], 16)
            if (high < 0 || low < 0) return null
            output[index] = ((high shl 4) or low).toByte()
        }
        return output
    }
}

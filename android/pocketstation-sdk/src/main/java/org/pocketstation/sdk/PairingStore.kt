package org.pocketstation.sdk

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.security.KeyStore
import java.util.Base64
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Per-peer pre-shared keys.
 *
 * Keys are wrapped with an AES-256-GCM key held in the Android Keystore and
 * stored in app-private preferences. Neither the PSK nor the wrapping key is
 * ever logged; the device id is a random identifier, not a secret.
 */
internal interface PairingStore {
    fun localId(): ByteArray

    fun load(workerId: String): ByteArray?

    fun save(workerId: String, psk: ByteArray)

    fun remove(workerId: String)

    fun isPaired(workerId: String): Boolean = load(workerId) != null
}

internal class KeystorePairingStore(context: Context) : PairingStore {
    private val preferences =
        context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE)

    override fun localId(): ByteArray = synchronized(preferences) {
        val existing = preferences.getString(KEY_LOCAL_ID, null)
        val decoded = existing?.let { Crypto.unhex(it) }
        if (decoded != null && decoded.size == Crypto.ID_BYTES) {
            return decoded.copyOf()
        }
        val created = Crypto.randomBytes(Crypto.ID_BYTES)
        preferences.edit().putString(KEY_LOCAL_ID, Crypto.hex(created)).commit()
        created.copyOf()
    }

    override fun load(workerId: String): ByteArray? = synchronized(preferences) {
        val encoded = preferences.getString(prefix(workerId), null) ?: return null
        val blob = runCatching { Base64.getDecoder().decode(encoded) }.getOrNull() ?: return null
        unwrap(blob) ?: run {
            // A reset Keystore key makes stored entries undecryptable. Drop the
            // entry so the user can pair again instead of failing forever.
            preferences.edit().remove(prefix(workerId)).commit()
            null
        }
    }

    override fun save(workerId: String, psk: ByteArray) {
        require(psk.size == Crypto.KEY_BYTES) { "unexpected PSK length" }
        val blob = wrap(psk)
        synchronized(preferences) {
            preferences.edit()
                .putString(prefix(workerId), Base64.getEncoder().encodeToString(blob))
                .commit()
        }
    }

    override fun remove(workerId: String) {
        synchronized(preferences) {
            preferences.edit().remove(prefix(workerId)).commit()
        }
    }

    private fun prefix(workerId: String): String = "$KEY_PREFIX$workerId"

    private fun wrappingKey(): SecretKey {
        val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (store.getKey(KEY_ALIAS, null) as? SecretKey)?.let { return it }
        val generator =
            KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        generator.init(
            KeyGenParameterSpec.Builder(
                KEY_ALIAS,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build(),
        )
        return generator.generateKey()
    }

    private fun wrap(psk: ByteArray): ByteArray {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, wrappingKey())
        val iv = cipher.iv
        val encrypted = cipher.doFinal(psk)
        return iv + encrypted
    }

    private fun unwrap(blob: ByteArray): ByteArray? {
        if (blob.size <= 12) return null
        return try {
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(
                Cipher.DECRYPT_MODE,
                wrappingKey(),
                GCMParameterSpec(Crypto.GCM_TAG_BITS, blob, 0, 12),
            )
            cipher.doFinal(blob, 12, blob.size - 12).takeIf { it.size == Crypto.KEY_BYTES }
        } catch (_: Exception) {
            null
        }
    }

    private companion object {
        const val PREFERENCES = "pocketstation_pairing_v1"
        const val KEY_ALIAS = "pocketstation.psk.wrap.v1"
        const val KEY_LOCAL_ID = "local_id"
        const val KEY_PREFIX = "psk_"
    }
}

/** Test double; never used on a device. */
internal class InMemoryPairingStore(
    private val id: ByteArray = Crypto.randomBytes(Crypto.ID_BYTES),
) : PairingStore {
    private val keys = mutableMapOf<String, ByteArray>()
    private val saved = mutableListOf<String>()

    override fun localId(): ByteArray = id.copyOf()

    override fun load(workerId: String): ByteArray? = keys[workerId]?.copyOf()

    override fun save(workerId: String, psk: ByteArray) {
        keys[workerId] = psk.copyOf()
        saved += workerId
    }

    override fun remove(workerId: String) {
        keys.remove(workerId)
    }

    fun savedFor(): List<String> = saved.toList()
}

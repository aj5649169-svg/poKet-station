package org.pocketstation.sdk

/**
 * Recoverable SDK failure: bad configuration, unavailable worker, rejected
 * pairing, model that does not fit or an unusable native result.
 *
 * The message is safe to show in diagnostics; it never contains prompts,
 * completions or pairing keys.
 */
class PocketStationException(
    message: String,
    cause: Throwable? = null,
) : Exception(message, cause)

// JNI bridge for the Pocket Station Android SDK.
//
// The bridge is deliberately thin: it converts Java values, calls the Rust C
// ABI in `crates/pocketstation-android/src/capi.rs`, and converts the result
// back. It owns no model state and makes no lifecycle decisions. All
// validation, cancellation and event semantics live in Rust and C++ so the JNI
// layer cannot diverge from the tested path.
//
// Error convention: functions returning a string may return `error=<message>`;
// functions returning a handle or id throw `IllegalStateException` on failure
// so a caller cannot mistake 0 for a live session.

#include <jni.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "engine_abi.h"

int32_t ps_android_abi_version(void);
const char * ps_android_version(void);
const char * ps_android_machine(void);
int32_t ps_android_inspect_model(const char * path, int32_t ctx, char * output, size_t output_len);
int32_t ps_android_plan_model(const char * path, int32_t ctx, uint64_t controller_available,
                              const uint64_t * worker_free, const uint64_t * worker_caps,
                              size_t worker_count, char * output, size_t output_len);
int32_t ps_android_probe_worker(const char * endpoint, int32_t timeout_ms, char * output,
                                size_t output_len);
uint64_t ps_android_session_create(const char * model, int32_t ctx, int32_t threads,
                                   const char * const * endpoints, size_t endpoint_count,
                                   const float * split, size_t split_count, int32_t baseline,
                                   int32_t reuse_prefix, char * output, size_t output_len);
int64_t ps_android_session_generate(uint64_t handle, const char * prompt, size_t prompt_len,
                                    int32_t max_tokens, char * output, size_t output_len);
int32_t ps_android_session_poll(uint64_t handle, int32_t timeout_ms, char * output,
                                size_t output_len);
int32_t ps_android_session_state(uint64_t handle);
int32_t ps_android_session_info(uint64_t handle, char * output, size_t output_len);
int32_t ps_android_session_cancel(uint64_t handle, int64_t request_id);
int32_t ps_android_session_reset(uint64_t handle);
int32_t ps_android_session_destroy(uint64_t handle);
int32_t ps_android_worker_start(const char * endpoint, const char * cache_root, int32_t threads,
                                int32_t timeout_ms, char * output, size_t output_len);
size_t ps_android_worker_endpoint(char * output, size_t output_len);
int32_t ps_android_cache_stats(const char * root, char * output, size_t output_len);
int32_t ps_android_cache_prune(const char * root, uint64_t max_bytes, char * output,
                               size_t output_len);
int32_t ps_android_cache_clear(const char * root, char * output, size_t output_len);
}

namespace {

constexpr jsize MAX_OUTPUT = 96 * 1024;

bool is_continuation(unsigned char byte) {
    return (byte & 0xc0) == 0x80;
}

// Decode UTF-8 into UTF-16 instead of using NewStringUTF, whose modified UTF-8
// would corrupt supplementary characters in diagnostics. Malformed input is
// replaced rather than decoded into a different code point: native error text
// and model paths can contain arbitrary bytes.
jstring to_jstring(JNIEnv * env, const char * data, size_t length) {
    std::u16string text;
    text.reserve(length);
    size_t index = 0;
    while (index < length) {
        const unsigned char lead = static_cast<unsigned char>(data[index]);
        uint32_t code = 0xfffd;
        size_t width = 1;
        if (lead < 0x80) {
            code = lead;
        } else if ((lead & 0xe0) == 0xc0 && lead >= 0xc2) {
            if (index + 1 < length && is_continuation(data[index + 1])) {
                code = ((lead & 0x1f) << 6) |
                       (static_cast<unsigned char>(data[index + 1]) & 0x3f);
                width = 2;
            }
        } else if ((lead & 0xf0) == 0xe0) {
            if (index + 2 < length && is_continuation(data[index + 1]) &&
                is_continuation(data[index + 2])) {
                code = ((lead & 0x0f) << 12) |
                       ((static_cast<unsigned char>(data[index + 1]) & 0x3f) << 6) |
                       (static_cast<unsigned char>(data[index + 2]) & 0x3f);
                width = 3;
                if (code < 0x800 || (code >= 0xd800 && code <= 0xdfff)) {
                    code = 0xfffd;
                }
            }
        } else if ((lead & 0xf8) == 0xf0) {
            if (index + 3 < length && is_continuation(data[index + 1]) &&
                is_continuation(data[index + 2]) && is_continuation(data[index + 3])) {
                code = ((lead & 0x07) << 18) |
                       ((static_cast<unsigned char>(data[index + 1]) & 0x3f) << 12) |
                       ((static_cast<unsigned char>(data[index + 2]) & 0x3f) << 6) |
                       (static_cast<unsigned char>(data[index + 3]) & 0x3f);
                width = 4;
                if (code < 0x10000 || code > 0x10ffff) {
                    code = 0xfffd;
                }
            }
        }
        index += width;
        if (code >= 0x10000) {
            const uint32_t adjusted = code - 0x10000;
            text.push_back(static_cast<char16_t>(0xd800 + (adjusted >> 10)));
            text.push_back(static_cast<char16_t>(0xdc00 + (adjusted & 0x3ff)));
        } else {
            text.push_back(static_cast<char16_t>(code));
        }
    }
    return env->NewString(reinterpret_cast<const jchar *>(text.data()),
                          static_cast<jsize>(text.size()));
}

// Encode UTF-16 to UTF-8 explicitly. `GetStringUTFChars` returns modified
// UTF-8, which would mangle supplementary characters in a model path.
std::string to_string(JNIEnv * env, jstring value) {
    if (value == nullptr) {
        return std::string();
    }
    const jsize length = env->GetStringLength(value);
    const jchar * chars = env->GetStringChars(value, nullptr);
    if (chars == nullptr) {
        return std::string();
    }
    std::string text;
    text.reserve(static_cast<size_t>(length));
    for (jsize index = 0; index < length; ++index) {
        uint32_t code = chars[index];
        if (code >= 0xd800 && code <= 0xdbff && index + 1 < length) {
            const uint32_t low = chars[index + 1];
            if (low >= 0xdc00 && low <= 0xdfff) {
                code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                ++index;
            }
        }
        // An unpaired surrogate cannot be encoded as UTF-8. Passing it through
        // would create an invalid byte sequence; replace it explicitly.
        if (code >= 0xd800 && code <= 0xdfff) {
            code = 0xfffd;
        }
        if (code < 0x80) {
            text.push_back(static_cast<char>(code));
        } else if (code < 0x800) {
            text.push_back(static_cast<char>(0xc0 | (code >> 6)));
            text.push_back(static_cast<char>(0x80 | (code & 0x3f)));
        } else if (code < 0x10000) {
            text.push_back(static_cast<char>(0xe0 | (code >> 12)));
            text.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
            text.push_back(static_cast<char>(0x80 | (code & 0x3f)));
        } else {
            text.push_back(static_cast<char>(0xf0 | (code >> 18)));
            text.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3f)));
            text.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
            text.push_back(static_cast<char>(0x80 | (code & 0x3f)));
        }
    }
    env->ReleaseStringChars(value, chars);
    return text;
}

void throw_illegal_state(JNIEnv * env, const char * message) {
    jclass type = env->FindClass("java/lang/IllegalStateException");
    if (type != nullptr) {
        env->ThrowNew(type, message);
        env->DeleteLocalRef(type);
    }
}

std::string error_text(const std::vector<char> & buffer) {
    if (buffer.empty()) {
        return "native call failed";
    }
    const char * text = buffer.data();
    const size_t length = strnlen(text, buffer.size());
    std::string message(text, length);
    const std::string prefix = "error=";
    if (message.rfind(prefix, 0) == 0) {
        message = message.substr(prefix.size());
    }
    if (message.empty()) {
        message = "native call failed";
    }
    return message;
}

jstring result_string(JNIEnv * env, std::vector<char> & buffer) {
    const size_t length = strnlen(buffer.data(), buffer.size());
    return to_jstring(env, buffer.data(), length);
}

} // namespace

extern "C" {

JNIEXPORT jint JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeAbiVersion(JNIEnv *, jobject) {
    return ps_android_abi_version();
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeVersion(JNIEnv * env,
                                                                               jobject) {
    return to_jstring(env, ps_android_version(), std::strlen(ps_android_version()));
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeMachine(JNIEnv * env,
                                                                               jobject) {
    return to_jstring(env, ps_android_machine(), std::strlen(ps_android_machine()));
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeInspectModel(
    JNIEnv * env, jobject, jstring path, jint ctx) {
    const std::string native_path = to_string(env, path);
    std::vector<char> buffer(MAX_OUTPUT, 0);
    ps_android_inspect_model(native_path.c_str(), ctx, buffer.data(), buffer.size());
    return result_string(env, buffer);
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativePlanModel(
    JNIEnv * env, jobject, jstring path, jint ctx, jlong controller_available,
    jlongArray worker_free, jlongArray worker_caps) {
    const std::string native_path = to_string(env, path);
    jsize count = worker_free != nullptr ? env->GetArrayLength(worker_free) : 0;
    std::vector<jlong> free_values(static_cast<size_t>(count));
    std::vector<jlong> cap_values(static_cast<size_t>(count));
    if (count > 0) {
        env->GetLongArrayRegion(worker_free, 0, count, free_values.data());
        if (worker_caps != nullptr && env->GetArrayLength(worker_caps) == count) {
            env->GetLongArrayRegion(worker_caps, 0, count, cap_values.data());
        }
    }
    std::vector<uint64_t> free_bytes(static_cast<size_t>(count));
    std::vector<uint64_t> caps(static_cast<size_t>(count));
    for (jsize index = 0; index < count; ++index) {
        free_bytes[static_cast<size_t>(index)] =
            free_values[static_cast<size_t>(index)] < 0
                ? 0
                : static_cast<uint64_t>(free_values[static_cast<size_t>(index)]);
        caps[static_cast<size_t>(index)] = cap_values[static_cast<size_t>(index)] < 0
                                               ? 0
                                               : static_cast<uint64_t>(
                                                     cap_values[static_cast<size_t>(index)]);
    }
    std::vector<char> buffer(MAX_OUTPUT, 0);
    ps_android_plan_model(native_path.c_str(), ctx, static_cast<uint64_t>(controller_available),
                          free_bytes.data(), caps.data(), free_bytes.size(), buffer.data(),
                          buffer.size());
    return result_string(env, buffer);
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeProbeWorker(
    JNIEnv * env, jobject, jstring endpoint, jint timeout_ms) {
    const std::string native_endpoint = to_string(env, endpoint);
    std::vector<char> buffer(4096, 0);
    ps_android_probe_worker(native_endpoint.c_str(), timeout_ms, buffer.data(), buffer.size());
    return result_string(env, buffer);
}

JNIEXPORT jlong JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeSessionCreate(
    JNIEnv * env, jobject, jstring model, jint ctx, jint threads, jobjectArray endpoints,
    jfloatArray split, jboolean baseline, jboolean reuse_prefix) {
    const std::string native_model = to_string(env, model);
    std::vector<std::string> endpoint_storage;
    std::vector<const char *> endpoint_pointers;
    const jsize endpoint_count = endpoints != nullptr ? env->GetArrayLength(endpoints) : 0;
    for (jsize index = 0; index < endpoint_count; ++index) {
        auto local = static_cast<jstring>(env->GetObjectArrayElement(endpoints, index));
        if (local == nullptr) {
            throw_illegal_state(env, "worker endpoint is null");
            return 0;
        }
        endpoint_storage.push_back(to_string(env, local));
        env->DeleteLocalRef(local);
    }
    for (auto & endpoint : endpoint_storage) {
        endpoint_pointers.push_back(endpoint.c_str());
    }
    std::vector<float> split_values;
    const jsize split_count = split != nullptr ? env->GetArrayLength(split) : 0;
    if (split_count > 0) {
        split_values.resize(static_cast<size_t>(split_count));
        env->GetFloatArrayRegion(split, 0, split_count, split_values.data());
    }
    std::vector<char> buffer(4096, 0);
    const uint64_t handle = ps_android_session_create(
        native_model.c_str(), ctx, threads,
        endpoint_pointers.empty() ? nullptr : endpoint_pointers.data(), endpoint_pointers.size(),
        split_values.empty() ? nullptr : split_values.data(), split_values.size(),
        baseline ? 1 : 0, reuse_prefix ? 1 : 0, buffer.data(), buffer.size());
    if (handle == 0) {
        throw_illegal_state(env, error_text(buffer).c_str());
        return 0;
    }
    return static_cast<jlong>(handle);
}

JNIEXPORT jlong JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeSessionGenerate(
    JNIEnv * env, jobject, jlong handle, jbyteArray prompt, jint max_tokens) {
    if (prompt == nullptr) {
        throw_illegal_state(env, "prompt is null");
        return 0;
    }
    const jsize length = env->GetArrayLength(prompt);
    if (length <= 0) {
        throw_illegal_state(env, "prompt is empty");
        return 0;
    }
    std::vector<char> prompt_bytes(static_cast<size_t>(length));
    env->GetByteArrayRegion(prompt, 0, length, reinterpret_cast<jbyte *>(prompt_bytes.data()));
    std::vector<char> buffer(4096, 0);
    const int64_t request = ps_android_session_generate(
        static_cast<uint64_t>(handle), prompt_bytes.data(), prompt_bytes.size(), max_tokens,
        buffer.data(), buffer.size());
    if (request <= 0) {
        throw_illegal_state(env, error_text(buffer).c_str());
        return 0;
    }
    return static_cast<jlong>(request);
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeSessionPoll(JNIEnv * env,
                                                                                   jobject,
                                                                                   jlong handle,
                                                                                   jint timeout_ms) {
    std::vector<char> buffer(MAX_OUTPUT, 0);
    ps_android_session_poll(static_cast<uint64_t>(handle), timeout_ms, buffer.data(),
                            buffer.size());
    return result_string(env, buffer);
}

JNIEXPORT jint JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeSessionState(JNIEnv *,
                                                                                 jobject,
                                                                                 jlong handle) {
    return ps_android_session_state(static_cast<uint64_t>(handle));
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeSessionInfo(JNIEnv * env,
                                                                                   jobject,
                                                                                   jlong handle) {
    std::vector<char> buffer(4096, 0);
    ps_android_session_info(static_cast<uint64_t>(handle), buffer.data(), buffer.size());
    return result_string(env, buffer);
}

JNIEXPORT void JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeSessionCancel(JNIEnv *,
                                                                                  jobject,
                                                                                  jlong handle,
                                                                                  jlong request) {
    ps_android_session_cancel(static_cast<uint64_t>(handle), static_cast<int64_t>(request));
}

JNIEXPORT void JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeSessionReset(JNIEnv *,
                                                                                 jobject,
                                                                                 jlong handle) {
    ps_android_session_reset(static_cast<uint64_t>(handle));
}

JNIEXPORT void JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeSessionDestroy(JNIEnv *,
                                                                                   jobject,
                                                                                   jlong handle) {
    ps_android_session_destroy(static_cast<uint64_t>(handle));
}

JNIEXPORT jint JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeWorkerStart(
    JNIEnv * env, jobject, jstring endpoint, jstring cache_root, jint threads, jint timeout_ms) {
    const std::string native_endpoint = to_string(env, endpoint);
    const std::string native_cache = to_string(env, cache_root);
    std::vector<char> buffer(4096, 0);
    const int32_t code = ps_android_worker_start(native_endpoint.c_str(), native_cache.c_str(),
                                                 threads, timeout_ms, buffer.data(), buffer.size());
    if (code < 0) {
        throw_illegal_state(env, error_text(buffer).c_str());
    }
    return code;
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeWorkerEndpoint(
    JNIEnv * env, jobject) {
    std::vector<char> buffer(256, 0);
    const size_t length = ps_android_worker_endpoint(buffer.data(), buffer.size());
    return to_jstring(env, buffer.data(), length < buffer.size() ? length : buffer.size());
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeCacheStats(JNIEnv * env,
                                                                                   jobject,
                                                                                   jstring root) {
    const std::string native_root = to_string(env, root);
    std::vector<char> buffer(4096, 0);
    ps_android_cache_stats(native_root.c_str(), buffer.data(), buffer.size());
    return result_string(env, buffer);
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeCachePrune(JNIEnv * env,
                                                                                   jobject,
                                                                                   jstring root,
                                                                                   jlong max_bytes) {
    const std::string native_root = to_string(env, root);
    std::vector<char> buffer(4096, 0);
    ps_android_cache_prune(native_root.c_str(),
                           max_bytes < 0 ? 0 : static_cast<uint64_t>(max_bytes), buffer.data(),
                           buffer.size());
    return result_string(env, buffer);
}

JNIEXPORT jstring JNICALL Java_org_pocketstation_sdk_NativeBridge_nativeCacheClear(JNIEnv * env,
                                                                                   jobject,
                                                                                   jstring root) {
    const std::string native_root = to_string(env, root);
    std::vector<char> buffer(4096, 0);
    ps_android_cache_clear(native_root.c_str(), buffer.data(), buffer.size());
    return result_string(env, buffer);
}

} // extern "C"

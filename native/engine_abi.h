// Stable C ABI around the Pocket Station engine and the in-process worker.
//
// This is the only boundary the Rust control plane and the JNI bridge use. It
// deliberately exposes plain values and caller-owned buffers: no C++ types,
// no exceptions across the boundary, no allocation transfers, and no pointer
// that outlives the call that produced it.
//
// ABI rules:
//  * every function validates its pointers and lengths;
//  * errors are written to a caller buffer and reported as negative codes;
//  * the engine is single-threaded; only `ps_engine_cancel` may be called
//    concurrently, and the bridge prefers the external cancel callback so it
//    never has to touch the engine from another thread;
//  * `ps_engine_take_log` copies and clears the captured log.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PS_ENGINE_ABI_VERSION 1
#define PS_GEN_REASON_MAX 32

typedef struct ps_engine ps_engine;

typedef int (*ps_token_sink_fn)(void * user, const char * data, size_t length, int32_t index);
typedef int32_t (*ps_cancel_fn)(void * user);

typedef struct ps_engine_config {
    const char * model_path;
    int32_t ctx;
    int32_t threads;
    const char * const * rpc_endpoints;
    size_t rpc_count;
    const float * tensor_split;
    size_t tensor_split_count;
    int32_t baseline;
    int32_t reuse_prefix;
    int32_t reuse_fault_rollback;
    int64_t phase_origin_us;
    ps_cancel_fn cancel_fn;
    void * cancel_user;
} ps_engine_config;

typedef struct ps_gen_result {
    int32_t prompt_tokens;
    int32_t output_tokens;
    int64_t ttft_us;
    int64_t total_us;
    int64_t prefill_us;
    int32_t matched_prefix;
    int32_t reused_prefix;
    int32_t evaluated_prompt;
    int32_t cancelled;
    char reuse_reason[PS_GEN_REASON_MAX];
} ps_gen_result;

int32_t ps_engine_abi_version(void);
const char * ps_engine_version(void);

/// Load a model. Returns NULL on failure and writes the reason to `error`.
ps_engine * ps_engine_create(const ps_engine_config * config, char * error, size_t error_len);

/// Run one greedy decode. Returns 0 when generation completed or was
/// cancelled (`result->cancelled`), or a negative code with `error` set and
/// `exit_class` holding the engine's EXIT_* value. The sink, when non-null, is
/// called on this thread for every token piece; returning 0 cancels.
int32_t ps_engine_generate(ps_engine * engine, const char * prompt, size_t prompt_len,
                           int32_t max_tokens, ps_token_sink_fn sink, void * sink_user,
                           ps_gen_result * result, int32_t * exit_class, char * error,
                           size_t error_len);

void ps_engine_cancel(ps_engine * engine);
void ps_engine_reset(ps_engine * engine);
void ps_engine_destroy(ps_engine * engine);

int32_t ps_engine_reuse_active(const ps_engine * engine);
uint64_t ps_engine_model_bytes(const ps_engine * engine);
uint64_t ps_engine_model_params(const ps_engine * engine);
uint32_t ps_engine_context_size(const ps_engine * engine);
double ps_engine_load_ms(const ps_engine * engine);

/// Copy and clear the captured llama.cpp log. Returns the number of bytes
/// copied. A capacity below 2 MiB can truncate the capture; the caller should
/// provide the documented maximum when it needs complete evidence.
size_t ps_engine_take_log(ps_engine * engine, char * output, size_t capacity);

/// Start the pinned ggml RPC server on a loopback endpoint in this process.
/// The pinned upstream API has no shutdown call, so the listener lives until
/// the process exits; a second call returns PS_WORKER_ALREADY_STARTED.
/// Returns 0 on success, PS_WORKER_ALREADY_STARTED when this endpoint is
/// already serving, or PS_WORKER_FAILED with `error` set.
#define PS_WORKER_OK 0
#define PS_WORKER_ALREADY_STARTED 1
#define PS_WORKER_FAILED (-1)

int32_t ps_worker_start(const char * endpoint, const char * cache_dir, int32_t threads,
                        int32_t timeout_ms, char * error, size_t error_len);
/// Copy the endpoint of the running in-process worker (empty when none).
size_t ps_worker_endpoint(char * output, size_t capacity);

#ifdef __cplusplus
} // extern "C"
#endif

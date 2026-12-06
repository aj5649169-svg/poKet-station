// Pocket Station shared native inference engine.
//
// One owner for every llama.cpp resource: model, vocabulary, context, sampler
// and batch. The process-based CLI executor and the in-process Android JNI
// bridge both drive this class, so placement, prefix reuse, timing and error
// handling have exactly one implementation. Inference kernels, tensor
// placement and the RPC data plane still belong to the pinned upstream
// llama.cpp/ggml code; this file only owns lifecycle, framing and reporting.
//
// The engine is not thread-safe. A caller must serialize `load`, `generate`,
// `reset_context` and destruction. `request_cancel` (and the C wrapper that
// exposes it) is the only exception: it sets an atomic flag that the decode
// loop, the token sink and the model-load progress callback observe.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct llama_batch_ext;
struct llama_context;
struct llama_model;
struct llama_sampler;
struct llama_vocab;

namespace pocketstation {

// Exit codes shared with the CLI and surfaced through the Android ABI.
constexpr int EXIT_USAGE = 2;
constexpr int EXIT_MODEL = 3;
constexpr int EXIT_CONTEXT = 4;
constexpr int EXIT_EVAL = 5;
constexpr int EXIT_RPC = 6;

// Bounds. The controller enforces the same limits; these exist so a malformed
// or hostile writer cannot exhaust the process.
constexpr std::size_t MAX_LINE_BYTES = 4u * 1024u * 1024u;
constexpr std::size_t MAX_PROMPT_BYTES = 1024u * 1024u;
constexpr int32_t MAX_TOKENS_LIMIT = 4096;
constexpr int32_t MAX_REQUESTS_LIMIT = 100000;
constexpr int32_t MAX_INVALID_REQUESTS = 32;
constexpr int32_t RESIDENT_PROTOCOL_VERSION = 2;

struct GenResult {
    int32_t prompt_tokens = 0;
    int32_t output_tokens = 0;
    int64_t ttft_us = 0;
    int64_t total_us = 0;
    /// Wall time of the prompt evaluation call itself. For a decoder-only model
    /// this is the first DECODE that carries prompt tokens; for an
    /// encoder-decoder model it is the ENCODE call.
    int64_t prefill_us = 0;
    /// Longest common token-ID prefix found against the evaluated history.
    int32_t matched_prefix_tokens = 0;
    /// Prompt tokens already in KV memory and kept for this request.
    int32_t reused_prefix_tokens = 0;
    /// Prompt tokens actually submitted to the backend for this request.
    int32_t evaluated_prompt_tokens = 0;
    /// Why reuse was or was not used: a fixed protocol identifier.
    const char * reuse_reason = "independent";
    /// The caller's cancellation flag stopped this request. The counters and
    /// text describe the partial work that actually happened.
    bool cancelled = false;
};

/// Incremental token sink. Each call carries exactly the bytes the backend
/// produced for one token, in order. Returning `false` requests cancellation;
/// the engine stops after the token it just delivered and reports
/// `GenResult::cancelled`. The sink runs on the thread that called `generate`.
class TokenSink {
  public:
    virtual ~TokenSink() = default;
    virtual bool on_token(const char * data, std::size_t length, int32_t index) = 0;
};

/// Capture llama.cpp log output (which is otherwise written to stderr). The
/// Android bridge uses it to keep backend placement evidence in-process; the
/// CLI leaves it disabled so its stderr stays byte-identical.
void install_log_capture();
/// Bytes captured since the previous call, up to `capacity`. The returned text
/// is a prefix of the captured stream; the buffer is cleared each time.
std::string take_captured_log(std::size_t capacity);

struct EngineConfig {
    std::string model;
    int32_t ctx = 512;
    int32_t threads = 2;
    std::vector<std::string> rpc;
    std::vector<float> tensor_split;
    bool baseline = false;
    /// Wait for one controller byte at each phase marker. Process mode only:
    /// the resident command stream cannot share stdin with phase barriers.
    bool phase_sync = false;
    bool reuse_prefix = false;
    bool reuse_fault_rollback = false;
    /// Origin for phase timestamps. Zero means "engine construction time".
    int64_t phase_origin_us = 0;
    bool capture_log = false;
    /// Optional external cancellation source. The bridge uses it so cancelling
    /// never needs a pointer to the engine itself. Returns non-zero to abort.
    int32_t (*cancel_fn)(void * user) = nullptr;
    void * cancel_user = nullptr;
};

class Engine {
  public:
    Engine();
    ~Engine();

    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;
    Engine(Engine &&) = delete;
    Engine & operator=(Engine &&) = delete;

    /// Register RPC workers, load the model and create the context. On failure
    /// sets `exit_code` to an EXIT_* value and leaves the object destructible.
    bool load(const EngineConfig & config, int & exit_code);

    /// Clear KV memory and the evaluated-token history. Weights stay resident.
    void reset_context();

    /// Run one greedy decode. `text`, when non-null, receives the generated
    /// bytes. With a null `text` and a null `sink` the pieces are written to
    /// stdout exactly as the one-shot CLI expects. With a sink, every piece is
    /// delivered incrementally and a `false` return cancels the request.
    bool generate(const char * prompt_data, std::size_t prompt_len, int32_t max_tokens,
                  int32_t ctx_size, std::string * text, TokenSink * sink, GenResult & result,
                  int & exit_code);

    /// Asynchronously request cancellation of a running generate or load. Safe
    /// to call from another thread. The flag is cleared by the next load or
    /// generate call, so a cancellation never leaks into a later request.
    void request_cancel();
    bool cancel_requested() const;

    bool reuse_active() const { return reuse_active_; }
    const char * reuse_fallback() const { return reuse_fallback_; }
    uint64_t model_bytes() const;
    uint64_t model_params() const;
    uint32_t context_size() const { return n_ctx_; }
    double load_ms() const { return load_ms_; }
    const std::string & load_error() const { return load_error_; }

  private:
    void emit_phase(const char * phase);
    bool cancelled() const { return cancel_requested_.load(std::memory_order_relaxed); }

    llama_model * model_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    llama_context * ctx_ = nullptr;
    llama_sampler * sampler_ = nullptr;
    llama_batch_ext * batch_ = nullptr;
    bool backend_initialized_ = false;
    int64_t phase_origin_ = 0;
    bool phase_sync_ = false;
    bool reuse_prefix_ = false;
    bool reuse_active_ = false;
    bool reuse_fault_rollback_ = false;
    const char * reuse_fallback_ = nullptr;
    std::vector<int32_t> history_;
    std::vector<float> tensor_split_;
    uint32_t n_ctx_ = 0;
    double load_ms_ = 0.0;
    std::string load_error_;
    std::atomic<bool> cancel_requested_{false};
    int32_t (*cancel_fn_)(void * user) = nullptr;
    void * cancel_user_ = nullptr;
};

} // namespace pocketstation

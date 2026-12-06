// Shared Pocket Station inference engine. See engine.h for the contract.

#include "engine.h"

#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"
#include "llama.h"
#include "prefix-reuse.h"

#include <cctype>
#include <cerrno>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifndef POCKETSTATION_LLAMA_PIN
#  define POCKETSTATION_LLAMA_PIN "unknown"
#endif

namespace pocketstation {
namespace {

// ------------------------------------------------------------- log capture
// llama.cpp writes to stderr through a process-global handler. Android has no
// useful stderr, so the bridge captures the same stream in memory and parses
// the placement evidence from it. The buffer is bounded and the handler is
// installed once per process.
constexpr std::size_t MAX_CAPTURE_BYTES = 2u * 1024u * 1024u;
std::mutex g_log_mutex;
std::string g_log_buffer;
bool g_log_truncated = false;

void capture_log(ggml_log_level /*level*/, const char * text, void * /*user*/) {
    if (text == nullptr) {
        return;
    }
    const std::size_t length = std::strlen(text);
    std::lock_guard<std::mutex> guard(g_log_mutex);
    if (g_log_buffer.size() + length > MAX_CAPTURE_BYTES) {
        if (!g_log_truncated) {
            g_log_buffer.append("\nPOCKETSTATION_LOG_TRUNCATED\n");
            g_log_truncated = true;
        }
        return;
    }
    g_log_buffer.append(text, length);
}

void report_device(int index, ggml_backend_dev_t device) {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
    const char * name = ggml_backend_dev_name(device);
    const char * description = ggml_backend_dev_description(device);
    std::fprintf(stderr,
        "POCKETSTATION_DEVICE {\"index\":%d,\"name\":\"%s\",\"description\":\"%s\","
        "\"free_bytes\":%zu,\"total_bytes\":%zu}\n",
        index, name ? name : "unknown", description ? description : "unknown",
        free_bytes, total_bytes);
    std::fflush(stderr);
}

bool batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens,
                      llama_pos pos_0) {
    if (batch == nullptr || n_tokens <= 0) {
        return false;
    }
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (index < 0) {
            return false;
        }
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, index, &pos);
    }
    return llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

bool progress_continue(float /*progress*/, void * user) {
    const auto * engine = static_cast<const Engine *>(user);
    return !engine->cancel_requested();
}

bool abort_decode(void * user) {
    const auto * engine = static_cast<const Engine *>(user);
    return engine->cancel_requested();
}

} // namespace

void install_log_capture() {
    llama_log_set(capture_log, nullptr);
}

std::string take_captured_log(std::size_t capacity) {
    std::lock_guard<std::mutex> guard(g_log_mutex);
    const std::size_t length = g_log_buffer.size() < capacity ? g_log_buffer.size() : capacity;
    std::string output = g_log_buffer.substr(0, length);
    g_log_buffer.clear();
    g_log_truncated = false;
    return output;
}

Engine::Engine() : phase_origin_(ggml_time_us()) {}

Engine::~Engine() {
    if (batch_ != nullptr) {
        llama_batch_ext_free(batch_);
        batch_ = nullptr;
    }
    if (sampler_ != nullptr) {
        llama_sampler_free(sampler_);
        sampler_ = nullptr;
    }
    if (ctx_ != nullptr) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
        vocab_ = nullptr;
    }
    if (backend_initialized_) {
        llama_backend_free();
        backend_initialized_ = false;
    }
}

void Engine::request_cancel() {
    cancel_requested_.store(true, std::memory_order_relaxed);
}

bool Engine::cancel_requested() const {
    if (cancel_requested_.load(std::memory_order_relaxed)) {
        return true;
    }
    return cancel_fn_ != nullptr && cancel_fn_(cancel_user_) != 0;
}

void Engine::emit_phase(const char * phase) {
    const int64_t elapsed_us = ggml_time_us() - phase_origin_;
    std::fprintf(stderr, "POCKETSTATION_PHASE {\"phase\":\"%s\",\"elapsed_us\":%lld}\n",
        phase, static_cast<long long>(elapsed_us));
    std::fflush(stderr);
    if (phase_sync_) {
        // The controller snapshots proxy counters at the marker and then sends
        // one byte. EOF means the controller is gone; do not block forever.
        if (std::fgetc(stdin) == EOF) {
            phase_sync_ = false;
        }
    }
}

bool Engine::load(const EngineConfig & config, int & exit_code) {
    cancel_requested_.store(false, std::memory_order_relaxed);
    phase_origin_ = config.phase_origin_us > 0 ? config.phase_origin_us : ggml_time_us();
    phase_sync_ = config.phase_sync;
    reuse_prefix_ = config.reuse_prefix;
    reuse_fault_rollback_ = config.reuse_fault_rollback;
    cancel_fn_ = config.cancel_fn;
    cancel_user_ = config.cancel_user;

    if (config.capture_log) {
        install_log_capture();
    }

    // The phase origin is the caller's process start, so the marker stream is
    // identical to the historical executor's.
    emit_phase("start");

    llama_backend_init();
    backend_initialized_ = true;

    const int64_t load_start_us = ggml_time_us();
    std::vector<ggml_backend_reg_t> registrations;
    std::vector<ggml_backend_dev_t> devices;
    for (std::size_t rpc_index = 0; rpc_index < config.rpc.size(); ++rpc_index) {
        const std::string & endpoint = config.rpc[rpc_index];
        const int64_t rpc_start_us = ggml_time_us();
        ggml_backend_reg_t registration = ggml_backend_rpc_add_server(endpoint.c_str());
        if (registration == nullptr) {
            load_error_ = "RPC worker " + endpoint + " did not answer or is incompatible";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_RPC;
            return false;
        }
        const std::size_t device_count = ggml_backend_reg_dev_count(registration);
        if (device_count == 0) {
            load_error_ = "RPC worker " + endpoint + " exposed no devices";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_RPC;
            return false;
        }
        for (std::size_t index = 0; index < device_count; ++index) {
            devices.push_back(ggml_backend_reg_dev_get(registration, index));
        }
        std::fprintf(stderr,
            "POCKETSTATION_RPC_SETUP {\"index\":%zu,\"elapsed_us\":%lld}\n",
            rpc_index, static_cast<long long>(ggml_time_us() - rpc_start_us));
        registrations.push_back(registration);
    }
    emit_phase("rpc_ready");
    if (!config.rpc.empty() && devices.empty()) {
        load_error_ = "no RPC devices registered";
        std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
        exit_code = EXIT_RPC;
        return false;
    }
    for (std::size_t index = 0; index < devices.size(); ++index) {
        report_device(static_cast<int>(index), devices[index]);
    }

    if (cancel_requested()) {
        load_error_ = "loading cancelled before model load";
        exit_code = EXIT_USAGE;
        return false;
    }

    std::vector<ggml_backend_dev_t> terminated = devices;
    terminated.push_back(nullptr);

    llama_model_params model_params = llama_model_default_params();
    if (!config.baseline) {
        model_params.devices = terminated.data();
        model_params.n_gpu_layers = 999;
        model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
        if (!config.tensor_split.empty()) {
            tensor_split_.assign(llama_max_devices(), 0.0f);
            for (std::size_t index = 0;
                 index < config.tensor_split.size() && index < tensor_split_.size(); ++index) {
                tensor_split_[index] = config.tensor_split[index];
            }
            model_params.tensor_split = tensor_split_.data();
        }
    } else {
        model_params.n_gpu_layers = 0;
        model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    }
    // A false return aborts model loading. This is the only cancellation point
    // that exists while llama.cpp is streaming and placing weights.
    model_params.progress_callback = progress_continue;
    model_params.progress_callback_user_data = this;

    model_ = llama_model_load_from_file(config.model.c_str(), model_params);
    if (model_ == nullptr) {
        load_error_ = "unable to load model " + config.model;
        if (cancel_requested()) {
            load_error_ = "model load cancelled";
        }
        std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
        exit_code = cancel_requested() ? EXIT_USAGE : EXIT_MODEL;
        return false;
    }
    emit_phase("model_loaded");

    vocab_ = llama_model_get_vocab(model_);
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(config.ctx);
    ctx_params.n_batch = static_cast<uint32_t>(config.ctx);
    ctx_params.n_ubatch = static_cast<uint32_t>(config.ctx);
    ctx_params.n_threads = config.threads;
    ctx_params.n_threads_batch = config.threads;
    ctx_params.no_perf = false;
    ctx_params.abort_callback = abort_decode;
    ctx_params.abort_callback_data = this;
    ctx_ = llama_init_from_model(model_, ctx_params);
    if (ctx_ == nullptr) {
        load_error_ = "failed to create context";
        std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
        exit_code = EXIT_CONTEXT;
        return false;
    }
    n_ctx_ = llama_n_ctx(ctx_);
    if (reuse_prefix_) {
        // An encoder-decoder model replaces the encoder output with a decoder
        // start token; keeping the prompt tokens in the decoder sequence would
        // be wrong. Serve those models independently.
        if (llama_model_has_encoder(model_)) {
            reuse_fallback_ = "encoder_decoder";
        }
        reuse_active_ = reuse_fallback_ == nullptr;
        if (!reuse_active_) {
            std::fprintf(stderr,
                "pocketstation: prefix reuse is unavailable for this model architecture (%s); "
                "serving independent requests\n", reuse_fallback_);
            std::fflush(stderr);
        }
    }

    llama_sampler_chain_params sampler_params = llama_sampler_chain_default_params();
    sampler_params.no_perf = false;
    sampler_ = llama_sampler_chain_init(sampler_params);
    if (sampler_ == nullptr) {
        load_error_ = "failed to create the sampler";
        exit_code = EXIT_EVAL;
        return false;
    }
    llama_sampler_chain_add(sampler_, llama_sampler_init_greedy());
    emit_phase("context_ready");

    batch_ = llama_batch_ext_init(ctx_);
    if (batch_ == nullptr) {
        load_error_ = "failed to allocate the batch";
        std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
        exit_code = EXIT_EVAL;
        return false;
    }
    load_ms_ = static_cast<double>(ggml_time_us() - load_start_us) / 1000.0;
    return true;
}

void Engine::reset_context() {
    if (ctx_ == nullptr) {
        return;
    }
    llama_memory_clear(llama_get_memory(ctx_), true);
    if (sampler_ != nullptr) {
        llama_sampler_reset(sampler_);
    }
    history_.clear();
}

bool Engine::generate(const char * prompt_data, std::size_t prompt_len, int32_t max_tokens,
                      int32_t ctx_size, std::string * text, TokenSink * sink, GenResult & result,
                      int & exit_code) {
    cancel_requested_.store(false, std::memory_order_relaxed);
    result = GenResult{};
    load_error_.clear();

    const bool reuse = reuse_active_;
    if (reuse) {
        llama_sampler_reset(sampler_);
    } else {
        reset_context();
    }

    const int n_prompt = -llama_tokenize(vocab_, prompt_data, prompt_len, nullptr, 0, true, true);
    if (n_prompt <= 0) {
        load_error_ = "failed to tokenize prompt";
        std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
        exit_code = EXIT_CONTEXT;
        return false;
    }
    if (n_prompt >= ctx_size) {
        load_error_ = "prompt has " + std::to_string(n_prompt) + " tokens but context is " +
            std::to_string(ctx_size);
        std::fprintf(stderr, "pocketstation: %s; increase --ctx\n", load_error_.c_str());
        exit_code = EXIT_CONTEXT;
        return false;
    }
    std::vector<llama_token> prompt_tokens(static_cast<std::size_t>(n_prompt));
    if (llama_tokenize(vocab_, prompt_data, prompt_len, prompt_tokens.data(),
                       prompt_tokens.size(), true, true) < 0) {
        load_error_ = "failed to tokenize prompt";
        std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
        exit_code = EXIT_CONTEXT;
        return false;
    }

    if (cancel_requested()) {
        result.cancelled = true;
        result.prompt_tokens = n_prompt;
        reset_context();
        return true;
    }

    int32_t evaluate_from = 0;
    if (reuse) {
        // The generation loop writes at most n_prompt + max_tokens - 2
        // positions, so this bound keeps every write inside the effective
        // context. The independent path keeps its historical check above.
        if (static_cast<int64_t>(n_prompt) + max_tokens > static_cast<int64_t>(n_ctx_)) {
            load_error_ = "prompt has " + std::to_string(n_prompt) +
                " tokens and the generation budget is " + std::to_string(max_tokens) +
                ", which exceeds the " + std::to_string(n_ctx_) +
                "-token context; increase --ctx";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_CONTEXT;
            return false;
        }
        const bool had_history = !history_.empty();
        const ReusePlan plan = plan_prefix_reuse(history_, prompt_tokens);
        evaluate_from = plan.evaluate_from;
        result.matched_prefix_tokens = plan.matched;
        bool rolled_back = true;
        if (had_history) {
            // Drop every position the new prompt does not share. A failed
            // partial removal leaves cache state uncertain, so the only safe
            // continuation is a cleared cache and a full prefill.
            rolled_back = !reuse_fault_rollback_ &&
                llama_memory_seq_rm(llama_get_memory(ctx_), 0, evaluate_from, -1);
        }
        if (!rolled_back) {
            llama_memory_clear(llama_get_memory(ctx_), true);
            history_.clear();
            evaluate_from = 0;
            result.matched_prefix_tokens = 0;
            result.reuse_reason = "rollback_failed";
            std::fprintf(stderr,
                "pocketstation: prefix rollback failed; cleared KV memory and "
                "re-evaluated the full prompt\n");
            std::fflush(stderr);
        } else if (!had_history) {
            result.reuse_reason = "cold_start";
        } else if (plan.replay_last) {
            result.reuse_reason = "full_hit_replay";
        } else if (plan.matched > 0) {
            result.reuse_reason = "partial_hit";
        } else {
            result.reuse_reason = "no_prefix";
        }
        result.reused_prefix_tokens = evaluate_from;
        result.evaluated_prompt_tokens = n_prompt - evaluate_from;
    } else {
        result.reuse_reason = reuse_fallback_ != nullptr ? reuse_fallback_ : "independent";
        result.evaluated_prompt_tokens = n_prompt;
    }

    if (!batch_set_tokens(batch_, prompt_tokens.data() + evaluate_from,
                          n_prompt - evaluate_from, evaluate_from)) {
        load_error_ = "failed to build the prompt batch";
        std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
        exit_code = EXIT_EVAL;
        return false;
    }
    int32_t n_tokens = n_prompt - evaluate_from;
    int32_t n_pos = evaluate_from;

    if (llama_model_has_encoder(model_)) {
        const int64_t encode_start_us = ggml_time_us();
        const int32_t encode_status = llama_process(ctx_, LLAMA_PROCESS_TYPE_ENCODE, batch_);
        if (encode_status != 0) {
            if (encode_status == 2) {
                result.cancelled = true;
                reset_context();
                return true;
            }
            load_error_ = "encoder evaluation failed";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_EVAL;
            return false;
        }
        result.prefill_us = ggml_time_us() - encode_start_us;
        llama_token decoder_start = llama_model_decoder_start_token(model_);
        if (decoder_start == LLAMA_TOKEN_NULL) {
            decoder_start = llama_vocab_bos(vocab_);
        }
        if (!batch_set_tokens(batch_, &decoder_start, 1, 0)) {
            load_error_ = "failed to build the decoder batch";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_EVAL;
            return false;
        }
        n_tokens = 1;
        emit_phase("prefill_done");
    }

    const int64_t start_us = ggml_time_us();
    int64_t ttft_us = -1;
    bool prefill_done = llama_model_has_encoder(model_) != 0;
    bool prefill_timed = prefill_done;
    int32_t decoded = 0;
    const int32_t limit = n_prompt + max_tokens;
    // Only a successful DECODE inserts tokens into KV memory. The final
    // sampled token is deliberately absent from this history until its own
    // decode succeeds.
    bool prefill_applied = false;
    llama_token pending_token = LLAMA_TOKEN_NULL;

    while (n_pos + n_tokens < limit) {
        if (cancel_requested()) {
            result.cancelled = true;
            reset_context();
            return true;
        }
        const int64_t process_start_us = ggml_time_us();
        const int32_t status = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
        if (status != 0) {
            if (status == 2) {
                // Upstream aborted inside the decode: processed ubatches stay
                // in memory, so the state is only safe after a full clear.
                result.cancelled = true;
                reset_context();
                return true;
            }
            load_error_ = "decode failed";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_EVAL;
            return false;
        }
        if (!prefill_timed) {
            result.prefill_us = ggml_time_us() - process_start_us;
            prefill_timed = true;
        }
        if (!prefill_done) {
            emit_phase("prefill_done");
            prefill_done = true;
        }
        if (reuse) {
            if (!prefill_applied) {
                // The retained prefix matched token for token, so KV now
                // holds exactly this prompt.
                history_.assign(prompt_tokens.begin(), prompt_tokens.end());
                prefill_applied = true;
            } else {
                history_.push_back(pending_token);
            }
        }
        n_pos += n_tokens;
        const llama_token token = llama_sampler_sample(sampler_, ctx_, -1);
        if (ttft_us < 0) {
            ttft_us = ggml_time_us() - start_us;
        }
        if (llama_vocab_is_eog(vocab_, token)) {
            break;
        }
        // A GGUF token string is not bounded by the tokenizer: a hostile or
        // unusual vocabulary can declare a piece far longer than a stack
        // buffer. Ask upstream for the exact size instead of truncating or
        // failing at 256 bytes.
        // Upstream reports a too-small buffer as the negated required size.
        // Mirror the upstream cache builder: try a stack-sized string, grow to
        // the reported size, then convert once more.
        std::string piece(256, '\0');
        int32_t length = llama_token_to_piece(
            vocab_, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true);
        if (length < 0) {
            piece.resize(static_cast<std::size_t>(-static_cast<int64_t>(length)));
            length = llama_token_to_piece(
                vocab_, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true);
        }
        if (length < 0) {
            load_error_ = "failed to convert token";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_EVAL;
            return false;
        }
        piece.resize(static_cast<std::size_t>(length));
        if (text != nullptr) {
            text->append(piece);
        }
        if (sink != nullptr) {
            const bool keep_going = sink->on_token(piece.data(), piece.size(), decoded);
            if (!keep_going) {
                result.cancelled = true;
            }
        } else if (text == nullptr &&
                   std::fwrite(piece.data(), 1, piece.size(), stdout) != piece.size()) {
            load_error_ = "failed to write output token";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_EVAL;
            return false;
        }
        if (text == nullptr && sink == nullptr) {
            std::fflush(stdout);
        }
        decoded += 1;
        if (result.cancelled || decoded >= max_tokens) {
            break;
        }
        if (!batch_set_tokens(batch_, &token, 1, n_pos)) {
            load_error_ = "failed to build the decode batch";
            std::fprintf(stderr, "pocketstation: %s\n", load_error_.c_str());
            exit_code = EXIT_EVAL;
            return false;
        }
        pending_token = token;
        n_tokens = 1;
    }
    result.ttft_us = ttft_us < 0 ? ggml_time_us() - start_us : ttft_us;
    result.total_us = ggml_time_us() - start_us;
    result.prompt_tokens = n_prompt;
    result.output_tokens = decoded;
    if (result.cancelled) {
        // A partial reply must never leave a prefix cache that claims more
        // evaluated tokens than the KV memory holds.
        reset_context();
    }
    emit_phase("decode_done");
    return true;
}

uint64_t Engine::model_bytes() const {
    return model_ != nullptr ? static_cast<uint64_t>(llama_model_size(model_)) : 0;
}

uint64_t Engine::model_params() const {
    return model_ != nullptr ? static_cast<uint64_t>(llama_model_n_params(model_)) : 0;
}

} // namespace pocketstation

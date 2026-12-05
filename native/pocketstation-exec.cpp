// Pocket Station native executor.
//
// A deliberately small process boundary around the pinned llama.cpp library.
// It registers remote ggml RPC devices, loads one GGUF model across them and
// performs greedy decoding. It never chooses a silent local fallback: if RPC
// registration fails, or no RPC device exists, it exits non-zero.
//
// Two lifecycle modes share one engine:
//
//  * one-shot (default): load, generate one prompt to stdout, exit. This is the
//    regression baseline used by `baseline`, `run` and `benchmark`.
//  * resident (`--resident`): load the model and create the context once, then
//    serve requests from stdin until CLOSE or EOF. By default each request
//    clears llama.cpp's KV memory first, so requests are independent. With
//    `--reuse-prefix` the executor keeps the token IDs it actually evaluated
//    into its single sequence and evaluates only the suffix that differs from
//    the new prompt. Weights stay resident and are never transferred again.
//
// Inference, tensor placement and kernels belong to upstream llama.cpp/ggml.
// This file contains only argument handling, lifecycle, framing and reporting.

#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"
#include "llama.h"
#include "prefix-reuse.h"

#include <cctype>
#include <cerrno>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef POCKETSTATION_VERSION
#  define POCKETSTATION_VERSION "0.1.0"
#endif
#ifndef POCKETSTATION_LLAMA_PIN
#  define POCKETSTATION_LLAMA_PIN "unknown"
#endif

namespace {

constexpr int EXIT_USAGE = 2;
constexpr int EXIT_MODEL = 3;
constexpr int EXIT_CONTEXT = 4;
constexpr int EXIT_EVAL = 5;
constexpr int EXIT_RPC = 6;

// Resident protocol bounds. The controller enforces the same limits; these
// exist so a malformed or hostile writer cannot exhaust this process.
constexpr size_t MAX_LINE_BYTES = 4u * 1024u * 1024u;
constexpr size_t MAX_PROMPT_BYTES = 1024u * 1024u;
constexpr int32_t MAX_TOKENS_LIMIT = 4096;
constexpr int32_t MAX_REQUESTS_LIMIT = 100000;
constexpr int32_t MAX_INVALID_REQUESTS = 32;
constexpr int32_t RESIDENT_PROTOCOL_VERSION = 2;

struct Args {
    std::string model;
    std::string prompt;
    int32_t ctx = 512;
    int32_t max_tokens = 32;
    int32_t threads = 2;
    std::vector<std::string> rpc;
    std::vector<float> tensor_split;
    bool baseline = false;
    bool phase_sync = false;
    bool resident = false;
    bool reuse_prefix = false;
    bool reuse_fault_rollback = false;
    int32_t max_requests = 1024;
};

bool g_phase_sync = false;

void emit_phase(const char * phase, int64_t start_us) {
    const int64_t elapsed_us = ggml_time_us() - start_us;
    std::fprintf(stderr, "POCKETSTATION_PHASE {\"phase\":\"%s\",\"elapsed_us\":%lld}\n",
        phase, static_cast<long long>(elapsed_us));
    std::fflush(stderr);
    if (g_phase_sync) {
        // The controller snapshots proxy counters at the marker and then sends
        // one byte. EOF means the controller is gone; do not block forever.
        if (std::fgetc(stdin) == EOF) {
            g_phase_sync = false;
        }
    }
}

void usage(const char * argv0) {
    std::fprintf(stderr,
        "Usage: %s --model PATH (--prompt TEXT | --resident) [options]\n"
        "\n"
        "options:\n"
        "  --model PATH           GGUF model file (required)\n"
        "  --prompt TEXT          prompt bytes (required unless --resident)\n"
        "  --ctx N                context size (default 512)\n"
        "  --max-tokens N         maximum generated tokens (default 32)\n"
        "  --threads N            CPU threads for local work (default 2)\n"
        "  --rpc HOST:PORT        register one RPC worker (repeatable)\n"
        "  --tensor-split CSV     relative per-RPC-device weights, e.g. 1,1\n"
        "  --baseline             run on the local CPU only, no RPC devices\n"
        "  --phase-sync           wait for a controller ack at each phase marker\n"
        "  --resident             serve requests on stdin\n"
        "  --reuse-prefix         resident: reuse a matching token prefix in KV\n"
        "  --reuse-fault-rollback lab: force prefix rollback failure (needs --reuse-prefix)\n"
        "  --max-requests N       resident request limit (default 1024)\n"
        "  --version              print build identity and exit\n"
        "\n"
        "resident protocol (line oriented, version 2):\n"
        "  controller -> executor: GEN <id> <max_tokens> <base64-prompt>\n"
        "                          RESET <id> | PING <id> | CLOSE <id>\n"
        "  executor -> controller: READY 2 <session> model_bytes=.. params=.. load_us=..\n"
        "                             pin=.. reuse=0|1 [reuse_fallback=..]\n"
        "                          OK <id> prompt_tokens=.. output_tokens=..\n"
        "                             ttft_us=.. total_us=.. prefill_us=..\n"
        "                             matched_prefix=.. reused_prefix=.. evaluated_prompt=..\n"
        "                             reuse_reason=.. bytes=.. output=<base64>\n"
        "                          RESET <id> ok | PONG <id> | BYE <id>\n"
        "                          ERR <id> <code> <base64-message>\n",
        argv0);
}

bool parse_i32(const char * text, int32_t & value, int32_t maximum) {
    char * end = nullptr;
    errno = 0;
    const long parsed = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < 0 || parsed > maximum) {
        return false;
    }
    value = static_cast<int32_t>(parsed);
    return true;
}

bool parse_args(int argc, char ** argv, Args & args) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char * name) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "pocketstation-exec: %s requires a value\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--model") {
            const char * value = next("--model");
            if (!value) return false;
            args.model = value;
        } else if (arg == "--prompt") {
            const char * value = next("--prompt");
            if (!value) return false;
            args.prompt = value;
        } else if (arg == "--ctx") {
            const char * value = next("--ctx");
            if (!value || !parse_i32(value, args.ctx, 1000000) || args.ctx <= 0) return false;
        } else if (arg == "--max-tokens") {
            const char * value = next("--max-tokens");
            if (!value || !parse_i32(value, args.max_tokens, MAX_TOKENS_LIMIT) || args.max_tokens <= 0) return false;
        } else if (arg == "--threads") {
            const char * value = next("--threads");
            if (!value || !parse_i32(value, args.threads, 1024) || args.threads <= 0) return false;
        } else if (arg == "--max-requests") {
            const char * value = next("--max-requests");
            if (!value || !parse_i32(value, args.max_requests, MAX_REQUESTS_LIMIT) || args.max_requests <= 0) return false;
        } else if (arg == "--rpc") {
            const char * value = next("--rpc");
            if (!value) return false;
            args.rpc.emplace_back(value);
        } else if (arg == "--tensor-split") {
            const char * value = next("--tensor-split");
            if (!value) return false;
            std::string text = value;
            size_t start = 0;
            while (start <= text.size()) {
                const size_t comma = text.find(',', start);
                const std::string part = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                char * end = nullptr;
                const float parsed = std::strtof(part.c_str(), &end);
                if (end == part.c_str() || *end != '\0' || !std::isfinite(parsed) || parsed <= 0.0f) {
                    std::fprintf(stderr, "pocketstation-exec: invalid --tensor-split value %s\n", part.c_str());
                    return false;
                }
                args.tensor_split.push_back(parsed);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else if (arg == "--baseline") {
            args.baseline = true;
        } else if (arg == "--phase-sync") {
            args.phase_sync = true;
        } else if (arg == "--resident") {
            args.resident = true;
        } else if (arg == "--reuse-prefix") {
            args.reuse_prefix = true;
        } else if (arg == "--reuse-fault-rollback") {
            args.reuse_fault_rollback = true;
        } else if (arg == "--version") {
            std::printf("pocketstation-exec %s (llama.cpp pin %s)\n", POCKETSTATION_VERSION, POCKETSTATION_LLAMA_PIN);
            std::exit(0);
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "pocketstation-exec: unknown argument %s\n", arg.c_str());
            return false;
        }
    }
    if (args.model.empty()) {
        return false;
    }
    if (!args.resident && args.prompt.empty()) {
        return false;
    }
    if (args.baseline && !args.rpc.empty()) {
        std::fprintf(stderr, "pocketstation-exec: --baseline cannot be combined with --rpc\n");
        return false;
    }
    if (args.resident && args.phase_sync) {
        // Phase barriers read an ack byte from stdin, which would corrupt the
        // resident command stream.
        std::fprintf(stderr, "pocketstation-exec: --phase-sync is not supported with --resident\n");
        return false;
    }
    if (args.reuse_prefix && !args.resident) {
        std::fprintf(stderr, "pocketstation-exec: --reuse-prefix requires --resident\n");
        return false;
    }
    if (args.reuse_fault_rollback && !args.reuse_prefix) {
        std::fprintf(stderr, "pocketstation-exec: --reuse-fault-rollback requires --reuse-prefix\n");
        return false;
    }
    if (!args.rpc.empty() && !args.tensor_split.empty() && args.tensor_split.size() != args.rpc.size()) {
        std::fprintf(stderr, "pocketstation-exec: --tensor-split needs one value per --rpc endpoint\n");
        return false;
    }
    return true;
}

bool valid_session_id(const char * value) {
    if (value == nullptr || std::strlen(value) != 32) {
        return false;
    }
    for (const char * cursor = value; *cursor != '\0'; ++cursor) {
        if (!std::isxdigit(static_cast<unsigned char>(*cursor))) {
            return false;
        }
    }
    return true;
}

const char * session_id_text() {
    const char * session_id = std::getenv("POCKETSTATION_SESSION_ID");
    if (!valid_session_id(session_id)) {
        return "unknown";
    }
    return session_id;
}

// ---------------------------------------------------------------- base64
// Encoding only. This is framing, not authentication or encryption.
constexpr char B64_ALPHABET[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64_encode(const unsigned char * data, size_t size) {
    std::string out;
    out.reserve(((size + 2) / 3) * 4);
    for (size_t i = 0; i < size; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = i + 1 < size ? data[i + 1] : 0;
        const uint32_t b2 = i + 2 < size ? data[i + 2] : 0;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(B64_ALPHABET[(triple >> 18) & 0x3f]);
        out.push_back(B64_ALPHABET[(triple >> 12) & 0x3f]);
        out.push_back(i + 1 < size ? B64_ALPHABET[(triple >> 6) & 0x3f] : '=');
        out.push_back(i + 2 < size ? B64_ALPHABET[triple & 0x3f] : '=');
    }
    return out;
}

bool base64_decode(const std::string & text, std::string & out) {
    if (text.size() % 4 != 0) {
        return false;
    }
    out.clear();
    out.reserve((text.size() / 4) * 3);
    for (size_t i = 0; i < text.size(); i += 4) {
        int values[4] = {0, 0, 0, 0};
        int padding = 0;
        for (int j = 0; j < 4; ++j) {
            const char c = text[i + j];
            if (c == '=') {
                if (i + 4 != text.size() || j < 2) {
                    return false;
                }
                ++padding;
                continue;
            }
            if (padding > 0) {
                return false;
            }
            const char * found = std::strchr(B64_ALPHABET, c);
            if (found == nullptr) {
                return false;
            }
            values[j] = static_cast<int>(found - B64_ALPHABET);
        }
        const uint32_t triple = (static_cast<uint32_t>(values[0]) << 18) |
                                (static_cast<uint32_t>(values[1]) << 12) |
                                (static_cast<uint32_t>(values[2]) << 6) |
                                static_cast<uint32_t>(values[3]);
        out.push_back(static_cast<char>((triple >> 16) & 0xff));
        if (padding < 2) {
            out.push_back(static_cast<char>((triple >> 8) & 0xff));
        }
        if (padding < 1) {
            out.push_back(static_cast<char>(triple & 0xff));
        }
    }
    return true;
}

// ------------------------------------------------------------ line reader
enum class ReadResult { Line, TooLong, Eof };

ReadResult read_line_bounded(std::string & line) {
    line.clear();
    int c = std::fgetc(stdin);
    if (c == EOF) {
        return ReadResult::Eof;
    }
    while (c != EOF) {
        if (c == '\n') {
            return ReadResult::Line;
        }
        if (line.size() >= MAX_LINE_BYTES) {
            while (c != EOF && c != '\n') {
                c = std::fgetc(stdin);
            }
            return ReadResult::TooLong;
        }
        line.push_back(static_cast<char>(c));
        c = std::fgetc(stdin);
    }
    return ReadResult::Line;
}

bool batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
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

void report_device(int index, ggml_backend_dev_t device) {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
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
};

// One owner for every native resource. Load once, generate many times, free
// exactly once in destruction.
struct Engine {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_context * ctx = nullptr;
    llama_sampler * sampler = nullptr;
    llama_batch_ext * batch = nullptr;
    bool backend_initialized = false;
    // Phase markers stay relative to process start in both modes.
    int64_t phase_origin = 0;
    // Opt-in prefix reuse. `history` is the token-ID sequence actually
    // evaluated into sequence 0's KV memory; it is never inferred from prompt
    // text, prompt length or a previous reply's text.
    bool reuse_prefix = false;
    bool reuse_active = false;
    bool reuse_fault_rollback = false;
    const char * reuse_fallback = nullptr;
    std::vector<llama_token> history;
    uint32_t n_ctx = 0;

    ~Engine() {
        if (batch != nullptr) {
            llama_batch_ext_free(batch);
            batch = nullptr;
        }
        if (sampler != nullptr) {
            llama_sampler_free(sampler);
            sampler = nullptr;
        }
        if (ctx != nullptr) {
            llama_free(ctx);
            ctx = nullptr;
        }
        if (model != nullptr) {
            llama_model_free(model);
            model = nullptr;
            vocab = nullptr;
        }
        if (backend_initialized) {
            llama_backend_free();
            backend_initialized = false;
        }
    }

    bool load(const Args & args, int64_t phase_origin_us, int & exit_code) {
        phase_origin = phase_origin_us;
        llama_backend_init();
        backend_initialized = true;

        std::vector<ggml_backend_reg_t> registrations;
        std::vector<ggml_backend_dev_t> devices;
        for (size_t rpc_index = 0; rpc_index < args.rpc.size(); ++rpc_index) {
            const std::string & endpoint = args.rpc[rpc_index];
            const int64_t rpc_start_us = ggml_time_us();
            ggml_backend_reg_t registration = ggml_backend_rpc_add_server(endpoint.c_str());
            if (registration == nullptr) {
                std::fprintf(stderr,
                    "pocketstation-exec: RPC worker %s did not answer or is incompatible\n",
                    endpoint.c_str());
                exit_code = EXIT_RPC;
                return false;
            }
            const size_t device_count = ggml_backend_reg_dev_count(registration);
            if (device_count == 0) {
                std::fprintf(stderr,
                    "pocketstation-exec: RPC worker %s exposed no devices\n", endpoint.c_str());
                exit_code = EXIT_RPC;
                return false;
            }
            for (size_t index = 0; index < device_count; ++index) {
                devices.push_back(ggml_backend_reg_dev_get(registration, index));
            }
            std::fprintf(stderr,
                "POCKETSTATION_RPC_SETUP {\"index\":%zu,\"elapsed_us\":%lld}\n",
                rpc_index, static_cast<long long>(ggml_time_us() - rpc_start_us));
            registrations.push_back(registration);
        }
        emit_phase("rpc_ready", phase_origin);
        if (!args.rpc.empty() && devices.empty()) {
            std::fprintf(stderr, "pocketstation-exec: no RPC devices registered\n");
            exit_code = EXIT_RPC;
            return false;
        }
        for (size_t index = 0; index < devices.size(); ++index) {
            report_device(static_cast<int>(index), devices[index]);
        }

        std::vector<ggml_backend_dev_t> terminated = devices;
        terminated.push_back(nullptr);

        llama_model_params model_params = llama_model_default_params();
        if (!args.baseline) {
            model_params.devices = terminated.data();
            model_params.n_gpu_layers = 999;
            model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
            if (!args.tensor_split.empty()) {
                static std::vector<float> split;
                split.assign(llama_max_devices(), 0.0f);
                for (size_t index = 0; index < args.tensor_split.size() && index < split.size(); ++index) {
                    split[index] = args.tensor_split[index];
                }
                model_params.tensor_split = split.data();
            }
        } else {
            model_params.n_gpu_layers = 0;
            model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
        }

        model = llama_model_load_from_file(args.model.c_str(), model_params);
        if (model == nullptr) {
            std::fprintf(stderr, "pocketstation-exec: unable to load model %s\n", args.model.c_str());
            exit_code = EXIT_MODEL;
            return false;
        }
        emit_phase("model_loaded", phase_origin);

        vocab = llama_model_get_vocab(model);
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx = static_cast<uint32_t>(args.ctx);
        ctx_params.n_batch = static_cast<uint32_t>(args.ctx);
        ctx_params.n_ubatch = static_cast<uint32_t>(args.ctx);
        ctx_params.n_threads = args.threads;
        ctx_params.n_threads_batch = args.threads;
        ctx_params.no_perf = false;
        ctx = llama_init_from_model(model, ctx_params);
        if (ctx == nullptr) {
            std::fprintf(stderr, "pocketstation-exec: failed to create context\n");
            exit_code = EXIT_CONTEXT;
            return false;
        }
        n_ctx = llama_n_ctx(ctx);
        reuse_prefix = args.reuse_prefix;
        reuse_fault_rollback = args.reuse_fault_rollback;
        if (reuse_prefix) {
            // An encoder-decoder model replaces the encoder output with a
            // decoder start token; keeping the prompt tokens in the decoder
            // sequence would be wrong. Serve those models independently.
            if (llama_model_has_encoder(model)) {
                reuse_fallback = "encoder_decoder";
            }
            reuse_active = reuse_fallback == nullptr;
            if (!reuse_active) {
                std::fprintf(stderr,
                    "pocketstation-exec: prefix reuse is unavailable for this model architecture (%s); "
                    "serving independent requests\n", reuse_fallback);
                std::fflush(stderr);
            }
        }

        llama_sampler_chain_params sampler_params = llama_sampler_chain_default_params();
        sampler_params.no_perf = false;
        sampler = llama_sampler_chain_init(sampler_params);
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
        emit_phase("context_ready", phase_origin);

        batch = llama_batch_ext_init(ctx);
        if (batch == nullptr) {
            std::fprintf(stderr, "pocketstation-exec: failed to allocate the batch\n");
            exit_code = EXIT_EVAL;
            return false;
        }
        return true;
    }

    /// Clear the KV memory so the next request starts from an empty context.
    /// Weights stay resident. The evaluated-token history is part of the same
    /// state and must never outlive the KV contents it describes.
    void reset_context() {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_sampler_reset(sampler);
        history.clear();
    }

    /// Run one greedy decode. Prompt bytes are copied into the returned text
    /// when `text` is non-null; otherwise each piece is written to stdout.
    bool generate(const char * prompt_data, size_t prompt_len, int32_t max_tokens,
                  int32_t ctx_size, std::string * text, GenResult & result, int & exit_code) {
        const bool reuse = reuse_active;
        if (reuse) {
            llama_sampler_reset(sampler);
        } else {
            reset_context();
        }

        const int n_prompt = -llama_tokenize(vocab, prompt_data, prompt_len, nullptr, 0, true, true);
        if (n_prompt <= 0) {
            std::fprintf(stderr, "pocketstation-exec: failed to tokenize prompt\n");
            exit_code = EXIT_CONTEXT;
            return false;
        }
        if (n_prompt >= ctx_size) {
            std::fprintf(stderr,
                "pocketstation-exec: prompt has %d tokens but context is %d; increase --ctx\n",
                n_prompt, ctx_size);
            exit_code = EXIT_CONTEXT;
            return false;
        }
        std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt));
        if (llama_tokenize(vocab, prompt_data, prompt_len, prompt_tokens.data(),
                           prompt_tokens.size(), true, true) < 0) {
            std::fprintf(stderr, "pocketstation-exec: failed to tokenize prompt\n");
            exit_code = EXIT_CONTEXT;
            return false;
        }

        int32_t evaluate_from = 0;
        if (reuse) {
            // The generation loop writes at most n_prompt + max_tokens - 2
            // positions, so this bound keeps every write inside the effective
            // context. The independent path keeps its historical check above.
            if (static_cast<int64_t>(n_prompt) + max_tokens > static_cast<int64_t>(n_ctx)) {
                std::fprintf(stderr,
                    "pocketstation-exec: prompt has %d tokens and the generation budget is %d, "
                    "which exceeds the %u-token context; increase --ctx\n",
                    n_prompt, max_tokens, n_ctx);
                exit_code = EXIT_CONTEXT;
                return false;
            }
            const bool had_history = !history.empty();
            const pocketstation::ReusePlan plan =
                pocketstation::plan_prefix_reuse(history, prompt_tokens);
            evaluate_from = plan.evaluate_from;
            result.matched_prefix_tokens = plan.matched;
            bool rolled_back = true;
            if (had_history) {
                // Drop every position the new prompt does not share. A failed
                // partial removal leaves cache state uncertain, so the only
                // safe continuation is a cleared cache and a full prefill.
                rolled_back = !reuse_fault_rollback &&
                    llama_memory_seq_rm(llama_get_memory(ctx), 0, evaluate_from, -1);
            }
            if (!rolled_back) {
                llama_memory_clear(llama_get_memory(ctx), true);
                history.clear();
                evaluate_from = 0;
                result.matched_prefix_tokens = 0;
                result.reuse_reason = "rollback_failed";
                std::fprintf(stderr,
                    "pocketstation-exec: prefix rollback failed; cleared KV memory and "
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
            result.reuse_reason = reuse_fallback != nullptr ? reuse_fallback : "independent";
            result.evaluated_prompt_tokens = n_prompt;
        }

        if (!batch_set_tokens(batch, prompt_tokens.data() + evaluate_from,
                              n_prompt - evaluate_from, evaluate_from)) {
            std::fprintf(stderr, "pocketstation-exec: failed to build the prompt batch\n");
            exit_code = EXIT_EVAL;
            return false;
        }
        int32_t n_tokens = n_prompt - evaluate_from;
        int32_t n_pos = evaluate_from;

        if (llama_model_has_encoder(model)) {
            const int64_t encode_start_us = ggml_time_us();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch)) {
                std::fprintf(stderr, "pocketstation-exec: encoder evaluation failed\n");
                exit_code = EXIT_EVAL;
                return false;
            }
            result.prefill_us = ggml_time_us() - encode_start_us;
            llama_token decoder_start = llama_model_decoder_start_token(model);
            if (decoder_start == LLAMA_TOKEN_NULL) {
                decoder_start = llama_vocab_bos(vocab);
            }
            if (!batch_set_tokens(batch, &decoder_start, 1, 0)) {
                std::fprintf(stderr, "pocketstation-exec: failed to build the decoder batch\n");
                exit_code = EXIT_EVAL;
                return false;
            }
            n_tokens = 1;
            emit_phase("prefill_done", phase_origin);
        }

        const int64_t start_us = ggml_time_us();
        int64_t ttft_us = -1;
        bool prefill_done = llama_model_has_encoder(model) != 0;
        bool prefill_timed = prefill_done;
        int32_t decoded = 0;
        const int32_t limit = n_prompt + max_tokens;
        // Only a successful DECODE inserts tokens into KV memory. The final
        // sampled token is deliberately absent from this history until its own
        // decode succeeds.
        bool prefill_applied = false;
        llama_token pending_token = LLAMA_TOKEN_NULL;

        while (n_pos + n_tokens < limit) {
            const int64_t process_start_us = ggml_time_us();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                std::fprintf(stderr, "pocketstation-exec: decode failed\n");
                exit_code = EXIT_EVAL;
                return false;
            }
            if (!prefill_timed) {
                result.prefill_us = ggml_time_us() - process_start_us;
                prefill_timed = true;
            }
            if (!prefill_done) {
                emit_phase("prefill_done", phase_origin);
                prefill_done = true;
            }
            if (reuse) {
                if (!prefill_applied) {
                    // The retained prefix matched token for token, so KV now
                    // holds exactly this prompt.
                    history.assign(prompt_tokens.begin(), prompt_tokens.end());
                    prefill_applied = true;
                } else {
                    history.push_back(pending_token);
                }
            }
            n_pos += n_tokens;
            const llama_token token = llama_sampler_sample(sampler, ctx, -1);
            if (ttft_us < 0) {
                ttft_us = ggml_time_us() - start_us;
            }
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }
            char buffer[256];
            const int length = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, true);
            if (length < 0) {
                std::fprintf(stderr, "pocketstation-exec: failed to convert token\n");
                exit_code = EXIT_EVAL;
                return false;
            }
            if (text != nullptr) {
                text->append(buffer, static_cast<size_t>(length));
            } else if (std::fwrite(buffer, 1, static_cast<size_t>(length), stdout) != static_cast<size_t>(length)) {
                std::fprintf(stderr, "pocketstation-exec: failed to write output token\n");
                exit_code = EXIT_EVAL;
                return false;
            }
            if (text == nullptr) {
                std::fflush(stdout);
            }
            decoded += 1;
            if (decoded >= max_tokens) {
                break;
            }
            if (!batch_set_tokens(batch, &token, 1, n_pos)) {
                std::fprintf(stderr, "pocketstation-exec: failed to build the decode batch\n");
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
        emit_phase("decode_done", phase_origin);
        return true;
    }
};

bool valid_request_id(const std::string & id) {
    if (id.size() != 32) {
        return false;
    }
    for (const char c : id) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

void send_error(const std::string & id, int code, const std::string & message) {
    const std::string encoded = base64_encode(
        reinterpret_cast<const unsigned char *>(message.data()), message.size());
    std::printf("ERR %s %d %s\n", id.empty() ? "-" : id.c_str(), code, encoded.c_str());
    std::fflush(stdout);
}

/// Tokenize `line` into at most `max_fields` whitespace-separated fields.
std::vector<std::string> split_fields(const std::string & line, size_t max_fields) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (start <= line.size() && fields.size() < max_fields) {
        while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start]))) {
            ++start;
        }
        if (start >= line.size()) {
            break;
        }
        size_t end = start;
        while (end < line.size() && !std::isspace(static_cast<unsigned char>(line[end]))) {
            ++end;
        }
        fields.push_back(line.substr(start, end - start));
        start = end;
    }
    return fields;
}

int run_resident(Engine & engine, const Args & args, int64_t process_start_us) {
    const char * session_id = session_id_text();
    std::printf("READY %d %s model_bytes=%llu params=%llu load_us=%lld pin=%s reuse=%d",
        RESIDENT_PROTOCOL_VERSION, session_id,
        static_cast<unsigned long long>(llama_model_size(engine.model)),
        static_cast<unsigned long long>(llama_model_n_params(engine.model)),
        static_cast<long long>(ggml_time_us() - process_start_us),
        POCKETSTATION_LLAMA_PIN, engine.reuse_active ? 1 : 0);
    if (engine.reuse_fallback != nullptr) {
        std::printf(" reuse_fallback=%s", engine.reuse_fallback);
    }
    std::printf("\n");
    std::fflush(stdout);

    int32_t served = 0;
    int32_t invalid = 0;
    for (;;) {
        std::string line;
        const ReadResult read = read_line_bounded(line);
        if (read == ReadResult::Eof) {
            return 0;
        }
        if (read == ReadResult::TooLong) {
            send_error("", EXIT_USAGE, "request line exceeds the protocol limit");
            if (++invalid > MAX_INVALID_REQUESTS) {
                return EXIT_USAGE;
            }
            continue;
        }
        const std::vector<std::string> fields = split_fields(line, 4);
        if (fields.empty()) {
            continue;
        }
        const std::string & command = fields[0];
        const std::string id = fields.size() > 1 ? fields[1] : std::string();
        if (command == "CLOSE") {
            if (!valid_request_id(id)) {
                send_error(id, EXIT_USAGE, "invalid request id");
                continue;
            }
            std::printf("BYE %s\n", id.c_str());
            std::fflush(stdout);
            return 0;
        }
        if (command == "PING") {
            if (!valid_request_id(id)) {
                send_error(id, EXIT_USAGE, "invalid request id");
                continue;
            }
            std::printf("PONG %s\n", id.c_str());
            std::fflush(stdout);
            continue;
        }
        if (command == "RESET") {
            if (!valid_request_id(id)) {
                send_error(id, EXIT_USAGE, "invalid request id");
                continue;
            }
            engine.reset_context();
            std::printf("RESET %s ok\n", id.c_str());
            std::fflush(stdout);
            continue;
        }
        if (command != "GEN") {
            send_error(id, EXIT_USAGE, "unknown command");
            if (++invalid > MAX_INVALID_REQUESTS) {
                return EXIT_USAGE;
            }
            continue;
        }
        if (!valid_request_id(id)) {
            send_error(id, EXIT_USAGE, "invalid request id");
            continue;
        }
        int32_t max_tokens = 0;
        if (fields.size() != 4 || !parse_i32(fields[2].c_str(), max_tokens, MAX_TOKENS_LIMIT) || max_tokens <= 0) {
            send_error(id, EXIT_USAGE, "GEN needs <id> <max_tokens> <base64-prompt>");
            if (++invalid > MAX_INVALID_REQUESTS) {
                return EXIT_USAGE;
            }
            continue;
        }
        std::string prompt;
        if (!base64_decode(fields[3], prompt) || prompt.size() > MAX_PROMPT_BYTES) {
            send_error(id, EXIT_USAGE, "prompt is not valid base64 within the size limit");
            if (++invalid > MAX_INVALID_REQUESTS) {
                return EXIT_USAGE;
            }
            continue;
        }
        if (served >= args.max_requests) {
            send_error(id, EXIT_USAGE, "resident request limit reached");
            return EXIT_USAGE;
        }

        std::string text;
        GenResult result;
        int exit_code = 0;
        if (!engine.generate(prompt.data(), prompt.size(), max_tokens, args.ctx, &text, result, exit_code)) {
            // Surface the actionable class in the frame; the detailed reason is
            // also on stderr, which the controller keeps as diagnostics.
            send_error(id, exit_code, exit_code == EXIT_CONTEXT
                ? "prompt or generation budget exceeds the context"
                : "generation failed");
            // A failed generation may leave uncertain context state. Clear it
            // so the next independent request cannot inherit corruption.
            engine.reset_context();
            if (++invalid > MAX_INVALID_REQUESTS) {
                return exit_code;
            }
            continue;
        }
        const std::string encoded = base64_encode(
            reinterpret_cast<const unsigned char *>(text.data()), text.size());
        std::printf("OK %s prompt_tokens=%d output_tokens=%d ttft_us=%lld total_us=%lld "
            "prefill_us=%lld matched_prefix=%d reused_prefix=%d evaluated_prompt=%d "
            "reuse_reason=%s bytes=%zu output=%s\n",
            id.c_str(), result.prompt_tokens, result.output_tokens,
            static_cast<long long>(result.ttft_us), static_cast<long long>(result.total_us),
            static_cast<long long>(result.prefill_us), result.matched_prefix_tokens,
            result.reused_prefix_tokens, result.evaluated_prompt_tokens, result.reuse_reason,
            text.size(), encoded.c_str());
        std::fflush(stdout);
        std::fprintf(stderr,
            "POCKETSTATION_REQUEST {\"session_id\":\"%s\",\"request_id\":\"%s\","
            "\"prompt_tokens\":%d,\"output_tokens\":%d,\"ttft_us\":%lld,\"total_us\":%lld,"
            "\"prefill_us\":%lld,\"matched_prefix_tokens\":%d,\"reused_prefix_tokens\":%d,"
            "\"evaluated_prompt_tokens\":%d,\"reuse_reason\":\"%s\"}\n",
            session_id, id.c_str(), result.prompt_tokens, result.output_tokens,
            static_cast<long long>(result.ttft_us), static_cast<long long>(result.total_us),
            static_cast<long long>(result.prefill_us), result.matched_prefix_tokens,
            result.reused_prefix_tokens, result.evaluated_prompt_tokens, result.reuse_reason);
        std::fflush(stderr);
        ++served;
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    Args args;
    if (!parse_args(argc, argv, args)) {
        usage(argv[0]);
        return EXIT_USAGE;
    }

    const int64_t process_start_us = ggml_time_us();
    g_phase_sync = args.phase_sync;
    emit_phase("start", process_start_us);

    Engine engine;
    int exit_code = 0;
    if (!engine.load(args, process_start_us, exit_code)) {
        return exit_code;
    }

    if (args.resident) {
        return run_resident(engine, args, process_start_us);
    }

    GenResult result;
    if (!engine.generate(args.prompt.data(), args.prompt.size(), args.max_tokens,
                         args.ctx, nullptr, result, exit_code)) {
        return exit_code;
    }
    std::fputc('\n', stdout);
    std::fflush(stdout);
    std::fprintf(stderr,
        "POCKETSTATION_METRIC {\"schema\":3,\"session_id\":\"%s\",\"backend\":\"llama.cpp\",\"backend_pin\":\"%s\","
        "\"ttft_us\":%lld,\"total_us\":%lld,\"prompt_eval_us\":%lld,\"prompt_tokens\":%d,\"output_tokens\":%d,"
        "\"ctx\":%d,\"max_tokens\":%d,\"model_size_bytes\":%llu,\"model_params\":%llu}\n",
        session_id_text(), POCKETSTATION_LLAMA_PIN,
        static_cast<long long>(result.ttft_us), static_cast<long long>(result.total_us),
        static_cast<long long>(result.prefill_us),
        result.prompt_tokens, result.output_tokens, args.ctx, args.max_tokens,
        static_cast<unsigned long long>(llama_model_size(engine.model)),
        static_cast<unsigned long long>(llama_model_n_params(engine.model)));
    return 0;
}

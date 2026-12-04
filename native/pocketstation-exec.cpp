// Pocket Station native executor.
//
// A deliberately small process boundary around the pinned llama.cpp library.
// It registers remote ggml RPC devices, loads one GGUF model across them and
// performs greedy decoding. It never chooses a silent local fallback: if RPC
// registration fails, or no RPC device exists, it exits non-zero.
//
// Inference, tensor placement and kernels belong to upstream llama.cpp/ggml.
// This file contains only argument handling, lifecycle and reporting.

#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"
#include "llama.h"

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
        "Usage: %s --model PATH --prompt TEXT [options]\n"
        "\n"
        "options:\n"
        "  --model PATH           GGUF model file (required)\n"
        "  --prompt TEXT          prompt bytes (required)\n"
        "  --ctx N                context size (default 512)\n"
        "  --max-tokens N         maximum generated tokens (default 32)\n"
        "  --threads N            CPU threads for local work (default 2)\n"
        "  --rpc HOST:PORT        register one RPC worker (repeatable)\n"
        "  --tensor-split CSV     relative per-RPC-device weights, e.g. 1,1\n"
        "  --baseline             run on the local CPU only, no RPC devices\n"
        "  --phase-sync           wait for a controller ack at each phase marker\n"
        "  --version              print build identity and exit\n",
        argv0);
}

bool parse_i32(const char * text, int32_t & value) {
    char * end = nullptr;
    errno = 0;
    const long parsed = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed < 0 || parsed > 1000000) {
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
            if (!value || !parse_i32(value, args.ctx) || args.ctx <= 0) return false;
        } else if (arg == "--max-tokens") {
            const char * value = next("--max-tokens");
            if (!value || !parse_i32(value, args.max_tokens) || args.max_tokens <= 0) return false;
        } else if (arg == "--threads") {
            const char * value = next("--threads");
            if (!value || !parse_i32(value, args.threads) || args.threads <= 0) return false;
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
    if (args.model.empty() || args.prompt.empty()) {
        return false;
    }
    if (args.baseline && !args.rpc.empty()) {
        std::fprintf(stderr, "pocketstation-exec: --baseline cannot be combined with --rpc\n");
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

    llama_backend_init();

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
            llama_backend_free();
            return EXIT_RPC;
        }
        const size_t device_count = ggml_backend_reg_dev_count(registration);
        if (device_count == 0) {
            std::fprintf(stderr,
                "pocketstation-exec: RPC worker %s exposed no devices\n", endpoint.c_str());
            llama_backend_free();
            return EXIT_RPC;
        }
        for (size_t index = 0; index < device_count; ++index) {
            devices.push_back(ggml_backend_reg_dev_get(registration, index));
        }
        std::fprintf(stderr,
            "POCKETSTATION_RPC_SETUP {\"index\":%zu,\"elapsed_us\":%lld}\n",
            rpc_index, static_cast<long long>(ggml_time_us() - rpc_start_us));
        registrations.push_back(registration);
    }
    emit_phase("rpc_ready", process_start_us);
    if (!args.rpc.empty() && devices.empty()) {
        std::fprintf(stderr, "pocketstation-exec: no RPC devices registered\n");
        llama_backend_free();
        return EXIT_RPC;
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

    llama_model * model = llama_model_load_from_file(args.model.c_str(), model_params);
    if (model == nullptr) {
        std::fprintf(stderr, "pocketstation-exec: unable to load model %s\n", args.model.c_str());
        llama_backend_free();
        return EXIT_MODEL;
    }

    emit_phase("model_loaded", process_start_us);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_prompt = -llama_tokenize(vocab, args.prompt.data(), args.prompt.size(), nullptr, 0, true, true);
    if (n_prompt <= 0) {
        std::fprintf(stderr, "pocketstation-exec: failed to tokenize prompt\n");
        llama_model_free(model);
        llama_backend_free();
        return EXIT_CONTEXT;
    }
    if (n_prompt >= args.ctx) {
        std::fprintf(stderr,
            "pocketstation-exec: prompt has %d tokens but context is %d; increase --ctx\n",
            n_prompt, args.ctx);
        llama_model_free(model);
        llama_backend_free();
        return EXIT_CONTEXT;
    }
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt));
    if (llama_tokenize(vocab, args.prompt.data(), args.prompt.size(), prompt_tokens.data(),
                       prompt_tokens.size(), true, true) < 0) {
        std::fprintf(stderr, "pocketstation-exec: failed to tokenize prompt\n");
        llama_model_free(model);
        llama_backend_free();
        return EXIT_CONTEXT;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(args.ctx);
    ctx_params.n_batch = static_cast<uint32_t>(args.ctx);
    ctx_params.n_ubatch = static_cast<uint32_t>(args.ctx);
    ctx_params.n_threads = args.threads;
    ctx_params.n_threads_batch = args.threads;
    ctx_params.no_perf = false;
    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (ctx == nullptr) {
        std::fprintf(stderr, "pocketstation-exec: failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return EXIT_CONTEXT;
    }

    llama_sampler_chain_params sampler_params = llama_sampler_chain_default_params();
    sampler_params.no_perf = false;
    llama_sampler * sampler = llama_sampler_chain_init(sampler_params);
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    emit_phase("context_ready", process_start_us);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr || !batch_set_tokens(batch, prompt_tokens.data(), n_prompt, 0)) {
        std::fprintf(stderr, "pocketstation-exec: failed to build the prompt batch\n");
        if (batch != nullptr) {
            llama_batch_ext_free(batch);
        }
        llama_sampler_free(sampler);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return EXIT_EVAL;
    }
    int32_t n_tokens = n_prompt;
    int32_t n_pos = 0;

    if (llama_model_has_encoder(model)) {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch)) {
            std::fprintf(stderr, "pocketstation-exec: encoder evaluation failed\n");
            llama_batch_ext_free(batch);
            llama_sampler_free(sampler);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return EXIT_EVAL;
        }
        llama_token decoder_start = llama_model_decoder_start_token(model);
        if (decoder_start == LLAMA_TOKEN_NULL) {
            decoder_start = llama_vocab_bos(vocab);
        }
        if (!batch_set_tokens(batch, &decoder_start, 1, 0)) {
            std::fprintf(stderr, "pocketstation-exec: failed to build the decoder batch\n");
            llama_batch_ext_free(batch);
            llama_sampler_free(sampler);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return EXIT_EVAL;
        }
        n_tokens = 1;
        emit_phase("prefill_done", process_start_us);
    }

    const int64_t start_us = ggml_time_us();
    int64_t ttft_us = -1;
    bool prefill_done = llama_model_has_encoder(model) != 0;
    int32_t decoded = 0;
    const int32_t limit = n_prompt + args.max_tokens;

    while (n_pos + n_tokens < limit) {
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            std::fprintf(stderr, "pocketstation-exec: decode failed\n");
            llama_batch_ext_free(batch);
            llama_sampler_free(sampler);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return EXIT_EVAL;
        }
        if (!prefill_done) {
            emit_phase("prefill_done", process_start_us);
            prefill_done = true;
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
            llama_batch_ext_free(batch);
            llama_sampler_free(sampler);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return EXIT_EVAL;
        }
        if (std::fwrite(buffer, 1, static_cast<size_t>(length), stdout) != static_cast<size_t>(length)) {
            std::fprintf(stderr, "pocketstation-exec: failed to write output token\n");
            llama_batch_ext_free(batch);
            llama_sampler_free(sampler);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return EXIT_EVAL;
        }
        std::fflush(stdout);
        decoded += 1;
        if (decoded >= args.max_tokens) {
            break;
        }
        if (!batch_set_tokens(batch, &token, 1, n_pos)) {
            std::fprintf(stderr, "pocketstation-exec: failed to build the decode batch\n");
            llama_batch_ext_free(batch);
            llama_sampler_free(sampler);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return EXIT_EVAL;
        }
        n_tokens = 1;
    }
    const int64_t total_us = ggml_time_us() - start_us;
    emit_phase("decode_done", process_start_us);
    std::fputc('\n', stdout);
    std::fflush(stdout);

    const char * session_id = std::getenv("POCKETSTATION_SESSION_ID");
    if (!valid_session_id(session_id)) {
        session_id = "unknown";
    }
    std::fprintf(stderr,
        "POCKETSTATION_METRIC {\"schema\":2,\"session_id\":\"%s\",\"backend\":\"llama.cpp\",\"backend_pin\":\"%s\","
        "\"ttft_us\":%lld,\"total_us\":%lld,\"prompt_tokens\":%d,\"output_tokens\":%d,"
        "\"ctx\":%d,\"max_tokens\":%d,\"model_size_bytes\":%llu,\"model_params\":%llu}\n",
        session_id, POCKETSTATION_LLAMA_PIN,
        static_cast<long long>(ttft_us < 0 ? total_us : ttft_us),
        static_cast<long long>(total_us),
        n_prompt, decoded, args.ctx, args.max_tokens,
        static_cast<unsigned long long>(llama_model_size(model)),
        static_cast<unsigned long long>(llama_model_n_params(model)));

    llama_batch_ext_free(batch);
    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

// Pocket Station native executor.
//
// A deliberately small process boundary around the shared engine in
// engine.cpp. It registers remote ggml RPC devices, loads one GGUF model across
// them and performs greedy decoding. It never chooses a silent local fallback:
// if RPC registration fails, or no RPC device exists, it exits non-zero.
//
// Two lifecycle modes share the same engine:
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
// The Android SDK bridge embeds the same engine in-process; this file is only
// argument parsing plus the line protocol.

#include "engine.h"
#include "ggml.h"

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

using pocketstation::EXIT_USAGE;
using pocketstation::MAX_LINE_BYTES;
using pocketstation::MAX_PROMPT_BYTES;
using pocketstation::MAX_REQUESTS_LIMIT;
using pocketstation::MAX_TOKENS_LIMIT;
using pocketstation::RESIDENT_PROTOCOL_VERSION;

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

int run_resident(pocketstation::Engine & engine, const Args & args, int64_t process_start_us) {
    const char * session_id = session_id_text();
    std::printf("READY %d %s model_bytes=%llu params=%llu load_us=%lld pin=%s reuse=%d",
        RESIDENT_PROTOCOL_VERSION, session_id,
        static_cast<unsigned long long>(engine.model_bytes()),
        static_cast<unsigned long long>(engine.model_params()),
        static_cast<long long>(ggml_time_us() - process_start_us),
        POCKETSTATION_LLAMA_PIN, engine.reuse_active() ? 1 : 0);
    if (engine.reuse_fallback() != nullptr) {
        std::printf(" reuse_fallback=%s", engine.reuse_fallback());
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
            if (++invalid > pocketstation::MAX_INVALID_REQUESTS) {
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
            if (++invalid > pocketstation::MAX_INVALID_REQUESTS) {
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
            if (++invalid > pocketstation::MAX_INVALID_REQUESTS) {
                return EXIT_USAGE;
            }
            continue;
        }
        std::string prompt;
        if (!base64_decode(fields[3], prompt) || prompt.size() > MAX_PROMPT_BYTES) {
            send_error(id, EXIT_USAGE, "prompt is not valid base64 within the size limit");
            if (++invalid > pocketstation::MAX_INVALID_REQUESTS) {
                return EXIT_USAGE;
            }
            continue;
        }
        if (served >= args.max_requests) {
            send_error(id, EXIT_USAGE, "resident request limit reached");
            return EXIT_USAGE;
        }

        std::string text;
        pocketstation::GenResult result;
        int exit_code = 0;
        if (!engine.generate(prompt.data(), prompt.size(), max_tokens, args.ctx, &text, nullptr,
                             result, exit_code)) {
            // Surface the actionable class in the frame; the detailed reason is
            // also on stderr, which the controller keeps as diagnostics.
            send_error(id, exit_code, exit_code == pocketstation::EXIT_CONTEXT
                ? "prompt or generation budget exceeds the context"
                : "generation failed");
            // A failed generation may leave uncertain context state. Clear it
            // so the next independent request cannot inherit corruption.
            engine.reset_context();
            if (++invalid > pocketstation::MAX_INVALID_REQUESTS) {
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

    pocketstation::EngineConfig config;
    config.model = args.model;
    config.ctx = args.ctx;
    config.threads = args.threads;
    config.rpc = args.rpc;
    config.tensor_split = args.tensor_split;
    config.baseline = args.baseline;
    config.phase_sync = args.phase_sync;
    config.reuse_prefix = args.reuse_prefix;
    config.reuse_fault_rollback = args.reuse_fault_rollback;
    config.phase_origin_us = process_start_us;

    pocketstation::Engine engine;
    int exit_code = 0;
    if (!engine.load(config, exit_code)) {
        return exit_code;
    }

    if (args.resident) {
        return run_resident(engine, args, process_start_us);
    }

    pocketstation::GenResult result;
    if (!engine.generate(args.prompt.data(), args.prompt.size(), args.max_tokens,
                         args.ctx, nullptr, nullptr, result, exit_code)) {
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
        static_cast<unsigned long long>(engine.model_bytes()),
        static_cast<unsigned long long>(engine.model_params()));
    return 0;
}

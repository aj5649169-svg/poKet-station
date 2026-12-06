// Host regression test for the C ABI the Android SDK calls.
//
// This exercises the real engine and the real in-process RPC worker start on a
// Linux host, against a deterministic fixture model. It is not an Android
// runtime test, a phone test or a distributed-inference test: placement here is
// the local CPU baseline.
//
// Usage: pocketstation-engine-test --model PATH [--ctx N]

#include "engine_abi.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(condition, message)                                                   \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (message)); \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

struct Capture {
    std::vector<std::string> tokens;
    std::atomic<int32_t> calls{0};
    std::atomic<bool> * cancel_after_first = nullptr;
};

int capture_sink(void * user, const char * data, size_t length, int32_t) {
    auto * capture = static_cast<Capture *>(user);
    capture->tokens.emplace_back(data, length);
    const int32_t count = capture->calls.fetch_add(1) + 1;
    if (capture->cancel_after_first != nullptr && count == 1) {
        capture->cancel_after_first->store(true);
    }
    return 1;
}

int stop_after_first(void * user, const char * data, size_t length, int32_t) {
    auto * capture = static_cast<Capture *>(user);
    capture->tokens.emplace_back(data, length);
    capture->calls.fetch_add(1);
    return 0;
}

std::atomic<bool> g_external_cancel{false};

int32_t external_cancel(void *) {
    return g_external_cancel.load() ? 1 : 0;
}

ps_engine * load(const std::string & model, int32_t ctx, bool reuse, int32_t * exit_class,
                 std::string * error) {
    std::vector<char> buffer(1024, 0);
    ps_engine_config config{};
    config.model_path = model.c_str();
    config.ctx = ctx;
    config.threads = 2;
    config.rpc_endpoints = nullptr;
    config.rpc_count = 0;
    config.tensor_split = nullptr;
    config.tensor_split_count = 0;
    config.baseline = 1;
    config.reuse_prefix = reuse ? 1 : 0;
    config.reuse_fault_rollback = 0;
    config.phase_origin_us = 0;
    config.cancel_fn = nullptr;
    config.cancel_user = nullptr;
    ps_engine * engine = ps_engine_create(&config, buffer.data(), buffer.size());
    if (engine == nullptr) {
        *error = buffer.data();
    }
    (void)exit_class;
    return engine;
}

// On failure the ABI reports the engine's message; the backend's own log is
// captured in-process, so print it line by line to make the reason visible.
void dump_backend_log(ps_engine * engine) {
    std::vector<char> log(256 * 1024, 0);
    const std::size_t bytes = ps_engine_take_log(engine, log.data(), log.size());
    std::size_t start = 0;
    while (start < bytes) {
        std::size_t end = start;
        while (end < bytes && log[end] != '\n') {
            ++end;
        }
        std::fprintf(stderr, "backend: %.*s\n", static_cast<int>(end - start),
                     log.data() + start);
        start = end + 1;
    }
}

bool port_free(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return false;
    }
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    const bool bound =
        ::bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0;
    ::close(fd);
    return bound;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model;
    int32_t ctx = 64;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--model" && index + 1 < argc) {
            model = argv[++index];
        } else if (argument == "--ctx" && index + 1 < argc) {
            ctx = static_cast<int32_t>(std::strtol(argv[++index], nullptr, 10));
        } else {
            std::fprintf(stderr, "usage: %s --model PATH [--ctx N]\n", argv[0]);
            return 2;
        }
    }
    if (model.empty() || ctx <= 0) {
        std::fprintf(stderr, "usage: %s --model PATH [--ctx N]\n", argv[0]);
        return 2;
    }

    std::printf("abi=%d version=%s\n", ps_engine_abi_version(), ps_engine_version());

    // ---------------------------------------------------------- invalid input
    {
        char error[256] = {0};
        CHECK(ps_engine_create(nullptr, error, sizeof(error)) == nullptr,
              "null config must be rejected");
        CHECK(std::strlen(error) > 0, "null config must produce a message");
        ps_engine_config config{};
        config.model_path = model.c_str();
        config.ctx = 0;
        config.threads = 2;
        config.baseline = 1;
        CHECK(ps_engine_create(&config, error, sizeof(error)) == nullptr,
              "zero context must be rejected");
        config.ctx = ctx;
        config.baseline = 0;
        CHECK(ps_engine_create(&config, error, sizeof(error)) == nullptr,
              "missing workers without baseline must be rejected");
        ps_engine_destroy(nullptr);
    }

    // ---------------------------------------------------------------- loading
    std::string error;
    ps_engine * engine = load(model, ctx, true, nullptr, &error);
    CHECK(engine != nullptr, error.c_str());
    if (engine == nullptr) {
        return 1;
    }
    CHECK(ps_engine_model_bytes(engine) > 0, "model size must be reported");
    CHECK(ps_engine_context_size(engine) > 0, "context size must be reported");

    std::vector<char> log(2 * 1024 * 1024, 0);
    const size_t log_bytes = ps_engine_take_log(engine, log.data(), log.size());
    const std::string log_text(log.data(), log_bytes);
    CHECK(log_bytes > 0, "captured backend log must not be empty");
    CHECK(log_text.find("model buffer size") != std::string::npos,
          "captured log must carry loader allocation evidence");

    // ------------------------------------------------------------ generation
    {
        Capture capture;
        ps_gen_result result{};
        int32_t exit_class = 0;
        char buffer[512] = {0};
        const char * prompt = "hello";
        const int32_t code = ps_engine_generate(engine, prompt, std::strlen(prompt), 8,
                                                capture_sink, &capture, &result, &exit_class,
                                                buffer, sizeof(buffer));
        CHECK(code == 0, buffer);
        if (code != 0) {
            dump_backend_log(engine);
        }
        CHECK(result.prompt_tokens > 0, "prompt tokens must be counted");
        CHECK(result.output_tokens >= 0, "output tokens must be counted");
        CHECK(static_cast<int32_t>(capture.tokens.size()) == result.output_tokens,
              "the sink must see exactly one call per reported token");
        CHECK(result.cancelled == 0, "an uncancelled request must not report cancellation");
        CHECK(result.reuse_reason[0] != 0, "reuse reason must be present");
    }

    // ---------------------------------------------- prefix reuse across calls
    {
        Capture capture;
        ps_gen_result result{};
        int32_t exit_class = 0;
        char buffer[512] = {0};
        const char * prompt = "hello";
        const int32_t code = ps_engine_generate(engine, prompt, std::strlen(prompt), 8,
                                                capture_sink, &capture, &result, &exit_class,
                                                buffer, sizeof(buffer));
        CHECK(code == 0, buffer);
        CHECK(result.reused_prefix >= 0, "reuse accounting must be present");
        CHECK(result.reused_prefix + result.evaluated_prompt == result.prompt_tokens,
              "reused + evaluated must equal the prompt token count");
    }

    // -------------------------------------------------------- sink cancellation
    {
        Capture capture;
        ps_gen_result result{};
        int32_t exit_class = 0;
        char buffer[512] = {0};
        const char * prompt = "hello";
        const int32_t code = ps_engine_generate(engine, prompt, std::strlen(prompt), 16,
                                                stop_after_first, &capture, &result, &exit_class,
                                                buffer, sizeof(buffer));
        CHECK(code == 0, buffer);
        if (capture.tokens.empty()) {
            std::printf("SKIP sink cancellation: the fixture emitted EOS first\n");
        } else {
            CHECK(result.cancelled == 1, "a sink returning 0 must cancel generation");
            CHECK(result.output_tokens == static_cast<int32_t>(capture.tokens.size()),
                  "cancelled metrics must describe the tokens actually delivered");
        }
    }

    // ------------------------------------------------------- reset and restart
    {
        ps_engine_reset(engine);
        Capture capture;
        ps_gen_result result{};
        int32_t exit_class = 0;
        char buffer[512] = {0};
        const char * prompt = "after reset";
        const int32_t code = ps_engine_generate(engine, prompt, std::strlen(prompt), 4,
                                                capture_sink, &capture, &result, &exit_class,
                                                buffer, sizeof(buffer));
        CHECK(code == 0, buffer);
        CHECK(result.reuse_reason[0] != 0, "a reset request must report a reuse reason");
    }
    ps_engine_destroy(engine);

    // ------------------------------------------------- external cancel callback
    {
        g_external_cancel.store(false);
        ps_engine_config config{};
        std::vector<char> message(512, 0);
        config.model_path = model.c_str();
        config.ctx = ctx;
        config.threads = 2;
        config.baseline = 1;
        config.reuse_prefix = 1;
        config.cancel_fn = external_cancel;
        ps_engine * cancellable = ps_engine_create(&config, message.data(), message.size());
        CHECK(cancellable != nullptr, message.data());
        if (cancellable != nullptr) {
            Capture capture;
            capture.cancel_after_first = &g_external_cancel;
            ps_gen_result result{};
            int32_t exit_class = 0;
            char buffer[512] = {0};
            const char * prompt = "hello";
            const int32_t code = ps_engine_generate(cancellable, prompt, std::strlen(prompt), 16,
                                                    capture_sink, &capture, &result, &exit_class,
                                                    buffer, sizeof(buffer));
            CHECK(code == 0, buffer);
            if (capture.tokens.empty()) {
                std::printf("SKIP external cancel: the fixture emitted EOS first\n");
            } else {
                CHECK(result.cancelled == 1, "the external cancel callback must stop generation");
            }
            ps_engine_destroy(cancellable);
        }
    }

    // ------------------------------------------------------------ worker rules
    {
        char message[512] = {0};
        CHECK(ps_worker_start("0.0.0.0:50099", "", 2, 500, message, sizeof(message)) ==
                  PS_WORKER_FAILED,
              "a routable worker bind must be refused");
        CHECK(std::strstr(message, "loopback") != nullptr,
              "the refusal must name the loopback requirement");
        CHECK(ps_worker_start("127.0.0.1:0", "", 2, 500, message, sizeof(message)) ==
                  PS_WORKER_FAILED,
              "port 0 must be refused");

        const int port = 51000 + (static_cast<int>(::getpid()) % 2000);
        if (port_free(port)) {
            char endpoint[64];
            std::snprintf(endpoint, sizeof(endpoint), "127.0.0.1:%d", port);
            CHECK(ps_worker_start(endpoint, "", 2, 5000, message, sizeof(message)) ==
                      PS_WORKER_OK,
                  message);
            CHECK(ps_worker_start(endpoint, "", 2, 1000, message, sizeof(message)) ==
                      PS_WORKER_ALREADY_STARTED,
                  "a second start on the same endpoint must report the resident listener");
            char reported[64] = {0};
            const size_t length = ps_worker_endpoint(reported, sizeof(reported) - 1);
            CHECK(std::string(reported, length) == endpoint, "the worker endpoint must be reported");
        } else {
            std::printf("SKIP worker start: port %d is busy\n", port);
        }
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("engine ABI test PASS\n");
    return 0;
}

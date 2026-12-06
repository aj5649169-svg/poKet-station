// C ABI implementation over the shared engine. See engine_abi.h.

#include "engine_abi.h"

#include "engine.h"

#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml.h"
#include "llama.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

void set_error(char * error, std::size_t length, const std::string & message) {
    if (error == nullptr || length == 0) {
        return;
    }
    const std::size_t copy = message.size() < length - 1 ? message.size() : length - 1;
    std::memcpy(error, message.data(), copy);
    error[copy] = '\0';
}

struct SinkAdapter final : pocketstation::TokenSink {
    ps_token_sink_fn function;
    void * user;

    SinkAdapter(ps_token_sink_fn fn, void * data) : function(fn), user(data) {}

    bool on_token(const char * data, std::size_t length, int32_t index) override {
        return function(user, data, length, index) != 0;
    }
};

bool parse_loopback_endpoint(const char * endpoint, std::string & host, int & port) {
    if (endpoint == nullptr) {
        return false;
    }
    const std::string text(endpoint);
    const std::size_t colon = text.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= text.size()) {
        return false;
    }
    host = text.substr(0, colon);
    const std::string port_text = text.substr(colon + 1);
    if (port_text.size() > 5) {
        return false;
    }
    int value = 0;
    for (const char c : port_text) {
        if (c < '0' || c > '9') {
            return false;
        }
        value = value * 10 + (c - '0');
    }
    if (value <= 0 || value > 65535) {
        return false;
    }
    port = value;
    // Raw RPC is unauthenticated. The in-process worker must never bind a
    // routable address; the encrypted transport in front of it is the only
    // path off the device.
    return host == "127.0.0.1";
}

bool tcp_reachable(const std::string & host, int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return false;
    }
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
        ::close(fd);
        return false;
    }
    const bool connected =
        ::connect(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0;
    ::close(fd);
    return connected;
}

std::mutex g_worker_mutex;
bool g_worker_started = false;
std::string g_worker_endpoint;

} // namespace

extern "C" {

int32_t ps_engine_abi_version(void) {
    return PS_ENGINE_ABI_VERSION;
}

const char * ps_engine_version(void) {
    return POCKETSTATION_VERSION " (llama.cpp pin " POCKETSTATION_LLAMA_PIN ")";
}

ps_engine * ps_engine_create(const ps_engine_config * config, char * error, std::size_t error_len) {
    if (config == nullptr || config->model_path == nullptr || config->model_path[0] == '\0') {
        set_error(error, error_len, "model path is required");
        return nullptr;
    }
    if (config->ctx <= 0 || config->ctx > 1000000) {
        set_error(error, error_len, "context size is outside 1..1000000");
        return nullptr;
    }
    if (config->threads <= 0 || config->threads > 1024) {
        set_error(error, error_len, "thread count is outside 1..1024");
        return nullptr;
    }
    if (config->rpc_count > 0 && config->rpc_endpoints == nullptr) {
        set_error(error, error_len, "RPC endpoint list is missing");
        return nullptr;
    }
    if (config->tensor_split_count > 0 && config->tensor_split == nullptr) {
        set_error(error, error_len, "tensor split list is missing");
        return nullptr;
    }
    if (config->tensor_split_count > 0 && config->tensor_split_count != config->rpc_count) {
        set_error(error, error_len, "tensor split needs one value per RPC endpoint");
        return nullptr;
    }
    if (config->baseline && config->rpc_count > 0) {
        set_error(error, error_len, "baseline cannot be combined with RPC endpoints");
        return nullptr;
    }
    if (!config->baseline && config->rpc_count == 0) {
        set_error(error, error_len, "at least one RPC endpoint or baseline is required");
        return nullptr;
    }
    if (config->rpc_count > static_cast<std::size_t>(llama_max_devices())) {
        set_error(error, error_len, "too many RPC endpoints for the pinned backend");
        return nullptr;
    }

    pocketstation::EngineConfig internal;
    internal.model = config->model_path;
    internal.ctx = config->ctx;
    internal.threads = config->threads;
    for (std::size_t index = 0; index < config->rpc_count; ++index) {
        if (config->rpc_endpoints[index] == nullptr || config->rpc_endpoints[index][0] == '\0') {
            set_error(error, error_len, "empty RPC endpoint");
            return nullptr;
        }
        internal.rpc.emplace_back(config->rpc_endpoints[index]);
    }
    for (std::size_t index = 0; index < config->tensor_split_count; ++index) {
        const float value = config->tensor_split[index];
        if (!(value > 0.0f) || value != value) {
            set_error(error, error_len, "tensor split values must be finite and positive");
            return nullptr;
        }
        internal.tensor_split.push_back(value);
    }
    internal.baseline = config->baseline != 0;
    internal.reuse_prefix = config->reuse_prefix != 0;
    internal.reuse_fault_rollback = config->reuse_fault_rollback != 0;
    internal.phase_origin_us = config->phase_origin_us;
    internal.capture_log = true;
    internal.cancel_fn = config->cancel_fn;
    internal.cancel_user = config->cancel_user;

    auto * engine = new (std::nothrow) pocketstation::Engine();
    if (engine == nullptr) {
        set_error(error, error_len, "out of memory");
        return nullptr;
    }
    int exit_code = 0;
    if (!engine->load(internal, exit_code)) {
        set_error(error, error_len,
                  engine->load_error().empty() ? "engine failed to load" : engine->load_error());
        delete engine;
        return nullptr;
    }
    return reinterpret_cast<ps_engine *>(engine);
}

int32_t ps_engine_generate(ps_engine * handle, const char * prompt, std::size_t prompt_len,
                           int32_t max_tokens, ps_token_sink_fn sink, void * sink_user,
                           ps_gen_result * result, int32_t * exit_class, char * error,
                           std::size_t error_len) {
    if (handle == nullptr) {
        set_error(error, error_len, "engine is null");
        return -1;
    }
    if (result == nullptr) {
        set_error(error, error_len, "result is null");
        return -1;
    }
    if (prompt == nullptr || prompt_len == 0 ||
        prompt_len > pocketstation::MAX_PROMPT_BYTES) {
        set_error(error, error_len, "prompt must be 1..=" +
            std::to_string(pocketstation::MAX_PROMPT_BYTES) + " bytes");
        return -1;
    }
    if (max_tokens <= 0 || max_tokens > pocketstation::MAX_TOKENS_LIMIT) {
        set_error(error, error_len, "max tokens must be 1.." +
            std::to_string(pocketstation::MAX_TOKENS_LIMIT));
        return -1;
    }

    auto * engine = reinterpret_cast<pocketstation::Engine *>(handle);
    pocketstation::GenResult internal;
    SinkAdapter adapter(sink, sink_user);
    int exit_code = 0;
    const bool ok = engine->generate(
        prompt, prompt_len, max_tokens, static_cast<int32_t>(engine->context_size()),
        nullptr, sink != nullptr ? &adapter : nullptr, internal, exit_code);

    std::memset(result, 0, sizeof(*result));
    result->prompt_tokens = internal.prompt_tokens;
    result->output_tokens = internal.output_tokens;
    result->ttft_us = internal.ttft_us;
    result->total_us = internal.total_us;
    result->prefill_us = internal.prefill_us;
    result->matched_prefix = internal.matched_prefix_tokens;
    result->reused_prefix = internal.reused_prefix_tokens;
    result->evaluated_prompt = internal.evaluated_prompt_tokens;
    result->cancelled = internal.cancelled ? 1 : 0;
    std::snprintf(result->reuse_reason, sizeof(result->reuse_reason), "%s",
                  internal.reuse_reason != nullptr ? internal.reuse_reason : "unknown");
    if (exit_class != nullptr) {
        *exit_class = exit_code;
    }
    if (!ok) {
        set_error(error, error_len,
                  exit_code == pocketstation::EXIT_CONTEXT
                      ? "prompt or generation budget exceeds the context"
                      : "generation failed");
        return -1;
    }
    return 0;
}

void ps_engine_cancel(ps_engine * handle) {
    if (handle != nullptr) {
        reinterpret_cast<pocketstation::Engine *>(handle)->request_cancel();
    }
}

void ps_engine_reset(ps_engine * handle) {
    if (handle != nullptr) {
        reinterpret_cast<pocketstation::Engine *>(handle)->reset_context();
    }
}

void ps_engine_destroy(ps_engine * handle) {
    delete reinterpret_cast<pocketstation::Engine *>(handle);
}

int32_t ps_engine_reuse_active(const ps_engine * handle) {
    if (handle == nullptr) {
        return 0;
    }
    return reinterpret_cast<const pocketstation::Engine *>(handle)->reuse_active() ? 1 : 0;
}

uint64_t ps_engine_model_bytes(const ps_engine * handle) {
    if (handle == nullptr) {
        return 0;
    }
    return reinterpret_cast<const pocketstation::Engine *>(handle)->model_bytes();
}

uint64_t ps_engine_model_params(const ps_engine * handle) {
    if (handle == nullptr) {
        return 0;
    }
    return reinterpret_cast<const pocketstation::Engine *>(handle)->model_params();
}

uint32_t ps_engine_context_size(const ps_engine * handle) {
    if (handle == nullptr) {
        return 0;
    }
    return reinterpret_cast<const pocketstation::Engine *>(handle)->context_size();
}

double ps_engine_load_ms(const ps_engine * handle) {
    if (handle == nullptr) {
        return 0.0;
    }
    return reinterpret_cast<const pocketstation::Engine *>(handle)->load_ms();
}

std::size_t ps_engine_take_log(ps_engine * handle, char * output, std::size_t capacity) {
    if (handle == nullptr || output == nullptr || capacity == 0) {
        return 0;
    }
    const std::string log = pocketstation::take_captured_log(capacity);
    const std::size_t copy = log.size() < capacity ? log.size() : capacity;
    std::memcpy(output, log.data(), copy);
    if (copy < capacity) {
        output[copy] = '\0';
    }
    return copy;
}

int32_t ps_worker_start(const char * endpoint, const char * cache_dir, int32_t threads,
                        int32_t timeout_ms, char * error, std::size_t error_len) {
    std::string host;
    int port = 0;
    if (!parse_loopback_endpoint(endpoint, host, port)) {
        set_error(error, error_len, "worker endpoint must be a 127.0.0.1:PORT loopback address");
        return PS_WORKER_FAILED;
    }
    if (threads <= 0 || threads > 1024) {
        set_error(error, error_len, "worker thread count is outside 1..1024");
        return PS_WORKER_FAILED;
    }
    const std::string cache = cache_dir != nullptr ? cache_dir : "";
    if (!cache.empty()) {
        // stat(), not fopen(): a directory can be opened by fopen on some
        // libcs and would pass a read check the RPC server later fails on.
        struct stat info {};
        if (::stat(cache.c_str(), &info) != 0) {
            set_error(error, error_len, "worker cache directory is not accessible: " + cache);
            return PS_WORKER_FAILED;
        }
        if (!S_ISDIR(info.st_mode)) {
            set_error(error, error_len, "worker cache path is not a directory: " + cache);
            return PS_WORKER_FAILED;
        }
    }

    std::lock_guard<std::mutex> guard(g_worker_mutex);
    if (g_worker_started) {
        if (g_worker_endpoint == endpoint) {
            return PS_WORKER_ALREADY_STARTED;
        }
        set_error(error, error_len,
                  "an in-process worker is already listening on " + g_worker_endpoint);
        return PS_WORKER_FAILED;
    }

    ggml_backend_load_all();
    ggml_backend_reg_t registration = ggml_backend_reg_by_name("RPC");
    if (registration == nullptr) {
        set_error(error, error_len, "the pinned RPC backend is not registered");
        return PS_WORKER_FAILED;
    }
    auto start_fn = reinterpret_cast<void (*)(const char *, const char *, std::size_t,
                                              std::size_t, ggml_backend_dev_t *)>(
        ggml_backend_reg_get_proc_address(registration, "ggml_backend_rpc_start_server"));
    if (start_fn == nullptr) {
        set_error(error, error_len, "the pinned RPC backend has no server entry point");
        return PS_WORKER_FAILED;
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        set_error(error, error_len, "no CPU backend device is available");
        return PS_WORKER_FAILED;
    }
    std::vector<ggml_backend_dev_t> devices{cpu};
    const std::string endpoint_copy = endpoint;
    const std::string cache_copy = cache;
    const std::size_t device_count = devices.size();
    // mutable: the upstream entry point takes a non-const device array, and a
    // by-value capture would otherwise hand it a const pointer from data().
    std::thread([start_fn, endpoint_copy, cache_copy, devices, device_count, threads]() mutable {
        start_fn(endpoint_copy.c_str(), cache_copy.empty() ? nullptr : cache_copy.c_str(),
                 static_cast<std::size_t>(threads), device_count, devices.data());
    }).detach();

    const int32_t wait_ms = timeout_ms > 0 ? timeout_ms : 5000;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (tcp_reachable(host, port)) {
            g_worker_started = true;
            g_worker_endpoint = endpoint_copy;
            return PS_WORKER_OK;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    set_error(error, error_len,
              "worker RPC server did not become reachable on " + endpoint_copy +
                  " within " + std::to_string(wait_ms) + " ms");
    return PS_WORKER_FAILED;
}

std::size_t ps_worker_endpoint(char * output, std::size_t capacity) {
    std::lock_guard<std::mutex> guard(g_worker_mutex);
    if (output == nullptr || capacity == 0) {
        return g_worker_endpoint.size();
    }
    const std::size_t copy =
        g_worker_endpoint.size() < capacity ? g_worker_endpoint.size() : capacity;
    std::memcpy(output, g_worker_endpoint.data(), copy);
    return copy;
}

} // extern "C"

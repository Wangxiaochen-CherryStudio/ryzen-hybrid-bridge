#include "utils/hybrid_state.hpp"
#ifndef RYZEN_BRIDGE_EMBEDDED
#include <dlfcn.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>

namespace ryzen_bridge {

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

template <class T>
static void write_value(std::ofstream& output, T value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

static void write_buffer(std::ofstream& output, const buffer<bf16>& data) {
    write_value(output, uint64_t(data.size()));
    if (data.size()) output.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(bf16));
}

static void publish_text(const std::filesystem::path& path, const char* text) {
    auto temporary = path;
    temporary += ".part";
    std::ofstream output(temporary, std::ios::binary);
    output << text;
    output.close();
    if (!output) throw std::runtime_error("could not write bridge status");
    std::filesystem::rename(temporary, path);
}

static void process_request(causal_lm* engine, const flm_state_api* api,
                            const std::filesystem::path& work) {
    std::vector<int> tokens;
    {
        const auto path = work / "in-flight.tokens";
        const auto bytes = std::filesystem::file_size(path);
        if (bytes < 2 * sizeof(int) || bytes % sizeof(int) || bytes > 32768 * sizeof(int)) {
            throw std::runtime_error("invalid token file length");
        }
        std::ifstream input(path, std::ios::binary);
        tokens.resize(bytes / sizeof(int));
        input.read(reinterpret_cast<char*>(tokens.data()), bytes);
        if (!input) throw std::runtime_error("could not read token IDs");
    }

    const auto start = Clock::now();
    engine->clear_context();
    constexpr size_t prefill_chunk = 4096;
    for (size_t begin = 0; begin < tokens.size(); begin += prefill_chunk) {
        const size_t end = std::min(tokens.size(), begin + prefill_chunk);
        std::vector<int> part(tokens.begin() + begin, tokens.begin() + end);
        engine->prefill(part, nullptr);
    }
    const auto prefill_finished = Clock::now();
    const double prefill_s = std::chrono::duration<double>(prefill_finished - start).count();
    std::unique_ptr<flm_state, void (*)(flm_state*)> state(api->state_new(engine), api->state_free);
    if (!state || api->state_read(engine, state.get(), 0) != static_cast<int>(tokens.size())) {
        throw std::runtime_error("FastFlowLM did not export the complete prefix");
    }
    const auto& context = *reinterpret_cast<const hybrid_engine_state*>(state.get());
    if (!context.filled || context.kv_from != 0 || context.state.size() != 32 ||
        context.kv_k.size() != 32 || context.kv_v.size() != 32) {
        throw std::runtime_error("unexpected Qwen3.5-4B snapshot layout");
    }
    {
        std::ofstream output(work / "state.part", std::ios::binary);
        write_value(output, uint32_t(0x464c4d32));
        write_value(output, uint32_t(context.context_length));
        write_value(output, uint32_t(context.general_token_idx));
        write_value(output, uint32_t(context.state.size()));
        write_value(output, prefill_s);
        const auto snapshot_offset = output.tellp();
        write_value(output, 0.0);
        for (size_t layer = 0; layer < context.state.size(); ++layer) {
            write_buffer(output, context.state[layer]);
            write_buffer(output, context.kv_k[layer]);
            write_buffer(output, context.kv_v[layer]);
        }
        output.flush();
        if (!output) throw std::runtime_error("could not save FastFlowLM state");
        output.seekp(snapshot_offset);
        write_value(output, seconds(prefill_finished));
        output.close();
        if (!output) throw std::runtime_error("could not save FastFlowLM state");
    }
    std::filesystem::rename(work / "state.part", work / "state.bin");
    std::fprintf(stderr, "BRIDGE exported %zu NPU tokens in %.3fs, snapshot+write %.3fs\n",
                 tokens.size(), prefill_s, seconds(prefill_finished));
}

static void serve(causal_lm* engine, const flm_state_api* api, const std::filesystem::path& work) {
    if (api->version != 1) throw std::runtime_error("unrecognized FastFlowLM state API");
    publish_text(work / "attached", "2");
    while (!std::filesystem::exists(work / "quit")) {
        for (const auto& entry : std::filesystem::directory_iterator(work)) {
            const auto& request = entry.path();
            if (request.filename().native().find(std::filesystem::path("request-").native()) != 0) continue;
            if (std::filesystem::exists(work / "quit")) break;

            std::error_code ec;
            std::filesystem::rename(request / "request.tokens", request / "in-flight.tokens", ec);
            if (ec) continue;
            try {
                process_request(engine, api, request);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "BRIDGE_NPU_ERROR %s\n", e.what());
                // Native filesystem errors can contain local-codepage paths on Windows.
                publish_text(request / "error", "FastFlowLM failed to export the state. See fastflowlm.log.");
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    publish_text(work / "stopped", "");
}

static void attach(causal_lm* engine, const flm_state_api* api) {
    if (!api) return;
#ifdef _WIN32
    const auto* directory = _wgetenv(L"FLM_BRIDGE_DIRECTORY");
    if (directory) serve(engine, api, directory);
#else
    const auto* directory = std::getenv("FLM_BRIDGE_DIRECTORY");
    if (directory) serve(engine, api, directory);
#endif
}

} // namespace ryzen_bridge

#ifndef RYZEN_BRIDGE_EMBEDDED
extern "C" const flm_state_api* qwen3_5vl_state_api(void* engine) {
    using StateApi = const flm_state_api* (*)(void*);
    static const auto real_api = reinterpret_cast<StateApi>(dlsym(RTLD_NEXT, "qwen3_5vl_state_api"));
    if (!real_api) {
        std::fputs("BRIDGE_NPU_ERROR could not resolve qwen3_5vl_state_api\n", stderr);
        std::abort();
    }
    const auto* api = real_api(engine);
    try {
        ryzen_bridge::attach(static_cast<causal_lm*>(engine), api);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "BRIDGE_NPU_ERROR %s\n", e.what());
        std::abort();
    }
    return api;
}
#endif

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
#include <stdexcept>
#include <thread>
#include <mutex>

namespace ryzen_bridge {

using Clock = std::chrono::steady_clock;
static double timestamp() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

template <class T>
static void write_value(std::ofstream& output, T value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

static void write_buffer(std::ofstream& output, const buffer<bf16>& data) {
    write_value(output, uint64_t(data.size()));
    if (data.size()) output.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(bf16));
}

static void process_request(causal_lm* engine, const flm_state_api* api,
                            const std::filesystem::path& work) {
    std::error_code ec;
    std::filesystem::rename(work / "request.tokens", work / "in-flight.tokens", ec);
    if (ec) return;

    std::ifstream input(work / "in-flight.tokens", std::ios::binary);
    const auto bytes = std::filesystem::file_size(work / "in-flight.tokens");
    if (bytes < 2 * sizeof(int) || bytes % sizeof(int) || bytes > 32768 * sizeof(int)) {
        throw std::runtime_error("invalid token file length");
    }
    std::vector<int> tokens(bytes / sizeof(int));
    input.read(reinterpret_cast<char*>(tokens.data()), bytes);
    if (!input) throw std::runtime_error("could not read token IDs");

    const double start = timestamp();
    engine->clear_context();
    constexpr size_t prefill_chunk = 4096;
    for (size_t begin = 0; begin < tokens.size(); begin += prefill_chunk) {
        const size_t end = std::min(tokens.size(), begin + prefill_chunk);
        std::vector<int> part(tokens.begin() + begin, tokens.begin() + end);
        engine->prefill(part, nullptr);
    }
    const double prefill_finished = timestamp();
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
        write_value(output, uint32_t(0x464c4d31));
        write_value(output, uint32_t(context.context_length));
        write_value(output, uint32_t(context.general_token_idx));
        write_value(output, uint32_t(context.state.size()));
        write_value(output, start);
        write_value(output, prefill_finished);
        for (size_t layer = 0; layer < context.state.size(); ++layer) {
            write_buffer(output, context.state[layer]);
            write_buffer(output, context.kv_k[layer]);
            write_buffer(output, context.kv_v[layer]);
        }
        output.close();
        if (!output) throw std::runtime_error("could not save FastFlowLM state");
    }
    std::filesystem::rename(work / "state.part", work / "state.bin");
    std::fprintf(stderr, "BRIDGE exported %zu NPU tokens in %.3fs, snapshot+write %.3fs\n",
                 tokens.size(), prefill_finished - start, timestamp() - prefill_finished);
}

static void attach(causal_lm* engine, const flm_state_api* api) {
    const char* directory = std::getenv("FLM_BRIDGE_DIRECTORY");
    if (!directory || !api) return;
    if (api->version != 1) throw std::runtime_error("unrecognized FastFlowLM state API");

    static std::once_flag start_worker;
    std::call_once(start_worker, [engine, api, work = std::filesystem::u8path(directory)] {
        std::ofstream(work / "attached") << api->version;
        std::thread([engine, api, work] {
            for (;;) {
                try {
                    process_request(engine, api, work);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "BRIDGE_NPU_ERROR %s\n", e.what());
                    std::ofstream(work / "error") << e.what();
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }).detach();
    });
}

} // namespace ryzen_bridge

#ifndef RYZEN_BRIDGE_EMBEDDED
extern "C" const flm_state_api* qwen3_5vl_state_api(void* engine) {
    using StateApi = const flm_state_api* (*)(void*);
    static const auto real_api = reinterpret_cast<StateApi>(dlsym(RTLD_NEXT, "qwen3_5vl_state_api"));
    if (!real_api) throw std::runtime_error("could not resolve qwen3_5vl_state_api");
    const auto* api = real_api(engine);
    ryzen_bridge::attach(static_cast<causal_lm*>(engine), api);
    return api;
}
#endif

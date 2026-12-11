#include "utils/hybrid_state.hpp"
#ifndef RYZEN_BRIDGE_EMBEDDED
#include <dlfcn.h>
#endif
#include <algorithm>
#include <atomic>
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

// run.py polls this directory, so a reader can arrive between the open and the
// flush and see a file that exists but is empty. The state hand-off already
// writes through a temporary; do the same for the small status files, or a
// failed export can surface in run.py as RuntimeError("").
static void publish(const std::filesystem::path& work, const char* name, const std::string& body) {
    const auto temporary = work / (std::string(name) + ".part");
    {
        std::ofstream output(temporary, std::ios::binary);
        output << body;
        output.close();
        if (!output) return;
    }
    std::error_code ec;
    std::filesystem::rename(temporary, work / name, ec);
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

// The export thread outlives attach() and touches the engine on every request,
// so it has to stand down before FastFlowLM destroys that engine. run.py
// normally stops the process with SIGTERM, where no destructor runs at all;
// this covers the orderly exit, where the alternative is the thread calling
// prefill() on a destroyed engine while the process unwinds.
static std::atomic<bool> stopping{false};
static std::atomic<bool> inside_engine{false};

struct stand_down {
    ~stand_down() {
        stopping.store(true, std::memory_order_release);
        // Bounded and best effort. The thread stays detached on purpose: a
        // join would park shutdown behind an NPU prefill that is already in
        // flight and cannot be interrupted. Waiting a little is worth it;
        // waiting forever is not.
        const auto deadline = Clock::now() + std::chrono::seconds(2);
        while (inside_engine.load(std::memory_order_acquire) && Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
};

// Never throws. On the LD_PRELOAD path this runs underneath an extern "C"
// interposer called by FastFlowLM, which need not share this module's C++
// runtime: build_linux.py already builds this file with g++/libstdc++ and the
// Vulkan worker with clang/libc++, and a std::runtime_error raised by one is
// not the type the other would catch. Declining to attach leaves no "attached"
// file, which run.py already reports as "FastFlowLM loaded without the bridge
// export worker".
static void attach(causal_lm* engine, const flm_state_api* api) noexcept {
    const char* directory = std::getenv("FLM_BRIDGE_DIRECTORY");
    if (!directory || !api) return;
    if (api->version != 1) {
        std::fprintf(stderr, "BRIDGE_NPU_ERROR unrecognized FastFlowLM state API version %d\n",
                     api->version);
        return;
    }

    static std::once_flag start_worker;
    try {
        std::call_once(start_worker, [engine, api, work = std::filesystem::u8path(directory)] {
            static stand_down guard;
            std::thread([engine, api, work] {
                while (!stopping.load(std::memory_order_acquire)) {
                    try {
                        inside_engine.store(true, std::memory_order_release);
                        process_request(engine, api, work);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "BRIDGE_NPU_ERROR %s\n", e.what());
                        publish(work, "error", e.what());
                    }
                    inside_engine.store(false, std::memory_order_release);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }).detach();
            // Written last: "attached" now means the worker really started,
            // not just that this function was reached.
            publish(work, "attached", std::to_string(api->version));
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "BRIDGE_NPU_ERROR could not start the export worker: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "BRIDGE_NPU_ERROR could not start the export worker\n");
    }
}

} // namespace ryzen_bridge

#ifndef RYZEN_BRIDGE_EMBEDDED
extern "C" const flm_state_api* qwen3_5vl_state_api(void* engine) {
    using StateApi = const flm_state_api* (*)(void*);
    static const auto real_api = reinterpret_cast<StateApi>(dlsym(RTLD_NEXT, "qwen3_5vl_state_api"));
    if (!real_api) {
        // Unwinding out of here would cross back into FastFlowLM, which need
        // not share this module's C++ runtime, so the exception would most
        // likely reach std::terminate with nothing printed. An unresolvable
        // symbol means the preload is broken past recovery; say so and stop.
        // run.py reports the exit as "FastFlowLM exited while loading" and the
        // reason is the last line of fastflowlm.log.
        std::fprintf(stderr, "BRIDGE_NPU_ERROR could not resolve qwen3_5vl_state_api via RTLD_NEXT\n");
        std::fflush(stderr);
        std::abort();
    }
    const auto* api = real_api(engine);
    ryzen_bridge::attach(static_cast<causal_lm*>(engine), api);
    return api;
}
#endif

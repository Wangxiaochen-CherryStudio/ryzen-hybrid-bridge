#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

static double seconds(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}
static void require(bool ok, const char * error) {
    if (!ok) throw std::runtime_error(error);
}
static Model load_model(const char * path, ggml_backend_dev_t * devices) {
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = 999;
    Model model(llama_model_load_from_file(path, params), llama_model_free);
    require(bool(model), "model load failed");
    return model;
}
static Context make_context(llama_model * model, int batch, int ubatch) {
    auto params = llama_context_default_params();
    params.n_ctx = 32768;
    params.n_batch = batch;
    params.n_ubatch = ubatch;
    params.n_seq_max = 1;
    params.n_threads = params.n_threads_batch = 8;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.type_k = params.type_v = GGML_TYPE_F16;
    Context context(llama_init_from_model(model, params), llama_free);
    require(bool(context), "context initialization failed");
    return context;
}
static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "cannot read prompt");
    std::string body((std::istreambuf_iterator<char>(input)), {});
    std::string prompt = "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<llama_token> tokens(prompt.size() + 4);
    auto n = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), true, true);
    require(n > 2 && n < 32768, "invalid token count");
    tokens.resize(n);
    return tokens;
}
static void evaluate(llama_context * context, llama_token * tokens, int n, int limit) {
    for (int start = 0; start < n; start += limit) {
        auto part = llama_batch_get_one(tokens + start, std::min(limit, n - start));
        require(llama_decode(context, part) == 0, "llama_decode failed");
    }
    llama_synchronize(context);
}
static void export_reference(llama_context* gpu, std::vector<llama_token>& tokens, int batch, const std::string& file) {
    evaluate(gpu, tokens.data(), int(tokens.size()) - 1, batch);
    std::vector<uint8_t> state(llama_state_seq_get_size(gpu, 0));
    require(llama_state_seq_get_data(gpu, state.data(), state.size(), 0) == state.size(), "GPU export failed");
    std::ofstream output(std::filesystem::u8path(file), std::ios::binary);
    output.write(reinterpret_cast<const char*>(state.data()), state.size());
    require(bool(output), "GPU state write failed");
}
static std::string read_state(const std::string& file) {
    std::ifstream input(std::filesystem::u8path(file), std::ios::binary | std::ios::ate);
    require(bool(input) && input.tellg() > 0, "missing converted state");
    std::string state(size_t(input.tellg()), '\0');
    input.seekg(0);
    input.read(state.data(), state.size());
    require(bool(input), "could not read converted state");
    return state;
}
static void generate(llama_context* gpu, const llama_vocab* vocab, std::vector<llama_token>& tokens,
                     int batch, int max_output, const std::string& state_file) {
    const bool bridged = !state_file.empty();
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
    const auto start = Clock::now();
    llama_memory_clear(llama_get_memory(gpu), true);
    double import_s = 0;
    if (bridged) {
        auto data = read_state(state_file);
        require(llama_state_seq_set_data(gpu, reinterpret_cast<const uint8_t*>(data.data()), data.size(), 0) ==
                data.size(), "Vulkan rejected converted state");
        llama_synchronize(gpu);
        require(llama_memory_seq_pos_max(llama_get_memory(gpu), 0) == static_cast<int>(tokens.size()) - 2,
                "Vulkan did not restore exact prefix length");
        import_s = seconds(start);
        evaluate(gpu, &tokens.back(), 1, 1);
    } else {
        evaluate(gpu, tokens.data(), int(tokens.size()), batch);
    }

    double first = 0, last = 0;
    int count = 0;
    int first_id = -1;
    std::string output;
    for (int i = 0; i < max_output; ++i) {
        auto next = llama_sampler_sample(sampler.get(), gpu, -1);
        if (llama_vocab_is_eog(vocab, next)) break;
        last = seconds(start);
        if (i == 0) {
            first = last;
            first_id = next;
            std::puts("FIRST");
            std::fflush(stdout);
        }
        char piece[512];
        int n = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, false);
        if (n > 0) output.append(piece, n);
        ++count;
        if (i + 1 < max_output) evaluate(gpu, &next, 1, 1);
    }

    const int markers = (output.find("R5F79Q") != std::string::npos) + (output.find("K8X41V") != std::string::npos);
    const double tps = last > first ? (count - 1) / (last - first) : 0;
    for (char& c : output) if (c == '\n' || c == '\r') c = ' ';
    printf("ANSWER %s\nRESULT {\"mode\":\"%s\",\"input\":%zu,\"gpu_prefill_tokens\":%zu,\"generated\":%d,"
           "\"prefix_import_s\":%.6f,\"decode_tps\":%.6f,\"markers\":%d,\"first_id\":%d}\n",
           output.c_str(), bridged ? "split" : "gpu", tokens.size(), bridged ? size_t(1) : tokens.size(),
           count, import_s, tps, markers, first_id);
    fflush(stdout);
}
int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: vulkan-worker CPU_BACKEND VULKAN_BACKEND GGUF BATCH UBATCH\n");
        return 2;
    }
    try {
        require(ggml_backend_load(argv[1]) != nullptr, "CPU backend load failed");
        require(ggml_backend_load(argv[2]) != nullptr, "Vulkan backend load failed");
        auto gpu_dev = ggml_backend_dev_by_name("Vulkan0");
        require(gpu_dev != nullptr, "Vulkan device missing");
        llama_backend_init();
        ggml_backend_dev_t gpu_list[] = {gpu_dev, nullptr};
        auto model = load_model(argv[3], gpu_list);
        const int batch = std::stoi(argv[4]);
        auto gpu = make_context(model.get(), batch, std::stoi(argv[5]));
        auto vocab = llama_model_get_vocab(model.get());
        struct PreparedPrompt {
            std::filesystem::path request;
            std::vector<llama_token> tokens;
        };
        std::optional<PreparedPrompt> prepared;
        std::cout << "READY" << std::endl;
        for (std::string line; std::getline(std::cin, line);) {
            std::istringstream request(line);
            std::string mode, prompt, state;
            request >> mode;
            if (mode == "quit") break;
            require(bool(request >> std::quoted(prompt) >> std::quoted(state)), "invalid request arguments");
            const auto state_path = std::filesystem::u8path(state);
            std::vector<llama_token> tokens;
            if (mode == "split") {
                require(prepared && prepared->request == state_path.parent_path(),
                        "split request has no matching prepared tokens");
                tokens = std::move(prepared->tokens);
                prepared.reset();
            } else {
                tokens = tokenize(vocab, std::filesystem::u8path(prompt));
            }
            if (mode == "tokens") {
                auto part = state_path;
                part += ".part";
                std::ofstream output(part, std::ios::binary);
                output.write(reinterpret_cast<const char*>(tokens.data()), (tokens.size() - 1) * sizeof(llama_token));
                output.close();
                require(bool(output), "could not write token IDs");
                std::filesystem::rename(part, state_path);
                prepared = PreparedPrompt{state_path.parent_path(), std::move(tokens)};
                printf("TOKENS %zu\n", prepared->tokens.size());
                fflush(stdout);
                continue;
            }
            if (mode == "ref") {
                llama_memory_clear(llama_get_memory(gpu.get()), true);
                export_reference(gpu.get(), tokens, batch, state);
                printf("REFERENCE %zu\n", tokens.size());
                fflush(stdout);
            } else if (mode == "gpu" || mode == "split") {
                int output = 96;
                require(bool(request >> output) && output > 0 && tokens.size() + output <= 32768,
                        "prompt and output exceed the available context");
                generate(gpu.get(), vocab, tokens, batch, output, mode == "split" ? state : "");
            } else {
                throw std::runtime_error("unrecognized worker command");
            }
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "BRIDGE_GPU_ERROR %s\n", error.what());
        return 1;
    }
}

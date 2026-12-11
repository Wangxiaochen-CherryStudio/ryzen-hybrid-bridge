#include "llama.h"
#include "ggml-backend.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

static double seconds(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

static void require(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}

#ifdef _WIN32
static std::string wide_to_utf8(const wchar_t* wstr) {
    if (!wstr || !*wstr) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    require(needed > 1, "UTF-8 argument conversion failed");
    std::string out(static_cast<size_t>(needed - 1), '\0');
    require(WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr) == needed,
            "UTF-8 argument conversion failed");
    return out;
}

static std::wstring utf8_to_wide(const std::string& str) {
    if (str.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, str.data(),
                                           static_cast<int>(str.size()), nullptr, 0);
    require(needed > 0, "UTF-8 path conversion failed");
    std::wstring out(static_cast<size_t>(needed), L'\0');
    require(MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, str.data(),
                                static_cast<int>(str.size()), out.data(), needed) == needed,
            "UTF-8 path conversion failed");
    return out;
}

// ggml_backend_load(const char*) constructs std::filesystem::path(const char*), which decodes
// narrow paths with the Windows ANSI/OEM code page instead of UTF-8.
static bool try_encode_for_fs_path(const std::wstring& wide, std::string& narrow_out) {
    if (wide.empty()) {
        narrow_out.clear();
        return true;
    }
    const UINT cp = AreFileApisANSI() ? CP_ACP : CP_OEMCP;
    const DWORD flags = (cp == CP_UTF8) ? 0 : WC_NO_BEST_FIT_CHARS;
    BOOL used_default = FALSE;
    BOOL* used_ptr = (cp == CP_UTF8) ? nullptr : &used_default;
    const int needed = WideCharToMultiByte(cp, flags, wide.data(), static_cast<int>(wide.size()),
                                           nullptr, 0, nullptr, used_ptr);
    if (needed <= 0 || used_default) return false;
    std::string candidate(static_cast<size_t>(needed), '\0');
    const int written = WideCharToMultiByte(cp, flags, wide.data(), static_cast<int>(wide.size()),
                                            candidate.data(), needed, nullptr, used_ptr);
    if (written != needed || used_default) return false;
    try {
        if (std::filesystem::path(candidate).wstring() != wide) return false;
    } catch (...) {
        return false;
    }
    narrow_out = std::move(candidate);
    return true;
}

class ScopedCurrentDirectory {
public:
    explicit ScopedCurrentDirectory(const std::filesystem::path& target) {
        const DWORD needed = GetCurrentDirectoryW(0, nullptr);
        if (needed == 0) return;
        std::wstring current(static_cast<size_t>(needed), L'\0');
        const DWORD len = GetCurrentDirectoryW(needed, current.data());
        if (len == 0 || len >= needed) return;
        current.resize(static_cast<size_t>(len));
        if (SetCurrentDirectoryW(target.c_str())) {
            previous_ = std::move(current);
            active_ = true;
        }
    }

    ~ScopedCurrentDirectory() {
        if (active_) SetCurrentDirectoryW(previous_.c_str());
    }

    bool active() const { return active_; }

    ScopedCurrentDirectory(const ScopedCurrentDirectory&) = delete;
    ScopedCurrentDirectory& operator=(const ScopedCurrentDirectory&) = delete;

private:
    std::wstring previous_;
    bool active_ = false;
};

static ggml_backend_reg_t load_backend_module(const std::string& utf8_path) {
    std::error_code ec;
    const std::filesystem::path wide_path(utf8_to_wide(utf8_path));
    const std::filesystem::path abs_path = wide_path.is_absolute()
        ? wide_path
        : std::filesystem::absolute(wide_path, ec);
    if (ec || !std::filesystem::is_regular_file(abs_path, ec)) return nullptr;

    std::string narrow;
    if (try_encode_for_fs_path(abs_path.wstring(), narrow)) {
        return ggml_backend_load(narrow.c_str());
    }

    const DWORD short_needed = GetShortPathNameW(abs_path.c_str(), nullptr, 0);
    if (short_needed > 0) {
        std::wstring short_wide(static_cast<size_t>(short_needed), L'\0');
        const DWORD short_len = GetShortPathNameW(abs_path.c_str(), short_wide.data(), short_needed);
        if (short_len > 0 && short_len < short_needed) {
            short_wide.resize(static_cast<size_t>(short_len));
            if (try_encode_for_fs_path(short_wide, narrow)) {
                return ggml_backend_load(narrow.c_str());
            }
        }
    }

    const std::wstring filename = abs_path.filename().wstring();
    if (!abs_path.parent_path().empty() && try_encode_for_fs_path(filename, narrow)) {
        ScopedCurrentDirectory cwd_guard(abs_path.parent_path());
        if (cwd_guard.active()) {
            return ggml_backend_load(narrow.c_str());
        }
    }

    DWORD old_mode = 0;
    const BOOL restore_mode = SetThreadErrorMode(SEM_FAILCRITICALERRORS, &old_mode);
    HMODULE handle = LoadLibraryExW(abs_path.c_str(), nullptr,
                                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (restore_mode) SetThreadErrorMode(old_mode, nullptr);
    if (!handle) return nullptr;

    using ScoreFn = int (*)();
    using InitFn = ggml_backend_reg_t (*)();
    auto score_fn = reinterpret_cast<ScoreFn>(reinterpret_cast<void*>(GetProcAddress(handle, "ggml_backend_score")));
    if (score_fn && score_fn() == 0) {
        FreeLibrary(handle);
        return nullptr;
    }
    auto init_fn = reinterpret_cast<InitFn>(reinterpret_cast<void*>(GetProcAddress(handle, "ggml_backend_init")));
    if (!init_fn) {
        FreeLibrary(handle);
        return nullptr;
    }
    ggml_backend_reg_t reg = init_fn();
    if (!reg) {
        FreeLibrary(handle);
        return nullptr;
    }
    // Keep handle loaded for process lifetime, matching ggml_backend_registry::~ggml_backend_registry.
    ggml_backend_register(reg);
    return reg;
}
#else
static ggml_backend_reg_t load_backend_module(const std::string& path) {
    return ggml_backend_load(path.c_str());
}
#endif

class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path) {
#ifdef _WIN32
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        require(file_ != INVALID_HANDLE_VALUE, "missing converted state");
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(file_, &li) || li.QuadPart <= 0) {
            close();
            throw std::runtime_error("missing converted state");
        }
        size_ = static_cast<size_t>(li.QuadPart);
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            close();
            throw std::runtime_error("could not map converted state");
        }
        data_ = static_cast<const uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!data_) {
            close();
            throw std::runtime_error("could not map converted state");
        }
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        require(fd >= 0, "missing converted state");
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            throw std::runtime_error("missing converted state");
        }
        size_ = static_cast<size_t>(st.st_size);
        void* mapped = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        require(mapped != MAP_FAILED, "could not map converted state");
        data_ = static_cast<const uint8_t*>(mapped);
#endif
    }

    ~MappedFile() {
        close();
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }

    void close() {
#ifdef _WIN32
        if (data_) {
            UnmapViewOfFile(data_);
            data_ = nullptr;
        }
        if (mapping_) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (data_) {
            ::munmap(const_cast<uint8_t*>(data_), size_);
            data_ = nullptr;
        }
#endif
    }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#endif
};

static Model load_model(const char* path, ggml_backend_dev_t* devices) {
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = 999;
    Model model(llama_model_load_from_file(path, params), llama_model_free);
    require(bool(model), "model load failed");
    return model;
}

static Context make_context(llama_model* model, int batch, int ubatch, ggml_type kv_type) {
    auto params = llama_context_default_params();
    params.n_ctx = 32768;
    params.n_batch = batch;
    params.n_ubatch = ubatch;
    params.n_seq_max = 1;
    params.n_threads = params.n_threads_batch = 8;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.type_k = params.type_v = kv_type;
    Context context(llama_init_from_model(model, params), llama_free);
    require(bool(context), "context initialization failed");
    return context;
}

static std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "cannot read prompt");
    std::string body((std::istreambuf_iterator<char>(input)), {});
    std::string prompt = "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<llama_token> tokens(prompt.size() + 4);
    auto n = llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
                            tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    require(n > 2 && n < 32768, "invalid token count");
    tokens.resize(static_cast<size_t>(n));
    return tokens;
}

static void evaluate(llama_context* context, llama_token* tokens, int n, int limit) {
    for (int start = 0; start < n; start += limit) {
        auto part = llama_batch_get_one(tokens + start, std::min(limit, n - start));
        require(llama_decode(context, part) == 0, "llama_decode failed");
    }
    llama_synchronize(context);
}

static void export_reference(llama_context* gpu, std::vector<llama_token>& tokens, int batch, const std::string& file) {
    evaluate(gpu, tokens.data(), static_cast<int>(tokens.size()) - 1, batch);
    std::vector<uint8_t> state(llama_state_seq_get_size(gpu, 0));
    require(llama_state_seq_get_data(gpu, state.data(), state.size(), 0) == state.size(), "GPU export failed");
    std::ofstream output(std::filesystem::u8path(file), std::ios::binary);
    output.write(reinterpret_cast<const char*>(state.data()), static_cast<std::streamsize>(state.size()));
    require(bool(output), "GPU state write failed");
}

static void generate(llama_context* gpu, const llama_vocab* vocab, std::vector<llama_token>& tokens,
                     int batch, int max_output, const std::string& state_file, size_t npu_tokens) {
    const bool bridged = !state_file.empty();
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
    const auto start = Clock::now();
    llama_memory_clear(llama_get_memory(gpu), true);
    double import_s = 0;
    size_t gpu_prefill = tokens.size();
    if (bridged) {
        require(npu_tokens > 0 && npu_tokens < tokens.size(), "invalid NPU prefix length");
        {
            MappedFile mapped(std::filesystem::u8path(state_file));
            require(llama_state_seq_set_data(gpu, mapped.data(), mapped.size(), 0) == mapped.size(),
                    "Vulkan rejected converted state");
        }
        llama_synchronize(gpu);
        require(llama_memory_seq_pos_max(llama_get_memory(gpu), 0) == static_cast<int>(npu_tokens) - 1,
                "Vulkan did not restore exact prefix length");
        import_s = seconds(start);
        gpu_prefill = tokens.size() - npu_tokens;
        evaluate(gpu, tokens.data() + npu_tokens, static_cast<int>(gpu_prefill), batch);
    } else {
        evaluate(gpu, tokens.data(), static_cast<int>(tokens.size()), batch);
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
        if (n > 0) output.append(piece, static_cast<size_t>(n));
        ++count;
        if (i + 1 < max_output) evaluate(gpu, &next, 1, 1);
    }

    const double tps = last > first ? (count - 1) / (last - first) : 0;
    for (char& c : output) if (c == '\n' || c == '\r') c = ' ';
    printf("ANSWER %s\nRESULT {\"mode\":\"%s\",\"input\":%zu,\"gpu_prefill_tokens\":%zu,\"generated\":%d,"
           "\"prefix_import_s\":%.6f,\"decode_tps\":%.6f,\"first_id\":%d}\n",
           output.c_str(), bridged ? "split" : "gpu", tokens.size(), gpu_prefill,
           count, import_s, tps, first_id);
    fflush(stdout);
}

static int run_worker(const std::vector<std::string>& args) {
    if (args.size() != 6 && args.size() != 7) {
        std::fprintf(stderr, "Usage: vulkan-worker CPU_BACKEND VULKAN_BACKEND GGUF BATCH UBATCH [f16|bf16]\n");
        return 2;
    }
    try {
        ggml_type kv_type = GGML_TYPE_F16;
        if (args.size() == 7) {
            if (args[6] == "bf16") kv_type = GGML_TYPE_BF16;
            else if (args[6] != "f16") throw std::runtime_error("unsupported KV cache type");
        }
        require(load_backend_module(args[1]) != nullptr, "CPU backend load failed");
        require(load_backend_module(args[2]) != nullptr, "Vulkan backend load failed");
        auto gpu_dev = ggml_backend_dev_by_name("Vulkan0");
        require(gpu_dev != nullptr, "Vulkan device missing");
        llama_backend_init();
        ggml_backend_dev_t gpu_list[] = {gpu_dev, nullptr};
        auto model = load_model(args[3].c_str(), gpu_list);
        const int batch = std::stoi(args[4]);
        auto gpu = make_context(model.get(), batch, std::stoi(args[5]), kv_type);
        auto vocab = llama_model_get_vocab(model.get());
        struct PreparedPrompt {
            std::filesystem::path request;
            std::vector<llama_token> tokens;
            size_t npu_tokens = 0;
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
            size_t npu_tokens = 0;
            if (mode == "split") {
                require(prepared && prepared->request == state_path.parent_path() && prepared->npu_tokens > 0,
                        "split request has no matching prepared tokens");
                tokens = std::move(prepared->tokens);
                npu_tokens = prepared->npu_tokens;
                prepared.reset();
            } else if (mode == "gpu" && prompt == "-" && prepared && !prepared->tokens.empty()) {
                tokens = std::move(prepared->tokens);
                prepared.reset();
            } else {
                prepared.reset();
                tokens = tokenize(vocab, std::filesystem::u8path(prompt));
            }
            if (mode == "tokens") {
                size_t max_gpu_tail = 0;
                size_t min_bridge_tokens = 0;
                if (request >> max_gpu_tail) {
                    if (!(request >> min_bridge_tokens)) min_bridge_tokens = 0;
                }
                if (min_bridge_tokens > 0 && tokens.size() < min_bridge_tokens) {
                    prepared = PreparedPrompt{state_path.parent_path(), std::move(tokens), 0};
                    printf("TOKENS %zu 0\n", prepared->tokens.size());
                    fflush(stdout);
                    continue;
                }
                npu_tokens = tokens.size() - 1;
                if (max_gpu_tail > 0 && npu_tokens >= 512) {
                    const size_t rem = npu_tokens % 512;
                    if (rem > 0 && rem <= max_gpu_tail) npu_tokens -= rem;
                }
                require(npu_tokens >= 1 && npu_tokens < tokens.size(), "invalid NPU prefix length");
                auto part = state_path;
                part += ".part";
                std::ofstream output(part, std::ios::binary);
                output.write(reinterpret_cast<const char*>(tokens.data()),
                             static_cast<std::streamsize>(npu_tokens * sizeof(llama_token)));
                output.close();
                require(bool(output), "could not write token IDs");
                std::filesystem::rename(part, state_path);
                prepared = PreparedPrompt{state_path.parent_path(), std::move(tokens), npu_tokens};
                printf("TOKENS %zu %zu\n", prepared->tokens.size(), npu_tokens);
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
                require(bool(request >> output) && output > 0 && tokens.size() + static_cast<size_t>(output) <= 32768,
                        "prompt and output exceed the available context");
                generate(gpu.get(), vocab, tokens, batch, output, mode == "split" ? state : "", npu_tokens);
            } else {
                throw std::runtime_error("unrecognized worker command");
            }
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "BRIDGE_GPU_ERROR %s\n", error.what());
        return 1;
    }
    return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) args.push_back(wide_to_utf8(argv[i]));
    return run_worker(args);
}
#else
int main(int argc, char** argv) {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    return run_worker(args);
}
#endif

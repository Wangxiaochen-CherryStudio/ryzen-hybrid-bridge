# Windows 移植与验证

联想小新 880M（Radeon 880M/XDNA2、Windows 11）已用 FastFlowLM 1.0.15 的原版 NPU DLL 和独立原生适配器，验证状态接力与 Vulkan 出字。下面是从 FastFlowLM 源码嵌入 worker 的构建方式，这条构建路径仍待验证。

## FastFlowLM

1. 使用一个专用的 FastFlowLM v1.0.15 源码检出，运行 `python tools/embed_flm.py <检出目录>`。脚本在 Qwen3.5 模型加载时接入相同的状态导出 worker，使用引擎原有的虚函数和状态 API，移除了 Windows 对 Linux `LD_PRELOAD` 的依赖。
2. 在 Visual Studio 的 x64 Developer PowerShell 中根据上游文档准备 XRT 和构建依赖，构建专用 `flm.exe` 及匹配的 Qwen3.5 引擎 DLL。模型使用相同的 Q4NX 素材和 `Qwen3.5-4B-NPU2` 内核。测试时先在目标设备上确认 NPU 能载入模型。 [FastFlowLM Windows 构建](https://github.com/ROCm/FastFlowLM/blob/v1.0.15/flm-dev-kit/README.md#windows)

## Vulkan

使用与 Linux 验证相同的 QVAC llama.cpp 提交和匹配的 ggml Windows 构建。已检查 [QVAC Fabric 0.38.0 Windows 包](https://registry.npmjs.org/@qvac%2ffabric-win32-x64/0.38.0)。它包含 `qvac-ggml-vulkan.dll`、通用 `qvac-ggml-cpu-x64.dll` 和 ggml 的 DLL 及导入库。还需从锁定的 QVAC llama.cpp 源码构建 `llama.dll` 与 `llama.lib`。

`tools/build_windows.ps1` 接受 QVAC 源码路径和 llama、ggml、ggml-base 导入库的路径。将配套 DLL 放到 `vulkan-worker.exe` 旁边或放进这个测试进程的 PATH。向 `tools/run.py` 传入两个后端 DLL 的实际路径和专用 `flm.exe`，省略 `--flm-worker`。第一轮使用 ASCII 路径，便于排除 Windows 原生工具链的路径编码差异。

通过标准是恢复后 Vulkan 的序列位置等于 N−2，仅补算 1 个输入 token，并正确找回测试提示中的两个验收码。通过后测 7K 与 14K 的首字和出字速度。

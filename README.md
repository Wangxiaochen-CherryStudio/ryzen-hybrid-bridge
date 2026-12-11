# Ryzen Hybrid Bridge

把 FastFlowLM 的 NPU 预填状态交给 QVAC 版 llama.cpp 的 Vulkan 后端。当前原型支持 Qwen3.5-4B 纯文本、单请求、贪心生成和 32K 上下文。

FastFlowLM 处理前 N−1 个输入 token，导出 8 层 KV 和 24 层线性注意力状态。桥接层转换 KV 精度，重排卷积历史和 GDN 矩阵。Vulkan 导入会话状态并验证位置，只计算最后一个输入 token，再生成所有输出。

| 设备 | 状态 |
| --- | --- |
| 极摩客 EVO-X1 Pro，Radeon 890M，Omarchy Linux | 已实测 Q4 和 IQ2 |
| 联想小新 Pro 16 GT，Radeon 880M，Windows 11 | Windows 构建入口已准备，硬件端到端待测 |

## 依赖

- [FastFlowLM v1.0.15](https://github.com/ROCm/FastFlowLM/releases/tag/v1.0.15) 和对应的开发源码 `c8106a253a55`，Linux 使用 XRT 版及开发头文件。
- [QVAC llama.cpp 源码 `9bb447650df4`](https://github.com/tetherto/qvac-fabric-llm.cpp/tree/9bb447650df4)，以及匹配的 [QVAC Fabric 0.38.0 Linux runtime](https://www.npmjs.com/package/@qvac/fabric-linux-x64/v/0.38.0) CPU、Vulkan 插件。桥接写入的序列状态布局与这个版本绑定。Linux 解码器构建使用 CMake、Ninja、clang++ 和匹配的 libc++。
- Python 和 `pip install -r requirements.txt`。转换权重另需 FastFlowLM dev kit 的 Python 依赖。
- 一份 Qwen3.5-4B GGUF、一份官方 Qwen3.5-4B-NPU2 模型模板，以及用同一份 GGUF 转出的 FastFlowLM 模型目录。

## Linux 构建和复现

~~~bash
python3 tools/build_linux.py \
  --flm-source "$FLM_SOURCE" --qvac-source "$QVAC_SOURCE" \
  --fabric-lib "$FABRIC_LIB" --libcxx-root "$LIBCXX_ROOT"

python3 tools/convert_q4nx.py "$GGUF" "$Q4NX_MODEL" \
  --flm-source "$FLM_SOURCE" --template "$OFFICIAL_FLM_MODEL"

python3 tools/run.py \
  --flm "$FLM_BINARY" --flm-worker build/flm-worker.so --npu-model "$Q4NX_MODEL" \
  --vulkan-worker build/vulkan-worker \
  --cpu-backend "$FABRIC_LIB/libqvac-ggml-cpu-zen4.so" \
  --vulkan-backend "$FABRIC_LIB/libqvac-ggml-vulkan.so" --gguf "$GGUF" \
  --prompt examples/retrieval-7k.txt --expect R5F79Q --expect K8X41V \
  --log-dir runs/retrieval
~~~

`$FLM_BINARY` 指向 FastFlowLM 的原版启动器。构建脚本默认从指定源码构建 `libllama`，也可以传 `--llama-lib` 复用已构建的匹配库。`$FABRIC_LIB` 是包含 ggml 后端共享库的 0.38.0 runtime 目录。`$LIBCXX_ROOT` 含 `include/c++/v1` 和 `lib`。模型转换的目标目录和日志目录应当是新目录。

命令会启动专用 FastFlowLM 和 Vulkan 进程，生成一行 JSON 对照结果。`--prompt` 可重复传入。首字时间包含导出、转换、导入和 Vulkan 补算的输入 token。Q4NX 转换会重排并重新量化部分张量，GPU 出字使用原始 GGUF。

暂存快照随运行结束清理。Linux 实测快照写在 tmpfs。`--work-root` 可指定有足够空间的暂存目录。FastFlowLM 的内部实例仅用于这次桥接，同一进程内的常规模型推理应交给独立实例。导出线程直接对引擎调 `clear_context()` 和 `prefill()`，而 `flm serve` 的 HTTP 端口全程是开着的；桥接侧无法给 FastFlowLM 自己的推理路径加锁，所以这个约束只能由调用方保证。如果在一次导出进行中有其他请求改动了上下文，`state_read` 返回的长度会对不上，导出以 `FastFlowLM did not export the complete prefix` 失败——这是唯一的检测手段，不是防护手段。后续要把这套做成常驻服务（见 [Cherry Studio 接入说明](docs/cherry-studio.md)），就需要在 FastFlowLM 侧把引擎访问串行化，而不是靠约定。

- [890M 复测数据](docs/benchmark.md)
- [Windows 移植与验证](docs/windows.md)
- [Cherry Studio 接入说明](docs/cherry-studio.md)

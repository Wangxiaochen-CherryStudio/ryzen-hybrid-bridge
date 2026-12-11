# 890M 复测

极摩客 EVO-X1 Pro，Ryzen AI 9 HX 470，Radeon 890M，Omarchy Linux。7,383 输入 token，至多输出 96 token。单次配对测试，首字包含状态交接开销。

| GGUF | 纯 Vulkan 首字 | 接力首字 | 纯 Vulkan 出字 | 接力出字 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B UD-Q4_K_XL | 9.18 s | 5.57 s | 24.08 tok/s | 24.46 tok/s |
| Qwen3.5-4B UD-IQ2_XXS | 8.44 s | 5.54 s | 39.23 tok/s | 39.65 tok/s |

两次接力均在 Vulkan 上补算了 1 个输入 token，随后生成 96 个 token，并找回仓储样本前后两处的验收码。纯 Vulkan 对照处理全部 7,383 个输入 token。

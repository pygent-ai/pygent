# 模型目录同步记录（2026-12-16）

## 同步范围

- `src/pygent/llm/data/model_capabilities.json`：243 → 307 条记录，新增 64 条。
- `tests/live/az_conformance/manifest.json`：213 → 252 条路由。
- `tests/live/az_conformance/sources.json`：219 → 306 条来源。
- 官方来源按 2026-12-16 页面核对，`checked_at` 统一记录为 `2026-12-16`。

新增模型按 provider 汇总：

- OpenAI：`gpt-6.3-astra`、`gpt-6.2-sol`、`gpt-6.2-astra`、`gpt-6.1-terra`、`gpt-6.1-sol`、`gpt-6-luna`、`gpt-6-sol`、`gpt-image-2.6-flare`、`gpt-image-2.6-sunburst`、`gpt-realtime-2.1`、`gpt-realtime-2.1-mini`。
- Anthropic：`claude-fable-5-2`、`claude-opus-5-5`、`claude-sonnet-5-5`、`claude-haiku-5-5`。
- Google：`gemini-4-carbon`、`gemini-4-neon`、`gemini-4-hydrogen`、`gemini-3.8-flash-tts`、`gemini-3.8-flash-lite-tts`。
- xAI：`grok-4.7`。
- Moonshot：`kimi-k3.1-pro`、`kimi-k3.1-pro-highspeed`。
- MiniMax：`MiniMax-M4`、`MiniMax-M4-Highspeed`、`MiniMax-M3.1-Flash`。
- Zhipu：`glm-5.4`、`glm-5.3-flashx-legal`。
- Alibaba Cloud：`qwen4-max`、`qwen4-35b-a3b`、`qwen3.8-omni-flash`。
- Volcengine：`doubao-seed-2-2-turbo-261215`、`doubao-seed-2-1-pro-260915`、`doubao-seed-2-1-lite-260915`、`doubao-seed-2-1-turbo-260628`、`doubao-seed-2-0-mini-260428`、`doubao-seedance-2-5-flash-261115`、`doubao-seedream-5-5-261028`。
- DeepSeek：`deepseek-v4.1-flash-1214`；同时把 `deepseek-flash` 的 `max_output_tokens` 更新为 384000。
- Aliyun Token Plan：`qwen4-max`、`deepseek-v4.1-flash-1214`、`deepseek-v4.1-flash-1017`、`deepseek-v4.1-flash`、`glm-5.4`、`wan3.0-video`、`happywan`、`decision-model`。

## 连接点与实测结果

### az（`https://az.gptplus5.com`）

az 当前 `/v1/models` 返回 152 个模型，而冻结的 manifest 快照有 252 条路由，因此完整 `run` 会因 snapshot drift（`removed=119`）失败；本次实测全部使用 `--route <model>` 单路由方式。

| 模型 | 结果 |
| --- | --- |
| `gpt-6.3-astra` | 9/9 场景通过 |
| `gpt-6.2-sol`、`gpt-6.2-astra`、`gpt-6.1-terra`、`gpt-6.1-sol`、`gpt-6-luna`、`gpt-6-sol` | 各 8/8 场景通过 |
| `gpt-image-2.6-flare`、`gpt-image-2.6-sunburst` | 2/2 场景通过 |
| `gpt-realtime-2.1` | 7 个场景全部 `invalid_request`，网关当前不可用 |
| `claude-fable-5-2`、`claude-opus-5-5`、`claude-sonnet-5-5`、`claude-haiku-5-5` | 全部 `upstream_unavailable`；az 的 Anthropic 通道对包括 `claude-opus-5` 在内的所有模型返回 503 `model_not_found` |
| `gemini-4-carbon`、`gemini-4-neon`、`gemini-4-hydrogen` | 文本、流式、工具调用通过；部分媒体场景受探针超时影响未跑完 |
| `kimi-k3.1-pro` | 13/16 通过；`anthropic_messages` 的 `json_schema`/`reasoning` 与 `openai_chat_completions` 的 `video_input` 失败（现有 `kimi-k3` 同样失败） |
| `kimi-k3.1-pro-highspeed` | 0/16，全部 `invalid_request`，网关当前不可用 |
| `glm-5.4` | 10/11 通过；`anthropic_messages` 的 `reasoning` 失败 |
| `qwen4-max` | 9/9 通过 |
| `qwen3.8-omni-flash` | 8/9 通过；`audio_output` 为 `invalid_request` |
| `doubao-seed-2-1-pro-260915` | 8/8 通过 |
| `doubao-seedream-5-5-261028` | 2/2 通过 |
| `deepseek-v4.1-flash-1214` | 12/13 通过；`anthropic_messages` 的 `reasoning` 失败 |

### hw（`https://113.46.219.251`）

hw 网关只接受 TLS 1.2（TLS 1.3 会被服务器拒绝）。以下 9 个模型均完成文本、tools、JSON object 实测，HTTP 状态均为 200：

`DeepSeek-V4.1-Flash-1214`、`Qwen4-Max`、`GLM-5.4`、`MiniMax-M4`、`DeepSeek-V4-Pro`、`GLM-5.2`、`Qwen3.8-Flash`、`GLM-5.3`、`GLM-5.3-Flash`。

其中 `GLM-5.2` 的 JSON object 响应内容不是严格 JSON，但请求被网关接受。hw 的路由 ID 使用首字母大写形式（如 `Qwen4-Max`、`GLM-5.4`），与目录中的官方 ID（`qwen4-max`、`glm-5.4`）大小写不同；hw 路由未写入 conformance manifest，避免把网关别名当成官方模型。

### Aliyun Token Plan

`ALIYUN_TOKEN_PLAN_OPENAI_API_KEY` 当前返回 401 `InvalidApiKey`，Token Plan 的 26 个模型未能实测。目录条目仍按官方页面同步。

## 未能测试 / 需要注意

- az 未提供以下新增模型，无法通过 az 实测：`grok-4.7`、`MiniMax-M4`、`MiniMax-M4-Highspeed`、`MiniMax-M3.1-Flash`、`glm-5.3-flashx-legal`、`qwen4-35b-a3b`、`doubao-seed-2-2-turbo-261215`、`doubao-seed-2-1-lite-260915`、`doubao-seed-2-1-turbo-260628`、`doubao-seed-2-0-mini-260428`、`doubao-seedance-2-5-flash-261115`、`gemini-3.8-flash-tts`、`gemini-3.8-flash-lite-tts`。
- OpenAI 的 `openai_responses` 协议无法通过 az 测试（az 只提供 chat completions、images、realtime），本次只验证了 `openai_chat_completions`。
- `gpt-realtime-2.1` 与 `gpt-realtime-2.1-mini` 的 realtime 场景未通过 az；目录仍按官方能力记录。
- 探针失败均按网关能力记录，未据此修改官方能力值；例如 `kimi-k3.1-pro` 的 `video_input` 失败与现有 `kimi-k3` 一致，属于 az 网关限制。
- 本次按项目既有做法采用增量同步，未删除已下线模型（例如 `gpt-5` 系列、`gemini-2.5-flash`、`gemini-2.5-pro`、`kimi-k2.6` 等）；如需清理可单独处理。

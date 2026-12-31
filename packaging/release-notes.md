## 新功能 / What's new

所有生成都在你自己的 Kaggle 会话上进行，除下面注明的以外，功能都在 Kaggle 双 T4 上实测过。All generation runs on your own Kaggle session; unless noted below, features were tested on Kaggle dual T4.

- **0.13.0：工坊搜索 Hugging Face**：列出并搜索所有能处理的模型（Qwen、Llama、Mistral、Gemma、Phi、GLM 等），不再只有三个 Qwen。
- **0.13.0：导入电脑上的模型**：选模型文件夹，自动传到自己的 Kaggle 私有数据集，再用双 T4 破甲或微调。和 Hugging Face 原版完全一样的模型不用上传，由 Kaggle 直接下载；其他模型只传一次，上传不耗 GPU 额度，断网后接着传，原文件不会被改动。
- **0.13.0：也可以在自己的电脑上破甲**，不需要 Kaggle。在 Windows 和 Linux 处理器、Apple M1 上用 Qwen3-0.6B 完整实测过，NVIDIA 显卡还没有实测。
- **0.12.0：模型工坊**：导航栏“工坊”，点选操作给语言模型**破甲**（逐层试或全部层，实时画出每层拒答率，做完对比前后）或做 **LoRA 微调**（JSONL / JSON / CSV，画出损失曲线）。结果可直接聊天、存到自己的 Kaggle 或下载 GGUF。实测 Qwen3-8B：没见过的题拒答 98% → 0%，数学没有下降，共约 20 分钟。14B 和“存到我的 Kaggle”还没有实测。
- **0.12.0：聊天可以传文件**：PDF、Word、Excel、PPT、代码等；多个对话自动保存；停止、重新生成、编辑重发。
- **0.12.0：全新界面**：所有页面统一重做，深色模式、手机底部导航、首次使用引导、任务进度和完成通知。
- **0.11.2：无审查版模型**：填 `OpenUncensored/Qwen4-35B-A3B-Uncensored:Q4_K_M` 即可加载 Qwen4-35B-A3B 无审查版，双 T4 实测 29.5 token/秒，工具调用通过。
- **0.11.1：更长上下文**：可选 256K / 512K / 100 万上下文，超过 128K 自动用 8 位 KV 缓存；Qwen4-35B-A3B Q4_K_M 在 128K 下 28.9 token/秒，6.5 万 token 长文 77.6 秒读完。双 T4 上建议 128K–256K。
- **0.11.0：Qwen4-35B-A3B**：双 T4 实测 `Qwen4-35B-A3B:Q4_K_M` 33.5 token/秒、自动选择的 Q6_K_XL 22.5 token/秒，工具调用通过；支持分片发布的大模型；模型名加 `:量化` 可指定版本；编程工具使用 32K 上下文。
- **语言模型（预览）**：聊天页 `/chat` 与 OpenAI 兼容接口 `/v1/chat/completions`。输入模型名（如 Qwen3-8B、Qwen3-30B-A3B），自动从 Hugging Face 选出能放进双 T4 的最佳 GGUF 量化版本：Qwen3-8B 约 27–37 token/秒，Qwen3-30B-A3B 约 55–66 token/秒。支持工具调用和图片输入，也可以在不占 GPU 额度的 CPU 会话上运行（Qwen3-30B-A3B 约 5 token/秒）。
- **多个 Kaggle 账号**：保存并切换账号，切换不会结束其他账号的会话。账号需分别属于不同的人。
- **本机 AI 工具**：自动发现 OpenCode、Aider、Continue、Open WebUI 等并一键接入当前模型；缺少时可一键安装。修改前备份原文件。
- **图片与视频**：图生图、局部编辑（橡皮擦、撤销、羽化）、图生视频（首帧，LTX 还支持首尾帧）、更多尺寸、负面提示词、批量与 ZIP、取消排队任务。
- **安卓 App（预览）**：与桌面版相同的界面，包括聊天页。

- **0.13.0: the workshop searches Hugging Face** for every model it can use (Qwen, Llama, Mistral, Gemma, Phi, GLM and more).
- **0.13.0: models from your computer**: choose a model folder; it goes to a private dataset in your own Kaggle account and is abliterated or fine-tuned on two T4s. A model identical to one on Hugging Face needs no upload; any other is uploaded once, without GPU quota, and an interrupted upload continues. Your files are never changed.
- **0.13.0: abliteration can also run on your own computer**, without Kaggle. Fully tested with Qwen3-0.6B on Windows and Linux processors and an Apple M1; NVIDIA cards are untested.
- **0.12.0: model workshop**: click-through **abliteration** (layer by layer or all layers, with a live refusal chart and a before/after comparison) and **LoRA fine-tuning** from JSONL, JSON or CSV. Chat with the result, save it to your Kaggle, or download the GGUF. Measured with Qwen3-8B: refusals on unseen questions 98% to 0% without a loss in maths, about 20 minutes. 14B and saving to Kaggle are untested.
- **0.12.0: files in chat** (PDF, Word, Excel, PowerPoint, code and more), saved conversations, stop, regenerate, edit and resend.
- **0.12.0: new interface** for all pages: dark mode, tabs on phones, a guided first run, progress and notifications.
- **0.11.2: uncensored variants**: `OpenUncensored/Qwen4-35B-A3B-Uncensored:Q4_K_M` loads the uncensored Qwen4-35B-A3B, 29.5 tok/s on dual T4 with tool calls.
- **0.11.1: longer contexts**: 256K, 512K and 1M, with an 8-bit KV cache above 128K; Qwen4-35B-A3B Q4_K_M at 128K runs 28.9 tok/s and read a 65K-token prompt in 77.6 s. On dual T4, 128K–256K is recommended.
- **0.11.0: Qwen4-35B-A3B** measured on dual T4: `Qwen4-35B-A3B:Q4_K_M` 33.5 tok/s, the automatic Q6_K_XL 22.5 tok/s, tool calls working; models published in split files; `:QUANT` pins a build; 32K context for coding tools.
- **Language models (preview):** a chat page and an OpenAI-compatible `/v1/chat/completions`. Enter a model name and the best GGUF build that fits dual T4 is chosen from Hugging Face (Qwen3-8B 27–37 tok/s, Qwen3-30B-A3B 55–66 tok/s). Tool calls, image input, and a CPU-only session that uses no GPU quota (about 5 tok/s for Qwen3-30B-A3B).
- **Several Kaggle accounts**, switched without ending the other sessions (each account must belong to a different person).
- **Local AI tools:** OpenCode, Aider, Continue, Open WebUI and others are found and connected in one click, or installed; changed files are backed up.
- **Images and video:** image-to-image, inpainting, image-to-video (LTX first and last frame), more sizes, negative prompts, batches with ZIP, cancelling queued tasks.
- **Android app (preview)** with the same pages, including chat.

详见源码中的 `CHANGELOG.md`、`docs/workshop.md`、`docs/llm.md`、`docs/editing.md`。See `CHANGELOG.md`, `docs/workshop.md`, `docs/llm.md` and `docs/editing.md` in the source.

## 下载 / Downloads

| 平台 / Platform | 文件 / File |
| --- | --- |
| Windows x64 | `*-setup.exe` |
| macOS Apple Silicon / Intel | `*-macos-arm64.dmg` / `*-macos-intel.dmg`（或 `.pkg`） |
| Linux x86_64 | `.deb` / `.rpm` |
| Android 10+（64 位） | `CC-Media-Studio-*-android.apk` |

本机只需填写 Kaggle 用户名和 API Key。Enter your Kaggle username and API key.

- **安卓（预览）**：允许“安装未知来源应用”后打开 APK。未配置发布签名时，APK 使用临时调试密钥签名：升级前需先卸载旧版本（会删除应用内的画廊与设置）。详见源码中的 `docs/android.md`。
- **Android (preview):** allow installing unknown apps, then open the APK. Without release signing configured, the APK is signed with a temporary debug key: uninstall the previous version before updating (this removes the in-app gallery and settings). See `docs/android.md` in the source.
- 从旧版本升级后，请重启本机后台，以启用语言模型和多账号。After updating, restart the local worker to enable language models and accounts.
- Windows 与 macOS 安装包未签名，Apple 公证未配置。Windows and macOS packages are unsigned and not notarized.
- 校验和见 `SHA256SUMS-*.txt`。Checksums are in `SHA256SUMS-*.txt`.

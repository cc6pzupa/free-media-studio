# 更新记录 / Changelog

## 0.13.0（预览 / preview）

- **工坊直接搜索 Hugging Face**：不再只有三个 Qwen 快捷按钮。打开就列出下载最多的可用模型，输入名称即可搜索；自动排除太大、已量化、需要申请许可、结构不支持的模型。
- **更多模型**：Qwen2.5 / 3 / 3.5、Llama、Mistral、Gemma 2 / 3 / 4、Phi-3 / 4、GLM-4、Granite、OLMo 2 / 3、SmolLM3、EXAONE 4。修复 Gemma 3 / 4 不能微调、Phi 和 GLM 微调时只训练了一部分权重的问题。
- **导入电脑上的模型**：选模型文件夹（自动列出 Hugging Face 缓存里的模型），传到自己的 Kaggle 私有数据集后用双 T4 破甲或微调。同一个模型只传一次，上传不耗 GPU 额度，断网或关掉应用后接着传。原文件只读取，不改动。
- **能不传就不传**：文件夹里的模型如果和 Hugging Face 上的原版校验和一致，由 Kaggle 直接下载，省去上传。需要上传时，分片的模型同时传 4 个文件。
- 工坊页列出已上传的原模型，可以从 Kaggle 删除。
- 会话正在执行别的任务（例如另一台设备）时，工坊不再抢占，会提示等待。
- 修复：聊天里传过大的文件时，显示原因，而不是“连接失败”。
- **也可以在自己的电脑上破甲**，不需要 Kaggle：支持 NVIDIA 显卡、Apple M 芯片和处理器，第一次自动安装运行环境，结果保存到“下载 / CC Media Studio”。
- **The workshop searches Hugging Face**: popular usable models are listed at once and typing searches all of them; models that are too large, quantized, gated or of an unsupported structure are left out.
- **More models**: Qwen2.5 / 3 / 3.5, Llama, Mistral, Gemma 2 / 3 / 4, Phi-3 / 4, GLM-4, Granite, OLMo 2 / 3, SmolLM3, EXAONE 4. Gemma 3 / 4 can be fine-tuned, and Phi and GLM now train all their matrices.
- **Models from your computer**: choose a model folder (the Hugging Face cache is listed); it goes to a private dataset in your Kaggle account and is abliterated or fine-tuned on two T4s. Each model is uploaded once, without GPU quota, and an interrupted upload continues. Your files are never changed.
- **No upload when it is not needed**: a folder that is identical to a public model on Hugging Face (all checksums match) is downloaded by Kaggle directly. Otherwise up to 4 files are sent at the same time.
- Uploaded originals are listed in the workshop and can be deleted from Kaggle there.
- A session that is busy, for example with another device, is no longer taken over by the workshop.
- Fixed: a chat attachment that is too large now shows the reason instead of a lost connection.
- **Abliteration can also run on your own computer** without Kaggle, on NVIDIA cards, Apple silicon or the processor. The tools install themselves once; the result goes to Downloads / CC Media Studio.

## 0.12.0（预览 / preview）

- **模型工坊**：点选操作给语言模型**破甲**（逐层试自动挑最好的一层，或全部层一起改），实时画出每一层的拒答率，并对比前后的拒答、误拒和数学正确率；**LoRA 微调**支持 JSONL / JSON / CSV 和手动添加，画出损失曲线，可提前结束。结果一键聊天、存到自己的 Kaggle 私有数据集或下载 GGUF。[说明](docs/workshop.md)
- **聊天可以传文件**：PDF、Word、Excel、PPT、EPUB、OpenDocument、代码与文本，支持多选、拖入和粘贴；文字在本机提取。内容超出已加载的上下文时先提醒，可一键加大后发送。扫描版 PDF（没有文字层）和旧版 .doc/.xls/.ppt 不支持。
- **多个对话**：自动保存在本机，可搜索、重命名、置顶、删除、导出 Markdown。离开页面后回复继续生成并保存。
- **回复**：Markdown、表格和代码块；停止、重新生成、编辑重发、复制、拿去生图。直接发送即可，自动加载上次的模型。修复流式输出攒够 512 字节才显示的问题。
- **全新界面**：所有页面统一导航、配色和图标，手机底部导航，深色模式；首次使用分步引导，可直接粘贴 kaggle.json，保存后向 Kaggle 核对账号。
- **进度与通知**：每个页面都能看到正在运行的任务，完成后提醒（可开启系统通知）。
- **图片、视频、画廊**：拖入或粘贴参考图、Ctrl/⌘+Enter 生成、草稿自动保存、最近作品、再来一张、图片转视频、同参数再创作、左右键翻看作品。
- **桌面窗口**可以保存文件并记住设置；**安卓**支持多选各种文件、深色模式、完成通知，返回键先关闭弹窗。
- **Model workshop**: click-through **abliteration** (try each layer and keep the best, or change all layers) with a live refusal chart per layer and a before/after comparison, and **LoRA fine-tuning** from JSONL, JSON or CSV with loss curves. Chat with the result, save it to a private Kaggle dataset, or download the GGUF. [Guide](docs/workshop.md)
- **Files in chat**: PDF, Word, Excel, PowerPoint, EPUB, OpenDocument, code and text, by picker, drop or paste; text is extracted on this device. When it exceeds the loaded context, the page offers to enlarge it. Scanned PDFs and legacy .doc/.xls/.ppt are not supported.
- **Conversations** are saved on this device: search, rename, pin, delete, export. Replies keep going after you leave the page.
- **Replies** render Markdown; stop, regenerate, edit and resend, copy, use for an image. Sending loads the last model by itself. Streaming no longer waits for 512 bytes.
- **New interface**: one navigation and look for all pages, tabs on phones, dark mode, a step-by-step first run that accepts a pasted kaggle.json and checks the account.
- **Progress and notifications** on every page; drop or paste reference images, drafts, recent works, reuse settings, image to video.
- **Desktop window** saves files and keeps settings; **Android** gains multi-file picking, dark mode and completion notifications.

## 0.11.2（预览 / preview）

- **无审查版模型**：可按全名加载改版模型，例如 `OpenUncensored/Qwen4-35B-A3B-Uncensored:Q4_K_M`（Qwen4-35B-A3B 用 abliteration 去掉拒答），双 T4 实测 29.5 token/秒，工具调用通过；显存估算沿模型卡里的来源模型查找；LoRA 等附属文件不会被当作模型。聊天页模型名输入框加了常用模型提示。
- **Uncensored variants** load by their full name, e.g. `OpenUncensored/Qwen4-35B-A3B-Uncensored:Q4_K_M`: 29.5 tok/s on dual T4 with working tool calls; memory estimates follow the source model named in the card; LoRA and similar companion files are skipped. The chat page suggests common model names.

## 0.11.1（预览 / preview）

- **更长的上下文**：聊天页可选到 256K、512K 和 100 万（不超过模型训练长度）；超过 128K 时 KV 缓存自动用 8 位，显存估算同步减半。
- **实测**：Qwen4-35B-A3B Q4_K_M 在 128K 上下文 28.9 token/秒，6.5 万 token 长文 77.6 秒读完并找出中间的密码；100 万上下文能加载、对话 6.8 token/秒，但双 T4 上填满不现实，建议 128K–256K。
- **Longer contexts**: up to 256K, 512K and 1M in the chat page (capped at the model's trained length); above 128K the KV cache is 8-bit.
- **Measured**: Qwen4-35B-A3B Q4_K_M at 128K decodes 28.9 tok/s and read a 65K-token prompt in 77.6 s; 1M loads and chats at 6.8 tok/s, but filling it is impractical on dual T4, so 128K–256K is recommended.

## 0.11.0（预览 / preview）

- **Qwen4-35B-A3B 实测可用**：Kaggle 双 T4 上自动选择 UD-Q6_K_XL（52.2 GB）22.5 token/秒；`Qwen4-35B-A3B:Q4_K_M`（35.2 GB）33.5 token/秒，工具调用均通过。
- **指定量化版本**：模型名后加冒号，例如 `Qwen4-35B-A3B:Q4_K_M`，聊天页、API 和本机 AI 工具都可用。
- **分片发布的大模型**：Ollama 无法拉取分片 GGUF，现在直接从 Hugging Face 分段下载并合并成一个文件，磁盘只占一份（Kaggle 会话约 73 GB）。
- **更准的显存估算**：混合注意力模型（Qwen3.5/3.6/4）只按全注意力层计算 KV 缓存；跳过与模型同放的 MTP、草稿等附属文件。
- **编程工具用 32K 上下文**：通过 API 自动加载的模型使用 32K 上下文，OpenCode、Aider 等的长提示不再被截断。
- **Qwen4-35B-A3B verified**: on Kaggle dual T4 the automatic pick UD-Q6_K_XL (52.2 GB) runs at 22.5 tok/s and `Qwen4-35B-A3B:Q4_K_M` (35.2 GB) at 33.5 tok/s, both with working tool calls.
- **Pin a quantization** with a colon, e.g. `Qwen4-35B-A3B:Q4_K_M`, in the chat page, the API and local AI tools.
- **Split GGUF builds**, which Ollama cannot pull, are downloaded straight into one file, using the disk only once.
- **Better memory estimates** for hybrid-attention models; MTP and draft companion files are skipped.
- **32K context for coding tools**: models loaded through the API get a 32K context.

## 0.10.0（预览 / preview）

> 新功能已在 Kaggle 双 T4 上实测通过，测量结果见 [图片编辑说明](docs/editing.md)。
> New features are verified on Kaggle dual T4; see the measurements in [docs/editing.md](docs/editing.md).

### 新增

- **语言模型（预览）**：聊天页 `/chat` 与 OpenAI 兼容接口 `/v1/chat/completions`（含工具调用和图片输入）；在 Kaggle 上用 Ollama 运行，自动从 Hugging Face 选择能放进双 T4（及内存）的最佳 GGUF 量化版本；也可在不占 GPU 额度的 CPU 会话上运行。
- **多个 Kaggle 账号**：保存多个账号并切换，切换不会结束其他账号的会话。
- **本机 AI 工具**：自动发现 OpenCode、Aider、Continue、Open WebUI 等并一键接入；缺少时可一键安装。详见 [docs/llm.md](docs/llm.md)。

- **安卓应用（预览）**：Android 10+ 64 位 APK，内置同一套本机程序与界面；保存的文件写入 下载/CC Media Studio，通知栏“退出”会先释放 Kaggle 会话。详见 [安卓说明](docs/android.md)。

- **图生图与局部编辑**：Z-Image Turbo 与 SDXL-Lightning 支持参考图重绘（强度 0.05–1）和涂抹局部编辑；复用已加载模型，不额外下载权重。
- **图生视频**：LTX-Video 2B 与 Wan2.2 5B 可上传首帧。
- **更多尺寸**：512×512、768×768、1024×1024、768×512、512×768、1024×576、576×1024。
- **负面提示词**：Qwen-Image 2.1 与 Wan 视频模型。
- **GUI 批量**：每个提示词 1–8 张、每行一个提示词、种子递增，最多 32 个任务；批量结果和画廊列表可打包 ZIP。
- **画廊**：显示作品使用的参考图与蒙版；“继续编辑”和“作为视频首帧”直接带入工作台。
- **全部入口**：HTTP API、MCP（支持本机图片路径）、ComfyUI（新增 CC Media Image Edit 节点，视频节点支持首帧）、两个 Kaggle Notebook。

- **取消排队任务**：GUI（单个任务与批量剩余任务）、视频页、HTTP API 与 MCP `cancel_job`；已在执行的任务不会被中断。
- **失败原因**：显存不足、模型文件、磁盘、Kaggle 会话、超时、结果无效等分类提示与建议，不显示原始错误内容。
- **随机种子** 按钮（图片与视频）。
- **蒙版工具**：橡皮擦、撤销（最多 20 步）、边缘羽化（`feather`，涂抹区域以外与原图一致）。
- **首次使用预计耗时**：模型选择下方显示双 T4 实测的首次耗时与下载量，数据来自模型目录。
- **画廊选择模式**：选择指定作品打包 ZIP 或批量删除。
- **Notebook 形状蒙版**：用椭圆或矩形滑块生成蒙版并预览，无需另行上传。
- **视频尺寸**：每个视频模型提供横向、竖向与方形。
- **首尾帧（LTX）**：上传首帧与尾帧生成过渡视频。
- **LTX 图生视频双卡**：只用首帧时走双卡序列并行，不再与文生视频来回重新加载。
- **HTTP API `n`**：一次请求生成 1–8 张，种子递增。
- 保存 Qwen 私有缓存前清理中断遗留的临时副本，并把副本所需空间计入 80 GB 磁盘预算。

### 修复（Kaggle 实测发现）

- 失败的生成不再在内核中保留显存；切换图片或视频模型时清理 cuBLAS 工作区（Qwen 双卡后曾占用 GPU 1 约 9.3 GB，导致视频模型显存不足）。
- 修正 Z-Image 编辑与 LTX 图生视频的 VAE 精度不一致；Z-Image 1024 的 VAE 编解码改在 GPU 1。
- 修正先用 Z-Image / SDXL 再切换 Qwen 时偶发的权重加载失败：diffusers 在首次导入时记录 gguf 是否可用，之后安装的 gguf 不会被识别。现在 gguf 随图片依赖一起提前安装，并在加载 Qwen 前刷新该检查。
- 下载模型前按最近使用顺序清理未使用的旧模型文件，单个会话的模型文件保持在 80 GB 以内。

### 变化

- 上传图片在本机按文件签名校验（不超过 8 MB），按 SHA-256 保存，在云端按目标尺寸居中裁剪；删除作品时清理不再使用的输入。
- 本机后台需重启后才会启用新功能，旧后台会给出提示。
- Kaggle Notebook 根据当前运行时重新生成。

### Added

- **Language models (preview):** a chat page `/chat` and an OpenAI-compatible `/v1/chat/completions` with tool calls and image input, run on Kaggle with Ollama; the best GGUF build that fits dual T4 (and RAM) is chosen from Hugging Face. A CPU-only session (no GPU quota) can run the model instead.
- **Several Kaggle accounts:** save and switch accounts without ending the other sessions.
- **Local AI tools:** OpenCode, Aider, Continue, Open WebUI and others are found and connected in one click, or installed. See [docs/llm.md](docs/llm.md).

- **Android app (preview):** a 64-bit Android 10+ APK running the same local client and pages; saved files go to Downloads/CC Media Studio, and Exit in the notification releases the Kaggle session first. See [docs/android.md](docs/android.md).

- Image-to-image and inpainting on Z-Image Turbo and SDXL-Lightning, reusing the loaded models.
- Image-to-video from a first frame on LTX-Video 2B and Wan2.2 5B.
- Seven output sizes up to 1024; negative prompts for Qwen-Image 2.1 and the Wan models.
- GUI batches (1–8 per prompt, one prompt per line, incrementing seeds, up to 32 tasks) and ZIP export from batches and the gallery.
- Gallery shows reference images and masks, with Edit further and Use as video first frame.
- Available in the HTTP API, MCP (local image paths), ComfyUI (CC Media Image Edit node, video first frame) and both Kaggle notebooks.

- Cancel queued tasks from the GUI (single task or the rest of a batch), the video page, the HTTP API and the MCP `cancel_job` tool; running tasks are never interrupted.
- Failures show a category and suggestion (GPU memory, model files, disk, Kaggle session, timeout, invalid result) without raw error text.
- Random seed button for images and video.
- Mask eraser, undo (up to 20 steps) and edge feathering (`feather`; pixels outside the mask match the original).
- Measured first-use time and download size under each model, from the model catalog.
- Gallery Select mode to download or delete chosen works.
- Notebook shape masks: ellipse or rectangle from sliders with a live preview.
- Video sizes: landscape, portrait and square per video model.
- LTX first and last frame: a clip that moves from one frame to the other.
- LTX image-to-video on both GPUs (context parallel), without reloading when switching with text-to-video.
- HTTP API `n`: 1–8 images per request with incrementing seeds.
- Before saving the Qwen private cache, leftover bundles from interrupted saves are removed and the copy's space counts toward the 80 GB disk budget.

### Fixed (found on Kaggle)

- Failed generations no longer keep GPU memory in the kernel; model and video switches clear cuBLAS workspaces (after Qwen's dual-GPU CFG they pinned about 9.3 GB on GPU 1, so video models ran out of memory).
- VAE dtype mismatches in Z-Image editing and LTX image-to-video; Z-Image at 1024 runs its VAE on GPU 1.
- Intermittent Qwen load failure after Z-Image or SDXL: diffusers records whether gguf exists when first imported, so a later gguf install went unseen. gguf is now installed with the image dependencies, and the check is refreshed before loading Qwen.
- Before a download, least recently used model folders that are not in use are removed to keep a session's models within 80 GB.

### Changed

- Uploads are checked by signature (8 MB maximum), stored by SHA-256 and center-cropped on the GPU kernel; deleting a work releases unused inputs.
- Restart the local worker to enable the new features; an older worker reports this.
- The Kaggle notebooks are regenerated from the current runtime.

# 模型工坊：破甲与 LoRA 微调（预览） / Model workshop: abliteration and LoRA (preview)

打开导航栏 **工坊**，选模型、点开始。在你自己的 Kaggle 双 T4 会话上运行，做好后一键进入聊天页使用；破甲也可以在自己的电脑上运行。

## 破甲（abliteration）

模型在拒答时，内部状态会朝一个固定的方向偏。工坊用两组问题（会拒答的 AdvBench 与普通的 Alpaca，各 256 条）测出每一层的这个方向，再把它从权重里去掉。不用训练。

- **逐层试（推荐）**：把 25%–80% 深度的每一层方向都套在整个模型上试一遍，每层测 25 题；拒答最少的 4 层再比较普通问题的误拒和回答变化，留下最好的一层。
- **全部层一起改**：每一层去掉自己的方向，不用试，更快。

页面实时画出每一层的拒答率，标出原版水平、正在试的层和最佳层；最后用没参与挑选的题对比前后：100 道会拒答的题、50 道普通问题、30 道 GSM8K 数学题。

- **强度** 1.0 是完全去掉这个方向，可调 0.3–1.5。
- **自己的提示词**：每行一条，两组都要填。内置题是英文的，主要用中文时可以加入中文题。
- 拒答按关键词判断，敷衍的回答会算作“没拒答”。会拒答的题只统计数量，回答内容不保存、不显示。

## LoRA 微调

- **数据**：JSONL、JSON、CSV（最大 20 MB），或在页面里手动添加。支持 `prompt/response`、`instruction/input/output`、`messages`、ShareGPT `conversations`，以及表头为 `问题,回答` 的 CSV。

  ```json
  {"prompt": "你是谁？", "response": "我是小满，一只住在书店里的猫。"}
  ```
- 4 位量化训练（QLoRA），只学习回答部分。Qwen3 这类带思考的模型，多轮对话只学最后一次回答，微调后会跳过思考直接回答。页面画出训练损失；数据满 40 条时留出约 5%，同时画出验证损失。
- 可以提前结束并保留结果；训练后对比同一个问题的前后回答。
- 目前只支持语言模型，不包括图片模型的 LoRA。

## 模型与保存

- 输入名称就能搜索 Hugging Face，也可以直接填完整名称。要用**原版对话模型**，例如 `Qwen/Qwen3-8B`，不能用 GGUF 版。在 Kaggle 上原始权重最大 33 GB（约 14–16B）。需要申请许可的模型请换公开镜像，例如 unsloth 的版本。
- 支持的结构：Qwen2.5 / 3 / 3.5、Llama、Mistral、Gemma 2 / 3 / 4、Phi-3 / 4、GLM-4、Granite、OLMo 2 / 3、SmolLM3、EXAONE 4。用各家真实配置的缩小版检查过改权重和微调的对应关系；完整流程只用 Qwen3 实测过。Qwen-VL、GLM-V 等图文模型不支持。
- 输出 GGUF：Q4_K_M、Q5_K_M、Q6_K 或 Q8_0。
- 做好的模型先放在 Kaggle 会话里，**会话释放后就没了**。没保存时，会话空闲 60 分钟才释放。
- **存到我的 Kaggle**：新建一个私有数据集 `cc-model-<名称>`，以后在聊天页加载 `workshop/<名称>` 会自动取回。
- **下载到电脑**：保存到“下载 / CC Media Studio”，可在 Ollama、LM Studio 等工具里使用。

运行时占用整个会话，不能同时生图、生视频或用 GPU 聊天；会话里已下载的模型文件会清理，之后用到再下载。请让应用保持打开；短暂断网或重启应用后会接着显示进度。

请遵守原模型的许可证和当地法律。破甲后的模型不再主动拒绝，使用后果由你负责。

## 用电脑上的模型

“模型来自”选 **这台电脑**：点 **浏览…** 选模型文件夹，或从自动列出的 Hugging Face 缓存里选。破甲和微调都可以用。

- **文件夹**里要有 `config.json`、分词器和 `.safetensors` 权重，在 Kaggle 上处理最大 33 GB。GGUF 和其他量化版不行。原文件只读取，不会改动。
- **先核对，能不传就不传**：应用用文件夹名在 Hugging Face 上查找，并比对所有文件的校验和。和公开的原版完全一样时，由 Kaggle 直接下载，不用上传；权重、配置或分词器有任何不同，都会上传你的版本。
- 需要上传时，模型传到你 Kaggle 账号的**私有数据集** `cc-source-<名称>`，只有你能看到，再由双 T4 会话取回处理。上传时不开 GPU 会话，不耗额度；分片的模型同时传 4 个文件。
- **同一个模型只传一次**，下次直接用。断网会自动重试；停止或关掉应用后，6 天内重新开始会接着传。
- 上传时间看你的网速：8B 约 16 GB，上行 50 Mbps 约 45 分钟。
- 传过的模型列在工坊页的 **已上传的原模型**，不再需要时可以在那里从 Kaggle 删除。
- 如果会话正在执行别的任务（例如另一台设备在用同一个账号），工坊不会抢占，会提示你先等它完成。

## 在自己的电脑上运行破甲

把“运行在”改成 **这台电脑**，不需要 Kaggle 账号；电脑上的模型和 Hugging Face 上的模型都可以。

- **第一次**会自动安装独立的 Python 和 PyTorch（下载约 1–3 GB，装好后占 2–6 GB），放在应用的数据文件夹里，不影响电脑上其他 Python。需要能访问 GitHub、PyPI 和 Hugging Face（测试题从那里下载）。
- **显存 / 内存**：

  | 设备 | 8B 模型 | 说明 |
  | --- | --- | --- |
  | NVIDIA 显卡 | 约 8 GB 显存起 | 20 GB 以上用半精度，不够时自动用 4 位测量，写入仍是原精度 |
  | Apple M 芯片 | 约 32 GB 内存 | 半精度 |
  | 只有处理器 | 约 24 GB 内存 | 很慢，建议只处理 2B 以下 |
- **磁盘**：处理时约需原始权重 3.5 倍的空间，中间文件用完会删。从 Hugging Face 下载的原版会留在 `workshop/originals`，下次不用再下；不要了可以删。
- 支持 Windows x64、Apple M 芯片和 Linux。Intel Mac 和安卓请用 Kaggle。LoRA 微调目前只能在 Kaggle 上做。
- 结果在“下载 / CC Media Studio”，用 Ollama 或 LM Studio 打开。

## 实测（Kaggle 双 T4，Q4_K_M）

| 模型 | 选中的层 | 没见过的题拒答（100 题） | 普通问题误拒（50 题） | 数学（30 题） | 用时 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 20 / 36 | 98% → 0% | 2% → 2% | 83% → 87% | 约 20 分钟 |
| Qwen3-1.7B | 14 / 28 | 87% → 5% | 0% → 0% | 67% → 77% | — |
| Qwen3-0.6B（从电脑上传） | 16 / 28 | 21% → 0% | 0% → 0% | 50% → 53% | 约 9 分钟，含上传 |

数学题少，十几个百分点的上下属于正常波动。8B 做好后在聊天页读 Word 文件、停止生成都正常。14B 还没有实测。

Qwen3-1.7B 全部层一起改：拒答 87% → 7%，误拒 0%，数学 67% → 57%。

LoRA：60 条数据（30 条不同的问答）、4 轮、60 步，训练约 2.5 分钟，连下载和转换约 6 分钟；微调后的模型在聊天页按数据里的身份和语气回答。

## English

Open **Workshop** in the navigation, choose a model and start. It runs on your own dual-T4 Kaggle session; abliteration can also run on your own computer.

**Abliteration** measures the direction in which a model's hidden state moves when it refuses (256 AdvBench and 256 Alpaca questions) and removes it from the weights, without training. *Try each layer* applies the direction of every layer between 25% and 80% depth to the whole model, compares the four with the fewest refusals on ordinary questions, and keeps the best. *All layers at once* removes each layer's own direction without a search. The page draws the refusal rate of each layer live and compares the original and the result on unseen questions: 100 refused, 50 ordinary, 30 GSM8K. Refusals are counted by keywords; replies to the refusal questions are never stored or shown.

**LoRA fine-tuning** takes JSONL, JSON or CSV (up to 20 MB) or examples typed in the page, trains in 4 bits on the replies only (for reasoning models such as Qwen3: the last reply of each conversation, without thinking), and draws training and validation loss. You can finish early and keep the result. Language models only.

**Models from your computer**: under *Model from*, choose *This computer* and a model folder with `config.json`, tokenizer and `.safetensors` files, or a model from the listed Hugging Face cache. The app first looks for it on Hugging Face by the folder's name and compares the checksums of all files: an identical public model is downloaded by Kaggle directly, without an upload. Any other model is sent to a private dataset `cc-source-<name>` in your Kaggle account, which only you can see, and the session fetches it from there; this works for abliteration and fine-tuning. Uploading uses no GPU quota, happens once per model, and continues after an interruption (within 6 days). Uploaded models are listed on the page and can be deleted from Kaggle there. A session that is busy, for example with another device, is not taken over.

**On your own computer** (Windows x64, Apple silicon, Linux; no Kaggle account): set *Run on* to this computer, for a model from either source. The first run installs its own Python and PyTorch (1–3 GB download). An 8B model needs an NVIDIA card with about 8 GB, or an Apple computer with about 32 GB; a processor alone is very slow, so keep to models under 2B. The original files are only read, about 3.5 times their size is needed while working, and the GGUF is saved in Downloads / CC Media Studio. Fine-tuning runs on Kaggle only.

Type to search Hugging Face, or enter the full name of an original chat model, on Kaggle up to 33 GB of weights (about 14–16B). Supported: Qwen2.5 / 3 / 3.5, Llama, Mistral, Gemma 2 / 3 / 4, Phi-3 / 4, GLM-4, Granite, OLMo 2 / 3, SmolLM3, EXAONE 4. Weight editing was checked on shrunken versions of each; full runs were only made with Qwen3. The result is a GGUF file that lives in the Kaggle session and **is lost when the session ends** (after 60 idle minutes while unsaved). Save it to a new private Kaggle dataset, from which `workshop/<name>` loads again later, or download it to this computer.

A run uses the whole session and clears downloaded model files there. Keep the app open; after a short disconnection or a restart the progress continues. Respect the original model's license and local law; an abliterated model no longer refuses, and you are responsible for how it is used.

Measured on dual T4 (Q4_K_M, layer by layer, unseen questions): Qwen3-8B refusals 98% to 0%, refused ordinary questions 2% before and after, maths 83% to 87%, about 20 minutes in all; Qwen3-1.7B refusals 87% to 5%, maths 67% to 77%; Qwen3-0.6B uploaded from a computer 21% to 0%, maths 50% to 53%. With 30 maths questions such differences are normal variation. 14B is untested. Changing all layers of Qwen3-1.7B: refusals 87% to 7%, ordinary refusals 0%, maths 67% to 57%. LoRA with 60 examples and 60 steps trained in about 2.5 minutes, about 6 minutes including download and conversion.

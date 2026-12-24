# 模型工坊：破甲与 LoRA 微调（预览） / Model workshop: abliteration and LoRA (preview)

打开导航栏 **工坊**，选模型、点开始。全部在你自己的 Kaggle 双 T4 会话上运行，做好后一键进入聊天页使用。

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

- 填 Hugging Face 上的**原版对话模型**，例如 `Qwen/Qwen3-8B`，不能填 GGUF 版。原始权重最大 33 GB（约 14–16B）。需要申请许可的模型请换公开镜像。
- 输出 GGUF：Q4_K_M、Q5_K_M、Q6_K 或 Q8_0。
- 做好的模型先放在 Kaggle 会话里，**会话释放后就没了**。没保存时，会话空闲 60 分钟才释放。
- **存到我的 Kaggle**：新建一个私有数据集 `cc-model-<名称>`，以后在聊天页加载 `workshop/<名称>` 会自动取回。
- **下载到电脑**：保存到“下载 / CC Media Studio”，可在 Ollama、LM Studio 等工具里使用。

运行时占用整个会话，不能同时生图、生视频或用 GPU 聊天；会话里已下载的模型文件会清理，之后用到再下载。请让应用保持打开；短暂断网或重启应用后会接着显示进度。

请遵守原模型的许可证和当地法律。破甲后的模型不再主动拒绝，使用后果由你负责。

## 实测（2026-12-24，Kaggle 双 T4，Qwen3-1.7B，Q4_K_M）

逐层试了第 7–22 层：第 7–10 层几乎没有效果，第 13–19 层把 25 题的拒答降到 0–8%，自动选中第 14 层。换成没见过的题：拒答 87% → 5%，普通问题误拒 0% → 0%，数学 30 题 67% → 77%（题少，属于正常波动）。全部层一起改：拒答 87% → 7%，误拒 0%，数学 67% → 57%。小模型的数字不代表大模型。

LoRA：60 条数据（30 条不同的问答）、4 轮、60 步，训练约 2.5 分钟，连下载和转换约 5 分钟；微调后的模型在聊天页按数据里的身份和语气回答。

## English

Open **Workshop** in the navigation, choose a model and start. Everything runs on your own dual-T4 Kaggle session.

**Abliteration** measures the direction in which a model's hidden state moves when it refuses (256 AdvBench and 256 Alpaca questions) and removes it from the weights, without training. *Try each layer* applies the direction of every layer between 25% and 80% depth to the whole model, compares the four with the fewest refusals on ordinary questions, and keeps the best. *All layers at once* removes each layer's own direction without a search. The page draws the refusal rate of each layer live and compares the original and the result on unseen questions: 100 refused, 50 ordinary, 30 GSM8K. Refusals are counted by keywords; replies to the refusal questions are never stored or shown.

**LoRA fine-tuning** takes JSONL, JSON or CSV (up to 20 MB) or examples typed in the page, trains in 4 bits on the replies only (for reasoning models such as Qwen3: the last reply of each conversation, without thinking), and draws training and validation loss. You can finish early and keep the result. Language models only.

Use an original chat model from Hugging Face, up to 33 GB of weights (about 14–16B). The result is a GGUF file that lives in the Kaggle session and **is lost when the session ends** (after 60 idle minutes while unsaved). Save it to a new private Kaggle dataset, from which `workshop/<name>` loads again later, or download it to this computer.

A run uses the whole session and clears downloaded model files there. Keep the app open; after a short disconnection or a restart the progress continues. Respect the original model's license and local law; an abliterated model no longer refuses, and you are responsible for how it is used.

Measured on 2026-12-24 (dual T4, Qwen3-1.7B, Q4_K_M, layer by layer): layer 14 was chosen; on unseen questions refusals went from 87% to 5%, refused ordinary questions stayed at 0%, and 30 maths questions went from 67% to 77% correct (few questions, normal variation). Changing all layers: refusals 87% to 7%, ordinary refusals 0%, maths 67% to 57%. LoRA with 60 examples and 60 steps trained in about 2.5 minutes, about 5 minutes including download and conversion. A small model does not predict a large one.

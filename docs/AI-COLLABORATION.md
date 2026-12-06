# AI 协作日志（AI Collaboration Log）

> **2026 AI Vibe Coding 大赛**
> 主办单位｜香港中文大学（深圳）人文社科学院跨文化交流学科部
>
> **2026 AI Vibe Coding Competition**
> Presented by the Division of Intercultural Communication
> School of Humanities and Social Science
> The Chinese University of Hong Kong, Shenzhen

> 项目 / Project：点映厅 Preview Room（Gameclip-SNA）
>
> — 发布前情绪预检小工具 / a pre-publish emotion pre-check toy tool. 

## 一、使用的 AI 工具与平台 / 1. AI tools and platforms

| 工具 / 平台 (Tool / Platform) | 用途 (Purpose) |
|---|---|
| **DeepSeek Harness 桌面端（Agent 模式）/ DeepSeek Harness desktop agent** | 主开发环境：AI 代理在真实工作区里读写文件、跑命令、推 GitHub、跑实验，全程留下可审计的操作记录（git 提交、脚本、日志）。Main development environment: the agent reads/writes files, runs commands, pushes to GitHub and runs experiments in the real workspace, leaving an auditable trail (commits, scripts, logs). |
| **deepseek-v4.1-flash（云端 MLLM）/ cloud MLLM** | A 臂提示梯实验（零样本 → 结构化 schema → 3-shot → 错误驱动规则）；评论情感教师标注；网页文案润色。Prompt-ladder experiments (zero-shot → schema → 3-shot → error-driven rules); teacher labelling of comment sentiment; copy polishing. |
| **Qwen3-VL-4B 本地模型（自训练）/ self-trained local model** | B 臂基座：用 1,049 条人工标注做 4-bit QLoRA 双头微调（8GB 单卡 2 epoch ≈ 6.6h），本地零 token 推理。Base model for the B arm: 4-bit QLoRA dual-head fine-tuning on 1,049 human labels (8 GB GPU, 2 epochs ≈ 6.6 h), token-free local inference. |
| **本地推理 skill（`train/local_chat.py`）/ local inference skill** | 把本地 4B 模型封装成可交互的「技能」：内置攻略（`--?`）、`--system` 人设、单条/批量/聊天模式，纯本地不消耗 token。Wraps the local 4B model as an interactive skill: built-in cheatsheet (`--?`), `--system` persona, single/batch/chat modes, fully local and token-free. |

## 二、AI 做了哪些事（可追踪）/ 2. What the AI did (traceable)

1. **数据管线 / Data pipeline**：爬取 2,201 条抖音游戏短视频元数据、抽帧、评论抓取、标注合并（`scripts/`、`train/` 下脚本）。Scraped metadata for 2,201 Douyin game clips, extracted frames, fetched comments, merged annotations (scripts under `scripts/`, `train/`).
2. **标注体系迭代 / Codebook iteration**：一轮 P/R 码表（20+96）→ 二轮 A/T 码表 v2（42+11），含提案、旧码映射、标注台页面、同步脚本。Round-1 P/R codebook (20+96) → round-2 AT codebook v2 (42+11), including proposal, old-code mapping, annotation page, sync scripts.
3. **模型训练与评测 / Training and evaluation**：B 臂 QLoRA 训练脚本、本地/云端评测管线、232 条测试集全指标（acc / macro-F1 / UAR / MAE / JS / 轨迹相关）。B-arm QLoRA training scripts, local/cloud evaluation pipelines, all metrics on 232 test clips.
4. **提示梯实验 / Prompt-ladder experiments**：A0–A3 四轮迭代（每次改动记录在 `train/report/LLM-ITERATION.md`）。Four A0–A3 rounds (each change logged in `train/report/LLM-ITERATION.md`).
5. **点映厅网页 / The web app**：前端页面（抽帧、报告卡、轨迹 SVG、反馈表单）与部署，全部由 AI 代理生成并迭代（每次改动有 commit）。Frontend and deployment, generated and iterated by the agent (every change has a commit).

## 三、由人判断 / 修改的步骤（从训练开始算，不是一键生成）/ 3. Steps decided or modified by humans (starting from training — not one-click)

- **训练方案是人的决定 / The training design was a human decision**：双头 QLoRA（stance/intensity 头 + 轨迹/评论头）、4-bit NF4、r=16/α=32、2 epoch ≈ 6.6h、8GB 显存预算——方案由人拍板，AI 只执行与给调参建议。Dual-head QLoRA (stance/intensity head + trajectory/comment head), 4-bit NF4, r=16/α=32, 2 epochs ≈ 6.6 h within an 8 GB budget — set by humans; the AI executed and suggested hyperparameters.
- **数据与切分由人定 / Data and splits**：目标集 1,049/232、全量 1,679/369、112 条旗标排除规则、mixed_type 因 κ≈−0.10 判为不可用而排除、负类不足时同时报 macro-F1 与 UAR——都是人定的口径。Target tier 1,049/232, all-tier 1,679/369, the 112-flag exclusion rule, dropping mixed_type (κ≈−0.10, unusable class), and reporting macro-F1 + UAR under class imbalance were all human decisions.
- **每一轮提示梯都来自人的错误分析 / Every prompt-ladder round came from human error analysis**：A0→A1→A2→A3 的改动基于人逐条看 232 条测试集的错误；R3 的错误驱动规则是人写的。Changes from A0→A1→A2→A3 were based on a human reading every error on the 232-clip test set; the R3 error-driven rules were written by a human.
- **训练踩坑由人发现并改方案 / Hardware pitfalls found and fixed by humans**：bf16 在 8GB 卡上 WDDM 换页导致 23 分钟/样本 → 人决定改用 4-bit NF4 全量重跑；A3-dev 无泄漏参照、bootstrap CI 协议、预注册预测都是人定的。bf16 with WDDM page thrashing on an 8 GB card took 23 min/clip → a human switched to 4-bit NF4 and re-ran everything; the leakage-free A3-dev reference, the bootstrap-CI protocol and the pre-registered predictions were human calls.

## 四、关键迭代（3 轮：关键 Prompt / 遇到的问题 / 修改过程 / 参赛者判断）/ 4. Key iterations (3 rounds: prompt, problems, modifications, human judgement)

### 迭代 1：方向迭代——从「人机协作标注」到「发布前情绪预检」/ Iteration 1: direction — from human-in-the-loop annotation to pre-publish emotion pre-check

- **背景 / Background**：最初作品是 Gameclip Lens（人机协作盲测标注台，用论文标注流程做人工复核）。The first build was Gameclip Lens, a human-in-the-loop blind-annotation booth used to audit the paper's annotation process.
- **问题 / Problem**：比赛要「实用的工具/轻量应用」，标注台是研究工具，不符合主题。The competition wants practical tools / light apps; an annotation booth is a research instrument and does not fit.
- **参赛者判断 / Human judgement**：Lens 保留作 openday 展台，另做一个面向创作者的工具；方向先由人拍板，AI 再给方案。Keep Lens for the open day and build a creator-facing tool instead; the human set the direction first, the AI then proposed options.
- **AI 动作 / AI action**：提出「发布前情绪预检」——为校园视频博主/游戏二创创作者做「剪完发之前，先坐进观众席看一眼」；实现为 `docs/precheck.html` 单页（上传抽帧、样例直方图匹配、报告卡、反馈）。Proposed the pre-publish emotion pre-check — “before you post, take a seat in the audience first” — for campus vloggers and game-creator channels; implemented as the single page `docs/precheck.html` (upload + frame extraction, sample histogram matching, report cards, feedback).
- **后续判断 / Follow-up human calls**：「先说方案再执行」、删掉「三方对照」卡（太复杂）、把工具定名「点映厅」。Propose before executing; drop the three-way comparison card (too complex); name the tool “点映厅 / Preview Room”.

### 迭代 2：实时推理接入——从演示模式到云端真推理 / Iteration 2: live inference — from demo mode to real cloud inference

- **关键 Prompt（简化）/ Key prompt (simplified)**：
  - 系统：「你是短视频情绪分析 Agent。用户会给你一条手机游戏短视频的关键帧（按时间顺序）以及元信息。你要判断：这条视频发出去后，观众看完的第一反应是什么。只输出一个 JSON 对象，不要输出任何解释或 Markdown。」System: “You are a short-video emotion analysis agent. You receive keyframes of a mobile-game clip in temporal order plus metadata. Judge what the audience's first reaction will be after it is published. Output only one JSON object, with no explanation or markdown.”
  - 字段 / fields：`stance`（positive/mixed/negative/neutral）、`intensity`（1–5）、`mixed_type`、`trace`（逐帧效价 −1~1 / per-frame valence）、`comment`（正/中/负分布 / pos-neu-neg distribution）、`summary`（画面内容概括 / what happens in the footage）、`reaction`（观众反应 / audience reaction）。
- **遇到的问题 / Problems**：① `file://` 直接打开页面时 `fetch` 样例被 CORS 拦 / sample JSON blocked by CORS under `file://`；② Cloudflare Worker 两次报 `Authentication Fails, Your api key: ****ined`——`****ined` 是 `undefined` 的尾缀，重新部署时环境变量没带过去 / env vars lost on redeploy (`****ined` = trailing `undefined`)；③ 8 帧长输出偶发 `model did not return JSON`——`max_tokens` 截断 / occasional truncation with long 8-frame outputs.
- **修改过程 / Fixes**：改用 `python -m http.server` 验证；在 Worker 的 Settings 重建 4 个变量后 Deploy；`max_tokens` 760 → 1024；页面加「演示模式回退」——云端失败时自动展示最相似样例报告，不白屏。Verified via a local HTTP server; recreated the four env vars in the Worker's Settings and redeployed; bumped max_tokens 760 → 1024; added a demo-mode fallback that shows the most similar sample report on failure.
- **参赛者判断 / Human calls**：选云端方案（自付 API 成本顾虑）、自己注册 Cloudflare 并部署、决定限流 30 次/小时/人。Chose the cloud route (aware of paying for API), registered Cloudflare and deployed it, set the 30-calls/hour-per-person rate limit.

### 迭代 3：报告可信度——让读者看出模型真的看了内容 / Iteration 3: report credibility — showing the model actually watched the footage

- **反馈（用户）/ Feedback (human)**：「这里可能加一点对内容的概括好一点，能让人看出来是真的看了内容的」「这几块有文字回应的都可以稍微长一点」。Add a content summary so it is visible that the model actually watched the clip; make the textual response blocks a bit longer.
- **修改过程 / Fixes**：提示词新增 `summary`（一两句话概括画面里实际发生了什么，≤80 字）、`reaction` 加长（≤60 字）；报告区新增「画面内容：…」一行；用同一云端模型给 20 条官方样例批量补齐 summary/reaction；关于弹窗与页脚文案去掉技术数字（用户要求「不要写太多技术细节」）。Added `summary` (1–2 sentences on what actually happens, ≤80 chars) and lengthened `reaction` (≤60 chars); added a “画面内容 / On screen” line to the report; back-filled summaries for all 20 official samples with the same cloud model; removed technical numbers from the about-dialog and footer copy.
- **参赛者判断 / Human calls**：坚持「简单、能看懂」——删掉三方对照卡、关于弹窗只保留一句诚实声明（发布前参考/不保证每条都准/视频不上传）。Insisted on simple and legible: dropped the three-way card; kept one honest sentence in the about dialog (reference only, not guaranteed accurate, video never uploaded).

### 参与者的判断贯穿始终 / Human judgement runs through everything

方向（做预检工具而非标注台）、交付形态（静态样例版先行）、是否接实时推理、报告里保留什么删什么、样例是否补齐内容概括——这些判断全部由参赛者做出；AI 负责实现、给方案、执行修改并留下记录。Direction (a pre-check tool rather than a booth), delivery form (static sample version first), whether to wire live inference, what to keep or cut in the report, whether to back-fill summaries — all are human calls; the AI implemented, proposed options, executed changes and kept the record.

## 五、边界与诚实声明 / 5. Boundaries and honest claims

- 模型不是「万能 AI」/ Not an oracle：点映厅是**发布前参考**，不是爆款预测；样例报告来自离线评测的静态结果，实时版本通过服务端代理调用。Preview Room is a pre-publish reference, not a virality predictor; sample reports are static offline-evaluation results, while live mode goes through a server-side proxy.
- AI 生成的数字全部可溯源 / All AI-generated numbers are traceable：B 臂 → `train/report/eval_b1/metrics.json` / `eval_b0/metrics.json`；A 臂 → `train/report/llm_iter_r3_summary.json`；README 与论文 v1.0 口径一致。B arm → `train/report/eval_b1/metrics.json` / `eval_b0/metrics.json`; A arm → `train/report/llm_iter_r3_summary.json`; README follows paper v1.0.
- 人机协作比例 / Human-AI split：代码/文案约 70% 由 AI 初稿完成，约 30% 由人修改/否决/重写；方向与验收全部由人负责。About 70% of code/copy came from AI first drafts, about 30% was rewritten, rejected or corrected by humans; direction and acceptance were human.

## 六、开发数据（可核对）/ 6. Development telemetry (verifiable)

- 迭代轮次 / iterations：**3 轮**（方向、实时推理、报告可信度）。Three rounds (direction, live inference, report credibility).
- 样例与生成 / samples and generation：20 条官方样例（7 款游戏），summary/reaction 由云端模型批量生成 **20/20**；A/T 参考码另批生成。20 official samples (7 games); summaries/reactions back-filled 20/20 by the cloud model; AT reference codes generated in a separate batch.
- 推理参数 / inference：`max_tokens` 760 → 1024；8 帧 × ≤512 px；`temperature 0.2`。Frame budget 8 frames at ≤512 px; temperature 0.2.
- 工程规模 / engineering：点映厅为 1 个单文件页面（约 40 KB）；云端代理为 1 个 Worker 文件（4 个环境变量）；本地推理封装为 1 个 skill（`train/local_chat.py`，内置攻略 `--?`）。Preview Room is one single-file page (~40 KB); the cloud proxy is one Worker file with four env vars; local inference ships as one skill script (`train/local_chat.py` with built-in `--?` cheatsheet).
- 数据与训练 / data and training：2,304 次标注提交 → 2,163 个唯一 clip；B 臂 1,049 条目标训练样本，4-bit QLoRA 2 epoch ≈ 6.6 h；测试 232 条。2,304 submissions → 2,163 unique clips; B arm trained on 1,049 target-tier clips with 4-bit QLoRA, 2 epochs ≈ 6.6 h; 232 test clips.

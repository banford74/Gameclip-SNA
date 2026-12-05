# Gameclip-SNA · 游戏短视频 P/R 标注与情感向度工作流

> 下载 → 抽帧 → 多模态理解 → **人工标注（stance 四分类 + AT 码 + 逐帧情绪曲线）** → 云端回收与信度检验 → 数据集构建 → QLoRA 微调与评测。
> 服务 CSS5230《From Content to Contagion》Task A（内容 stance）/ Task B（评论 valence）。

## 完整工作流

从抖音抓取、清洗分层、在线标注、数据集构建、QLoRA 微调到评测与 GitHub Pages 发布的全链路步骤（阶段 → 命令 → 产物 → 校验）见 **[docs/WORKFLOW.md](docs/WORKFLOW.md)**。

当前数据规模：**2201** 条（目标集 1319 / 长尾 729 / 范围外 153），**4 人**分工标注，一轮已回收 **2304** 条标注（覆盖 **2163** 个 clip，截至 12-04）；二轮 90 条 4 人重叠评测进行中（用于终版信度 κ）。数据集两套口径：全量 `train/dataset` = train 1679 / test 369 / oos 112（轨迹覆盖 96.7%）；**B 臂实际训练评测用目标集** `train/dataset_target` = **train 1049 / test 232 / oos 112**（轨迹 100% / 评论 99.7%）。数据闭环：**2,201 爬取池 → 2,304 次提交按 latest-wins 去重 → 2,163**（135 个 clip 双交/改判；另 38 条未到标注板）→ 旗标排除 **112**（无关 81 / 重复 14 / 失效 13 / 官方 4）+ 帧问题 3 → **2,048 进 split**；oos 112 保留为可审计排除集，不删除。

## 当前结果（2026-12-05，test = 232 条目标集）

| 系统 | Acc | Macro-F1 | UAR | 强度 MAE | 备注 |
| --- | --- | --- | --- | --- | --- |
| A0 zero-shot（deepseek-v4.1-flash） | 0.4914 | 0.4187 | 0.4427 | 1.1511 | LLM API 基线 |
| A1（+格式与维度约束） | 0.5259 | 0.4118 | 0.4442 | 1.1467 | |
| A2（+分层 few-shot） | 0.5474 | 0.4444 | 0.4721 | 0.7644 | 强度 MAE 大降 |
| A3 规则版（迭代终点） | 0.6164 | 0.4924 | 0.4934 | 0.6444 | 同 split 选规则 = 样本内上界 |
| A3-dev（规则 dev 冻结，无泄漏） | 0.5690 | 0.4537 | 0.4536 | 0.6471 | 诚实口径 |
| B1 Qwen3-VL-4B + QLoRA | **0.5905** | 0.4002 | 0.4101 | 0.6267 | 95% CI 0.526–0.651 |
| B0 无 adapter 基线 | 0.3147 | 0.2121 | 0.2063 | 1.8065 | 同栈 zero-shot（QLoRA 增益 +0.2758） |

- **结构化输出轨迹**：B1 的时序轨迹 trace MAE **0.201 ≈ 人-人 0.203**——轨迹头预测达到标注者间一致水平；回合方向 acc 0.685。
- **多模型 zero-shot**（A0 prompt）：gpt-6-luna n=232 Acc 0.4526；gemini-4-argon n=92 0.5326（配额中断）；glm / hy4 / kimi 因配额未跑。
- **Task B（评论 valence）负结果**：B1 分布 JS 0.0531 / 优势类 acc 0.570，输给 Audience-Prior Null（JS 0.0432）。
- **信度**（47 clip 中期）：Fleiss κ(stance) 0.4756；强度人-人 MAE 0.448 / Pearson 0.896；mixed_type κ −0.10（mixed 人际不可靠 → 正是轨迹表示的动机）。
- **主要错误家族**：mixed→positive 81.8%（36/44）、neutral→positive、结构头小误差。

论文初稿（含全部表格、置信区间与口径说明）：**[docs/REPORT-DRAFT.md](docs/REPORT-DRAFT.md)**。

## 标签体系

**码表 v2（2026-12-03）：AT 两层结构码**——机器可读 [configs/codebook_v2.json](configs/codebook_v2.json)，人审真源 [configs/codebook_v2_proposal.md](configs/codebook_v2_proposal.md)。

- **A 码（内容形态锚点）42 个 / 7 组**：A1 剧情/叙事、A2 玩法/技术、A3 娱乐/二创、A4 记录/生活、A5 展示/商业、A6 信息/社区、A7 例外/兜底。每条视频 1–3 个，**首个为主形态**；A999「其他」必须填自由词。
- **T 码（情绪触发点）11 个**：T01 情怀/回忆、T02 反差/反转、T03 共情/代入、T04 爽感/释放、T05 幽默/荒诞、T06 愤怒/争议、T07 悬念/好奇、T08 治愈/美感、T09 热忱/热爱、T10 紧张/焦虑、T99 无明显触发。每条 **1 主因 + 至多 2 次因**，与 stance 建立可解释的对应关系。
- **递归完善机制**：A999 自由词每轮聚成候选码，≥5 条样本使用即评审升版（v2.0 → v2.1 …）；兜底占比监控目标 <5%。
- **旧体系已弃用**：P 码 15 项 / R 码 91 项（一轮存档：[docs/PR-LABEL-SYSTEM.md](docs/PR-LABEL-SYSTEM.md)）与十级机械标签不再使用；**R 码自二轮起不再人工标注**；旧 P → 新 A/T 映射见 [configs/codebook_v2_oldmap.json](configs/codebook_v2_oldmap.json)（仅回测，不回改一轮标注）。
- **训练与评测口径**（与论文一致，[docs/REPORT-DRAFT.md](docs/REPORT-DRAFT.md) §7）：内容 stance 四分类（positive/mixed/negative/neutral）+ 强度 1–5 + mixed_type（pos_to_neg / neg_to_pos / interleaved / coexist）+ 逐帧情绪轨迹（8 帧 × [-1,1]）+ 评论区反应分布（positive/neutral/negative + dominant + themes）+ 证据（指明帧号/时间段）。AT 码是标注层结构特征，用于信度检验（A 码 Jaccard）与后续 A/T micro-F1 评测，不进入模型监督目标。
- **轮次**：一轮 2,304 条标注（覆盖 2163 clip，P/R 体系）→ 训练/测试集（目标集 1049/232/112）；二轮 90 条 × 4 人重叠标注（[docs/eval.html](docs/eval.html)，进行中）启用 AT 码表：A/T 码按既往标注 / AI 预判预填、人工确认改写，另标 stance 四分类 + 强度 + mixed_type + 情绪曲线（模型预填 + 拖点微调）+ 证据。
- 设计与历史文档：[docs/ANNOTATION-MANUAL.md](docs/ANNOTATION-MANUAL.md)（标注规范）、[docs/SENTIMENT-VAD.md](docs/SENTIMENT-VAD.md)（v1 情感词典设计存档）、[docs/CODEBOOK-EVOLUTION.md](docs/CODEBOOK-EVOLUTION.md)。

## 目录

```
src/
  ua_agent/            Agent：下载→抽帧→关键帧→VLM 理解→P/R 打标→情感→报告/标注
    agent.py           ClipAgent 主流程（G1–G6）
    pr_tagger.py       P/R 打标（VLM A 路 + 规则层 B 路，置信分层）
    pr_codebook.py     15 P + 91 R 码表与校验（一轮存档）
    pr_sentiment.py    P/R → 评论 valence 先验映射（可被 bootstrapp 更新）
    download.py        抖音无登录下载（feed API + CDN）
    cloud.py           Release 上传 + clips.csv（预览列前置、human_correction）
    run.py             CLI
    ua_src/            多模态引擎（抽帧/关键帧/VLM/评论/报告）
  sentiment/           情感 VAD（词典 + 学习器 + 校准脚本）
    lexicons.py        NRC 多语言表 → 中文 VAD/Emotion 词典（缓存）
    analyze.py         最长匹配/否定/程度/转折/虚拟语气 → VAD
    learn.py           从标注评论学词表（bootstrapp，5 折 CV）
  config.py codebook.py soft_labels.py metrics.py models.py
  train_taskA.py taskB.py falsify.py ch_sims_check.py balance.py
configs/balance_plan.json   多游戏/多形态配比 + OOD 留出（防过拟合）
configs/codebook_v2.json    AT 码表 v2（A 42 / T 11，机器可读）
configs/codebook_v2_proposal.md  AT 码表人审真源（原则 / 映射 / 回测标准）
data/clips.csv              标注总表（预览/情感/人工回填）
data/lexicons/              vad.json / emo.json / zh_seed.json
docs/                       标注规范 / 码表存档 / 下载 playbook / WORKFLOW / REPORT-DRAFT / 在线标注与二轮评测页
scripts/                    make_player.py（Pages 播放页）、dl_mobile.js
```

## 快速开始

```bash
pip install -r requirements.txt
export OPENCODE_API_KEY=...   # OpenCode Go 订阅的 key；逐帧视觉 + P/R 打标都走这个端点
                              # 默认模型 deepseek-v4.1-flash（可用 OPENCODE_BASE_URL / OPENCODE_MODEL 覆盖）
                              # 注意：Go 端点是 https://opencode.ai/inference/go/openai/v1，
                              # 请求必须带 x-opencode-session 头（脚本已自动带上）

python -m src.ua_agent.run --video x.mp4 --game 和平精英 --format 实机录屏
python -m src.ua_agent.run --url "https://www.douyin.com/video/7709870849365478116"
python -m src.ua_agent.run --video x.mp4 --comments-file comments.json   # 带评论 → 评论 VAD + P/R 映射
```

产物：`outputs/<clip_id>/annotation.json`（pr + sentiment{content, by_frame, comments, pr_mapping}）+ `report.md`。

## 云端人工确认

```bash
export GITHUB_TOKEN=...  UA_CLOUD_REPO=banford74/Gameclip-SNA  UA_PAGES_BASE=https://banford74.github.io/Gameclip-SNA
python -m src.ua_agent.cloud
```

`clips.csv` 列顺序：`clip_id, game, format, preview_url, human_correction, review_status, pr_p, pr_conf, content_label, content_vae, comment_pred, ...`（预览与人工列前置）。
人工回填 `human_correction`（修正 P/R、改情感标签）→ `review_status=corrected` → 作为 gold 进 `soft_labels.py` / 训练。

## 情感校准（已跑，务必看结论）

在 780 条三 rater 评论上做聚合对比：v1 GT 净情绪 +0.254 vs 词典 +0.212（✅）；v2 GT −0.168 vs 词典 +0.14（❌ 偏乐观）。
——词典兜得住阳光内容、兜不住软性吐槽；v2 需要 LLM 上下文标注 + 微调。详见 [docs/SENTIMENT-VAD.md](docs/SENTIMENT-VAD.md)。

## 与论文的对应

- 论文初稿：**[docs/REPORT-DRAFT.md](docs/REPORT-DRAFT.md)**（A 臂 = LLM prompt 迭代，B 臂 = QLoRA 微调；§7 结果表与 README「当前结果」同源）；
- 本仓库打标 ≈ §2.6 的 **B5（商业 MLLM prompt 基线）**本地实现；
- `src/falsify.py` 内置 §2.7 预注册证伪（B6 vs B6′ parity+ECE、品类内置换、Audience-Prior Null）；
- 多游戏/形态配比与 OOD 留出见 `configs/balance_plan.json`。

## 说明

- 只用公开分发的视频流；不落盘 cookie、不逆向评论接口签名。
- Release 只镜像原片（下载用途），Pages 托管 480p 预览（可内嵌播放）；2000 条规模需分批 Pages 或对象存储。

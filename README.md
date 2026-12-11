> **2026 AI Vibe Coding 大赛**
> 主办单位｜香港中文大学（深圳）人文社科学院跨文化交流学科部
>
> **2026 AI Vibe Coding Competition**
> Presented by the Division of Intercultural Communication
> School of Humanities and Social Science
> The Chinese University of Hong Kong, Shenzhen

# Gameclip-SNA · Game Short-Video Emotion Annotation & Benchmarking

> A Douyin (TikTok China) corpus of 2,201 short videos from 8 long-running games, annotated by 4 annotators for **stance (4-way) / intensity / per-frame emotion trajectory / comment reaction**, with two benchmarks: the **A arm** (cloud MLLM prompt ladder; no weight updates) and the **B arm** (local Qwen3-VL-4B dual-head QLoRA). Companion to the paper *CSS5230 Final Project Report* (v1.0, kept local in `report/`, not distributed with this repository).
>
> **All numbers in this README follow the paper v1.0 / Figure 1.** Stale snapshots from earlier drafts (e.g. 2,009 labels, 1,562 splits) are deprecated.

**Annotation booth**: https://banford74.github.io/Gameclip-SNA/ ｜ **Preview Room 点映厅 (bilingual · upload + case quiz)**: https://banford74.github.io/Gameclip-SNA/previewroom.html ｜ **Workflow manual**: [docs/WORKFLOW.md](docs/WORKFLOW.md) ｜ **Codebook v2**: [configs/codebook_v2_proposal.md](configs/codebook_v2_proposal.md)

![Gameclip-SNA end-to-end workflow (paper Figure 1)](docs/figures/fig1_workflow.png)

## 0. 作品说明 / About the Work（双语）

**目标用户 / Target users.** 校园视频博主（社团招新、活动 Vlog、晚会回顾）与游戏二创创作者（整活、攻略、剧情向）。Campus video creators (club recruitment, event vlogs, gala recaps) and game-content creators (memes, guides, story-driven edits).

**实际问题 / The problem.** 剪完还没发、最怕「自己看着热血、观众看完无感」：开头劝退、中段掉情绪、结尾没落点、整活被误解成引战。发布前缺少一个「观众视角」的快速检查。Creators cannot see an audience's first reaction before publishing — the opening loses people, the middle sags, the ending lands flat, or a joke reads as flame bait.

**使用方法 / How to use.** 打开 [点映厅 Preview Room](https://banford74.github.io/Gameclip-SNA/previewroom.html)（右上角可切中/英） → 拖入视频（浏览器本地抽 8 帧，视频不上传）→ 30 秒拿到试映报告：整体氛围（正面/中性/负面/混合）、强度 1–5、8 点情绪轨迹（标出低谷/转折/落点）、画面内容概括、3–4 条可执行修改建议 → 按建议回剪辑软件调整，再试映一次；用「准/部分准/不准」反馈。Open the page, drop in a video (8 frames are extracted locally in the browser; the file is never uploaded), and get a report in ~30s: overall mood, intensity, an 8-point emotion trajectory with low/turn/landing markers, a content summary, and 3–4 actionable edits. Iterate, and rate the result.

**AI 工具 / AI tools.** DeepSeek Harness 桌面端 AI Agent（deepseek-v4.1-flash）完成数据管线、标注台、提示梯实验、网页与报告初稿；自训练 Qwen3-VL-4B（4-bit QLoRA，1,049 条人工标注）负责本地离线推理与论文 B 臂；GitHub Pages 部署。Built with the DeepSeek Harness desktop agent (deepseek-v4.1-flash); a self-trained Qwen3-VL-4B (4-bit QLoRA on 1,049 human labels) provides offline inference for the paper's B arm; deployed on GitHub Pages.

**用户反馈与改进 / Feedback & improvements.**

1. **反馈（校园视频博主视角，开发期试用）**：「报告只有一句『观众反应』，看不出模型是不是真看了内容，而且建议太短、不够具体。」→ **改进**：报告新增「画面内容」概括（一句话描述画面里实际发生的事），「观众反应」与建议文案加长、写得更具体。
   *Feedback:* "The report only had one line of audience reaction — I couldn't tell whether the model actually watched the content, and the suggestions were too short." → *Improvement:* added a content summary written from the frames, and lengthened the reaction text and suggestions.
2. **反馈（游戏二创创作者视角，开发期试用）**：「20 条样例翻来覆去就那几类，看不出你们的样本有多多样，也不知道每条视频属于什么内容类型、触发了什么情绪。」→ **改进**：样例换成 v2 选样——7 款游戏、四种氛围各 5 条、同一游戏×同一类型不重复（原先光遇负面样例重复的两条已换掉）；每条报告底部新增一行「二轮标注参考码（AI 预填，非人工确认）：A301 整活 · T05 幽默」，展示内容形态与情绪触发点。
   *Feedback:* "The 20 samples keep showing the same few types — I can't see how diverse your corpus is, and I can't tell what content form or emotional trigger each video has." → *Improvement:* re-selected the samples (7 games; 5 clips for each of the four moods; no repeated game×mood pair — the duplicated 光遇 negative samples were replaced), and each report now ends with a "round-2 reference codes (AI-prefilled, not human-confirmed)" line such as *A301 entertainment remix · T05 humour*.

## 1. Project Overview

| Item | Content |
|---|---|
| Corpus | 2,201 Douyin game short videos from 8 long-running games (long-lived, currently active, enough high-like clips) |
| Annotation | 4 annotators; 2,304 submissions → **2,163** uniquely annotated clips (98.3%); a round-2 blind overlap of 90 clips (annotators 1–2 complete; annotator 3 on a 24-clip subset) |
| Splits | all-tier train/test = **1,679 / 369**; target tier (2026 releases, likes ≥ 1,000, non-long-tail game) = **1,049 / 232**; both share the same 112-clip out-of-scope set (flagged, never trained or evaluated) |
| Labels | stance (4-way) + intensity 1–5 + 8-point per-frame trajectory (LLM teacher + audit) + comment-valence simplex over 3 classes (positive / neutral / negative, sums to 1) + AT codes + evidence frames |
| A arm | deepseek-v4.1-flash prompt ladder: zero-shot → schema → 3-shot → error-driven rules; 0.4914 → 0.6164 on the 232-clip test set (A3 is an in-sample upper bound); leakage-free dev reference 0.5690 |
| B arm | Qwen3-VL-4B 4-bit NF4 dual-head QLoRA (stance/intensity head + trajectory/comment head), single 8 GB GPU, 2 epochs ≈ 6.6 h; test 0.3147 → **0.5905** (bootstrap CI 0.526–0.651); trajectory MAE 0.201 vs human ceiling 0.203 |
| Key findings | The trajectory head is reliable; 4-way stance is capped by label reliability (Cohen κ = 0.393, annotators 1×2); the comment distribution is almost unpredictable from the clip (JS 0.0531 vs a train-fitted prior of 0.0433 — a negative result, reported as such) |

## 2. Data

### 2.1 Annotation accounting (paper Table 1)

Crawl pool **2,201** clips (8 games) → **2,304** annotation submissions → latest-wins dedup = **2,163** unique clips (98.3% coverage; 135 clips were re-submitted or re-judged) → **112** flagged clips removed (81 unrelated / 14 duplicate / 13 unavailable / 4 official) plus **3** frame issues → **2,048** clips enter the splits: all-tier train **1,679** / test **369**; target tier train **1,049** / test **232**; both splits share the same **112** out-of-scope clips (`oos`, never trained or evaluated).

### 2.2 Size and class distribution (paper Table 2)

| Tier | split | positive | neutral | mixed | negative | Total |
|---|---|---:|---:|---:|---:|---:|
| Target (primary) | train | 526 | 235 | 205 | 83 | 1,049 |
| Target (primary) | test | 117 | 52 | 44 | 19 | 232 |
| All-tier | train | 833 | 404 | 292 | 150 | 1,679 |
| All-tier | test | 184 | 89 | 63 | 33 | 369 |

The negative class is only 7.9% of target-train (83/1,049) and 8.9% of all-tier train (150/1,679); we therefore report macro-F1 and UAR alongside accuracy.

### 2.3 Data files

- `data/clips.csv` — metadata for 2,201 clips (clip_id / Douyin link / game / likes / publish year / tier / flag)
- Train/test splits (all-tier 1,679/369/112 and target 1,049/232/112, jsonl) — in [`data/splits/`](data/splits/) (the 112-clip out-of-scope set is shared by both tiers)
- `data/comments/` — comment-level reaction annotations
- `data/blind_ids.txt`, `data/flags.tsv`, `data/incremental_manifest*.jsonl` — blind-overlap list, flags, crawl increments

## 3. Results (test = 232 target-tier clips)

### 3.1 Main results of both arms (paper Table 3)

| System | stance acc | macro-F1 | UAR | intensity MAE | trajectory MAE | comment JS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| A0 zero-shot | 0.4914 | 0.4187 | 0.4427 | 1.1511 | — | — |
| A1 +schema | 0.5259 | 0.4118 | 0.4442 | 1.1467 | 0.2407 | — |
| A2 +3-shot | 0.5474 | 0.4444 | 0.4721 | 0.7644 | 0.2564 | — |
| A3 +error-driven rules | 0.6164ᵃ | 0.4924 | 0.4934 | 0.6444 | 0.2583 | — |
| A3-dev (leakage-free reference) | 0.5690 | 0.4537 | 0.4536 | 0.6471 | — | — |
| B0 untuned (base + same prompt) | 0.3147 | 0.2121 | 0.2063 | 1.8065 | 0.302 | 0.1893 |
| **B1 dual-head QLoRA (ours)** | **0.5905** (0.526–0.651) | 0.4002 | 0.4101 | 0.6267 | **0.201** | **0.0531** |

ᵃ A3's rules were distilled from the same 232-clip test set — an in-sample upper bound; A3-dev is the leakage-free reference. B1 achieves trajectory correlation 0.546 and turn accuracy 0.685 (human self-consistency ceiling: MAE 0.203 / r 0.505).

### 3.2 Zero-shot cloud-model comparison (paper Table 3a)

| Model | n | acc | macro-F1 | UAR | intensity MAE | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| deepseek-v4.1-flash | 232 | 0.4914 | 0.4187 | 0.4427 | 1.1511 | 0.187 |
| gpt-6-luna | 232 | 0.4526 | 0.3727 | 0.3779 | 0.7822 | 0.186 |
| glm-5.3-flash | 232 | 0.5647 | 0.4290 | 0.4421 | 1.1467 | 0.144 |
| hy4-flash (paid) | 232 | 0.4397 | 0.4069 | 0.4426 | 1.3111 | 0.223 |
| kimi-k3.1-pro | 232 | 0.4310 | 0.3593 | 0.4054 | 1.1378 | 0.241 |
| gemini-4-argon | 123ᵇ | 0.5285 | 0.4093 | 0.4135 | 1.1570 | 0.339 |

ᵇ Partial coverage (123/232) due to provider quota. The 13.4-point accuracy spread between zero-shot models exceeds the gain of the A-arm prompt ladder (A0→A2: 5.6 points).

### 3.3 Task B comment reaction (paper Table 5 — negative result)

| System | JS divergence (nats) ↓ | dominant-mood accuracy |
|---|---:|---:|
| Audience-prior null (train prior) | 0.0433 | 0.5609 |
| Stance-conditioned copy (train means) | 0.0427 | 0.5609 |
| Ours (B1) | 0.0531 | 0.570 |

The fine-tuned comment head does not beat the corpus prior — the comment distribution is dominated by the platform-wide prior (clip–comment stance correlation only r = 0.123). The two baselines are fitted on the train split and applied to the test split. Task B is therefore presented as an auxiliary head, not as a main claim.

## 4. Codebook: two-layer AT codebook v2

- **A codes (42 codes across 7 groups)**: A1 narrative / A2 gameplay & skill / A3 entertainment & remix (variety-style edits, memes, recut) / A4 vlog & personal / A5 showcase & commercial (version trailers, events, shops) / A6 information & community (guides, announcements, community) / A7 fallback (A701 low-narrative environment / A702 unrelated / A999 other + free text).
- **T codes (11 emotional triggers)**: T01 nostalgia / T02 contrast / T03 empathy / T04 catharsis / T05 humour / T06 anger & controversy / T07 suspense / T08 healing & aesthetics / T09 passion / T10 tension / T99 none.
- Annotation protocol: 1–3 A codes (first = dominant form), 1 primary T code + at most 2 secondary; fallback codes kept under 5% and monitored; free-text words trigger recursive version upgrades.
- Human-audited source: [configs/codebook_v2_proposal.md](configs/codebook_v2_proposal.md) (the annotation booth embeds the same file); structure: [configs/codebook_v2.json](configs/codebook_v2.json).
- Round-1 legacy codebook (20 P codes / 96 R codes, 1,429 labels) is deprecated; this repository ships only the final v2 codebook.

### Annotation reliability

The round-2 blind overlap is complete: 90 clips, and the headline figures use annotators 1 and 2, who labelled all 90 (180 labels); annotator 3 submitted a 24-clip subset and serves as a consistency check. **Cohen κ = 0.393** (raw agreement 63.3%) on the four-class stance; on the 24-clip three-annotator subset pairwise κ is 0.663 / 0.695. Intensity r = 0.314, MAE = 1.148 (88 pairs); trajectory MAE = 0.276, r = 0.280 (20 pairs); `mixed_type` κ = 0.25 on the 13 co-labelled pairs (sparse).

## 5. Repository layout

| Directory | Content |
|---|---|
| `data/` | clip metadata, comment annotations, reproduction splits (`splits/`), blind lists, flags |
| `configs/` | codebook v2 (JSON + proposal), legacy-code map, game roster, balance plan |
| `docs/` | workflow manual, annotation manual, annotation booth (index/blind/progress/eval), sync docs |
| `scripts/` | scraping, frame extraction, annotation-page generation, label merging, Google-Sheets sync (.gs / sync_server.py) |
| `src/` | MERBench-aligned metric implementations (macro-F1 / UAR / ordinal MAE / Spearman / ECE / JS) |
| `train/` | reproducible training/evaluation pipeline (frame extraction, dataset building, QLoRA training, local & cloud evaluation, prompt ladder) — weights are not distributed |

## 6. Quick start

1. **Browse the annotation booth**: open [GitHub Pages](https://banford74.github.io/Gameclip-SNA/); or `python -m http.server` locally and open `docs/index.html` (blind labelling: `docs/blind.html`; progress: `docs/progress.html`).
2. **Get the data**: `git clone` this repository; the splits ship in `data/splits/*.jsonl` (no extra download).
3. **Reproduce the metrics**: `src/metrics.py` is a pure-numpy implementation that computes every metric of paper §6.5 from arbitrary predictions.
4. **Reproduce training/evaluation**: paper §6.4 gives the full configuration (data format, 4-bit NF4 QLoRA hyper-parameters, 8 GB VRAM budget: load 2.91 GB / inference 5.66 GB / training peak 7.93 GB, 2 epochs ≈ 6.6 h). Code is in `train/` (see `train/README.md`); default paths follow the paper's local layout and can be overridden. The A arm needs an OpenAI-compatible MLLM gateway key. Base and LoRA weights are not distributed, but the code fully reproduces them.

## 7. Doc index

| Document | Description |
|---|---|
| [docs/WORKFLOW.md](docs/WORKFLOW.md) | Full workflow manual: selection → download → frame extraction → annotation → frame directories → evaluation |
| [docs/ANNOTATION-MANUAL.md](docs/ANNOTATION-MANUAL.md) | Annotation manual (round-2 AT version) |
| [docs/DOUYIN-DOWNLOAD-PLAYBOOK.md](docs/DOUYIN-DOWNLOAD-PLAYBOOK.md) | Douyin download playbook (direct/preview links, mobile download) |
| [scripts/SYNC.md](scripts/SYNC.md) | Label round-trip to Google Sheets |

## 8. Mapping to the paper

| Repository | Paper CSS5230 v1.0 |
|---|---|
| Annotation accounting §2.1, Figure 1 workflow | §6.1, Table 1, Figure 1 |
| Splits and class distribution §2.2 | Table 2 |
| Main results §3.1 | Table 3 / 3b / 3c / 3d |
| Cloud-model comparison §3.2 | Table 3a |
| Task B §3.3 | Table 5 |
| Annotation reliability §4 | §7.1, Table 6 |
| Codebook v2 §4 | §6.3 (A/T codebooks) |

> The paper is a course submission (local docx); this repository maintains the data, annotation artifacts and evaluation metrics only, and does not publish new paper drafts.

## 9. Summary (English)

**Gameclip-SNA** — game short-video emotion annotation and benchmarking on Douyin. 2,201 game clips from 8 long-running games; 4 annotators produced 2,304 submissions → 2,163 unique annotated clips (latest-wins dedup), plus a 90-clip blind-overlap round for reliability (annotators 1–2 complete; a third annotator on 24 clips).

- **Splits**: all-tier train/test **1,679 / 369**; target tier (2026, likes ≥ 1,000, non-long-tail) **1,049 / 232**; both share a 112-clip out-of-scope set (flagged, never trained/evaluated).
- **Labels**: stance (pos/neu/mixed/neg), intensity 1–5, 8-point per-frame emotion trajectory, comment-valence simplex (pos/neu/neg), AT codebook (42 A = content form + 11 T = emotional trigger).
- **A arm** (prompt-level adaptation, training-free): deepseek-v4.1-flash ladder zero-shot → schema → 3-shot → error-driven rules; test acc 0.4914 → 0.6164 (A3 in-sample upper bound), leakage-free dev 0.5690.
- **B arm** (ours): Qwen3-VL-4B, 4-bit NF4 dual-head QLoRA on one 8 GB GPU, 2 epochs ≈ 6.6 h; test acc 0.3147 (B0) → **0.5905** (B1, bootstrap CI 0.526–0.651), trajectory MAE 0.201 vs a human inter-annotator error of 0.276.
- **Task B (comment reaction)**: negative result — the comment head does not beat a train-fitted corpus-prior baseline (JS 0.0531 vs 0.0433); clip–comment stance correlation only r = 0.123.
- **Codebook v2**: A1–A7 (42 codes) + T01–T99 (11 triggers); see [configs/codebook_v2_proposal.md](configs/codebook_v2_proposal.md). The legacy P/R codebook is deprecated.
- **Reliability** (round-2 overlap, 90 clips; annotators 1–2 complete): Cohen κ = 0.393; intensity r = 0.314, MAE = 1.148; trajectory MAE = 0.276 / r = 0.280.

**Demo**: [Preview Room](https://banford74.github.io/Gameclip-SNA/previewroom.html) — one page, bilingual (top-right zh/en switch). Two ways in: (1) drop in a short video for a live audience-reaction pre-check (4-way mood, intensity, 8-point trajectory, actionable suggestions; frames are extracted in the browser and only frames go to a server-side proxy — API keys never reach the browser); (2) play the 20-sample case quiz from the offline evaluation: guess the stance first, then compare human labels, the cloud model and the local Qwen3-VL model. The old `lens.html` case showcase is merged into this page.

**Repo**: `data/` clips, comment annotations and reproduction splits; `configs/` codebooks; `docs/` workflow, annotation manual, labeling UI pages; `scripts/` scraping/frame-extraction/merge/sync; `src/` MERBench-aligned metrics (numpy); `train/` reproducible training/evaluation pipeline (weights not distributed).

**Quick start**: clone; open `docs/index.html` via a local `python -m http.server`; splits are in `data/splits/`; reproduce metrics with `src/metrics.py`; training code is in `train/`. Paper: CSS5230 Final Project Report v1.0 (kept local, not in this repo).

**AI collaboration**: see [docs/AI-COLLABORATION.md](docs/AI-COLLABORATION.md).

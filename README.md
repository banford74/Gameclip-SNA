# Gameclip-SNA · Game Short-Video Emotion Annotation & Benchmarking

> A Douyin (TikTok China) corpus of 2,201 short videos from 8 long-running games, annotated by 4 annotators and **audited in two rounds** for **GSCS (Game Stance–Comment Schema)**: four-way stance (with *mixed* as a structural label), intensity, an 8-point emotion trajectory, a three-class comment-reaction simplex, and A/T content-form / emotion-trigger codes. Two benchmarks: the **A arm** (cloud MLLM prompt ladder; no weight updates) and the **B arm** (local Qwen3-VL-4B QLoRA with structure-aware post-training).
>
> Companion to the paper *Structural Ambivalence: Audited Annotation and Structure-Aware Training for Mixed Sentiment in Short-Form Game Videos* (v0.14, kept local in `report/`, not distributed with this repository).
>
> **All numbers below use the audited gold v2 and paper v0.14.** Pre-audit (gold v1) numbers appear only where the audit shift is discussed.

**Annotation booth**: https://banford74.github.io/Gameclip-SNA/ ｜ **Preview Room 点映厅 (bilingual · upload + case quiz · live inference)**: https://banford74.github.io/Gameclip-SNA/previewroom.html ｜ **Workflow manual**: [docs/WORKFLOW.md](docs/WORKFLOW.md) ｜ **Codebook v2**: [configs/codebook_v2_proposal.md](configs/codebook_v2_proposal.md) ｜ **Preview Room cloud proxy**: [cloud/README.md](cloud/README.md)

![Gameclip-SNA end-to-end workflow (paper Figure 1)](docs/figures/fig1_workflow.png)

## 1. Project Overview

| Item | Content |
|---|---|
| Corpus | 2,201 Douyin game short videos from 8 long-running games (long-lived, currently active, enough high-like clips) |
| Annotation | 4 annotators; 2,304 submissions → **2,163** uniquely annotated clips (98.3%); **two-round audit of all 249 mixed candidates** (52 human-reviewed: all 44 test + 8 train; 197 model-adjudicated): 28 labels flipped, test mixed 44 → **28** |
| Splits | all-tier train/test = **1,679 / 369**; target tier (2026 releases, likes ≥ 1,000, non-long-tail game) = **1,049 / 232**; both share the same 112-clip out-of-scope set (flagged, never trained or evaluated) |
| Labels | stance 4-way + intensity 1–5 + 8-point per-frame trajectory + comment-valence simplex over 3 classes (positive / neutral / negative, sums to 1; auxiliary) + A/T codes (teacher features) + evidence frames |
| Audit (gold v2) | 232-clip test: positive **126** / negative **23** / neutral **55** / mixed **28**; 52 reviewed clips: human–machine agreement 63.5–65.4% |
| A arm | deepseek-v4.1-flash prompt ladder: zero-shot → schema → 3-shot → error-driven rules; audited test acc **0.5345 → 0.6681** (A3 is an in-sample upper bound; clean 232-clip dev holdout 0.5733) |
| B arm | Qwen3-VL-4B 4-bit NF4 QLoRA (stance/trajectory/comment decoder), single 8 GB GPU, 2 epochs ≈ 6.6 h; test **0.4353 → 0.6336** acc |
| Post-training (M1–M6) | structure-aware data balance is the lever: **M4** balanced 4-frame macro-F1 **0.4834**; the same adapter evaluated at 8 frames gives **0.4966** (best macro-F1 in the study); ASR-subtitle arm **M6** 0.4641 macro-F1 with mixed recall 0.464; prompt-level definition M5 0.4471 (no gain); A/T-rationale distillation alone M3 0.3635 (mixed recall 0) |
| Key findings | (1) *mixed* collapses into positive in every system; (2) label audit moves every number and the class imbalance still concentrates gains in the majority class; (3) structure-aware balance lifts minority recall, definitions and rationale distillation without balancing do not, and the frame count at evaluation is itself a lever; (4) the comment head is a negative result (JS 0.0531 vs a train-fitted prior of 0.0433); (5) the long-tail ordering survives under legacy labels (M4 > B1) |

## 2. Data

### 2.1 Annotation accounting (paper Table 1)

Crawl pool **2,201** clips (8 games) → **2,304** annotation submissions → latest-wins dedup = **2,163** unique clips (98.3% coverage; 135 clips were re-submitted or re-judged) → **112** flagged clips removed (81 unrelated / 14 duplicate / 13 unavailable / 4 official) plus **3** frame issues → **2,048** clips enter the splits: all-tier train **1,679** / test **369**; target tier train **1,049** / test **232**; both splits share the same **112** out-of-scope clips (`oos`, never trained or evaluated).

**Label audit (round 2).** All **249** mixed-labelled candidates were targeted: 52 were human-reviewed (all 44 test candidates + 8 train), 19 of them flipped to a single-valence class; the remaining 197 were adjudicated by an independent model reviewer (`claude-opus-5-5`) against the same rubric and 9 more were flipped, for **28 flips** (test 44 mixed → **28**). The audited labels are `gold v2`; the pre-audit labels are kept as `gold v1` in `data/splits/*_preaudit.jsonl` and in `data/splits/target_*.jsonl` under `gold_v1`.

### 2.2 Size and class distribution (audited gold v2 for target tier; round-1 labels for all-tier)

| Tier | split | positive | neutral | mixed | negative | Total |
|---|---|---:|---:|---:|---:|---:|
| Target (audited) | train | 536 | 236 | 193 | 84 | 1,049 |
| Target (audited) | test | 126 | 55 | 28 | 23 | 232 |
| All-tier (round-1) | train | 833 | 404 | 292 | 150 | 1,679 |
| All-tier (round-1) | test | 184 | 89 | 63 | 33 | 369 |

The negative class is only 8.0% of target-train (84/1,049) and 9.9% of target-test (23/232); we therefore report macro-F1 and UAR alongside accuracy.

### 2.3 Data files

- `data/clips.csv` — metadata for 2,201 clips (clip_id / Douyin link / game / likes / publish year / tier / flag)
- `data/splits/` — `target_train.jsonl` / `target_test.jsonl` (audited gold v2: `target` = gold v2, `meta.stance` = pre-audit round-1 label), `target_train_preaudit.jsonl` / `target_test_preaudit.jsonl` (pre-audit gold v1 snapshots), plus all-tier and out-of-scope splits
- `data/comments/` — comment-level reaction annotations
- `data/blind_ids.txt`, `data/flags.tsv`, `data/incremental_manifest*.jsonl` — blind-overlap list, flags, crawl increments
- `configs/codebook_v2.json` — A/T codebook definitions (42 A codes, 11 T triggers + T99) with expected-stance priors

## 3. Results (test = 232 target-tier clips, audited gold v2)

### 3.1 Main results of both arms + post-training (paper Tables 1 and 5)

| System | Protocol (frames) | Acc | Macro-F1 | Mixed F1 | Mixed recall | Neg recall |
|---|---|---:|---:|---:|---:|---:|
| A0 zero-shot prompt | 8 | 0.5345 | 0.4627 | 0.273 | 0.321 | 0.609 |
| A1 + schema | 8 | 0.5431 | 0.4474 | 0.415 | 0.786 | 0.478 |
| A2 + three-shot | 8 | 0.5819 | 0.4911 | 0.468 | 0.643 | 0.609 |
| A3 + error-driven rules | 8 | **0.6681**ᵃ | **0.5423**ᵃ | 0.364 | 0.286 | 0.609 |
| A3-dev (clean 232-clip dev holdout) | 8 | 0.5733 | 0.4557 | — | — | — |
| B0 untuned Qwen3-VL-4B | 8 | 0.4353 | 0.3125 | 0.167 | 0.143 | 0.522 |
| **B1 QLoRA SFT (ours)** | 8 | **0.6336** | 0.4191 | 0.059 | 0.036 | 0.261 |
| B1 SFT | 4 | 0.6121 | 0.4396 | 0.182 | 0.107 | 0.304 |
| RFT self-distillation | 4f-train / 8f-eval | 0.6078 | 0.4375 | 0.182 | 0.143 | 0.217 |
| M1 trace-first + mixed×3 + definition | 4 | 0.5086 | 0.4041 | 0.311 | 0.571 | 0.087 |
| M2 + hard negatives + neg×2 + definition | 4 | 0.5431 | 0.4601 | 0.313 | 0.464 | 0.261 |
| M3 A/T + rationale distillation | 4 | 0.5948 | 0.3635 | 0.000 | 0.000 | 0.174 |
| M4 balanced (mixed×2, neg×2; no definition) | 4 | 0.6078 | 0.4834 | 0.280 | 0.250 | 0.391 |
| M4 (4f-train, 8f-eval) | 4f / 8f | 0.6121 | **0.4966** | 0.344 | 0.393 | 0.348 |
| M5 definition + balance (plain JSON) | 4 | 0.5603 | 0.4471 | 0.273 | 0.321 | 0.217 |
| M5 (4f-train, 8f-eval) | 4f / 8f | 0.5603 | 0.4642 | **0.354** | **0.500** | 0.217 |
| M6 M5 recipe + ASR subtitles | 4 | 0.5345 | 0.4641 | 0.317 | 0.464 | 0.304 |

ᵃ A3's rules were distilled from round-2's error profile on the same 232-clip test set — an in-sample upper bound; A3-dev is the leakage-free reference. Eight-frame *training* of the post-training arms did not fit the 8 GB GPU (854 s/optimizer step at eight frames vs 24–35 s at four, paper §4.6); the 8-frame rows evaluate 4-frame-trained adapters at 8 frames without retraining. The audited labels moved the numbers: on pre-audit labels A0 = 0.4914, A3 = 0.6164, B1@8f = 0.5905, M4@4f = 0.5690.

### 3.2 Zero-shot cloud-model comparison (paper Table 2)

| Model | n | Acc | Macro-F1 | Mixed F1 | Mixed recall | Neg recall |
|---|---:|---:|---:|---:|---:|---:|
| deepseek-v4.1-flash (A0 anchor) | 232 | 0.5345 | 0.4627 | 0.273 | 0.321 | 0.609 |
| glm-5.3-flash | 232 | 0.6034 | 0.4673 | 0.383 | 0.321 | 0.478 |
| gpt-6.2-sol (m) | 232 | 0.4914 | 0.4291 | 0.267 | 0.429 | 0.478 |
| gpt-6.3-astra (m) | 232 | 0.5603 | 0.4829 | 0.277 | 0.321 | 0.565 |
| gpt-6-luna | 232 | 0.4784 | 0.3898 | 0.229 | 0.286 | 0.391 |
| kimi-k3.1-pro | 232 | 0.4741 | 0.4001 | 0.240 | 0.321 | 0.696 |
| gemini-4-neon (m) | 232 | 0.4914 | 0.4133 | 0.157 | 0.143 | 0.696 |
| hy4-flash | 232 | 0.4353 | 0.4078 | 0.286 | 0.607 | 0.565 |
| claude-opus-5-5 (m)† | 178 | 0.5562 | 0.4997 | 0.381 | 0.522 | 0.611 |
| minimax-m4† | 224 | 0.4375 | 0.3802 | 0.255 | 0.520 | 0.391 |
| gemini-4-argon† | 123 | 0.6016 | 0.4848 | 0.286 | 0.250 | 0.455 |

† Endpoint-limited rows: `minimax-m4` was empty on 8 of 232 requests, `claude-opus-5-5` on 54 (and emitted flat or inverted intensity values), and `gemini-4-argon` on 109 (quota); their rows are computed on valid predictions only (n shown; scoring empties as errors gives 0.4224 / 0.4267 / 0.3190). `gemini-4-neon` was empty on 12 requests in the first pass; a budget-raising retry (max_tokens 1600–3200) recovered all 12, so its row uses all 232 items. (m) = served through a second gateway under the same prompt with larger output budgets. The eight fully covered rows (n = 232) are the only fair cross-model reading. GLM-5.3-Flash leads accuracy (0.6034); GPT-6.3-Astra has the best macro-F1 among fully covered rows (0.4829); both exceed the A0 anchor on accuracy and macro-F1, but both trail B1@8f (0.6336) on accuracy, and no cloud system approaches A3 (0.6681 in-sample; 0.5733 clean dev).

### 3.3 Task B comment reaction (paper Table 4 — negative result)

| System | JS divergence (nats) ↓ | dominant-mood accuracy |
|---|---:|---:|
| Audience-prior null (train prior) | 0.0433 | 0.5609 |
| Stance-conditioned copy (train means) | 0.0427 | 0.5609 |
| Ours (B1) | 0.0531 | 0.570 |

The fine-tuned comment head does not beat the corpus prior — the comment distribution is dominated by the platform-wide prior (clip–comment stance correlation only r = 0.123). The two baselines are fitted on the train split and applied to the test split. Task B is therefore presented as an auxiliary head, not as a main claim.

### 3.4 Post-training follow-ups and the 8-frame transfer (paper Table 5)

One structure-aware recipe, four directions: (i) **balance** (M1 → M2 → M4) moves mixed and negative recall at a cost in accuracy; (ii) **definitions** on a balanced plain-JSON recipe (M5) do not help; (iii) **A/T-rationale distillation** without balancing (M3) collapses mixed recall to 0; (iv) **inputs** (M6: eight time-aligned ASR subtitle segments + audio features) buy mixed recall (+14.3 points over M5) at a cost of 7.3 accuracy points; and (v) **frame count at evaluation** is a lever on the same adapter (M4 4f→8f: +1.3 macro-F1, +14.3 mixed-recall points; M5 4f→8f: mixed recall 0.321 → 0.500). The 8-frame training cell remains untested on this hardware (paper §4.6).

### 3.5 Long-tail check (paper Table 10; 300 stratified clips, legacy labels, not audited)

| Arm | n | Acc | Macro-F1 | Mixed F1 |
|---|---:|---:|---:|---:|
| B1 (4f, plain SFT) | 300 | 0.5233 | 0.4100 | 0.069 |
| M4 (4f, balanced) | 300 | 0.5567 | 0.4614 | 0.248 |
| M4 (4f-train → 8f-eval) | 300 | **0.5767** | **0.4744** | 0.344 |
| B1 (8f, plain SFT) | 300 | 0.5300 | 0.4146 | 0.081 |
| deepseek-v4.1-flash A0 zero-shot (8f, cloud) | 299 | 0.4849 | 0.4587 | 0.448 |
| deepseek-v4.1-flash A1 + schema (8f) | 300 | 0.6467 | 0.5234 | 0.608 |
| deepseek-v4.1-flash A2 + 3-shot (8f) | 300 | **0.6500** | **0.6001** | 0.554 |
| deepseek-v4.1-flash A3 + rules (8f) | 300 | 0.5867 | 0.5371 | 0.195 |

The long-tail set is the 920-clip remainder of the crawl pool (same eight titles; not out-of-distribution in the domain sense, never audited). The 300-clip subset is stratified by legacy clip-level label (145 positive / 111 mixed / 27 neutral / 17 negative), seed 20261217; only stance is scored (no trace / mixed_type / intensity target). The ordering survives: M4 > B1 on every metric and 8-frame transfer adds again; the prompt ladder transfers too (A0 → A2 +16.5 accuracy), while A3's rules trade mixed recall for precision on legacy labels that still over-call mixed (paper §5.2–5.4). Cloud ladder: A2 (3-shot) is the best cloud rung (0.6500 / 0.6001); A3's rules trade mixed recall for negative recall on legacy labels.

### 3.6 Annotation reliability (paper §3.3, Table 6)

No human–human inter-annotator agreement is reported (human traces were not re-annotated; 23 clips carry a stance/trace conflict). The reported reliability is **human–machine agreement on the 52 audited mixed candidates**: round-1 gold 33/52 (63.5%), DeepSeek-V4.1-flash 31/52 (59.6%), Gemini-4-Hydrogen 34/52 (65.4%), Opus auto-review 12/19 (63.2%); on the test-44 subset: 28/44, 26/44, 29/44, 8/14. By disagreement group, machine consensus is reliable (all three agree: 11/11 human confirmed; when DS and H agree against old gold: 18 clips, human sided with the machines 11/18); three-way disagreements are genuinely hard (DS 0/4, H 2/4, adjudicator 2/4). The audit reduced test mixed from 19.0% to 12.1% and left the remaining mixed clips with a verifiable trace structure.

## 4. Codebook: two-layer AT codebook v2

- **A codes (42 codes across 7 groups)**: A1 narrative / A2 gameplay & skill / A3 entertainment & remix (variety-style edits, memes, recut) / A4 vlog & personal / A5 showcase & commercial (version trailers, events, shops) / A6 information & community (guides, announcements, community) / A7 fallback.
- **T codes (11 emotional triggers + T99)**: T01 nostalgia / T02 contrast & twist / T03 empathy / T04 catharsis / T05 humour / T06 anger & controversy / T07 suspense / T08 healing & aesthetics / T09 passion / T10 tension / T99 none. Each T code carries an expected-stance prior used as a diagnostic (T02 → mixed).
- **Source**: A/T codes and a short rationale were assigned by a vision–language teacher (`gemini-4-argon` on 4 frames, grounded in the codebook definitions) for all **1,049** training clips. They are **teacher-assigned features, not human labels**, and are not scored as a prediction head; they enter M3/M4 only as the semantic scaffolding of rationale targets.
- Human-audited source: [configs/codebook_v2_proposal.md](configs/codebook_v2_proposal.md) (the annotation booth embeds the same file); structure: [configs/codebook_v2.json](configs/codebook_v2.json).
- Round-1 legacy codebook (20 P codes / 96 R codes, 1,429 labels) is deprecated; this repository ships only the final v2 codebook.

## 5. Repository layout

| Directory | Content |
|---|---|
| `data/` | clip metadata, comment annotations, reproduction splits (`splits/`: audited gold v2 + pre-audit snapshots), blind lists, flags |
| `configs/` | codebook v2 (JSON + proposal), legacy-code map, game roster, balance plan |
| `docs/` | workflow manual, annotation manual, annotation booth (index/blind/progress/eval/eval-mixed/previewroom), sync docs |
| `scripts/` | scraping, frame extraction, annotation-page generation, label merging, Google-Sheets sync (.gs / sync_server.py) |
| `src/` | MERBench-aligned metric implementations (macro-F1 / UAR / ordinal MAE / Spearman / ECE / JS) |
| `train/` | reproducible training/evaluation pipeline (frame extraction, dataset building, QLoRA training, local & cloud evaluation, prompt ladder) — weights are not distributed |
| `cloud/` | Preview Room cloud inference proxy (Cloudflare Worker + Node local fallback; API key server-side; see `cloud/README.md`) |

## 6. Quick start

1. **Browse the annotation booth**: open [GitHub Pages](https://banford74.github.io/Gameclip-SNA/); or `python -m http.server` locally and open `docs/index.html` (blind labelling: `docs/blind.html`; progress: `docs/progress.html`; mixed audit page: `docs/eval-mixed.html`).
2. **Get the data**: `git clone` this repository; the splits ship in `data/splits/*.jsonl` (no extra download; `target_*.jsonl` are audited gold v2, `*_preaudit.jsonl` are gold v1 snapshots).
3. **Reproduce the metrics**: `src/metrics.py` is a pure-numpy implementation that computes every metric of paper §4.2 from arbitrary predictions.
4. **Reproduce training/evaluation**: paper §4.1/§4.5 give the configurations (4-bit NF4 QLoRA, 8 GB VRAM budget: load 2.91 GB / inference 5.66 GB / training peak 7.93 GB; 4-frame arms 24–35 s/step; B1 2 epochs ≈ 6.6 h). Code is in `train/` (see `train/README.md`); default paths follow the paper's local layout and can be overridden. The A arm needs an OpenAI-compatible MLLM gateway key. Base and LoRA weights are not distributed, but the code fully reproduces them.
5. **Preview Room**: static page `docs/previewroom.html`; live inference uses the Worker in `cloud/` — deployment and key steps are in [cloud/README.md](cloud/README.md).

## 7. Doc index

| Document | Description |
|---|---|
| [docs/WORKFLOW.md](docs/WORKFLOW.md) | Full workflow manual: selection → download → frame extraction → annotation → frame directories → evaluation |
| [docs/ANNOTATION-MANUAL.md](docs/ANNOTATION-MANUAL.md) | Annotation manual (round-2 AT version) |
| [docs/DOUYIN-DOWNLOAD-PLAYBOOK.md](docs/DOUYIN-DOWNLOAD-PLAYBOOK.md) | Douyin download playbook (direct/preview links, mobile download) |
| [scripts/SYNC.md](scripts/SYNC.md) | Label round-trip to Google Sheets |
| [cloud/README.md](cloud/README.md) | Preview Room cloud proxy (Worker + local Node fallback, DeepSeek upstream, key handling) |

## 8. Mapping to the paper (v0.14)

| Repository | Paper v0.14 |
|---|---|
| Data collection & splits §2.1–2.2 | §3.1–3.2, Tables 1–2 |
| Label audit & annotation protocol §2.1, §3.6 | §3.3, Table 6 |
| Codebook A/T §4 | §3.3, Appendix A |
| Main results §3.1 | §4.1, §4.3, Table 1 |
| Cloud-model comparison §3.2 | §4.1, Table 2 |
| Task B §3.3 | §4.4, Table 4 |
| Post-training §3.4 | §4.5, Table 5; protocol matrix Table 7 |
| Long-tail check §3.5 | §5.4, Table 10 |
| Audit effect on numbers §3.6 | §5.2–5.3 |

> The paper is a course submission (local docx/pdf); this repository maintains the data, annotation artifacts and evaluation metrics only, and does not publish paper drafts.

## 9. Summary (English)

**Gameclip-SNA** — game short-video emotion annotation and benchmarking on Douyin. 2,201 game clips from 8 long-running games; 4 annotators produced 2,304 submissions → 2,163 unique annotated clips (latest-wins dedup); a two-round audit of all 249 mixed candidates (52 human-reviewed) flipped 28 labels (test mixed 44 → 28).

- **Splits**: all-tier train/test **1,679 / 369**; target tier **1,049 / 232**; both share a 112-clip out-of-scope set. Audited test labels: 126 positive / 23 negative / 55 neutral / 28 mixed.
- **Labels**: stance (4-way, mixed = structural), intensity 1–5, 8-point per-frame emotion trajectory, comment-valence simplex (auxiliary), A/T codes (42 A = content form + 11 T = emotion trigger; teacher features).
- **A arm** (prompt-level adaptation, training-free): deepseek-v4.1-flash ladder zero-shot → schema → 3-shot → error-driven rules; audited test acc 0.5345 → 0.6681 (A3 in-sample upper bound; clean 232-clip dev 0.5733).
- **B arm** (ours): Qwen3-VL-4B, 4-bit NF4 QLoRA on one 8 GB GPU; test acc 0.4353 (B0) → **0.6336** (B1, 8 frames), macro-F1 0.3125 → 0.4191; trajectory MAE 0.201 against teacher targets.
- **Post-training**: balanced 4-frame recipe M4 (macro-F1 0.4834) and its 8-frame transfer (0.4966) are the best post-training results; ASR subtitles (M6) buy mixed recall at an accuracy cost; prompt-level definitions (M5) and unbalanced A/T-rationale distillation (M3) do not help.
- **Task B (comment reaction)**: negative result — the comment head does not beat a train-fitted corpus-prior baseline (JS 0.0531 vs 0.0433); clip–comment stance correlation only r = 0.123.
- **Long-tail check**: on 300 stratified clips with legacy labels, M4 > B1 and 8-frame transfer adds again; the prompt ladder transfers too.
- **Reliability**: human–machine agreement 63.5–65.4% on the 52 audited mixed candidates; no human–human IAA is reported.

**Demo**: [Preview Room](https://banford74.github.io/Gameclip-SNA/previewroom.html) — one page, bilingual (top-right zh/en switch). Two ways in: (1) drop in a short video for a live audience-reaction pre-check (4-way mood, intensity, 8-point trajectory, actionable suggestions; frames are extracted in the browser and only frames go to a server-side proxy — API keys never reach the browser); (2) play the 20-sample case quiz from the offline evaluation: guess the stance first, then compare human labels, the cloud model and the local Qwen3-VL model.

**Repo**: `data/` clips, comment annotations and reproduction splits; `configs/` codebooks; `docs/` workflow, annotation manual, labeling UI pages; `scripts/` scraping/frame-extraction/merge/sync; `src/` MERBench-aligned metrics (numpy); `train/` reproducible training/evaluation pipeline (weights not distributed); `cloud/` Preview Room proxy.

**Quick start**: clone; open `docs/index.html` via a local `python -m http.server`; splits are in `data/splits/`; reproduce metrics with `src/metrics.py`; training code is in `train/`. Paper: *Structural Ambivalence* v0.14 (kept local, not in this repo).

**AI collaboration**: see [docs/AI-COLLABORATION.md](docs/AI-COLLABORATION.md).

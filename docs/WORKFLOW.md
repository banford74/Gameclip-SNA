# Gameclip-SNA Complete Data and Training Workflow

This document is the full-chain operations manual for the whole project: "from Douyin scraping → cleaning and tiering → human annotation → dataset construction → QLoRA fine-tuning → evaluation → release".
Each stage is organized as **stage → concrete commands → products → verification**, and all commands correspond to scripts that actually exist in the workspace/repo (2026-12 version).
Parameters follow the script source; when unsure, consult the script rather than guessing.

Related documents:
- Annotation manual: [ANNOTATION-MANUAL.md](ANNOTATION-MANUAL.md)
- Codebook v2 (AT two-layer codes, enabled from round two): [codebook_v2_proposal.md](../configs/codebook_v2_proposal.md), [codebook_v2.json](../configs/codebook_v2.json);
  Round-one P/R archive: [PR-LABEL-SYSTEM.md](PR-LABEL-SYSTEM.md), [CODEBOOK-EVOLUTION.md](CODEBOOK-EVOLUTION.md)
- Douyin download details: [DOUYIN-DOWNLOAD-PLAYBOOK.md](DOUYIN-DOWNLOAD-PLAYBOOK.md)
- Online annotation entry: <https://banford74.github.io/Gameclip-SNA/>

## 0. Directory conventions and overview

| Location | Role | Committed to repo |
| --- | --- | --- |
| `Gameclip-SNA/` | repo copy (`src/` AI pre-labeling, `scripts/` annotation system, `data/` tables, `docs/` pages, `portfolio/` job-application slice) | yes |
| `train/` | frame extraction, dataset construction, QLoRA training, local evaluation | no (workspace; weights/data are large) |
| `_probe/` | one-off scripts for scraping, cleaning, tiering, pushing, etc. | no |
| `_push/<date>_<topic>/` | push staging area; the relative paths inside the directory **are** repo paths | no |
| `D:/ua_data/` | raw data (metadata, preview videos, frames, models) | no, never committed |

Unless otherwise stated, the following commands are executed in the **workspace root** (the parent of `Gameclip-SNA/`). Python uniformly uses the training environment
`D:\envs\vlm\Scripts\python.exe` (see stage 4), or activate that venv first.

Pipeline overview:

```
Douyin feed API ──► D:/ua_data/feed_meta_board.jsonl ─┐
                                                      ├─► reselect_target.py ─► Gameclip-SNA/data/clips.csv (2201)
clips.csv + codebook.json ──► make_annotator.py ──► docs/index.html ──► 4-person annotation ──► Google Sheet
                                                                             │
                                                         _sheet_latest.csv ◄─┘
                                                                 │
                   make_gold.py ──► gold.csv / preds.csv        │
                                                                 ▼
D:/ua_data/previews/*.mp4 ──► extract_frames.py ──► D:/ua_data/frames_v2 ──► build_dataset.py
                   ──► train/dataset/{train,test,oos}.jsonl ──► train_qlora.py ──► merge_lora.py
                   ──► eval_local.py ──► train/report/eval/metrics.json
                                                                 │
                   _probe/gh_add_files.js ──► GitHub Pages (banford74.github.io/Gameclip-SNA)
```

Current scale (2026-12-05):

| Metric | Value |
| --- | --- |
| Total entries `data/clips.csv` | 2201 |
| Target set (year 2026 and feed likes ≥1000) | 1319 |
| Long tail (likes <1000, year 2026) | 729 |
| Out of scope (not 2026 / irrelevant / official / duplicate / video missing) | 153 |
| Number of annotators | 4 (`?a=1..4` division of labor) |
| Recovered annotations (round one, as of 12-04) | 2304 entries (covering 2163 clips); round-two 90-item 4-person overlap evaluation in progress |
| Dataset split (full `train/dataset`) | train 1679 / test 369 / oos 112 (traj 96.7% / comment 81.0%) |
| Dataset split (target set `train/dataset_target`, used for B-arm training/evaluation) | train 1049 / test 232 / oos 112 (traj 100% / comment 99.7%) |

---

## A. Data scraping and cleaning

### A1. Douyin video metadata scraping

```bash
python _probe/fetch_meta_board.py            # only fill missing ids, resumable repeatedly
python _probe/fetch_meta_board.py --all      # full re-scrape
python _probe/fetch_meta_board.py --workers 4
```

- Data source: aweme feed API
  `https://aweme.snssdk.com/aweme/v1/feed/?aweme_id=<aweme_id>&aid=1128&version_code=290100&device_platform=android&os_version=13`
- Requests must carry an Android/browser UA (the script has built in
  `com.ss.android.ugc.aweme/290100 (Linux; U; Android 13; zh_CN)` and a Referer), otherwise some endpoints return 403 directly.
- **Biggest pitfall (must be written into the code)**: when the queried `aweme_id` does not exist, the API does not error and HTTP still returns 200, but instead returns
  6~7 **other people's recommended videos**. So you must verify that the returned list contains the entry with `aweme_id == <queried id>` before taking fields, otherwise record it as a miss:

  ```python
  hit = next((x for x in j["aweme_list"] if str(x["aweme_id"]) == str(aid)), None)
  ```

- **Only trust the `digg_count` of this feed API for likes**. Early scraping truncated "3.2 wan" (32k) into 3, so the likes/like counts in
  `D:/ua_data/results/*/v.json` and `progress.jsonl` are **untrustworthy** and cannot be used for tiering.

Products:
- `D:/ua_data/feed_meta_board.jsonl`: one entry per line, fields `aweme_id / create_time / duration_ms / digg / comment / share / collect / desc / author`
- `D:/ua_data/feed_meta_board_miss.txt`: ids confirmed unobtainable

Verification: `feed_meta_board.jsonl` line count ≈ expected id count; the number of ids in the `miss` file is exactly the gap; randomly take 3 entries and manually check likes and dates with
`https://www.douyin.com/video/<id>`.

### A2. Publish-time completion (`aweme_id >> 32`)

The high 32 bits of a Douyin `aweme_id` are exactly the publish Unix seconds: `publish_time = int(aweme_id) >> 32`.
Use this to fill in dates for entries without metadata (day-level precision is enough). Already validated on 2288 entries: the date restored from the id and the date of the feed-returned
`create_time` have a **median same-day difference of 0 days** (max 5 days, from time zones/crossing days), so it can serve as the fallback convention.

```python
from datetime import datetime, timezone, timedelta
ts = int("7xxx") >> 32
print(datetime.fromtimestamp(ts, tz=timezone(timedelta(hours=8))))
```

### A3. Tiering convention (target set / long tail / out of scope)

`_probe/reselect_target.py` recomputes the tiers per the unified convention and writes back to `clips.csv` (row order unchanged):

```bash
python _probe/reselect_target.py                 # dry-run, only prints statistics
python _probe/reselect_target.py --floor 1000    # custom likes threshold (default 1000)
python _probe/reselect_target.py --apply         # actually write back to clips.csv
```

Convention:
- **Target set**: publish time in 2026 and feed likes ≥ `--floor` (default 1000)
- **Long tail**: 2026 entries with likes < 1000 (games such as Justice Mobile are downgraded as a whole)
- **Out of scope**: not in 2026, irrelevant content, official accounts, duplicates, video missing

Date priority: `board.create_time` (+8h converted to Beijing time) → cross feed's `publish_date` → `aweme_id >> 32`.
Likes priority: board `digg` → manifest `likes` → `results/<id>/v.json` (fallback only, see A1's trustworthiness note).

Products: the rewritten `Gameclip-SNA/data/clips.csv`; downgraded entries have `review_status = deprioritized`,
and `notes` states the reason (`downgraded: not 2026 (date)` / `downgraded: long tail (likes N < 1000, 2026)` / long videos over 60s retained).

Verification: after recomputation it should be **2201 = target 1319 + long tail 729 + out of scope 153** (`portfolio/eval/tiers.py::tier_of`
gives the same convention and can be used for assertions).

### A4. Data quality flags

`_probe/flags_v2.py` performs the last health check before persisting:

```bash
python _probe/flags_v2.py                # dry-run report
python _probe/flags_v2.py --apply        # write back the flag column of clips.csv
python _probe/flags_v2.py --no-network   # use only local cache, do not re-probe whether videos still exist
```

Flag types (written into `data/flags.tsv` and the `flag` column of `clips.csv`):

| flag | Meaning |
| --- | --- |
| `unrelated` | unrelated to game content (lifestyle streams, irrelevant reposts, etc.) |
| `official` | official account/official material |
| `duplicate` | the same content published repeatedly (deduplicated by desc + author) |
| `missing` | video no longer exists/deleted |
| `novideo` | no usable video file, cannot extract frames |

- Humans may edit `Gameclip-SNA/data/flags.tsv` (`clip_id \t flag \t game \t note`) and then rerun `--apply`;
  the script preserves human judgments and only adds new entries.
- Early on, a batch of entries whose "videos actually still exist" were misjudged as `missing`; `flags_v2` re-reviewed 46 entries and handled them leniently;
  `--no-network` skips multi-round probing and avoids misjudgments caused by network jitter.

Products: `Gameclip-SNA/data/flags.tsv`, `Gameclip-SNA/data/clips.csv` (`flag` column).
Verification: `flags.tsv` line count = number of entries with a non-empty flag; currently 2117 rows in `clips.csv` have an empty flag.

---

## B. Online annotation system

### B1. Generate the annotation page (4-person division)

```bash
python Gameclip-SNA/scripts/make_annotator.py
```

- Reads `Gameclip-SNA/data/clips.csv` + `portfolio/src/codebook.json` and generates `Gameclip-SNA/docs/index.html`.
- Division `assign(rows, n=4)`: stratified round-robin by `(game, is_hard)`; within each stratum sorted by `clip_id` and then assigned one by one to the annotator with the
  **fewest current tasks**, so row order is stable and the result reproducible (currently about 551/550/550/550).
  `is_hard` = `review_status == pending_analysis` or missing P code or confidence < 0.6.
- The page stores progress in `localStorage` keyed by `clip_id`, and supports CSV import/export to resume annotation; the 4 division links are `?a=1`, `?a=2`, `?a=3`, `?a=4`.
- Common parameters: `--ids <file>` (annotate only the given id list), `--out <path>`, `--banner <text>`, `--blind`, `--shared`.

Products: `Gameclip-SNA/docs/index.html` (about 1.4MB, containing all clip data and image links).
Verification: open `docs/index.html?a=1` in a browser; the top shows the annotator number and the total number of items matches the division; progress is still there after refreshing.

### B2. Blind annotation overlap round (for computing κ)

`docs/blind.html` is the blind annotation page: **it does not show AI pre-labels**; 4 people annotate the same 30 items, used to compute robot-human and human-human agreement.

```bash
python Gameclip-SNA/scripts/pick_blind_overlap.py --n 30 --seed 20261128 --out Gameclip-SNA/data/blind_ids.txt
python Gameclip-SNA/scripts/make_annotator.py --blind --shared \
  --ids Gameclip-SNA/data/blind_ids.txt \
  --banner "Blind annotation round (30 items, 4-person overlap): this page does not show AI pre-labels; please judge independently per the annotation manual" \
  --out Gameclip-SNA/docs/blind.html
```

- Sampling pool: 2026 target set, `review_status=pending`, has a preview video, duration ≥6s, not yet annotated; sample 30 items proportional to game.
- `--blind` wipes the stance/P/R/conf pre-labels from the page; `--shared` makes all 4 `?a=` enter the same shared pool (i.e. all 4 annotate the same batch).
- Currently `data/blind_ids.txt` has 30 ids.

Products: `Gameclip-SNA/docs/blind.html`, `Gameclip-SNA/data/blind_ids.txt`.
Verification: `blind.html?a=1` and `blind.html?a=4` show exactly the same 30 items, and no AI pre-label fields are visible on the page.

### B3. Annotation return and export

- The annotation page has a built-in sync endpoint (Google Apps Script Web App); during annotation it auto-POSTs to the `labels` table with a 1.2s debounce;
  when offline it saves to localStorage and uploads after recovery. Endpoint connectivity check:
  `python Gameclip-SNA/scripts/test_sync_endpoint.py <exec URL>` (should return `{"ok": true, ...}`).
- The progress page `docs/progress.html` can directly read statistics via `?data=<exec URL>?format=csv`.
- Without external network/for end-to-end debugging, use the local `python Gameclip-SNA/scripts/sync_server.py`.
- Periodically export from Google Sheet "File → Download → CSV", name it `portfolio/eval/_sheet_<date>.csv`,
  and copy one as `portfolio/eval/_sheet_latest.csv` (downstream scripts read `_sheet_latest.csv` by default).
- Agreement analysis: `python portfolio/eval/agreement.py` (by default takes the lexicographically last `_sheet_*.csv`;
  an explicit path may also be passed). Output: valid annotation count after dedup, number of covered entries, per-annotator distribution by game, blind-annotation recovery status,
  pairwise Cohen κ / Fleiss κ, code Jaccard (round-one P codes / round-two A codes), absolute intensity difference, pairwise confusion matrix.

Products: `portfolio/eval/_sheet_latest.csv` (as of 2026-12-04, 2304 rows in total covering 2163 clips; annotators 1/2/3/4 have
539/548/663/554 entries respectively), `portfolio/eval/agreement_report.md`; round-two overlap annotation (AT codebook) recovered into `portfolio/eval/_r2_live.csv`.
Verification: the `_sheet_latest.csv` line count keeps growing; `agreement.py` can report κ when blind annotations from ≥2 people are recovered (when blind annotations are not fully recovered, the
header explicitly notes "insufficient samples"); the historical snapshot `agreement_report.md` is for reference only and not the latest conclusion.

---

## C. Annotation data cleaning and dataset construction

### C1. Annotation → gold/preds

```bash
python portfolio/eval/make_gold.py \
  --labels portfolio/eval/_sheet_latest.csv \
  --clips Gameclip-SNA/data/clips.csv
```

- Drop `test` / `probe` / `e2e` rows and invalid stances;
- When the same entry has multiple/multiple-time annotations, take the latest (by `annotated_at`);
- `gold.csv` (human gold): `clip_id, stance, p_codes, r_codes, annotator, annotated_at`
- `preds.csv` (AI pre-label): from `content_label / pr_p / pr_r / pr_conf` in `clips.csv`

Products: `portfolio/eval/gold.csv`, `portfolio/eval/preds.csv`.
Verification: both files have the same line count; all `stance` values in `gold.csv` belong to
`positive/negative/neutral/mixed`, round-one P/R codes match `^[PR]\d{3}$`; the round-two CSV (`_r2_live.csv`) keeps the column names
`p_codes/r_codes` but the contents are A codes (`^A\d{3}$`) / T codes (`^T\d{2}$`), plus `mixed_type / trace_points / irony_guess` columns.

### C2. Frame extraction

```bash
python train/extract_frames.py                 # incremental: extract only what is missing
python train/extract_frames.py --n 8 --workers 6
python train/extract_frames.py --only-new      # process only those never extracted
python train/extract_frames.py --redo-sparse 4 # re-extract those with too few frames
python train/extract_frames.py --limit 20      # small-batch trial run
```

- Input: `D:/ua_data/previews/<clip_id>.mp4|.mov` (original videos have been cleaned up; only previews remain);
- Use `ffprobe` to read the **real duration**; do not trust file size/preview names — preview mp4s are often truncated, and extracting 8 frames directly yields blank frames;
- `ffmpeg` frame extraction: `fps = min(n/real duration, 30)`, scale the long side to 768 (short side -2 keeps the ratio),
  output `D:/ua_data/frames_v2/<clip_id>/f_01.jpg ...`; on extraction failure fall back to a single frame `select=eq(n,5)`.

Products: `D:/ua_data/frames_v2/<clip_id>/` (8 frames by default, currently averaging 7.66 frames/item).
Verification: randomly take 10 directories with `Get-ChildItem -File | Measure-Object`; frame count should be 8;
open the first/last frames to confirm they are not black/frozen.

### C3. Dataset construction

```bash
python train/build_dataset.py
python train/build_dataset.py --test-ratio 0.18 --seed 20261202 --n-frames 8
```

Rules (`train/build_dataset.py` + `train/common.py`):
1. Read `portfolio/eval/_sheet_latest.csv`; **error out immediately if it does not exist** (prompting to export annotations first);
2. Drop test/probe/e2e rows; for the same entry take the latest by `annotated_at`, older values are used to fill gaps;
3. `stance` is required and must be valid (one of the 4 classes), otherwise dropped;
4. Code regex validation: round-one P/R `^[PR]\d{3}$`, round-two A `^A\d{3}$` / T `^T\d{2}$`;
5. If `flag` hits `unrelated / missing / novideo / duplicate / official` → goes into `oos.jsonl` (out-of-scope, does not participate in training/testing);
6. Entries without frames are dropped;
7. Frame-level MD5 deduplication (MD5 of the first 65536 bytes of each frame, keyed by `game + hash`), to avoid the same video from different publishers leaking into train/test;
8. Stratified split by `(game, stance)`, test set ratio 18% (guarantee at least 1 item when the stratum is too small; only split when the stratum has ≥4).

Products: `train/dataset/train.jsonl`, `test.jsonl`, `oos.jsonl` + `stats.json`.
Current values (full `train/dataset`): **train 1679 / test 369 / oos 112**; train stance distribution positive 833 /
neutral 404 / mixed 292 / negative 150; average 7.65 frames; traj 96.7% / comment 81.0%; drop reasons: irrelevant content 81,
video missing 13, duplicate video 14, official content 4, no frames extracted 1, duplicate frames 2.

Target-set subset (**the actual B-arm training/evaluation convention**): `train/dataset_target` = **train 1049 / test 232 / oos 112**
(build: `--tiers target --out train/dataset_target`, dropping 767 non-target items); train stance distribution positive 526 /
neutral 235 / mixed 205 / negative 83; average 7.61 frames; traj 100% / comment 99.7%. All A/B arm metrics
(README "Current Results", docs/REPORT-DRAFT.md §7) are based on this test=232 set.

Verification:
```bash
(Get-Content train\dataset\train.jsonl | Measure-Object -Line).Lines          # 1679
(Get-Content train\dataset\test.jsonl  | Measure-Object -Line).Lines          # 369
(Get-Content train\dataset\oos.jsonl   | Measure-Object -Line).Lines          # 112
(Get-Content train\dataset_target\train.jsonl | Measure-Object -Line).Lines   # 1049
(Get-Content train\dataset_target\test.jsonl  | Measure-Object -Line).Lines   # 232
```
Also check that `n_train/n_test/n_oos` in `stats.json` match the line counts, and that each class in `test_by_stance` is ≥1.

---

## D. Local training (QLoRA)

### D1. Environment

- Python 3.11 venv: `D:\envs\vlm`
- Key versions: `torch 2.11.0+cu128`, `transformers 5.25.0`, `peft 0.22.0`, `bitsandbytes 0.50.2`
- Base model: `Qwen/Qwen3-VL-4B-Instruct`, downloaded to `D:\ua_data\models\Qwen3-VL-4B-Instruct`
- GPU: RTX 4060 Laptop 8GB (a laptop with 8G VRAM can also run 4bit QLoRA)

```bash
D:\envs\vlm\Scripts\python.exe -V
D:\envs\vlm\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### D2. Three pitfalls you must know on Windows

1. **`USE_HUB_KERNELS`**: Qwen3-VL by default tries to pull the liger kernel; on Windows without triton it is directly
   `No module named 'triton'`. You must set `os.environ["USE_HUB_KERNELS"]="NO"`.
   `train/train_qlora.py`, `train/smoke_test.py`, `train/eval_local.py` already have
   `os.environ.setdefault("USE_HUB_KERNELS", "NO")` built in at the top; add it manually when writing your own inference script.
2. **`TrainingArguments` has no `warmup_ratio`**: transformers 5.25 removed this parameter, so only
   `warmup_steps` (default 40 in the script) can be used. Writing `warmup_ratio=` will directly raise `TypeError`.
3. **Missing `torchvision`**: Qwen3VLVideoProcessor depends on torchvision; without it you get `ImportError`.
   `pip install torchvision` — install the cu128 version matching torch.

### D3. Smoke test (get it running before training)

```bash
D:\envs\vlm\Scripts\python.exe train/smoke_test.py
```

Does four things: loads the base model in 4bit (NF4 + double quantization), runs single-sample inference on the first entry of `train/dataset/test.jsonl`,
prints peak VRAM, and prints model output side by side with gold.
Current measurement: 4bit loading VRAM 2.91GB, input 2571 tokens, generation 0.31 s/token.

Verification: printing VRAM and generated text means it passed; if OOM, first lower `--image-max-pixels` or the number of frames.

### D4. Training

```bash
D:\envs\vlm\Scripts\python.exe train/train_qlora.py ^
  --model D:/ua_data/models/Qwen3-VL-4B-Instruct ^
  --data train/dataset/train.jsonl ^
  --out train/ckpt/lora_v1 ^
  --epochs 2 --bs 1 --grad-accum 8 --lr 1e-4 ^
  --max-frames 8 --max-len 4096 ^
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 ^
  --warm-steps 40 --seed 20261202
```

(In PowerShell, replace `^` with `` ` ``, or write the whole line on one line.)

- LoRA is attached only to the language side's `q/k/v/o/gate/up/down_proj` (`visual.*` is not attached); loss is computed only on the assistant segment (the prompt part has
  labels=-100); bf16 + gradient checkpointing; save a checkpoint every 200 steps (keep 2).
- Other common parameters: `--limit N` runs only N items to test, `--max-steps N` limits steps, `--no-4bit` (full precision when VRAM allows).
- Measured (RTX 4060 Laptop 8GB, 8 frames, long side 768): training peak **7.93GB**, about **96s/optimization step** (grad-accum 8),
  **2 epochs ≈ 7.5 hours**. If VRAM is tight, reduce the number of frames or `--max-len`.

Products: `train/ckpt/lora_v1/` (adapter + tokenizer, etc.).
Verification: training log loss keeps decreasing and `checkpoint-200/400/...` appears; `adapter_config.json` has
`r=16, lora_alpha=32`; at the end the directory contains `adapter_model.safetensors`.

### D5. Merge LoRA

```bash
D:\envs\vlm\Scripts\python.exe train/merge_lora.py ^
  --base D:/ua_data/models/Qwen3-VL-4B-Instruct ^
  --adapter train/ckpt/lora_v1 ^
  --out D:/ua_data/models/Qwen3-VL-4B-lora-v1
```

(`--base / --adapter / --out` are all required; if VRAM is insufficient add `--cpu` to merge on CPU.)

Products: merged full weight directory `D:/ua_data/models/Qwen3-VL-4B-lora-v1`.
Verification: `model.safetensors` (or shards) + `config.json` appear in the directory, size ≈ base model size; running one inference with it does not error.

---

## E. Evaluation

### E1. Local quantitative evaluation

```bash
D:\envs\vlm\Scripts\python.exe train/eval_local.py ^
  --model D:/ua_data/models/Qwen3-VL-4B-Instruct ^
  --adapter train/ckpt/lora_v1 --load-4bit ^
  --data train/dataset_target/test.jsonl ^
  --out train/report/eval_b1
```

- You can also evaluate the adapter directly (without merging): `--adapter train/ckpt/lora_v1 --model D:/ua_data/models/Qwen3-VL-4B-Instruct`.
  **The B1 final version used exactly this + `--load-4bit`**: merged bf16 weights (8.28GB) on an 8GB card will WDDM-page to 23min/item,
  while adapter + 4bit is about 22s/item;
- Long test (232 items) in chunks to prevent interruption: `train/run_eval_chunked.ps1 -Model ... -Adapter ... -Load4bit -Chunk 40 -Out train/report/eval_b1`,
  and after running use `train/merge_eval.py` to merge each chunk's `*/predictions.csv` → total `metrics.json` + `predictions.csv`;
- `--limit 20` for a quick check; `--max-new-tokens 256`, `--max-frames 8`, `--image-max-pixels` control cost.
- Metrics: `json_valid_rate` (JSON validity rate), `schema_complete_rate` (field completeness rate),
  `stance_accuracy` / `stance_macro_f1` (with per-class P/R/F1 and confusion matrix),
  intensity MAE / Spearman, trace MAE and turn accuracy, comment distribution JS (final numbers see E3).

Products: `train/report/eval_v1/metrics.json` + `predictions.csv` (per-item prediction vs gold).
Verification: the 6 top-level metrics in `metrics.json` are all present; `json_valid_rate` and `schema_complete_rate` are hard thresholds —
if notably low, first check whether the prompt/codebook drifted rather than continuing to tune parameters.

### E2. Tiered and error analysis

```bash
python portfolio/eval/analyze.py ^
  --gold portfolio/eval/gold.csv ^
  --preds portfolio/eval/preds.csv ^
  --clips Gameclip-SNA/data/clips.csv ^
  --meta D:/ua_data/feed_meta.jsonl ^
  --out portfolio/eval/analysis.md
```

- The tiering convention reuses `portfolio/eval/tiers.py` (`tier_of(row)` returns `target / long_tail / out_of_scope`);
  all metrics must be reported in two columns "target set / long tail", not just totals;
- `analyze.py` outputs: stance confusion, accuracy by game, confidence calibration bins, Top error cases (`--max-errors` controls the count),
  P/R code set micro-F1 (round-one convention; the round-two overlap set switches to A/T codes);
- Human reliability (κ, code Jaccard: round-one P codes / round-two A codes) uses `portfolio/eval/agreement.py`, see B3; for the historical snapshot see `agreement_report.md`.

Products: `portfolio/eval/analysis.md`, `portfolio/eval/agreement_report.md`.
Verification: both reports clearly state the convention (date, sample count, target-set/long-tail columns) and failure-case attribution; numbers must be reproducible in
`metrics.json` / CSV — hand-filling is forbidden.

### E3. Final results (2026-12-05, test = 232 target-set items in `train/dataset_target/test.jsonl`)

A arm (deepseek-v4.1-flash, prompt four iterations, `train/llm_eval.py`):

| System | Acc | Macro-F1 | UAR | Intensity MAE |
| --- | --- | --- | --- | --- |
| A0 zero-shot | 0.4914 | 0.4187 | 0.4427 | 1.1511 |
| A1 +format and dimension constraints | 0.5259 | 0.4118 | 0.4442 | 1.1467 |
| A2 +stratified few-shot | 0.5474 | 0.4444 | 0.4721 | 0.7644 |
| A3 rule version (in-sample upper bound) | 0.6164 | 0.4924 | 0.4934 | 0.6444 |
| A3-dev (rule dev frozen) | 0.5690 | 0.4537 | 0.4536 | 0.6471 |

Multi-model zero-shot (A0 prompt, `train/multi_model_zero.py`): deepseek-v4.1-flash n=232 0.4914;
gpt-6-luna n=232 0.4526; gemini-4-argon n=92 0.5326 (quota interrupted); glm / hy4 / kimi not run due to quota.

B arm (Qwen3-VL-4B + QLoRA, `--adapter --load-4bit` chunked evaluation):

| System | Acc | Macro-F1 | UAR | Intensity MAE | Trace MAE | Turn acc | Comment JS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 QLoRA | 0.5905 (CI 0.526–0.651) | 0.4002 | 0.4101 | 0.6267 | 0.201 (human-human 0.276) | 0.685 | 0.0531 |
| B0 no adapter | 0.3147 | 0.2121 | 0.2063 | 1.8065 | 0.302 | 0.632 | 0.1893 |

- Task B (comment valence, `train/task_b_baselines.py`, baselines fitted on train, evaluated on test): B1 JS 0.0531 / dominant-class acc 0.570, losing to
  Audience-Prior Null (JS 0.0433) — negative results reported honestly;
- Reliability (round-2 overlap complete, 90 clips; headline on annotators 1–2, who labelled all 90): Cohen κ(stance) 0.393; intensity human-human Pearson 0.314 / MAE 1.148 (88 pairs); trajectory human-human MAE 0.276 / r 0.280 (20 pairs);
  mixed_type κ −0.08 (mixed is interpersonally unreliable → motivation for trajectory representation);
- Main error families: mixed→positive 81.8% (36/44), neutral→positive, small errors in the structural head.

Full convention, confidence intervals, and confusion matrices see the paper draft (kept local, not in this repository); metric implementations in
`train/metrics.py` (including `js_divergence`).

---

## F. Release

### F1. Push to GitHub Pages

The `main` branch of repo `banford74/Gameclip-SNA` is the Pages source (<https://banford74.github.io/Gameclip-SNA/>).
The local copy `Gameclip-SNA/` is **not a git repository**; do not `git push` inside it; uniformly use the push script:

```bash
# 1) Put the files to be updated into the staging directory by "repo-relative path"
#    e.g.: _push/20261203_workflow/docs/WORKFLOW.md  →  repo docs/WORKFLOW.md
# 2) Push (the token is in _probe/.gh_token.txt; the script reads it automatically)
node _probe/gh_add_files.js _push/20261203_workflow banford74/Gameclip-SNA "docs: add complete data and training workflow description"
```

- The script uses the GitHub Git Data API: create blob → merge base_tree → commit → update `refs/heads/main`, and on success prints
  `commit: <sha> files: N`;
- **Only push the files you changed**; never bring large files under `data/` or local data up;
- Before updating an existing file (e.g. `README.md`), fetch the online version first and append on top of it, to avoid overwriting others' changes:
  `web_fetch https://raw.githubusercontent.com/banford74/Gameclip-SNA/main/README.md`

Products: the corresponding files in the GitHub repo + Pages site refresh.
Verification: `https://raw.githubusercontent.com/banford74/Gameclip-SNA/main/<path>` returns the new content;
`https://github.com/banford74/Gameclip-SNA/commits/main` shows the corresponding commit.

### F2. Cache issues

- GitHub Pages has CDN caching; after pushing, the page may still be old: **hard refresh** (Ctrl+F5) or append a query string
  `<page>?v=20261203` to bypass;
- `docs/` is about 367MB (`index.html` 1.4MB + `media/` images); the Pages site limit is 1GB, so weigh it before adding media;
- After the annotation page data is updated, remind annotators to reopen the link (the data in an old page is a snapshot from when it was opened).

---

## Appendix 1: Script index

| Script | Purpose | Stage |
| --- | --- | --- |
| `_probe/fetch_meta_board.py` | fetch feed metadata (with aweme_id validation) | A1 |
| `_probe/reselect_target.py` | recompute/write back the tiering convention | A3 |
| `_probe/flags_v2.py` | quality flags flags.tsv / flag column | A4 |
| `Gameclip-SNA/scripts/make_annotator.py` | generate the annotation page (4-person division / blind annotation) | B1 |
| `Gameclip-SNA/scripts/pick_blind_overlap.py` | sample the blind overlap set | B2 |
| `Gameclip-SNA/scripts/test_sync_endpoint.py` | validate the Apps Script endpoint | B3 |
| `Gameclip-SNA/scripts/sync_server.py` | local sync service (fallback) | B3 |
| `portfolio/eval/make_gold.py` | labels+clips → gold/preds | C1 |
| `portfolio/eval/agreement.py` | human-human κ / Jaccard | B3 |
| `train/extract_frames.py` | ffmpeg frame extraction | C2 |
| `train/build_dataset.py` | cleaning, dedup, stratified split | C3 |
| `train/smoke_test.py` | 4bit loading + single-sample inference smoke test | D3 |
| `train/train_qlora.py` | QLoRA training | D4 |
| `train/merge_lora.py` | merge LoRA | D5 |
| `train/eval_local.py` | local evaluation | E1 |
| `train/llm_eval.py` | A-arm LLM (OpenCode-compatible endpoint) prompt iteration evaluation | E3 |
| `train/multi_model_zero.py` | multi-model zero-shot comparison (A0 prompt) | E3 |
| `train/run_eval_chunked.ps1` | local evaluation in chunks (interruption-proof) | E1 |
| `train/merge_eval.py` | merge chunked predictions → total metrics | E1 |
| `train/task_b_baselines.py` | Task B two baselines (Null / Stance-cond) | E3 |
| `train/metrics.py` | metric library (acc/macro-F1/UAR/MAE/JS etc.) | E1/E3 |
| `portfolio/eval/analyze.py` | tiered/error/calibration analysis | E2 |
| `portfolio/eval/tiers.py` | target set/long tail/out-of-scope convention (for import) | A3/E2 |
| `_probe/gh_add_files.js` | push files to GitHub | F1 |

## Appendix 2: Common errors quick reference

| Symptom | Cause | Handling |
| --- | --- | --- |
| likes/content returned by feed do not match | the API fell back to the recommendation stream (HTTP 200) | verify `aweme_id == X`, otherwise record a miss |
| 403 | missing UA / Referer | use the script's built-in Android UA + Referer |
| `No module named 'triton'` | Qwen3-VL pulls the liger kernel | `USE_HUB_KERNELS=NO` |
| `TypeError: warmup_ratio` | transformers 5.25 removed the parameter | use `warmup_steps` instead |
| `ImportError: torchvision` | Qwen3VLVideoProcessor dependency | install the matching torchvision version |
| extracted frames all black/duplicated | the preview video is truncated | read the real duration with ffprobe and compute fps from the real duration |
| training OOM (8GB) | frames/sequence too long | reduce `--max-frames`, lower `--max-len`, keep `--image-max-pixels` |
| merged bf16 inference 23min/item | 8.28GB weights WDDM-paging on an 8GB card | switch evaluation to `--adapter` + `--load-4bit` (about 22s/item) |
| Pages still shows the old page | CDN cache | hard refresh / add `?v=` |
| dataset construction reports "annotation export not found" | missing `_sheet_latest.csv` | first export a CSV from Google Sheet |

## Appendix 3: Reproduction checklist

- [ ] `clips.csv` has 2201 lines, tiers 1319 / 729 / 153 add up
- [ ] the flag column of `flags.tsv` and `clips.csv` are consistent
- [ ] `docs/index.html`, `docs/blind.html` regenerated and pushed
- [ ] `_sheet_latest.csv` exported and `make_gold.py` has no drop warnings
- [ ] `train/dataset/stats.json` matches the line counts of the three jsonl files (full set 1679/369/112; target set `dataset_target` 1049/232/112)
- [ ] `smoke_test.py` VRAM peak reproducible (2.91GB load / 7.93GB training)
- [ ] `metrics.json` + `analysis.md` generated, numbers traceable to CSV
- [ ] after pushing, verify the online content with raw.githubusercontent.com, then hard-refresh Pages

# Local Fine-Tuning Recipe (Qwen3-VL-4B · RTX 4060 Laptop 8G)

Goal: distill the "AI pre-annotation + human calibration" data into a 4B multimodal model that runs locally, replacing API calls;
the deliverables are **reproducible training/eval scripts + a comparison report** (raw AI rubric vs human gold vs post-fine-tuning).

## 0. Hardware and Constraints

| Item | Value | Impact |
|---|---|---|
| GPU | RTX 4060 Laptop **8188 MiB**, driver 616.92 / CUDA 13.4 | 4B + QLoRA (4bit) is trainable; bs can only be 1, so rely on gradient accumulation |
| RAM | 31 GB | frame decoding / data loading is not the bottleneck |
| Disk | 50GB free on C / 141GB free on D | env at `D:\envs\vlm`, frames at `D:\ua_data\frames_v2`, weights at `D:\ua_data\ckpt` |
| Network | connection to download.pytorch.org is flaky (the 2.7GB wheel keeps dropping) | install torch with `--resume-retries` for resumable downloads |
| Power | on battery the discrete GPU is switched off (`nvlddmkm` stops) | **must be plugged in before training**, otherwise `torch.cuda.is_available()` is False |

## 1. Data Flow

```
D:/ua_data/previews/<id>.mp4        preview mp4 (2200 clips, 638MB)
        │  train/extract_frames.py   fixed-rate sampling of 8 frames, long edge 768
        ▼
D:/ua_data/frames_v2/<id>/00.jpg…   done: 2200 dirs / 1639 with 8 frames
        │
Gameclip-SNA/data/clips.csv         2201 rows, with game/format/flag/duration/preview_url
portfolio/eval/_sheet_latest.csv    human annotations (annotator/clip_id/stance/intensity/p_codes/r_codes/evidence/notes)
        │  train/build_dataset.py    cleaning + frame-MD5 dedupe + (game,stance) stratified split
        ▼
train/dataset/{train,test}.jsonl    JSON contract: {stance,intensity,p_codes,r_codes,evidence}
train/dataset/stats.json            split stats (reproducible: seed 20261202)
```

Cleaning rules (`train/build_dataset.py`):
- drop test/probe rows (`test*` / `__probe__` / `e2e`);
- for multiple submissions of the same clip keep the latest by `annotated_at`; old values are used only to fill empty fields;
- rows with `flag` ∈ {unrelated, missing, novideo, duplicate, official} do not enter the training set (official is kept for "official content" negative-example analysis);
- stance must be one of the four classes, P/R codes must match `^[PR]\d{3}$`, otherwise dropped and counted;
- **frame-content MD5 dedupe**: when the same video is indexed under two ids keep only one (avoids train/test leakage);
- stratify by (game, stance); test is 18% by default (`--test-ratio`), **fixed once and never changed**.

Current output (annotation not yet fully complete): train 1129 / test 249 / oos 51; train distribution positive 542 / neutral 280 / mixed 197 / negative 110.

## 2. Training Configuration (8G VRAM measured approach)

- precision: `load_in_4bit` NF4 + double quantization, bf16 compute;
- LoRA attached to the language side only (q/k/v/o/gate/up/down_proj, excluding `visual.*`), r=16 α=32 dropout 0.05;
- sequence: 8 frames × long edge 768 (`max_pixels=512*28*28` per frame) ≈ 2.5k–3.5k vision tokens;
- bs=1 + grad_accum=8 (effective 8), epochs 2, lr 1e-4 cosine, warmup 3%;
- compute loss only on the assistant span (prompt prefix set to -100);
- estimate: ~1130 samples × 2 epochs = 2260 steps, 3–5 s per step → **2–3 hours**; peak VRAM estimated 6.5–7.5GB.

One command:
```powershell
D:\envs\vlm\Scripts\python.exe train\train_qlora.py `
  --model Qwen/Qwen3-VL-4B-Instruct --data train\dataset\train.jsonl `
  --out D:\ua_data\ckpt\lora_v1 --epochs 2 --max-frames 8
```

## 3. Merge and Evaluation

```powershell
# merge
D:\envs\vlm\Scripts\python.exe train\merge_lora.py --base Qwen/Qwen3-VL-4B-Instruct `
  --adapter D:\ua_data\ckpt\lora_v1 --out D:\ua_data\ckpt\merged_v1

# eval (locked test.jsonl)
D:\envs\vlm\Scripts\python.exe train\eval_local.py --model D:\ua_data\ckpt\merged_v1 `
  --out train\report\eval_v1
```

Metrics (`train/eval_local.py` writes `metrics.json` + `predictions.csv`):
- `json_valid_rate`, `schema_complete_rate` (parsable + all five fields present);
- `stance_accuracy`, `stance_macro_f1`, per-stance P/R/F1, confusion matrix;
- P-code / R-code **micro P/R/F1** (set-level, per-row intersection/union of code sets).
- also reports **three-way comparison**: AI pre-labels (`pr_p/pr_r/content_label`), human gold, post-fine-tuning output.

## 4. Schedule (this week)

| Day | Task |
|---|---|
| Wed | environment (torch cu128) + full data re-split + baseline eval (Qwen3-VL-4B zero-shot / few-shot) |
| Thu | QLoRA training + mid-run val spot checks (save a checkpoint every 200 steps) |
| Fri | merge → test eval → error analysis (confusion matrix + typical cases) |
| Sat | report: data/config/metrics/failure modes/distillation next steps; produce jsonl prediction files |

## 5. Risks and Fallbacks

- **torch won't install**: fall back to the CPU build to get the script chain working first (data/eval code is device-agnostic), and defer GPU training; or use `uv pip install` with multiple sources and retries.
- **VRAM OOM**: first reduce the number of frames to 4 and `max_pixels` to `384*28*28`, or drop LoRA r to 8; if that still fails, switch to the 2B base model.
- **Overfitting the 4B**: 1129 samples is on the small side for 4B; suppress it with 2 epochs + dropout + language-side-only LoRA; if necessary add frozen vision + single-frame training.
- **Class imbalance** (negative is only 10%): use class-weighted sampling during training; report per-class metrics instead of accuracy alone at eval.
- **License**: Qwen3-VL is Apache-2.0 (verify the specific weights card); do another dependency and data-de-identification review before open-sourcing.

## 6. Distillation Roadmap (after this round)

1. Use the calibrated human gold to build distillation samples of "key frames + prompt → canonical JSON";
2. Cloud large models (DeepSeek-V4.1-Flash etc.) generate candidates on **hard examples** (low confidence, mixed, official/device boundaries); humans only accept/reject, cutting human labeling from 100% to 20% review;
3. Feed hard examples back into the training set, rolling iteration for 2–3 rounds;
4. Final routing: local 4B handles routine batches, cloud handles only high-difficulty clips.

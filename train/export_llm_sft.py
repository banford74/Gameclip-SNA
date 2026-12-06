"""Export the LLM-critic path to local-model SFT data (text-only critic track).

Why this exists
---------------
The cloud LLM path (R0 zero-shot -> R1 schema -> R2 few-shot -> R3 error-driven
rules, plus ContextCriticBench-mini) is a *data recipe*. This script turns it
into supervised data so the same task can later be trained into the local
Qwen3-VL decoder with the same protocol as the encoder-side run:

  * training data comes ONLY from the project train split (train + dev);
  * the project test split is never exported here (final eval only);
  * the same split protocol as the decoder run: train/dev for development,
    test for the single final evaluation.

Output (train/dataset_llm/):
  critic_sft_train.jsonl   ~24k comment-level critic SFT samples
  critic_sft_dev.jsonl     ~6k  (for early stopping / prompt dev)
  manifest.json            counts + provenance + prompt version

Each line follows the project's chat fine-tune schema:
  {"messages":[{"role":"system",...},{"role":"user",...},{"role":"assistant",...}],
   "meta":{"split","clip_id","cid","gold_polarity","gold_label_source"}}

Assistant target = JSON with the comment's LLM gold polarity + whether it is
context-consistent (accept/reject) against the clip's gold comment-dominant
polarity. The `verdict` target is derived from gold, not human labels — see
DATASET_CARD.md ("LLM gold, human audit 0").

Usage:
    python train/export_llm_sft.py
    python train/export_llm_sft.py --mini-data contextcritic-mini/data --out train/dataset_llm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
MINI = WS / "contextcritic-mini"
THREE = ("positive", "negative", "neutral")

SYSTEM = (
    "你是游戏短视频评论语境评审员。给定视频语境和一条观众评论，判断："
    "1) 评论本身的情绪极性 positive/negative/neutral/mixed；"
    "2) 该评论是否与这条视频实际的观众评论主导情绪一致（accept/reject）。"
    "反讽、玩梗、亚文化表达按真实情绪理解。"
    '只输出 JSON：{"polarity":"...","verdict":"accept|reject","reason":"不超过30字"}'
)


def clip_contexts() -> dict[str, str]:
    """Human-readable clip block from the project prompts (both splits)."""
    out = {}
    for split in ("train", "test"):
        p = WS / "train/dataset_target" / f"{split}.jsonl"
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            rec = json.loads(line)
            prompt = rec.get("prompt") or ""
            head = prompt.split("请输出")[0] if "请输出" in prompt else prompt
            out[str(rec["id"])] = head.strip()[:700]
    return out


def target_wire(comment: dict) -> str:
    """The exact assistant string the local model should learn to emit."""
    pol = comment["gold_polarity"]
    c3 = pol if pol in THREE else None
    dom = comment.get("clip_gold_dominant")
    verdict = "accept" if (c3 is not None and c3 == dom) else "reject"
    obj = {"polarity": pol, "verdict": verdict,
           "reason": ""}
    return json.dumps(obj, ensure_ascii=False)


def export_split(mini_data: Path, split: str, out_path: Path,
                 ctxs: dict[str, str]) -> int:
    clips = {}
    p = mini_data / f"clips_{split}.jsonl"
    if not p.exists():
        return 0
    for line in p.open(encoding="utf-8"):
        c = json.loads(line)
        clips[c["clip_id"]] = c
    n = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        cp = mini_data / f"comments_{split}.jsonl"
        for line in cp.open(encoding="utf-8"):
            comment = json.loads(line)
            clip = clips.get(comment["clip_id"])
            if not clip:
                continue
            default_ctx = f"游戏：{clip.get('game')}"
            ctx = ctxs.get(comment["clip_id"], default_ctx)
            user = f"视频信息：\n{ctx}\n\n观众评论：{comment['text']}\n\n请输出 JSON。"
            rec = {
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": user},
                             {"role": "assistant", "content": target_wire(comment)}],
                "meta": {"split": split, "clip_id": comment["clip_id"],
                         "cid": comment["cid"],
                         "gold_polarity": comment["gold_polarity"],
                         "gold_label_source": clip.get("source", "flash_v1"),
                         "clip_comment_dist": clip.get("comment_dist"),
                         "clip_comment_dominant": clip.get("comment_dominant")},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini-data", default=str(MINI / "data"))
    ap.add_argument("--out", default=str(WS / "train/dataset_llm"))
    args = ap.parse_args(argv)
    mini_data = Path(args.mini_data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctxs = clip_contexts()
    counts = {}
    for split in ("train", "dev"):
        counts[split] = export_split(mini_data, split,
                                     out / f"critic_sft_{split}.jsonl", ctxs)
    manifest = {
        "purpose": "local-model SFT for the context-aware comment critic track",
        "assistant_target": '{"polarity","verdict","reason"} with verdict derived from gold consistency',
        "splits": {"train": "learn", "dev": "model/prompt selection", "test": "never exported / final eval only"},
        "counts": counts,
        "prompt_version": "critic-v1 (from ContextCriticBench-mini)",
        "gold_provenance": "LLM labels flash_v1/flash_deep; human audit 0",
        "source": "contextcritic-mini/data (built by scripts/build_data.py)",
        "note": "For schema/trace SFT use train/dataset_target/{train,dev} directly (same Qwen3-VL chat format).",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(f"wrote {out}: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""Local model evaluation: run inference on the locked test.jsonl, compute JSON validity rate /
stance accuracy / macro-F1 / P, R code micro-F1, and persist per-sample predictions.

Usage:
    python train/eval_local.py --model train/ckpt/merged_v1 --data train/dataset/test.jsonl \
        --out train/report/eval_merged_v1
    python train/eval_local.py --model Qwen/Qwen3-VL-4B-Instruct \
        --adapter train/ckpt/lora_v1 --out train/report/eval_base
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import STANCES, parse_json_block  # noqa: E402
import metrics as M  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor  # noqa: E402


def code_scores(gold_sets: list[set], pred_sets: list[set]) -> dict:
    tp = sum(len(g & p) for g, p in zip(gold_sets, pred_sets))
    fp = sum(len(p - g) for g, p in zip(gold_sets, pred_sets))
    fn = sum(len(g - p) for g, p in zip(gold_sets, pred_sets))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn}


def _as_trace(v, n: int = 8) -> list[float] | None:
    if not isinstance(v, list) or len(v) != n:
        return None
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    if any(x < -1.5 or x > 1.5 for x in out):
        return None
    return out


def _as_comment(v) -> dict | None:
    if not isinstance(v, dict):
        return None
    dist = v.get("dist")
    if not isinstance(dist, dict):
        return None
    try:
        d = {k: float(dist.get(k) or 0) for k in ("positive", "neutral", "negative")}
    except (TypeError, ValueError):
        return None
    s = sum(d.values())
    if s <= 0:
        return None
    d = {k: v / s for k, v in d.items()}
    return {"dist": d,
            "dominant": v.get("dominant") if v.get("dominant") in ("positive", "neutral", "negative") else None}


def encoder_decoder_scores(gold_traces, pred_traces, gold_mtypes, pred_mtypes,
                           gold_comments, pred_comments) -> dict:
    """Three metric blocks: trace / mixed_type / comment distribution (samples missing gold are skipped)."""
    out: dict = {}

    pairs = [(g, p) for g, p in zip(gold_traces, pred_traces) if g and p]
    if pairs:
        mae = sum(abs(a - b) for g, p in pairs for a, b in zip(g, p)) / (8 * len(pairs))
        gm = [sum(g) / 8 for g, _ in pairs]
        pm = [sum(p) / 8 for _, p in pairs]
        out["trace"] = {"n": len(pairs), "mae": round(mae, 4),
                        "mean_corr": round(M.spearman(gm, pm) or 0.0, 4),
                        "turn_acc": round(sum(1 for g, p in pairs
                                              if _turn_of(g) == _turn_of(p)) / len(pairs), 4)}
    mt = [(g, p) for g, p in zip(gold_mtypes, pred_mtypes) if g and p]
    if mt:
        out["mixed_type"] = {"n": len(mt),
                             "acc": round(sum(1 for g, p in mt if g == p) / len(mt), 4)}
    cm = [(g, p) for g, p in zip(gold_comments, pred_comments) if g and p]
    if cm:
        js = sum(M.js_divergence([g["dist"][k] for k in ("positive", "neutral", "negative")],
                                 [p["dist"][k] for k in ("positive", "neutral", "negative")])
                 for g, p in cm) / len(cm)
        dom = [1 for g, p in cm if g.get("dominant") and g.get("dominant") == p.get("dominant")]
        out["comment"] = {"n": len(cm), "js_mean": round(js, 4),
                          "dominant_acc": round(len(dom) / len(cm), 4)}
    return out


def _turn_of(trace: list[float]) -> str:
    """Same rule as deriveTurn in traj_generate.js: polarity segments with a ±0.15 threshold."""
    seq = [1 if v > 0.15 else (-1 if v < -0.15 else 0) for v in trace]
    runs = []
    for x in seq:
        if x != 0 and (not runs or runs[-1] != x):
            runs.append(x)
    if len(runs) <= 1:
        return "none"
    if len(runs) == 2:
        return "pos_to_neg" if runs[0] > 0 else "neg_to_pos"
    return "interleaved"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--data", default="train/dataset/test.jsonl")
    ap.add_argument("--out", default="train/report/eval")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--image-max-pixels", type=int, default=512 * 28 * 28)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    from transformers import AutoModelForImageTextToText
    load_kwargs = dict(trust_remote_code=True, device_map={"": 0})
    if args.load_4bit:
        # On an 8GB card the bf16 8.28GB merged weights cause WDDM paging (measured 23 min/sample),
        # so the official eval uses the 4bit base + LoRA adapter, matching the numerical setup at training time.
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
    model = AutoModelForImageTextToText.from_pretrained(args.model, **load_kwargs)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        if not args.load_4bit:
            model = model.merge_and_unload()
    model.eval()

    recs = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    if args.start:
        recs = recs[args.start:]
    if args.limit:
        recs = recs[:args.limit]
    print(f"评测样本 {len(recs)} 条 (start={args.start})")

    gold_stance, pred_stance = [], []
    gold_p, pred_p, gold_r, pred_r = [], [], [], []
    gold_int, pred_int, pred_conf = [], [], []
    gold_trace, pred_trace, gold_mtype, pred_mtype = [], [], [], []
    gold_comment, pred_comment = [], []
    valid_json = complete = 0
    rows_out = []
    for i, r in enumerate(recs, 1):
        imgs = [Image.open(p).convert("RGB") for p in r["images"][:args.max_frames]]
        msgs = r["messages"][:2]           # system + user
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        try:
            inputs = processor(text=[prompt], images=imgs if len(imgs) > 1 else imgs[0],
                               return_tensors="pt", max_pixels=args.image_max_pixels).to(model.device)
        except TypeError:
            inputs = processor(text=[prompt], images=imgs if len(imgs) > 1 else imgs[0],
                               return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)[0].strip()
        obj = parse_json_block(raw)
        g = json.loads(r["target"])
        ps = (obj or {}).get("stance")
        pp = [c for c in (obj or {}).get("p_codes") or [] if isinstance(c, str)]
        pr = [c for c in (obj or {}).get("r_codes") or [] if isinstance(c, str)]
        if obj is not None:
            valid_json += 1
            # schema-complete rate is judged against the current target contract: stance/intensity are
            # mandatory, trace and comment depend on whether the data carries that field
            # (since v2 the codes are gone from the target)
            if isinstance(obj.get("stance"), str) and isinstance(obj.get("intensity"), (int, float)) \
                    and ("trace" not in g or isinstance(obj.get("trace"), list)):
                complete += 1
        gold_stance.append(g["stance"])
        pred_stance.append(ps if ps in STANCES else "invalid")
        # codes may be absent from the target (when --keep-codes is off); that header then does not score
        gold_p.append(set(g.get("p_codes") or []))
        pred_p.append(set(pp))
        gold_r.append(set(g.get("r_codes") or []))
        pred_r.append(set(pr))
        gold_int.append(g.get("intensity"))
        pi = (obj or {}).get("intensity")
        pred_int.append(pi if isinstance(pi, (int, float)) else None)
        pc = (obj or {}).get("confidence")
        pred_conf.append(pc if isinstance(pc, (int, float)) else None)
        gt = _as_trace(g.get("trace"))
        pt = _as_trace((obj or {}).get("trace"))
        gold_trace.append(gt)
        pred_trace.append(pt)
        gold_mtype.append((g.get("mixed_type") or "").strip() if gt else "")
        pmt = ((obj or {}).get("mixed_type") or "")
        pred_mtype.append(pmt.strip() if isinstance(pmt, str) else "")
        gc = g.get("comment")
        gold_comment.append(gc if isinstance(gc, dict) and isinstance(gc.get("dist"), dict) else None)
        pred_comment.append(_as_comment((obj or {}).get("comment")))
        rows_out.append({"id": r["id"], "game": r["meta"]["game"],
                         "gold_stance": g["stance"], "pred_stance": ps or "",
                         "gold_p": ";".join(g.get("p_codes") or []), "pred_p": ";".join(pp),
                         "gold_r": ";".join(g.get("r_codes") or []), "pred_r": ";".join(pr),
                         "gold_trace": ";".join(f"{x:+.2f}" for x in gt) if gt else "",
                         "pred_trace": ";".join(f"{x:+.2f}" for x in pt) if pt else "",
                         "gold_mixed_type": gold_mtype[-1], "pred_mixed_type": pred_mtype[-1],
                         "gold_intensity": "" if g.get("intensity") is None else g.get("intensity"),
                         "pred_intensity": "" if pi is None else pi,
                         "gold_comment": json.dumps(gc, ensure_ascii=False) if isinstance(gc, dict) else "",
                         "pred_comment": json.dumps(_as_comment((obj or {}).get("comment")), ensure_ascii=False),
                         "raw": raw[:400]})
        if i % 20 == 0:
            acc = sum(1 for a, b in zip(gold_stance, pred_stance) if a == b) / i
            print(f"  {i}/{len(recs)} acc={acc:.3f} json={valid_json / i:.3f}")

    acc = sum(1 for a, b in zip(gold_stance, pred_stance) if a == b) / max(1, len(gold_stance))
    task_a = M.summarize_task_a({"stance": gold_stance, "intensity": gold_int},
                                {"stance": pred_stance, "confidence": pred_conf,
                                 "intensity": pred_int}, list(STANCES))
    metrics = {
        "model": args.model,
        "adapter": args.adapter,
        "n": len(recs),
        "json_valid_rate": round(valid_json / max(1, len(recs)), 4),
        "schema_complete_rate": round(complete / max(1, len(recs)), 4),
        "task_a": task_a,
        "encoder_decoder": encoder_decoder_scores(gold_trace, pred_trace, gold_mtype, pred_mtype,
                                                  gold_comment, pred_comment),
        "p_codes": code_scores(gold_p, pred_p),
        "r_codes": code_scores(gold_r, pred_r),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out_dir / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\n写到 {out_dir}")


if __name__ == "__main__":
    main()

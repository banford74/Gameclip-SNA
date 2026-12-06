"""Merge chunked evaluation results (eval_local.py --start/--limit) into metrics.json /
predictions.csv that are exactly identical to a single full run.

Why this exists: on an 8GB machine a 232-sample evaluation takes 4 hours; one kill loses
everything. So we run it in chunks with each chunk persisted independently, and this script
stitches them back in data order and recomputes the metrics (same metric functions as eval_local).

Usage:
    python train/merge_eval.py --data train/dataset_target/test.jsonl \
        --chunks train/report/eval_b1_chunks --out train/report/eval_b1
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_local as E  # noqa: E402
import metrics as M  # noqa: E402


def parse_trace(s):
    s = (s or "").strip()
    if not s:
        return None
    try:
        return [float(x) for x in s.split(";") if x.strip()]
    except ValueError:
        return None


def parse_comment(s):
    s = (s or "").strip()
    if not s:
        return None
    try:
        return E._as_comment(json.loads(s))
    except (ValueError, TypeError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    targets = {r["id"]: json.loads(r["target"]) for r in recs}
    order = [r["id"] for r in recs]

    by_id = {}
    for p in sorted(Path(args.chunks).glob("*/predictions.csv")):
        with open(p, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                by_id[row["id"]] = row
    missing = [i for i in order if i not in by_id]
    print(f"data={len(order)} chunks_rows={len(by_id)} missing={len(missing)}")
    if missing:
        print("缺失前 5 个:", missing[:5])

    gold_stance, pred_stance = [], []
    gold_p, pred_p, gold_r, pred_r = [], [], [], []
    gold_int, pred_int, pred_conf = [], [], []
    gold_trace, pred_trace, gold_mtype, pred_mtype = [], [], [], []
    gold_comment, pred_comment = [], []
    valid_json = complete = 0
    rows_out = []

    for cid in order:
        row = by_id.get(cid)
        if row is None:
            continue
        g = targets[cid]
        raw = row.get("raw") or ""
        obj = E.parse_json_block(raw)
        ps = (obj or {}).get("stance")
        pp = [c for c in (obj or {}).get("p_codes") or [] if isinstance(c, str)]
        pr = [c for c in (obj or {}).get("r_codes") or [] if isinstance(c, str)]
        if obj is not None:
            valid_json += 1
            if isinstance(obj.get("stance"), str) and isinstance(obj.get("intensity"), (int, float)) \
                    and ("trace" not in g or isinstance(obj.get("trace"), list)):
                complete += 1
        gi = row.get("gold_intensity") or ""
        pi_s = row.get("pred_intensity") or ""
        gold_stance.append(g["stance"])
        pred_stance.append(ps if ps in E.STANCES else "invalid")
        gold_p.append(set(g.get("p_codes") or []))
        pred_p.append(set(pp))
        gold_r.append(set(g.get("r_codes") or []))
        pred_r.append(set(pr))
        gold_int.append(float(gi) if gi not in ("", None) else None)
        pred_int.append(float(pi_s) if pi_s not in ("", None) else None)
        pred_conf.append(None)
        gt = parse_trace(row.get("gold_trace"))
        pt = parse_trace(row.get("pred_trace"))
        gold_trace.append(gt)
        pred_trace.append(pt)
        gold_mtype.append((g.get("mixed_type") or "").strip() if gt else "")
        pred_mtype.append((row.get("pred_mixed_type") or "").strip())
        gold_comment.append(parse_comment(row.get("gold_comment")))
        pred_comment.append(parse_comment(row.get("pred_comment")))
        rows_out.append(row)

    n = len(rows_out)
    task_a = M.summarize_task_a({"stance": gold_stance, "intensity": gold_int},
                                {"stance": pred_stance, "confidence": pred_conf,
                                 "intensity": pred_int}, list(E.STANCES))
    metrics = {
        "model": rows_out[0].get("model", "") if rows_out else "",
        "n": n,
        "json_valid_rate": round(valid_json / max(1, n), 4),
        "schema_complete_rate": round(complete / max(1, n), 4),
        "task_a": task_a,
        "encoder_decoder": E.encoder_decoder_scores(gold_trace, pred_trace, gold_mtype, pred_mtype,
                                                    gold_comment, pred_comment),
        "p_codes": E.code_scores(gold_p, pred_p),
        "r_codes": E.code_scores(gold_r, pred_r),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows_out:
        with open(out / "predictions.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\n写到 {out}")


if __name__ == "__main__":
    main()

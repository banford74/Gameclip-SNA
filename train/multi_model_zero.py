#!/usr/bin/env python3
"""Multi-model zero-shot (A0) comparison: same 232-sample test set, same prompt, same frame count/resolution.

Purpose: the cloud-model side-by-side comparison in report Table 3 (different vendors/scales), sharing
the same test set and the same metric implementation (train/metrics.py) as the R0-R3 iteration chain
and the local B0/B1 runs.

Usage:
  python train/multi_model_zero.py --models kimi-k3.1-pro,glm-5.3-flash --conc 6
  python train/multi_model_zero.py --models gpt-6-luna --resume
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
import llm_eval as le  # noqa: E402
import metrics as M  # noqa: E402

ENDPOINT = le.ENDPOINT
UA = le.UA
SESSION = "multi-" + uuid.uuid4().hex[:8]
OUT = WS / "train" / "report"
LOCK = threading.Lock()
COUNTERS = {"req": 0, "err": 0, "tok_in": 0, "tok_out": 0}


def _key() -> str:
    k = os.environ.get("OPENCODE_API_KEY")
    if k:
        return k.strip()
    p = Path.home() / ".dsh" / ".credentials.yaml"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("OPENCODE_API_KEY:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit("no OPENCODE_API_KEY")


KEY = _key()


def chat(model: str, messages: list, max_tokens: int = 300, timeout: int = 150, retries: int = 3):
    """OpenAI-compatible call; automatically retries with a downgraded payload when reasoning_effort is unsupported."""
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    payloads = [{**body, "reasoning_effort": "none"}, body]
    last = ""
    for attempt in range(retries):
        for pl in payloads:
            req = urllib.request.Request(
                ENDPOINT, data=json.dumps(pl).encode("utf-8"),
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                         "User-Agent": UA, "x-opencode-session": SESSION})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = json.loads(r.read().decode("utf-8"))
                choice = (data.get("choices") or [{}])[0].get("message") or {}
                text = choice.get("content") or ""
                if isinstance(text, list):
                    text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
                with LOCK:
                    COUNTERS["req"] += 1
                    u = data.get("usage") or {}
                    COUNTERS["tok_in"] += int(u.get("prompt_tokens") or 0)
                    COUNTERS["tok_out"] += int(u.get("completion_tokens") or 0)
                return text
            except urllib.error.HTTPError as e:
                last = f"http {e.code}: {e.read()[:200]!r}"
                if e.code in (400, 404) and pl is payloads[0]:
                    continue  # the model does not support reasoning_effort; switch to the downgraded payload
            except Exception as e:  # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
        time.sleep(3 * (attempt + 1))
    with LOCK:
        COUNTERS["err"] += 1
    raise RuntimeError(last)


def run_one(model: str, rec: dict, n_frames: int, long_edge: int, quality: int, max_tokens: int):
    content = le.build_content(rec, n_frames, long_edge, quality)
    content = content + [{"type": "text", "text": le.zs_text(n_frames)}]
    t0 = time.time()
    raw = chat(model, [{"role": "user", "content": content}], max_tokens=max_tokens)
    gold = json.loads(rec["target"])
    return {
        "id": rec["id"], "game": rec.get("meta", {}).get("game", ""),
        "gold_stance": gold.get("stance"), "pred_stance": le.parse_stance_loose(raw),
        "gold_intensity": gold.get("intensity"), "pred_intensity": le.parse_intensity_loose(raw),
        "raw": raw.replace("\n", " ")[:400], "ms": int((time.time() - t0) * 1000),
    }


def evaluate(model: str, recs: list, args) -> dict:
    tag = model.replace("/", "_")
    csv_path = OUT / f"multimodel_{tag}.csv"
    cpath = OUT / f"multimodel_{tag}.json"
    done = {}
    if args.resume and csv_path.exists():
        import csv as _csv
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for row in _csv.DictReader(f):
                # only rows with a prediction count as done; ERROR rows from a previous run must be retried
                if (row.get("pred_stance") or "").strip():
                    done[row["id"]] = row
    todo = [r for r in recs if r["id"] not in done]
    print(f"[{model}] total={len(recs)} done={len(done)} todo={len(todo)}", flush=True)

    import csv as _csv
    cols = ["id", "game", "gold_stance", "pred_stance", "gold_intensity", "pred_intensity", "raw", "ms"]
    if args.resume and csv_path.exists():
        # rewrite the csv: drop ERROR and duplicate rows, keep only rows with predictions
        # (otherwise they would be skipped as already done)
        tmp = csv_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as g:
            w2 = _csv.DictWriter(g, fieldnames=cols)
            w2.writeheader()
            for r in recs:
                if r["id"] in done:
                    w2.writerow({k: done[r["id"]].get(k, "") for k in cols})
        tmp.replace(csv_path)
        new_file = False
    else:
        new_file = True
    f = open(csv_path, "a" if not new_file else "w",
             encoding="utf-8", newline="")
    w = _csv.DictWriter(f, fieldnames=cols)
    if new_file:
        w.writeheader()
    f.flush()

    with ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = {ex.submit(run_one, model, r, args.frames, args.long_edge, args.quality,
                          args.max_tokens): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001
                row = {"id": futs[fut]["id"], "game": "", "gold_stance": "", "pred_stance": "",
                       "gold_intensity": "", "pred_intensity": "", "raw": f"ERROR {e}", "ms": 0}
            w.writerow(row)
            f.flush()
            done[row["id"]] = row
            if i % 20 == 0:
                print(f"  [{model}] {i}/{len(todo)} req={COUNTERS['req']} err={COUNTERS['err']}", flush=True)
    f.close()

    rows = [done[r["id"]] for r in recs if r["id"] in done]
    gold = {"stance": [r["gold_stance"] for r in rows],
            "intensity": [float(r["gold_intensity"]) for r in rows if r["gold_intensity"] not in ("", None)]}
    pred = {"stance": [r["pred_stance"] or "unknown" for r in rows],
            "intensity": [float(r["pred_intensity"]) for r in rows if r["pred_intensity"] not in ("", None)]}
    ta = M.summarize_task_a(gold, pred, list(le.STANCES))
    gi = {r["id"]: float(r["gold_intensity"]) for r in rows if r["gold_intensity"] not in ("", None)}
    pi = {r["id"]: float(r["pred_intensity"]) for r in rows if r["pred_intensity"] not in ("", None)}
    common = sorted(set(gi) & set(pi))
    ta["intensity_mae"] = M._finite(M.ordinal_mae([gi[i] for i in common], [pi[i] for i in common]))
    ta["intensity_spearman"] = M._finite(M.spearman([gi[i] for i in common], [pi[i] for i in common]))
    out = {"model": model, "n": len(rows), "task_a": ta,
           "requests": COUNTERS["req"], "errors": COUNTERS["err"],
           "tok_in": COUNTERS["tok_in"], "tok_out": COUNTERS["tok_out"]}
    cpath.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{model}] acc={ta['stance_accuracy']} mf1={ta['stance_macro_f1']} "
          f"mae={ta['intensity_mae']} -> {cpath}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="kimi-k3.1-pro,glm-5.3-flash,gpt-6-luna,gemini-4-argon,hy4-flash-free")
    ap.add_argument("--data", default=str(WS / "train" / "dataset_target" / "test.jsonl"))
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--long-edge", type=int, default=512)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--conc", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    recs = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    summary = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        try:
            summary.append(evaluate(model, recs, args))
        except Exception as e:  # noqa: BLE001
            print(f"[{model}] FAILED {e}", flush=True)
            summary.append({"model": model, "error": str(e)})
    (OUT / "multimodel_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done ->", OUT / "multimodel_summary.json")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Cloud LLM evaluation under two protocols (zero-shot baseline vs schema protocol), run on the frozen test.jsonl.

Reference point: the local Qwen3-VL-4B QLoRA fine-tune (the protocol in train/eval_local.py).
Both protocols run the same records and the same frames (default 8 frames, long edge 512, JPEG q85).

  1. zero-shot: the plainest prompt; only frames + the 4-way label/intensity requirement, no JSON contract, no label table;
     output parsed leniently (English labels first, tolerating Chinese synonyms / free text).
  2. schema: uses the test set's ready-made system (messages[0].content) + prompt field (messages[2]
     user text, which already describes the fields); requires strict JSON:
     stance / intensity / mixed_type / trace / comment{dist,dominant,themes} / evidence.

Metrics reuse train/metrics.py; the trace / mixed_type / comment parts follow the
encoder_decoder_scores definition in train/eval_local.py, implemented locally (eval_local is not imported, to avoid pulling in torch).

Usage (Windows PowerShell, working directory = workspace root):
    & C:\\Users\\12275\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe train/llm_eval.py --mode all
    ... --mode zero-shot --limit 40          # smoke-test the pipeline first
    ... --mode all --resume                  # resume (skip already-done ids from the existing csv)
    ... --recompute                          # recompute aggregates from the existing csv only, no requests

Outputs:
    train/report/llm_eval_zero-shot.csv / .json
    train/report/llm_eval_schema.csv / .json
    train/report/llm_eval_compare.json     (two-protocol agreement / illusion check)
    train/report/llm_eval_report.md        (human-readable report)
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ---- Local proxy trap: the env contains a dead 127.0.0.1:10808 that requests would use -> clear them all ----
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
           "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
    os.environ.pop(_k, None)

import requests  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
import metrics as M  # noqa: E402

ENDPOINT = "https://opencode.ai/inference/go/openai/v1/chat/completions"
MODEL = os.environ.get("LLM_EVAL_MODEL", "deepseek-v4.1-flash").strip() or "deepseek-v4.1-flash"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36")
SESSION = "llm-eval-" + uuid.uuid4().hex[:8]

STANCES = ("positive", "mixed", "negative", "neutral")
MIXED_TYPES = ("pos_to_neg", "neg_to_pos", "interleaved", "coexist")
CSV_COLS = ["id", "game", "gold_stance", "pred_stance", "gold_intensity", "pred_intensity",
            "gold_mixed_type", "pred_mixed_type", "trace_json", "pred_trace_json",
            "pred_comment_json", "raw", "ms"]
MODES = ("zero-shot", "schema")
BACKOFF = (3, 8, 24)
LOCAL = threading.local()
COUNTERS = {"requests": 0, "retries": 0, "errors": 0}
COUNTERS_LOCK = threading.Lock()

# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
ZS_PROMPT = """下面按时间顺序给出同一个手机游戏短视频的 {n} 张关键帧（第1张最早，最后1张最晚）。
请判断这段视频内容本身的情绪基调，从 positive / mixed / negative / neutral 中四选一；
再判断情绪强度：1=很弱，5=很强，取 1-5 的整数。
用一两句话说明理由。
请按以下格式作答：
stance: <positive|mixed|negative|neutral>
intensity: <1-5>
理由: <一句话>"""


def zs_text(n: int) -> str:
    return ZS_PROMPT.format(n=n)


def schema_text(rec: dict, n: int) -> str:
    """The test set's own prompt field; when --max-frames trims frames, update the frame count in sync to keep the contract consistent."""
    text = rec["prompt"]
    real_n = len(rec["images"])
    if n != real_n:
        text = re.sub(r"帧数：\d+", f"帧数：{n}", text)
        text = re.sub(r"长度为\s*\d+\s*的数组", f"长度为 {n} 的数组", text)
    return text


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------
_ALIAS = {
    "正向": "positive", "积极": "positive", "正面": "positive", "喜悦": "positive",
    "欢乐": "positive", "爽": "positive", "燃": "positive", "快乐": "positive",
    "混合": "mixed", "复杂": "mixed", "矛盾": "mixed", "亦正亦负": "mixed",
    "负向": "negative", "消极": "negative", "负面": "negative", "悲伤": "negative",
    "愤怒": "negative", "压抑": "negative", "失望": "negative",
    "中性": "neutral", "中立": "neutral", "平淡": "neutral", "无情绪": "neutral",
}


def norm_stance(v) -> str | None:
    if not isinstance(v, str):
        return None
    s = v.strip().lower()
    for lb in STANCES:
        if s == lb:
            return lb
    for zh, lb in _ALIAS.items():
        if zh in s and len(s) <= 8:  # only short labels count, to avoid false matches on long sentences
            return lb
    return None


def parse_stance_loose(raw: str) -> str | None:
    """Lenient zero-shot parsing: JSON-ish stance key > declarative sentence > Chinese synonyms > English word frequency."""
    if not raw:
        return None
    t = raw
    m = re.search(r'["\']?stance["\']?\s*[:：=]\s*["\']?(positive|mixed|negative|neutral)', t, re.I)
    if m:
        return m.group(1).lower()
    m = re.search(r'(?:情绪基调|基调|情绪|判断|归类|标签|结论)\s*(?:为|是|:|：)\s*'
                  r'[「“\'\"]?(positive|mixed|negative|neutral|正向|积极|混合|负向|消极|中性|中立)[」”\'"]?', t, re.I)
    if m:
        return norm_stance(m.group(1))
    # Chinese synonyms (exact match, take the unique hit)
    counts = Counter()
    for zh, lb in _ALIAS.items():
        c = t.count(zh)
        if c:
            counts[lb] += c
    if counts:
        top = counts.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            return top[0][0]
    # English word frequency (word boundaries)
    counts = Counter()
    for lb in STANCES:
        counts[lb] = len(re.findall(r"\b" + lb + r"\b", t, re.I))
    if counts:
        top = counts.most_common(2)
        if top[0][1] > 0 and (len(top) == 1 or top[0][1] > top[1][1]):
            return top[0][0]
    return None


def parse_intensity_loose(raw: str):
    if not raw:
        return None
    t = raw
    m = re.search(r"intensity\s*[:：=]\s*([1-5])", t, re.I)
    if m:
        return float(m.group(1))
    m = re.search(r"强度\s*(?:为|是|:|：|=)?\s*([1-5])", t)
    if m:
        return float(m.group(1))
    m = re.search(r"([1-5])\s*/\s*5", t)
    if m:
        return float(m.group(1))
    m = re.search(r"(?<![\d.])([1-5])(?![\d.])", t)
    if m:
        return float(m.group(1))
    return None


def parse_json_block(text: str) -> dict | None:
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"```\s*$", "", s).strip()
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i, ch in enumerate(s[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def parse_trace(v, n: int) -> list[float] | None:
    if not isinstance(v, (list, tuple)):
        return None
    if not 2 <= len(v) <= 16:
        return None
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    if any(math.isnan(x) or abs(x) > 1.5 for x in out):
        return None
    return [max(-1.0, min(1.0, x)) for x in out]


def parse_comment(v) -> dict | None:
    if not isinstance(v, dict):
        return None
    dist = v.get("dist")
    if not isinstance(dist, dict):
        return None
    try:
        d = {k: max(0.0, float(dist.get(k) or 0)) for k in ("positive", "neutral", "negative")}
    except (TypeError, ValueError):
        return None
    s = sum(d.values())
    if s <= 0:
        return None
    d = {k: x / s for k, x in d.items()}
    dom = v.get("dominant") if v.get("dominant") in ("positive", "neutral", "negative") else None
    themes = v.get("themes") if isinstance(v.get("themes"), list) else []
    themes = [str(x)[:20] for x in themes][:3]
    return {"dist": d, "dominant": dom, "themes": themes}


def parse_schema(raw: str, n: int) -> dict:
    obj = parse_json_block(raw)
    if obj is None:
        return {"json_valid": False, "complete": False, "stance": None, "intensity": None,
                "mixed_type": None, "trace": None, "comment": None, "evidence": ""}
    stance = norm_stance(obj.get("stance"))
    inten = obj.get("intensity")
    try:
        inten = float(inten)
        if not 1 <= inten <= 5:
            inten = None
    except (TypeError, ValueError):
        inten = None
    mt = obj.get("mixed_type")
    mt = mt.strip().lower() if isinstance(mt, str) else None
    if mt in ("none", "null", ""):
        mt = None
    if mt not in MIXED_TYPES:
        mt = None
    trace = parse_trace(obj.get("trace"), n)
    comment = parse_comment(obj.get("comment"))
    evidence = obj.get("evidence") if isinstance(obj.get("evidence"), str) else ""
    complete = (stance is not None and inten is not None
                and isinstance(obj.get("trace"), list) and isinstance(obj.get("comment"), dict)
                and isinstance(obj.get("evidence"), str))
    return {"json_valid": True, "complete": complete, "stance": stance, "intensity": inten,
            "mixed_type": mt, "trace": trace, "comment": comment, "evidence": evidence}


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------
_KEY: str | None = None


def api_key() -> str:
    global _KEY
    if _KEY:
        return _KEY
    k = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not k:
        p = Path(os.environ.get("USERPROFILE") or r"C:\Users\12275") / ".dsh" / ".credentials.yaml"
        m = re.search(r"^\s*OPENCODE_API_KEY:\s*(\S+)\s*$", p.read_text(encoding="utf-8"), re.M)
        if not m:
            raise SystemExit("找不到 OPENCODE_API_KEY（环境变量与 %s 均无）" % p)
        k = m.group(1)
    _KEY = k
    return k


def session() -> requests.Session:
    s = getattr(LOCAL, "s", None)
    if s is None:
        s = requests.Session()
        s.trust_env = False  # do not use environment proxies
        LOCAL.s = s
    return s


def headers() -> dict:
    return {"Authorization": "Bearer " + api_key(),
            "Content-Type": "application/json",
            "User-Agent": UA,
            "x-opencode-session": SESSION}


def chat(messages: list, max_tokens: int, timeout: int, max_retry: int = 3):
    """Returns (obj|None, content, elapsed_s, retries_used, err|None)."""
    last_err = None
    retries = 0
    for attempt in range(max_retry + 1):
        t0 = time.time()
        with COUNTERS_LOCK:
            COUNTERS["requests"] += 1
        try:
            r = session().post(ENDPOINT, headers=headers(),
                               json={"model": MODEL, "messages": messages, "temperature": 0,
                                     "max_tokens": max_tokens, "reasoning_effort": "none"},
                               timeout=timeout)
            dt = time.time() - t0
            if r.status_code == 200:
                obj = r.json()
                content = (obj.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                if content.strip():
                    return obj, content, dt, retries, None
                last_err = "empty content"
            elif r.status_code == 408 or r.status_code == 429 or r.status_code >= 500:
                last_err = f"http {r.status_code}: {r.text[:160]}"
            else:
                return None, "", dt, retries, f"http {r.status_code}: {r.text[:200]}"
        except Exception as e:  # noqa: BLE001
            dt = time.time() - t0
            last_err = f"{type(e).__name__}: {e}"
        if attempt < max_retry:
            retries += 1
            with COUNTERS_LOCK:
                COUNTERS["retries"] += 1
            time.sleep(BACKOFF[min(attempt, len(BACKOFF) - 1)])
    return None, "", 0.0, retries, last_err


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------
def data_url(path: str, long_edge: int, quality: int) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((long_edge, long_edge))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_content(rec: dict, n_frames: int, long_edge: int, quality: int) -> list:
    items = []
    for p in rec["images"][:n_frames]:
        if not Path(p).exists():
            raise FileNotFoundError(f"missing image {p}")
        items.append({"type": "image_url", "image_url": {"url": data_url(p, long_edge, quality)}})
    return items


# ----------------------------------------------------------------------------
# Single request
# ----------------------------------------------------------------------------
def run_one(mode: str, rec: dict, args) -> dict:
    t0 = time.time()
    rid = rec["id"]
    n = min(len(rec["images"]), args.max_frames)
    try:
        content = build_content(rec, n, args.long_edge, args.quality)
        if mode == "schema":
            messages = [{"role": "system", "content": rec["messages"][0]["content"]},
                        {"role": "user", "content": content + [{"type": "text", "text": schema_text(rec, n)}]}]
        else:
            messages = [{"role": "user", "content": content + [{"type": "text", "text": zs_text(n)}]}]
        obj, raw, dt, retries, err = chat(messages, args.max_tokens, args.timeout)
        ms = int((time.time() - t0) * 1000)
        if err:
            with COUNTERS_LOCK:
                COUNTERS["errors"] += 1
            return {"id": rid, "error": err, "ms": ms, "raw": ""}
        if obj is not None:
            u = obj.get("usage") or {}
            usage = {"prompt": int(u.get("prompt_tokens") or 0),
                     "completion": int(u.get("completion_tokens") or 0),
                     "total": int(u.get("total_tokens") or 0),
                     "cached": int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0),
                     "cost": float(u.get("cost") or 0.0)}
            oc = u.get("opencode") or {}
            usage["list_cost"] = float(oc.get("list_cost") or 0.0)
            usage["allowance"] = float(oc.get("allowance") or 0.0)
        else:
            usage = {}
        if mode == "schema":
            parsed = parse_schema(raw, n)
        else:
            parsed = {"json_valid": None, "complete": None,
                      "stance": parse_stance_loose(raw),
                      "intensity": parse_intensity_loose(raw),
                      "mixed_type": None, "trace": None, "comment": None, "evidence": ""}
        return {"id": rid, "error": None, "ms": ms, "raw": raw, "usage": usage,
                "retries": retries, "parsed": parsed}
    except Exception as e:  # noqa: BLE001
        with COUNTERS_LOCK:
            COUNTERS["errors"] += 1
        return {"id": rid, "error": f"{type(e).__name__}: {e}", "ms": int((time.time() - t0) * 1000), "raw": ""}


def row_from_result(mode: str, rec: dict, res: dict) -> dict:
    g = json.loads(rec["target"])
    p = res.get("parsed") or {}
    err = res.get("error")
    raw = res.get("raw") or ""
    if err:
        raw = "__ERROR__: " + err
    pred_stance = p.get("stance")
    pred_stance = pred_stance if pred_stance in STANCES else ("invalid" if err is None else "")
    return {
        "id": rec["id"],
        "game": rec.get("meta", {}).get("game", ""),
        "gold_stance": g.get("stance") or rec.get("meta", {}).get("stance", ""),
        "pred_stance": pred_stance or "",
        "gold_intensity": "" if g.get("intensity") is None else int(g["intensity"]),
        "pred_intensity": "" if p.get("intensity") is None else round(float(p["intensity"]), 2),
        "gold_mixed_type": g.get("mixed_type") or "",
        "pred_mixed_type": p.get("mixed_type") or "",
        "trace_json": json.dumps(g.get("trace") or [], ensure_ascii=False),
        "pred_trace_json": json.dumps(p.get("trace"), ensure_ascii=False) if p.get("trace") else "",
        "pred_comment_json": json.dumps(p.get("comment"), ensure_ascii=False) if p.get("comment") else "",
        "raw": raw[:4000],
        "ms": res.get("ms", 0),
    }


# ----------------------------------------------------------------------------
# Run one mode
# ----------------------------------------------------------------------------
def read_csv_rows(path: Path) -> dict:
    rows = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("id"):
                rows[r["id"]] = r
    return rows


def ensure_csv(path: Path, resume: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and path.exists():
        path.unlink()
    if not path.exists() or path.stat().st_size == 0:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_COLS).writeheader()


def run_mode(mode: str, args, recs: list) -> dict:
    with COUNTERS_LOCK:
        COUNTERS.update(requests=0, retries=0, errors=0)
    csv_path = Path(args.out) / f"llm_eval_{mode}.csv"
    ensure_csv(csv_path, args.resume)
    done = {}
    if args.resume:
        done = {i: r for i, r in read_csv_rows(csv_path).items()
                if not (r.get("raw") or "").startswith("__ERROR__")}
        if done:
            print(f"  [{mode}] resume: 已完成 {len(done)} 条，跳过")
    queue = [r for r in recs if r["id"] not in done]
    if args.limit:
        queue = queue[:args.limit]
    if not queue:
        print(f"  [{mode}] 无可跑记录，直接汇总")
        return finalize_mode(mode, recs, args)

    per_req = min(len(recs[0]["images"]), args.max_frames) * args.img_tokens + \
        (430 if mode == "schema" else 160)
    out_per = 220 if mode == "schema" else 40
    print(f"  [{mode}] queue={len(queue)} conc={args.conc} model={MODEL} session={SESSION}")
    print(f"  [{mode}] 预估 prompt tokens ≈ {len(queue) * per_req:,}，输出 tokens ≈ {len(queue) * out_per:,}")

    t0 = time.time()
    usage_tot = {"prompt": 0, "completion": 0, "total": 0, "cached": 0,
                 "cost": 0.0, "list_cost": 0.0, "allowance": 0.0}
    usage_lock = threading.Lock()
    write_lock = threading.Lock()
    n_done = 0

    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        lock = threading.Lock()

        def work(rec):
            return rec, run_one(mode, rec, args)

        with ThreadPoolExecutor(max_workers=max(1, args.conc)) as ex:
            futs = [ex.submit(work, r) for r in queue]
            for fut in as_completed(futs):
                rec, res = fut.result()
                row = row_from_result(mode, rec, res)
                with lock:
                    w.writerow(row)
                    f.flush()
                u = res.get("usage") or {}
                with usage_lock:
                    for k in usage_tot:
                        usage_tot[k] += u.get(k, 0)
                    n_done += 1
                if n_done % 20 == 0 or n_done == len(queue):
                    el = max(time.time() - t0, 1e-6)
                    print(f"    [{mode}] {n_done}/{len(queue)}  {el:.0f}s  "
                          f"{n_done / el * 60:.1f} 条/分  tok_in={usage_tot['prompt']:,} "
                          f"tok_out={usage_tot['completion']:,}  err={COUNTERS['errors']}")
    elapsed = round(time.time() - t0, 1)

    summary = finalize_mode(mode, recs, args, run_meta={
        "elapsed_s": elapsed,
        "tokens": {k: round(v, 6) if isinstance(v, float) else int(v) for k, v in usage_tot.items()},
        "requests": COUNTERS["requests"], "retries": COUNTERS["retries"],
        "errors": COUNTERS["errors"],
    })
    print(f"  [{mode}] 完成：{elapsed}s，tokens in/out = {usage_tot['prompt']:,}/{usage_tot['completion']:,}")
    return summary


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def _resample(v: list[float], n: int = 8) -> list[float]:
    m = len(v)
    if m == n:
        return list(v)
    if m == 1:
        return [v[0]] * n
    out = []
    for i in range(n):
        pos = i * (m - 1) / (n - 1)
        lo = int(math.floor(pos))
        hi = min(m - 1, lo + 1)
        fr = pos - lo
        out.append(v[lo] * (1 - fr) + v[hi] * fr)
    return out


def _turn_of(trace: list[float]) -> str:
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


def encoder_decoder_scores(gold_traces, pred_traces, gold_mtypes, pred_mtypes,
                           gold_comments, pred_comments) -> dict:
    """Same definition as encoder_decoder_scores in train/eval_local.py; the trace side additionally resamples to 8 points."""
    out: dict = {}
    pairs = [(g, p) for g, p in zip(gold_traces, pred_traces) if g and p]
    if pairs:
        mae = sum(abs(a - b) for g, p in pairs for a, b in zip(g, p)) / (8 * len(pairs))
        gm = [sum(g) / 8 for g, _ in pairs]
        pm = [sum(p) / 8 for _, p in pairs]
        turn = sum(1 for g, p in pairs if _turn_of(g) == _turn_of(p)) / len(pairs)
        # Extra: mean of per-sample Pearson (more informative than Spearman on mean curves only)
        rs = []
        for g, p in pairs:
            a, b = np.asarray(g, float), np.asarray(p, float)
            if a.std() > 1e-9 and b.std() > 1e-9:
                rs.append(float(np.corrcoef(a, b)[0, 1]))
        out["trace"] = {"n": len(pairs), "mae": round(mae, 4),
                        "mean_corr": round(_nan0(M.spearman(gm, pm)), 4),
                        "turn_acc": round(turn, 4),
                        "sample_pearson_mean": round(sum(rs) / len(rs), 4) if rs else None,
                        "n_sample_pearson": len(rs)}
    mt = [(g, p) for g, p in zip(gold_mtypes, pred_mtypes) if g and p]
    if mt:
        out["mixed_type"] = {"n": len(mt),
                             "acc": round(sum(1 for g, p in mt if g == p) / len(mt), 4)}
    cm = [(g, p) for g, p in zip(gold_comments, pred_comments) if g and p]
    if cm:
        js = sum(M.js_divergence([g["dist"][k] for k in ("positive", "neutral", "negative")],
                                 [p["dist"][k] for k in ("positive", "neutral", "negative")])
                 for g, p in cm) / len(cm)
        dom = sum(1 for g, p in cm if g.get("dominant") and g.get("dominant") == p.get("dominant"))
        out["comment"] = {"n": len(cm), "js_mean": round(js, 4),
                          "dominant_acc": round(dom / len(cm), 4)}
    return out


def _nan0(x):
    return 0.0 if x is None or (isinstance(x, float) and math.isnan(x)) else x


def clean(o):
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def load_gold(recs: list) -> dict:
    out = {}
    for r in recs:
        g = json.loads(r["target"])
        comment = g.get("comment")
        if not (isinstance(comment, dict) and isinstance(comment.get("dist"), dict)):
            comment = None
        else:
            d = comment["dist"]
            try:
                dd = {k: max(0.0, float(d.get(k) or 0)) for k in ("positive", "neutral", "negative")}
                s = sum(dd.values())
                dd = {k: v / s for k, v in dd.items()} if s > 0 else None
            except (TypeError, ValueError):
                dd = None
            comment = {"dist": dd, "dominant": comment.get("dominant")} if dd else None
        trace = g.get("trace")
        trace = [float(x) for x in trace] if isinstance(trace, list) and len(trace) >= 2 else None
        out[r["id"]] = {"stance": g.get("stance") or r.get("meta", {}).get("stance"),
                        "intensity": g.get("intensity"),
                        "mixed_type": g.get("mixed_type"),
                        "trace": trace, "comment": comment,
                        "game": r.get("meta", {}).get("game", "")}
    return out


def metrics_from_rows(mode: str, rows: dict, recs: list, gold: dict, run_meta: dict | None) -> dict:
    ids = [r["id"] for r in recs if r["id"] in rows]
    gold_stance, pred_stance = [], []
    gold_int, pred_int = [], []
    gold_trace, pred_trace = [], []
    gold_mt, pred_mt = [], []
    gold_cm, pred_cm = [], []
    valid_json = complete = ok_rows = fail_rows = 0
    stance_parsed = inten_parsed = 0
    for rid in ids:
        row = rows[rid]
        g = gold[rid]
        raw = row.get("raw") or ""
        if raw.startswith("__ERROR__"):
            fail_rows += 1
            continue
        ok_rows += 1
        ps = (row.get("pred_stance") or "").strip()
        ps = ps if ps in STANCES else "invalid"
        pred_stance.append(ps)
        gold_stance.append(g["stance"])
        if ps in STANCES:
            stance_parsed += 1
        # intensity
        gi = g["intensity"]
        pi = row.get("pred_intensity") or ""
        try:
            pi = float(pi) if pi != "" else None
        except (TypeError, ValueError):
            pi = None
        if pi is not None and not (1 <= pi <= 5):
            pi = None
        if pi is not None:
            inten_parsed += 1
        gold_int.append(gi)
        pred_int.append(pi)
        # mixed_type / trace / comment
        gmt = (g["mixed_type"] or "").strip()
        pmt = (row.get("pred_mixed_type") or "").strip()
        if pmt.lower() in ("none", "null"):
            pmt = ""
        gold_mt.append(gmt)
        pred_mt.append(pmt)
        try:
            pt = json.loads(row["pred_trace_json"]) if row.get("pred_trace_json") else None
        except json.JSONDecodeError:
            pt = None
        pt = parse_trace(pt, 8) if pt else None
        gt = g["trace"]
        if gt and pt:
            gt8 = _resample(gt, 8)
            pt8 = _resample(pt, 8)
            gold_trace.append(gt8)
            pred_trace.append(pt8)
        else:
            gold_trace.append(None)
            pred_trace.append(None)
        try:
            pc = json.loads(row["pred_comment_json"]) if row.get("pred_comment_json") else None
        except json.JSONDecodeError:
            pc = None
        pc = parse_comment(pc) if pc else None
        gold_cm.append(g["comment"])
        pred_cm.append(pc)
        # schema completeness / validity rate
        if mode == "schema":
            obj = parse_json_block(raw)
            if obj is not None:
                valid_json += 1
                sp = parse_schema(raw, 8)
                if sp["complete"]:
                    complete += 1

    n = len(gold_stance)
    task_a = M.summarize_task_a(
        {"stance": gold_stance, "intensity": gold_int},
        {"stance": pred_stance, "confidence": None, "intensity": pred_int},
        list(STANCES))
    # majority-class baseline (class-imbalance illusion check)
    maj = Counter(gold_stance).most_common(1)
    maj_acc = (maj[0][1] / n) if maj and n else None
    per_game = {}
    for rid in ids:
        row = rows[rid]
        ps = (row.get("pred_stance") or "").strip()
        ps = ps if ps in STANCES else "invalid"
        g = gold[rid]
        d = per_game.setdefault(g["game"] or "?", {"n": 0, "correct": 0})
        d["n"] += 1
        d["correct"] += 1 if ps == g["stance"] else 0
    per_game = {k: {"n": v["n"], "acc": round(v["correct"] / v["n"], 4)} for k, v in per_game.items()}

    metrics = {
        "mode": mode,
        "model": MODEL,
        "endpoint": ENDPOINT,
        "n_records": len(recs),
        "n_eval": n,
        "n_api_ok": ok_rows,
        "n_api_failed": fail_rows,
        "tokens": (run_meta or {}).get("tokens"),
        "elapsed_s": (run_meta or {}).get("elapsed_s"),
        "requests": (run_meta or {}).get("requests"),
        "retries": (run_meta or {}).get("retries"),
        "avg_ms": round(sum(float(r.get("ms") or 0) for r in rows.values()) / max(1, len(rows)), 1),
        "task_a": task_a,
        "majority_baseline_accuracy": round(maj_acc, 4) if maj_acc is not None else None,
        "gold_stance_dist": dict(Counter(gold_stance)),
        "pred_stance_dist": dict(Counter(pred_stance)),
        "per_game": per_game,
        "parse": {
            "stance_parse_rate": round(stance_parsed / max(1, n), 4),
            "intensity_parse_rate": round(inten_parsed / max(1, n), 4),
        },
        "notes": {
            "ece": "冻结的 JSON 契约与本地 eval 的 prompt 都没有 confidence 字段，"
                   "ECE 无定义 → task_a.ece 为 null；本地微调模型同口径也是 null，可比较。",
            "trace": "pred trace 长度随帧数（5/6/7/8）→ 线性重采样到 8 点后与 gold(8) 比；"
                     "本地 eval 遇非 8 点 pred 直接跳过，故 n 可能略大。",
            "mixed_type": "encoder_decoder.mixed_type 与 eval_local 同定义（gold/pred 都非空才配对）；"
                          "mixed_type_strict_mixed_gold 为 gold=mixed 的 44 条上、缺预测算错。",
        },
    }
    if mode == "schema":
        metrics["parse"]["json_valid_rate"] = round(valid_json / max(1, n), 4)
        metrics["parse"]["schema_complete_rate"] = round(complete / max(1, n), 4)
        metrics["encoder_decoder"] = encoder_decoder_scores(
            gold_trace, pred_trace, gold_mt, pred_mt, gold_cm, pred_cm)
        # mixed_type strict protocol: on samples whose gold is mixed, a missing or wrong prediction counts as an error
        strict = [(g, p) for g, p in zip(gold_mt, pred_mt) if g in MIXED_TYPES]
        if strict:
            metrics["mixed_type_strict_mixed_gold"] = {
                "n": len(strict),
                "acc": round(sum(1 for g, p in strict if g == p) / len(strict), 4)}
        # comment peak as a confidence proxy (auxiliary metric, not a primary one)
        conf_proxy = [max(c["dist"].values()) if c else None for c in pred_cm]
        correct = [int(a == b) for a, b in zip(gold_stance, pred_stance)]
        e_proxy, _ = M.ece(conf_proxy, correct)
        metrics["ece_comment_peak_proxy"] = None if (e_proxy is None or math.isnan(e_proxy)) else round(e_proxy, 4)
    return clean(metrics)


def finalize_mode(mode: str, recs: list, args, run_meta: dict | None = None) -> dict:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"llm_eval_{mode}.csv"
    json_path = out_dir / f"llm_eval_{mode}.json"
    rows = read_csv_rows(csv_path)
    # On recompute-only runs, reuse the previous run_meta
    if run_meta is None and json_path.exists():
        try:
            prev = json.loads(json_path.read_text(encoding="utf-8"))
            run_meta = {"tokens": prev.get("tokens"), "elapsed_s": prev.get("elapsed_s"),
                        "requests": prev.get("requests"), "retries": prev.get("retries")}
        except (json.JSONDecodeError, OSError):
            run_meta = None
    gold = load_gold(recs)
    metrics = metrics_from_rows(mode, rows, recs, gold, run_meta)
    # Rewrite CSV: dataset order, deduplicated (same id keeps the last row)
    ordered = [rows[r["id"]] for r in recs if r["id"] in rows]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for r in ordered:
            w.writerow({k: r.get(k, "") for k in CSV_COLS})
    json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    ta = metrics["task_a"]
    print(f"  [{mode}] n={metrics['n_eval']} acc={ta['stance_accuracy']} "
          f"macroF1={ta['stance_macro_f1']} UAR={ta['stance_uar']} "
          f"MAE={ta['intensity_mae']} rho={ta['intensity_spearman']}")
    return metrics


# ----------------------------------------------------------------------------
# Two-protocol agreement / illusion check
# ----------------------------------------------------------------------------
def cohen_kappa(pairs: list[tuple[str, str]], labels: tuple = STANCES) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca = Counter(a for a, _ in pairs)
    cb = Counter(b for _, b in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def compare(args, recs: list) -> dict:
    out_dir = Path(args.out)
    zs = read_csv_rows(out_dir / "llm_eval_zero-shot.csv")
    sc = read_csv_rows(out_dir / "llm_eval_schema.csv")
    gold = load_gold(recs)
    pairs, gs = [], []
    int_pairs = []
    both, zs_only, sc_only, both_wrong = 0, 0, 0, 0
    n = 0
    for r in recs:
        rid = r["id"]
        if rid not in zs or rid not in sc:
            continue
        rz, rs = zs[rid], sc[rid]
        if (rz.get("raw") or "").startswith("__ERROR__") or (rs.get("raw") or "").startswith("__ERROR__"):
            continue
        g = gold[rid]
        a = (rz.get("pred_stance") or "").strip()
        b = (rs.get("pred_stance") or "").strip()
        a = a if a in STANCES else "invalid"
        b = b if b in STANCES else "invalid"
        n += 1
        if a in STANCES and b in STANCES:
            pairs.append((a, b))
            gs.append(g["stance"])
        ia, ib = _num(rz.get("pred_intensity")), _num(rs.get("pred_intensity"))
        if ia is not None and ib is not None:
            int_pairs.append((ia, ib))
        za, sb = (a == g["stance"]), (b == g["stance"])
        both += za and sb
        zs_only += za and not sb
        sc_only += (not za) and sb
        both_wrong += (not za) and (not sb)
    n_valid = len(pairs)
    agree = sum(1 for a, b in pairs if a == b) / n_valid if n_valid else None
    # Paired accuracy on the common subset where both protocols are valid (fair comparison)
    zs_acc = sum(1 for (a, _), g in zip(pairs, gs) if a == g) / n_valid if n_valid else None
    sc_acc = sum(1 for (_, b), g in zip(pairs, gs) if b == g) / n_valid if n_valid else None
    disagree = [(a, b, g) for (a, b), g in zip(pairs, gs) if a != b]
    dis_sc_right = sum(1 for a, b, g in disagree if b == g)
    dis_zs_right = sum(1 for a, b, g in disagree if a == g)
    int_mae = sum(abs(a - b) for a, b in int_pairs) / len(int_pairs) if int_pairs else None
    out = {
        "n_common": n,
        "n_valid_stance_pairs": n_valid,
        "stance_agreement": round(agree, 4) if agree is not None else None,
        "cohen_kappa": cohen_kappa(pairs),
        "paired_accuracy": {
            "zero_shot": round(zs_acc, 4) if zs_acc is not None else None,
            "schema": round(sc_acc, 4) if sc_acc is not None else None,
            "schema_minus_zero_shot": round(sc_acc - zs_acc, 4) if zs_acc is not None else None,
        },
        "correctness_overlap": {
            "both_correct": both, "zero_shot_only": zs_only,
            "schema_only": sc_only, "both_wrong": both_wrong},
        "on_disagreements": {
            "n_disagree": len(disagree),
            "schema_matches_gold": dis_sc_right,
            "zero_shot_matches_gold": dis_zs_right,
            "neither": len(disagree) - dis_sc_right - dis_zs_right,
        },
        "intensity_between_modes": {
            "n": len(int_pairs),
            "mae": round(int_mae, 4) if int_mae is not None else None,
            "exact": round(sum(1 for a, b in int_pairs if a == b) / len(int_pairs), 4) if int_pairs else None,
            "within_1": round(sum(1 for a, b in int_pairs if abs(a - b) <= 1) / len(int_pairs), 4) if int_pairs else None,
            "spearman": round(_nan0(M.spearman([a for a, _ in int_pairs], [b for _, b in int_pairs])), 4)
            if len(int_pairs) >= 3 else None,
        },
        "interpretation": "",
    }
    if out["paired_accuracy"]["schema_minus_zero_shot"] is not None:
        d = out["paired_accuracy"]["schema_minus_zero_shot"]
        out["interpretation"] = (
            f"同一批 {n_valid} 条上 schema 口径比 zero-shot {'高' if d > 0 else ('低' if d < 0 else '持平')}"
            f" {abs(d):.4f} 准确率；两口径 stance 一致率 {out['stance_agreement']}，"
            f"分歧 {len(disagree)} 条中 schema 对 gold {dis_sc_right} 条、zero-shot 对 {dis_zs_right} 条。")
    return clean(out)


def _num(v):
    try:
        f = float(v)
        return f if 1 <= f <= 5 else None
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------------
# Markdown report
# ----------------------------------------------------------------------------
def _fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_markdown(args, metrics: dict) -> Path:
    out_dir = Path(args.out)
    zs = metrics.get("zero-shot", {})
    sc = metrics.get("schema", {})
    cmp_ = metrics.get("compare") or {}
    ta_z, ta_s = zs.get("task_a", {}), sc.get("task_a", {})
    lines = [f"# 云端 LLM 两口径评测报告（{MODEL}）", ""]
    lines += ["固定测试集：`train/dataset_target/test.jsonl`（232 条，情绪内容 + 观众反应双任务）。",
              "本地对照：Qwen3-VL-4B QLoRA 微调（`train/eval_local.py` 口径）。", ""]
    lines += ["## 口径定义", "",
              "- **zero-shot**：只给 8 帧 + 朴素提示词（四分类 + 强度 1-5），不给 JSON 契约与码表；输出宽松解析。",
              "- **schema**：测试集自带 system + `prompt` 字段（含字段说明），要求严格 JSON："
              "`stance/intensity/mixed_type/trace(8)/comment{dist,dominant,themes}/evidence`。", ""]
    lines += ["## 运行与成本", "",
              "| 口径 | 样本数 | API 成功/失败 | 用时(s) | prompt tok | completion tok | 请求 | 重试 |",
              "|---|---|---|---|---|---|---|---|"]
    for name, m in (("zero-shot", zs), ("schema", sc)):
        tok = m.get("tokens") or {}
        lines.append(f"| {name} | {m.get('n_eval')} | {m.get('n_api_ok')}/{m.get('n_api_failed')} | "
                     f"{m.get('elapsed_s')} | {tok.get('prompt')} | {tok.get('completion')} | "
                     f"{m.get('requests')} | {m.get('retries')} |")
    lines += ["", "> 成本口径：token 数来自每次响应 `usage` 字段的累计；zero-shot 为全量批次实测，"
                  "schema 为 192 条全量批次 + 3 条续跑补跑批次的合计（含 3 条 429 重试后仍失败、补跑成功）。", ""]
    lines += ["", "## 主指标（Task A：内容情绪）", "",
              "| 指标 | zero-shot | schema |", "|---|---|---|"]
    rows = [("accuracy", "stance_accuracy"), ("macro-F1", "stance_macro_f1"),
            ("UAR", "stance_uar"), ("intensity MAE", "intensity_mae"),
            ("intensity Spearman", "intensity_spearman"), ("ECE", "ece")]
    for label, key in rows:
        lines.append(f"| {label} | {_fmt(ta_z.get(key))} | {_fmt(ta_s.get(key))} |")
    lines.append(f"| majority baseline acc | {_fmt(zs.get('majority_baseline_accuracy'))} | "
                 f"{_fmt(sc.get('majority_baseline_accuracy'))} |")
    lines += ["", "> ECE 为 null：冻结的 JSON 契约与本地 eval 的 prompt 都没有 confidence 字段，"
                  "两种口径都不可算（本地微调模型同口径也是 null，保持可比较）。", ""]
    if sc:
        ed = sc.get("encoder_decoder", {})
        tr = ed.get("trace", {})
        mt = ed.get("mixed_type", {})
        cm = ed.get("comment", {})
        lines += ["## schema 口径附加指标（Task B / 结构化输出）", "",
                  "| 指标 | 值 | n |", "|---|---|---|"]
        lines.append(f"| JSON 合法率 | {_fmt(sc.get('parse', {}).get('json_valid_rate'))} | {sc.get('n_eval')} |")
        lines.append(f"| schema 完整率 | {_fmt(sc.get('parse', {}).get('schema_complete_rate'))} | {sc.get('n_eval')} |")
        lines.append(f"| trace MAE | {_fmt(tr.get('mae'))} | {tr.get('n')} |")
        lines.append(f"| trace mean corr（均值曲线） | {_fmt(tr.get('mean_corr'))} | {tr.get('n')} |")
        lines.append(f"| trace 逐条 Pearson 均值 | {_fmt(tr.get('sample_pearson_mean'))} | {tr.get('n_sample_pearson')} |")
        lines.append(f"| trace turn 一致率 | {_fmt(tr.get('turn_acc'))} | {tr.get('n')} |")
        lines.append(f"| mixed_type acc（配对） | {_fmt(mt.get('acc'))} | {mt.get('n')} |")
        st = sc.get("mixed_type_strict_mixed_gold", {})
        lines.append(f"| mixed_type acc（gold=mixed 严格） | {_fmt(st.get('acc'))} | {st.get('n')} |")
        lines.append(f"| comment JS 散度 | {_fmt(cm.get('js_mean'))} | {cm.get('n')} |")
        lines.append(f"| comment dominant acc | {_fmt(cm.get('dominant_acc'))} | {cm.get('n')} |")
        lines += [""]
    if cmp_:
        lines += ["## 两口径一致性（错觉检查）", "",
                  f"- 共同样本：{cmp_.get('n_common')}，stance 均有效 {cmp_.get('n_valid_stance_pairs')}。",
                  f"- stance 一致率：**{_fmt(cmp_.get('stance_agreement'))}**（Cohen's κ = {_fmt(cmp_.get('cohen_kappa'))}）。",
                  f"- 同子集配对准确率：zero-shot {_fmt(cmp_.get('paired_accuracy', {}).get('zero_shot'))}，"
                  f"schema {_fmt(cmp_.get('paired_accuracy', {}).get('schema'))}"
                  f"（差 {_fmt(cmp_.get('paired_accuracy', {}).get('schema_minus_zero_shot'))}）。",
                  f"- 正确性交集：都对 {cmp_.get('correctness_overlap', {}).get('both_correct')}，"
                  f"仅 zero-shot 对 {cmp_.get('correctness_overlap', {}).get('zero_shot_only')}，"
                  f"仅 schema 对 {cmp_.get('correctness_overlap', {}).get('schema_only')}，"
                  f"都错 {cmp_.get('correctness_overlap', {}).get('both_wrong')}。",
                  f"- 分歧 {cmp_.get('on_disagreements', {}).get('n_disagree')} 条：schema 对 gold "
                  f"{cmp_.get('on_disagreements', {}).get('schema_matches_gold')} 条，zero-shot 对 "
                  f"{cmp_.get('on_disagreements', {}).get('zero_shot_matches_gold')} 条。",
                  f"- 强度跨口径：MAE {_fmt(cmp_.get('intensity_between_modes', {}).get('mae'))}，"
                  f"完全一致 {_fmt(cmp_.get('intensity_between_modes', {}).get('exact'))}，"
                  f"±1 内 {_fmt(cmp_.get('intensity_between_modes', {}).get('within_1'))}。", "",
                  f"**判读**：{cmp_.get('interpretation', '')}", ""]
    lines += ["## 产物", "",
              "- `train/report/llm_eval_zero-shot.csv` / `.json`",
              "- `train/report/llm_eval_schema.csv` / `.json`",
              "- `train/report/llm_eval_compare.json`",
              "- `train/report/llm_eval_report.md`（本文件）", ""]
    p = out_dir / "llm_eval_report.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero-shot", "schema", "all"], default="all")
    ap.add_argument("--data", default="train/dataset_target/test.jsonl")
    ap.add_argument("--out", default="train/report")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--recompute", action="store_true", help="不发请求，只从已有 csv 重算 json/报告")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--long-edge", type=int, default=512)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--img-tokens", type=int, default=190, help="用于预估 token（8 帧实测 ≈190/帧）")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.is_absolute():
        data = WS / data
    recs = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not args.out:
        args.out = str(WS / "train" / "report")
    out = Path(args.out)
    if not out.is_absolute():
        out = WS / out
    args.out = str(out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"数据 {data}（{len(recs)} 条）  输出 {out}")
    print(f"模型 {MODEL}  并发 {args.conc}  frames<={args.max_frames}  long_edge={args.long_edge}")
    print(f"session {SESSION}")
    modes = list(MODES) if args.mode == "all" else [args.mode]
    metrics = {}
    t_all = time.time()
    for mode in modes:
        if args.recompute:
            metrics[mode] = finalize_mode(mode, recs, args)
        else:
            metrics[mode] = run_mode(mode, args, recs)
    if args.mode == "all" or (len(modes) == 2):
        cmp_ = compare(args, recs)
        (out / "llm_eval_compare.json").write_text(
            json.dumps(cmp_, ensure_ascii=False, indent=2), encoding="utf-8")
        metrics["compare"] = cmp_
        print("\n=== 一致性 ===")
        print(json.dumps(cmp_, ensure_ascii=False, indent=2))
    rp = write_markdown(args, metrics)
    print(f"\n报告 {rp}")
    print(f"总用时 {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()

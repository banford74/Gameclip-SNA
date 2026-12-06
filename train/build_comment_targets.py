# -*- coding: utf-8 -*-
"""Turn comment data into decoder-side training targets (one target per video).

Data sources (priority order):
  1. D:/ua_data/comment_labels/<aid>.json        labeled with deepseek-v4.1-flash this time (25 comments/video)
     | D:/ua_data/comment_labels_deep/<aid>.json deep-crawl version (up to 8 pages; overrides the shallow one when n is larger)
     for the same video take the directory with the largest n; on a tie take comment_labels
     (source recorded as flash_v1 / flash_deep)
  2. D:/ua_data/comment_vad.jsonl          11-24 legacy three-rater aggregate (fallback)
  3. D:/ua_data/comment_rows.jsonl         legacy per-comment rows (take top_comments / top_terms)

Output:
  train/dataset/comment_targets.jsonl
    {clip_id, game, n, dist:{positive,negative,neutral}, net, mean_vad:{v,a,d},
     dominant, top_terms:[...], top_comments:[{text,digg}], source}

Usage: python train/build_comment_targets.py
"""
from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(__file__).resolve().parent.parent
UA = Path("D:/ua_data")
LABELS = UA / "comment_labels"
DEEP_LABELS = UA / "comment_labels_deep"
CLIPS = WS / "Gameclip-SNA" / "data" / "clips.csv"
OUT = WS / "train" / "dataset" / "comment_targets.jsonl"

STOP = set("这个 那个 什么 怎么 就是 不是 没有 时候 自己 可以 知道 真的 感觉 但是 因为 所以 现在 "
           "我们 你们 他们 一个 一下 这样 那样 还是 已经 还有 这种 那种 哈哈 哈哈哈 笑死 太 了 "
           "的 是 我 你 他 她 它 们 在 有 和 就 都 也 很 要 会 说 看 这 那 吧 啊 吗 呢 哦 呀 嘛".split())


def terms(texts, k=12):
    """Coarse Chinese tokens: grab contiguous 2-4 character Han segments, dropping stopwords and very frequent function words."""
    cnt = collections.Counter()
    for t in texts:
        for seg in re.findall(r"[\u4e00-\u9fff]{2,4}", t or ""):
            if seg in STOP or len(seg) < 2:
                continue
            cnt[seg] += 1
    return [w for w, c in cnt.most_common(k * 3) if c >= 2][:k]


def load_new_labels(specs=None):
    """Read multiple label dirs; for the same video keep the one with the largest n
    (on a tie, the higher-priority dir earlier in the list).

    specs: [(dir Path, source name), ...], defaulting to [(comment_labels, flash_v1),
    (comment_labels_deep, flash_deep)]. Returns {aid: (label_dict, source)}.
    """
    if specs is None:
        specs = [(LABELS, "flash_v1"), (DEEP_LABELS, "flash_deep")]
    out = {}
    for d_dir, src in specs:
        if not d_dir.exists():
            continue
        for f in d_dir.glob("*.json"):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not d.get("n"):
                continue
            aid = str(d.get("aweme_id") or f.stem)
            cur = out.get(aid)
            if cur is None or int(d["n"]) > int(cur[0]["n"]):
                out[aid] = (d, src)
    return out


def load_old_vad():
    out = {}
    p = UA / "comment_vad.jsonl"
    if p.exists():
        for line in p.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[str(r["aweme_id"])] = r
    return out


def load_old_rows():
    out = collections.defaultdict(list)
    p = UA / "comment_rows.jsonl"
    if p.exists():
        for line in p.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[str(r["aweme_id"])].append(r)
    return out


def main() -> None:
    new = load_new_labels()
    old = load_old_vad()
    rows_by = load_old_rows()
    clips = {r["clip_id"]: r for r in csv.DictReader(CLIPS.open(encoding="utf-8-sig", newline=""))}
    OUT.parent.mkdir(parents=True, exist_ok=True)

    n_out = n_new = n_deep = n_old = 0
    with OUT.open("w", encoding="utf-8") as f:
        for cid, clip in clips.items():
            pair = new.get(cid)
            nl = pair[0] if pair else None
            ov = old.get(cid)
            if not nl and not ov:
                continue
            if nl:
                n, dist, net, mvd = nl["n"], nl.get("dist") or {}, float(nl.get("net") or 0.0), nl.get("mean_vad") or {}
                comments = nl.get("comments") or []
                src = pair[1]
            else:
                n = ov.get("n", 0)
                dist = ov.get("dist") or {}
                net = float(ov.get("net", 0.0))
                mvd = (ov.get("mean_vad_llm") or {})
                comments = rows_by.get(cid, [])
                src = "old_3rater"
            if n <= 0:
                continue
            rec = {
                "clip_id": cid,
                "game": clip.get("game", ""),
                "n": n,
                "dist": {k: round(float(dist.get(k, 0.0)), 4) for k in ("positive", "negative", "neutral")},
                "net": round(net, 4),
                "mean_vad": {k: round(float(mvd.get(k, 0.0) or 0.0), 3) for k in ("v", "a", "d")},
                "dominant": max(
                    ("positive", "negative", "neutral"),
                    key=lambda k: float(dist.get(k, 0.0)),
                ) if dist else "",
                "top_terms": terms([c.get("text", "") for c in comments]),
                "top_comments": [
                    {"text": (c.get("text") or "")[:80], "digg": int(c.get("digg") or 0)}
                    for c in sorted(comments, key=lambda x: -int(x.get("digg") or 0))[:8]
                ],
                "source": src,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_out += 1
            if src == "flash_deep":
                n_deep += 1
            elif src == "flash_v1":
                n_new += 1
            else:
                n_old += 1
    print(f"写出 {OUT}：{n_out} 条视频目标（flash_v1 {n_new} / flash_deep {n_deep} / 旧聚合 {n_old}），"
          f"覆盖 {n_out}/{len(clips)} = {n_out / len(clips) * 100:.1f}%")


if __name__ == "__main__":
    main()

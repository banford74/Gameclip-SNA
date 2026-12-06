# -*- coding: utf-8 -*-
"""Turn human annotations + clips metadata + extracted key frames into SFT train/test sets.

Cleaning rules
  1. Drop test/probe rows (annotator=test, clip_id=__probe__, notes containing e2e/probe)
  2. Multiple submissions for the same clip → keep the latest; fill empty fields (take non-empty
     values from the clip's other submissions)
  3. Drop entries carrying a source flag (unrelated / video missing / no video / duplicate / official)
  4. stance must be one of the four classes; P/R codes must match the P###/R### shape, invalid codes dropped
  5. Must have extracted frames (otherwise it cannot be trained on)

Output (train/dataset/)
  train.jsonl  training set
  test.jsonl   locked test set (stratified sampling, 15-20%)
  oos.jsonl    flagged boundary samples (official/unrelated etc.), only for generalization/robustness eval
  stats.json   distribution statistics

Usage: python train/build_dataset.py [--test-ratio 0.18] [--seed 20261202]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLIPS_CSV, CODE_RE, FLAG_DROP, FRAMES_DIR, OUT_DIR, SHEET_CSV,  # noqa: E402
                    STANCES, SYSTEM_PROMPT, USER_TEMPLATE, USER_TEMPLATE_NC, norm_stance,
                    split_codes, user_content, target_json)

TRAJ_JSONL = OUT_DIR / "trajectories.jsonl"
COMMENT_JSONL = OUT_DIR / "comment_targets.jsonl"
BOARD_JSONL = Path("D:/ua_data/feed_meta_board.jsonl")


def load_board() -> dict[str, dict]:
    """clip_id -> authoritative feed metadata (desc/author/duration_ms).

    Note: the notes column of clips.csv holds tier descriptions ("long video 342s (>60s kept)" etc.),
    which must not be fed to the model as a title -- that is label leakage + noise; the real
    title/author come from the feed API.
    """
    out: dict[str, dict] = {}
    if not BOARD_JSONL.exists():
        return out
    with BOARD_JSONL.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = str(r.get("aweme_id") or "")
            if cid:
                out[cid] = r
    return out



def load_trajectories() -> dict[str, dict]:
    """clip_id -> 8-point emotion curve record (output of train/traj_generate.js)."""
    out: dict[str, dict] = {}
    if not TRAJ_JSONL.exists():
        return out
    with TRAJ_JSONL.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = str(r.get("clip_id") or "")
            v = r.get("v") or []
            if not cid or len(v) != 8:
                continue
            out[cid] = {
                "v": [round(float(x), 4) for x in v],
                "mean": round(float(r.get("mean") or 0), 4),
                "delta": round(float(r.get("delta") or 0), 4),
                "turn": r.get("turn") or "none",
                "mixed_type": r.get("mixed_type") or "none",
                "irony": bool(r.get("irony")),
            }
    return out


def load_annotations() -> dict[str, dict]:
    """clip_id -> merged annotation (for multiple rows of the same clip keep the latest, fill empty fields from old values)."""
    if not SHEET_CSV.exists():
        raise SystemExit(f"找不到标注导出 {SHEET_CSV}，先跑导出脚本")
    rows = list(csv.DictReader(open(SHEET_CSV, encoding="utf-8-sig", newline="")))
    rows.sort(key=lambda r: r.get("annotated_at") or "")
    merged: dict[str, dict] = {}
    for r in rows:
        cid = (r.get("clip_id") or "").strip()
        ann = (r.get("annotator") or "").strip().lower()
        blob = f"{r.get('evidence','')} {r.get('notes','')}".lower()
        if not cid or cid in ("__probe__",) or ann in ("test", "probe"):
            continue
        if "e2e" in blob or "probe" in blob or "self-test" in blob:
            continue
        prev = merged.get(cid, {})
        cur = dict(prev)
        for k in ("stance", "intensity", "p_codes", "r_codes", "evidence", "notes",
                  "annotator", "annotated_at", "confidence"):
            v = (r.get(k) or "").strip()
            if v:
                cur[k] = v
        cur["n_submits"] = int(prev.get("n_submits", 0)) + 1
        merged[cid] = cur
    return merged


def load_comment_targets() -> dict[str, dict]:
    """clip_id -> decoder supervision target (output of train/build_comment_targets.py).

    Normalized into the training form {dist:{positive,neutral,negative}, dominant, themes};
    themes take the first 3 top_terms (multi-word phrases are split on `|` or the ideographic comma).
    """
    out: dict[str, dict] = {}
    if not COMMENT_JSONL.exists():
        return out
    with COMMENT_JSONL.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = str(r.get("clip_id") or "")
            dist = r.get("dist") or {}
            if not cid or not dist:
                continue
            try:
                pos = float(dist.get("positive") or dist.get("pos") or 0)
                neu = float(dist.get("neutral") or dist.get("neu") or 0)
                neg = float(dist.get("negative") or dist.get("neg") or 0)
            except (TypeError, ValueError):
                continue
            total = pos + neu + neg
            if total <= 0:
                continue
            themes = []
            for t in (r.get("top_terms") or [])[:6]:
                t = str(t).strip()
                if not t:
                    continue
                for part in re.split(r"[|、,，]", t):
                    part = part.strip()
                    if part and part not in themes:
                        themes.append(part)
                if len(themes) >= 3:
                    break
            out[cid] = {
                "dist": {"positive": round(pos / total, 3),
                         "neutral": round(neu / total, 3),
                         "negative": round(neg / total, 3)},
                "dominant": (r.get("dominant") or "").strip() or None,
                "themes": themes[:3],
                "n": int(r.get("n") or 0),
            }
    return out


def frame_list(cid: str, n: int = 8) -> list[str]:
    d = FRAMES_DIR / cid
    if not d.exists():
        return []
    fs = sorted(d.glob("f_*.jpg"))[:n]
    return [str(p) for p in fs]


def make_record(cid: str, clip: dict, ann: dict, images: list[str],
                traj: dict | None = None, comment: dict | None = None,
                board: dict | None = None, with_codes: bool = False) -> dict | None:
    stance = norm_stance(ann.get("stance", ""))
    if not stance:
        return None
    p_codes = [c for c in split_codes(ann.get("p_codes", "")) if CODE_RE.match(c) and c[0] == "P"]
    r_codes = [c for c in split_codes(ann.get("r_codes", "")) if CODE_RE.match(c) and c[0] == "R"]
    intensity = ann.get("intensity", "").strip()
    try:
        intensity = int(float(intensity)) if intensity else None
    except ValueError:
        intensity = None
    if intensity is not None and not 1 <= intensity <= 5:
        intensity = None
    t = traj or {}
    # mixed_type only makes sense when stance=mixed: a flat curve (turn=none) mixed becomes coexist (both present)
    mt = t.get("mixed_type")
    if stance != "mixed":
        mt = None
    elif mt in (None, "", "none"):
        mt = "coexist"
    b = board or {}
    desc = (b.get("desc") or "").strip() or (clip.get("format") or "").strip() or "（无标题）"
    author = (b.get("author") or "").strip()
    dur_ms = b.get("duration_ms")
    duration = round(dur_ms / 1000, 1) if isinstance(dur_ms, (int, float)) and dur_ms else (clip.get("duration_sec") or "?")
    tpl = USER_TEMPLATE if with_codes else USER_TEMPLATE_NC
    user = tpl.format(game=clip.get("game", ""), desc=desc, author=author or "-",
                      duration=duration, n_frames=len(images))
    target = target_json(stance, intensity, p_codes, r_codes,
                         (ann.get("evidence") or "").strip(),
                         trace=t.get("v"), mixed_type=mt,
                         comment=({k: v for k, v in comment.items() if k != "n"} if comment else None),
                         with_codes=with_codes)
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content(len(images), user)},
        {"role": "assistant", "content": target},
    ]
    return {
        "id": cid,
        "images": images,
        "messages": msgs,
        "prompt": user,
        "target": target,
        # frame-level emotion curve (encoder supervision target): 8-point valence + derived fields; None if absent
        "traj": traj,
        # audience reaction (decoder supervision target): dist/dominant/themes; None if absent
        "comment": comment,
        "meta": {
            "game": clip.get("game", ""),
            "stance": stance,
            "intensity": intensity,
            "n_p": len(p_codes),
            "n_r": len(r_codes),
            "flag": clip.get("flag", ""),
            "duration": clip.get("duration_sec", ""),
            "annotator": ann.get("annotator", ""),
            "has_traj": bool(traj),
            "mixed_type": (traj or {}).get("mixed_type"),
            "has_comment": bool(comment),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-ratio", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--tiers", default="", help="keep only these tiers (comma-separated): target,long_tail,new_crawl")
    ap.add_argument("--out", default="", help="output directory, default train/dataset")
    ap.add_argument("--keep-codes", action="store_true",
                    help="keep legacy P/R codes as supervision targets (dropped by default: the old code table "
                         "is deprecated; v1 only learns stance/intensity/trace/comment)")
    args = ap.parse_args()

    clips = {r["clip_id"]: r for r in csv.DictReader(open(CLIPS_CSV, encoding="utf-8-sig", newline=""))}
    anns = load_annotations()
    trajs = load_trajectories()
    comments = load_comment_targets()
    boards = load_board()
    print(f"标注（合并后）{len(anns)} 条；clips {len(clips)} 条；轨迹 {len(trajs)} 条；"
          f"评论目标 {len(comments)} 条；feed 元数据 {len(boards)} 条；"
          f"监督码={'保留 P/R' if args.keep_codes else '不含 P/R'}")

    keep, oos, dropped = [], [], collections.Counter()
    for cid, ann in anns.items():
        clip = clips.get(cid)
        if not clip:
            dropped["不在 clips.csv"] += 1
            continue
        flag = (clip.get("flag") or "").strip()
        imgs = frame_list(cid, args.n_frames)
        rec = make_record(cid, clip, ann, imgs, trajs.get(cid), comments.get(cid),
                          board=boards.get(cid), with_codes=args.keep_codes)
        if rec is None:
            dropped["stance 非法/空"] += 1
            continue
        if flag in FLAG_DROP:
            oos.append(rec)
            dropped[f"标记:{FLAG_DROP[flag]}"] += 1
            continue
        if not imgs:
            dropped["没有抽帧"] += 1
            continue
        keep.append(rec)

    # content-level dedupe: for the same (game, target JSON, frame count) with identical frame MD5 keep only one
    seen: dict[str, str] = {}
    uniq = []
    for rec in keep:
        h = hashlib.md5()
        for p in rec["images"]:
            h.update(Path(p).read_bytes()[:65536])
        key = f"{rec['meta']['game']}|{h.hexdigest()}"
        if key in seen:
            dropped["重复帧内容"] += 1
            continue
        seen[key] = rec["id"]
        uniq.append(rec)
    keep = uniq

    # keep only the specified tiers (target / long_tail / new_crawl)
    if args.tiers:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "portfolio" / "eval"))
        from tiers import tier_of  # noqa: E402
        want = {t.strip() for t in args.tiers.split(",") if t.strip()}
        before = len(keep)
        keep = [r for r in keep if tier_of(clips[r["id"]]) in want]
        dropped[f"非指定档({args.tiers})"] += before - len(keep)

    # stratified split: game × stance
    rnd = random.Random(args.seed)
    strata: dict[tuple, list[dict]] = collections.defaultdict(list)
    for rec in keep:
        strata[(rec["meta"]["game"], rec["meta"]["stance"])].append(rec)
    train, test = [], []
    for key, items in strata.items():
        rnd.shuffle(items)
        n_test = max(1, round(len(items) * args.test_ratio)) if len(items) >= 4 else 0
        test.extend(items[:n_test])
        train.extend(items[n_test:])
    train.sort(key=lambda r: r["id"])
    test.sort(key=lambda r: r["id"])
    oos.sort(key=lambda r: r["id"])

    out_dir = Path(args.out) if args.out else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("train", train), ("test", test), ("oos", oos)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for rec in data:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "n_train": len(train),
        "n_test": len(test),
        "n_oos": len(oos),
        "train_by_game": dict(collections.Counter(r["meta"]["game"] for r in train)),
        "test_by_game": dict(collections.Counter(r["meta"]["game"] for r in test)),
        "train_by_stance": dict(collections.Counter(r["meta"]["stance"] for r in train)),
        "test_by_stance": dict(collections.Counter(r["meta"]["stance"] for r in test)),
        "dropped": dict(dropped),
        "avg_frames": round(sum(len(r["images"]) for r in train) / max(1, len(train)), 2),
        "n_traj": sum(1 for r in train + test if r.get("traj")),
        "traj_coverage": round(sum(1 for r in train + test if r.get("traj")) / max(1, len(train) + len(test)), 3),
        "n_comment": sum(1 for r in train + test if r.get("comment")),
        "comment_coverage": round(sum(1 for r in train + test if r.get("comment")) / max(1, len(train) + len(test)), 3),
        "seed": args.seed,
        "test_ratio": args.test_ratio,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\n写到 {out_dir}")


if __name__ == "__main__":
    main()

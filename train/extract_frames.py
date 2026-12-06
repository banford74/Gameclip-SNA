# -*- coding: utf-8 -*-
"""Batch frame extraction: sample N frames at uniform time points, resize the long edge to 768px,
and write to D:/ua_data/frames_v2/<clip_id>/.

Usage:
    python train/extract_frames.py            # all clips in clips.csv that have a local video
    python train/extract_frames.py --only-new # only fill in the ones not extracted yet
    python train/extract_frames.py --n 8 --workers 6
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLIPS_CSV, FRAMES_DIR, PREVIEWS_DIR  # noqa: E402

FFMPEG = "ffmpeg"


def find_video(clip_id: str, row: dict) -> Path | None:
    for p in (PREVIEWS_DIR / f"{clip_id}.mp4",
              PREVIEWS_DIR / f"{clip_id}.mov",
              Path("D:/ua_data/media") / f"{clip_id}.mp4"):
        if p.exists() and p.stat().st_size > 1024:
            return p
    f = (row.get("file") or "").strip()
    if f:
        for base in (PREVIEWS_DIR, Path("D:/ua_data/media"), Path("D:/ua_data/raw")):
            p = base / f
            if p.exists() and p.stat().st_size > 1024:
                return p
    return None


def already_done(clip_id: str, n: int) -> bool:
    d = FRAMES_DIR / clip_id
    return d.exists() and len(list(d.glob("f_*.jpg"))) >= max(1, n // 2)


def probe_duration(video: Path) -> float | None:
    """Real duration (duration_sec in clips.csv is the original clip length; preview mp4s are often truncated)."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(video)],
            capture_output=True, text=True, timeout=30)
        v = float((r.stdout or "").strip())
        return v if v > 0 else None
    except Exception:  # noqa: BLE001
        return None


def extract(video: Path, out_dir: Path, n: int, dur: float | None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    real = probe_duration(video) or dur
    scale = "scale='if(gt(iw,ih),768,-2)':'if(gt(iw,ih),-2,768)'"
    if real and real > 0.4:
        fps = min(n / real, 30.0)          # sample n frames uniformly
        vf = f"fps={fps:.6f},{scale}"
    else:
        vf = f"fps=2,{scale}"
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", str(video),
           "-vf", vf, "-frames:v", str(n), "-q:v", "3",
           str(out_dir / "f_%02d.jpg")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        # fallback: a single frame (the fps filter fails on some videos)
        cmd2 = [FFMPEG, "-y", "-loglevel", "error", "-i", str(video),
                "-vf", "select=eq(n\\,5),scale='if(gt(iw,ih),768,-2)':'if(gt(iw,ih),-2,768)'",
                "-frames:v", "1", "-q:v", "3", str(out_dir / "f_00.jpg")]
        subprocess.run(cmd2, capture_output=True, text=True)
        raise RuntimeError((r.stderr or "").strip()[:160] or "ffmpeg failed")
    return len(list(out_dir.glob("f_*.jpg")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only-new", action="store_true")
    ap.add_argument("--redo-sparse", type=int, default=0,
                    help="re-extract entries that have fewer frames than this (e.g. --redo-sparse 5)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open(CLIPS_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    todo = []
    for r in rows:
        cid = r["clip_id"]
        if args.only_new and already_done(cid, args.n):
            continue
        if args.redo_sparse:
            d = FRAMES_DIR / cid
            have = len(list(d.glob("f_*.jpg"))) if d.exists() else 0
            if have >= args.redo_sparse:
                continue
        v = find_video(cid, r)
        if not v:
            continue
        dur = None
        try:
            d = float(r.get("duration_sec") or 0)
            dur = d if d > 0 else None
        except ValueError:
            dur = None
        todo.append((cid, v, dur))
    if args.limit:
        todo = todo[:args.limit]
    print(f"待抽帧 {len(todo)} 条（本地缺视频的自动跳过）")

    ok = err = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(extract, v, FRAMES_DIR / cid, args.n, dur): cid
                for cid, v, dur in todo}
        for i, fu in enumerate(as_completed(futs), 1):
            cid = futs[fu]
            try:
                fu.result()
                ok += 1
            except Exception as exc:  # noqa: BLE001
                err += 1
                if err <= 10:
                    print(f"  [err] {cid}: {str(exc)[:120]}")
            if i % 50 == 0:
                el = time.time() - t0
                print(f"  {i}/{len(todo)} ok={ok} err={err} {el:.0f}s "
                      f"({el / i:.2f}s/条, 预计剩 {el / i * (len(todo) - i) / 60:.1f} 分钟)")
    print(f"完成 ok={ok} err={err} 用时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()

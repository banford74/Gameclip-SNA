# -*- coding: utf-8 -*-
"""Evaluation metrics: aligned with the assessment criteria of the course proposal (CSS5230 proposal).

Task A: macro-F1, UAR (unbiased average recall), ordinal MAE (intensity), Spearman ρ (intensity), ECE.
Task B: Jensen–Shannon divergence (comment sentiment distribution) + ECE.
Statistics: bootstrap 95% CI; Wilcoxon signed-rank + Holm–Bonferroni multiple-comparison correction.

Dependencies: numpy only (already in the venv); scipy is not pulled in.
"""
from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

import numpy as np

STANCES = ["positive", "mixed", "neutral", "negative"]
INTENSITY_ORDER = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> tuple[float, dict]:
    per = {}
    for lb in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p != lb)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[lb] = {"precision": round(prec, 4), "recall": round(rec, 4),
                   "f1": round(f1, 4), "support": sum(1 for t in y_true if t == lb)}
    macro = sum(v["f1"] for v in per.values()) / len(labels) if labels else 0.0
    return macro, per


def uar(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    """Unbiased Average Recall: arithmetic mean of per-class recall (robust to class imbalance)."""
    recalls = []
    for lb in labels:
        n = sum(1 for t in y_true if t == lb)
        if n == 0:
            continue
        recalls.append(sum(1 for t, p in zip(y_true, y_pred) if t == lb and p == lb) / n)
    return sum(recalls) / len(recalls) if recalls else 0.0


def ordinal_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    vals = [(a, b) for a, b in zip(y_true, y_pred) if a is not None and b is not None]
    if not vals:
        return float("nan")
    return sum(abs(a - b) for a, b in vals) / len(vals)


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (handles ties)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    # handle ties: equal values get the average rank
    sorted_x = x[order]
    i = 0
    while i < len(sorted_x):
        j = i
        while j + 1 < len(sorted_x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        if j > i:
            avg = (i + 1 + j + 1) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def spearman(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    vals = [(a, b) for a, b in zip(y_true, y_pred) if a is not None and b is not None]
    if len(vals) < 3:
        return float("nan")
    a = np.asarray([v[0] for v in vals], dtype=float)
    b = np.asarray([v[1] for v in vals], dtype=float)
    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / denom) if denom else float("nan")


def _finite(x, nd=4):
    """NaN/inf -> None so the JSON stays valid; otherwise round."""
    try:
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return round(float(x), nd)
    except Exception:
        return None


def ece(confidences: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> tuple[float, list]:
    """Expected Calibration Error. correct is 0/1."""
    pairs = [(c, k) for c, k in zip(confidences, correct) if c is not None]
    if not pairs:
        return float("nan"), []
    bins = [[] for _ in range(n_bins)]
    for c, k in pairs:
        idx = min(n_bins - 1, max(0, int(c * n_bins)))
        bins[idx].append((c, k))
    total = len(pairs)
    out, rows = 0.0, []
    for i, b in enumerate(bins):
        if not b:
            continue
        acc = sum(k for _, k in b) / len(b)
        conf = sum(c for c, _ in b) / len(b)
        gap = abs(acc - conf)
        out += len(b) / total * gap
        rows.append({"bin": i / n_bins, "n": len(b), "acc": round(acc, 4),
                     "conf": round(conf, 4), "gap": round(gap, 4)})
    return out, rows


def js_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-8) -> float:
    """Jensen–Shannon divergence (natural log, range 0..ln2)."""
    p = [max(eps, float(x)) for x in p]
    q = [max(eps, float(x)) for x in q]
    sp, sq = sum(p), sum(q)
    p = [x / sp for x in p]
    q = [x / sq for x in q]
    m = [(a + b) / 2 for a, b in zip(p, q)]
    kl = lambda a, b: sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 42) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    arr = list(values)
    stats = []
    for _ in range(n_boot):
        sample = [arr[rng.randrange(len(arr))] for _ in range(len(arr))]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[int((1 - alpha / 2) * n_boot) - 1]
    return lo, hi


def paired_bootstrap_diff(correct_a: Sequence[float], correct_b: Sequence[float],
                          n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired accuracy difference of two systems on the same sample set + bootstrap CI."""
    assert len(correct_a) == len(correct_b)
    rng = random.Random(seed)
    diffs = [a - b for a, b in zip(correct_a, correct_b)]
    idx = list(range(len(diffs)))
    stats = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(len(idx))] for _ in idx]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    mean = sum(diffs) / len(diffs) if diffs else 0.0
    return {"mean_diff": round(mean, 4),
            "ci95": [round(stats[int(0.025 * n_boot)], 4), round(stats[int(0.975 * n_boot) - 1], 4)]}


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> dict:
    """Paired Wilcoxon signed-rank test (normal approximation, ties and zero diffs handled). Returns z and two-sided p."""
    diffs = [x - y for x, y in zip(a, b) if x != y]
    if len(diffs) < 10:
        return {"n": len(diffs), "z": None, "p": None, "note": "样本<10，不做正态近似"}
    ranks = _rank(np.abs(np.asarray(diffs, dtype=float)))
    w_pos = sum(r for r, d in zip(ranks, diffs) if d > 0)
    n = len(diffs)
    mean = n * (n + 1) / 4
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    z = (w_pos - mean) / sd if sd else 0.0
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))
    return {"n": n, "w_plus": float(w_pos), "z": round(z, 4), "p": round(p, 6)}


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted([(k, v) for k, v in pvals.items() if v is not None], key=lambda x: x[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - i)))
        out[k] = round(adj, 6)
        prev = adj
    return out


def summarize_task_a(gold: dict, pred: dict, labels: Sequence[str] = STANCES) -> dict:
    """gold/pred in the form {'stance': [], 'intensity': [], 'confidence': []}."""
    from collections import Counter

    y_true, y_pred = gold["stance"], pred["stance"]
    acc = sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, len(y_true))
    macro, per = macro_f1(y_true, y_pred, labels)
    correct = [1.0 if a == b else 0.0 for a, b in zip(y_true, y_pred)]
    lo, hi = bootstrap_ci(correct)
    e, bins = ece(pred.get("confidence") or [None] * len(y_true), [int(c) for c in correct])
    return {
        "n": len(y_true),
        "stance_accuracy": round(acc, 4),
        "stance_accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "stance_macro_f1": round(macro, 4),
        "stance_uar": round(uar(y_true, y_pred, labels), 4),
        "intensity_mae": round(ordinal_mae(gold.get("intensity") or [], pred.get("intensity") or []), 4),
        "intensity_spearman": _finite(spearman(gold.get("intensity") or [], pred.get("intensity") or [])),
        "ece": _finite(e),
        "ece_bins": bins,
        "per_stance": per,
        "confusion": dict(Counter(f"{a}->{b}" for a, b in zip(y_true, y_pred))),
    }

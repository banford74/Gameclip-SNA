"""Offline Task B baselines: Audience-Prior Null and Stance-conditioned copy.

Both references are fitted on the TRAIN split and evaluated on the TEST split
(no GPU needed), so the reported numbers are honest lower bounds rather than
in-sample fits:
  - Audience-Prior Null: always predict the training split's mean dist.
  - Stance-conditioned copy: predict the mean dist of training clips sharing
    the gold stance of the test clip (fallback: train prior).
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from metrics import js_divergence  # noqa: E402

CLS = ["positive", "neutral", "negative"]
TRAIN = Path(__file__).parent / "dataset_target" / "train.jsonl"
TEST = Path(__file__).parent / "dataset_target" / "test.jsonl"


def vec(dist):
    v = [max(0.0, float(dist.get(c) or 0.0)) for c in CLS]
    s = sum(v)
    return [x / s for x in v] if s > 0 else [1 / 3] * 3


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            tgt = d["target"] if isinstance(d["target"], dict) else json.loads(d["target"])
            if d.get("comment") and d["comment"].get("dist"):
                rows.append((tgt["stance"], vec(d["comment"]["dist"]),
                             d["comment"].get("dominant")))
    return rows


def main():
    train = load(TRAIN)
    test = load(TEST)
    print(f"train rows with comment_dist: {len(train)}  test rows: {len(test)}")

    prior = [0.0] * 3
    for _, v, _ in train:
        for i in range(3):
            prior[i] += v[i]
    prior = [x / len(train) for x in prior]

    by_stance = {}
    for s, v, _ in train:
        by_stance.setdefault(s, []).append(v)
    cond = {s: [sum(c) / len(vs) for c in zip(*vs)] for s, vs in by_stance.items()}
    print("train stance counts:", {s: len(vs) for s, vs in by_stance.items()})

    js_null = [js_divergence(v, prior) for _, v, _ in test]
    js_cond = [js_divergence(v, cond.get(s, prior)) for s, v, _ in test]
    print("Audience-Prior Null (train prior): JS mean=%.4f median=%.4f"
          % (statistics.mean(js_null), statistics.median(js_null)))
    print("Stance-conditioned (train means):  JS mean=%.4f median=%.4f"
          % (statistics.mean(js_cond), statistics.median(js_cond)))

    corpus_argmax = CLS[prior.index(max(prior))]
    dom_null = sum(1 for _, _, dom in test if dom == corpus_argmax) / len(test)
    cond_argmax = {s: CLS[c.index(max(c))] for s, c in cond.items()}
    dom_cond = sum(1 for s, _, dom in test
                   if dom == cond_argmax.get(s, corpus_argmax)) / len(test)
    print("train argmax=%s  null dominant_acc=%.4f" % (corpus_argmax, dom_null))
    print("cond argmax=%s  cond dominant_acc=%.4f" % (cond_argmax, dom_cond))


if __name__ == "__main__":
    main()

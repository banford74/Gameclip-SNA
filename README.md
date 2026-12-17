# Splits and reproduction data

All files are JSONL, one record per clip. They are copies of the exact files used for training and
evaluation (see paper §3.2 and §4.2); `id` is the Douyin aweme id.

| file | records | notes |
|---|---:|---|
| `target_train.jsonl` | 1,049 | primary (target-tier) training split, **audited gold v2**: `target` = gold v2, `meta.stance` = pre-audit round-1 label |
| `target_test.jsonl` | 232 | primary test split, **audited gold v2**: 126 positive / 23 negative / 55 neutral / 28 mixed (all B-arm, A-arm, M-arm and cloud numbers in the paper) |
| `target_train_preaudit.jsonl` | 1,049 | pre-audit gold v1 snapshot of the training split (526 / 235 / 205 / 83) |
| `target_test_preaudit.jsonl` | 232 | pre-audit gold v1 snapshot of the test split (117 / 52 / 44 / 19) |
| `target_oos.jsonl` | 112 | out-of-scope clips (placed at crawl time, removed before labeling); shared with the all-tier split, never trained or evaluated |
| `all_train.jsonl` | 1,679 | all-tier training split (superset of target train; round-1 labels) |
| `all_test.jsonl` | 369 | all-tier test split (round-1 labels) |
| `comment_targets.jsonl` | 1,658 | clip-level comment-polarity targets (3-class simplex per clip) |
| `trajectories.jsonl` | 1,980 | clip-level emotion trajectories (8 fixed points, model-produced) |

Record fields: `id`, `images` (frames), `messages` (chat-format input), `prompt`, `target` (JSON
string: stance, intensity, mixed_type, trace, evidence), `traj`, `comment` (simplex distribution,
dominant, themes), `meta` (game, stance, intensity, flags, annotator, etc.).

**Label audit (round 2).** All 249 mixed-labelled candidates were targeted: 52 human-reviewed (all 44
test + 8 train) and 197 model-adjudicated. 28 labels flipped (test 16: 9 mixed→positive, 4→negative,
3→neutral; train 12: 10→positive, 1→neutral, 1→negative). The audited labels are in `target_*.jsonl`
(`target` field); the pre-audit labels are the `*_preaudit.jsonl` snapshots and the `meta.stance`
field. For the records that were not touched by the audit, `target` and `meta.stance` agree.

The 112 out-of-scope clips + 3 clips without valid frames explain the step from 2,163 labeled clips to
the 2,048 that enter the splits (2,163 − 112 − 3 = 2,048); target-tier train+test = 1,049 + 232 =
1,281. Exact provenance: `train/dataset*/{train,test,oos}.jsonl` on the authors' machines, built by
`train/build_dataset.py`.

# Splits and reproduction data

All files are JSONL, one record per clip. They are copies of the exact files used for training and
evaluation (see paper §6.1–6.5); `id` is the Douyin aweme id.

| file | records | notes |
|---|---:|---|
| `target_train.jsonl` | 1,049 | primary (target-tier) training split of B1 |
| `target_test.jsonl` | 232 | primary test split, all B-arm and A-arm numbers in the paper |
| `target_oos.jsonl` | 112 | out-of-scope clips (placed at crawl time, removed before labeling); shared with the all-tier split, never trained or evaluated |
| `all_train.jsonl` | 1,679 | all-tier training split (superset of target train) |
| `all_test.jsonl` | 369 | all-tier test split |
| `comment_targets.jsonl` | 1,658 | clip-level comment-polarity targets (3-class simplex per clip) |
| `trajectories.jsonl` | 1,980 | clip-level emotion trajectories (8 fixed points, model-produced) |

Record fields: `id`, `images` (frames), `messages` (chat-format input), `prompt`, `target` (JSON
string: stance, intensity, mixed_type, trace, evidence), `traj`, `comment` (simplex distribution,
dominant, themes), `meta` (game, stance, intensity, flags, annotator, etc.).

The 112 out-of-scope clips + 3 clips without valid frames explain the step from 2,163 labeled clips to
the 2,048 that enter the splits (2,163 − 112 − 3 = 2,048); target-tier train+test = 1,049 + 232 =
1,281. Exact provenance: `train/dataset*/{train,test,oos}.jsonl` on the authors' machines, built by
`train/build_dataset.py`.

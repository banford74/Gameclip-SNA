# Gameclip-SNA 完整数据与训练工作流

本文档是整个项目「从抖音抓取 → 清洗分层 → 人工标注 → 数据集构建 → QLoRA 微调 → 评测 → 发布」的全链路操作手册。
每个环节按 **阶段 → 具体命令 → 产物 → 校验方式** 组织，命令均对应工作区/仓库中真实存在的脚本（2026-12 版）。
参数以脚本源码为准；不确定的参数宁可查脚本也不要猜。

相关文档：
- 标注规范：[ANNOTATION-MANUAL.md](ANNOTATION-MANUAL.md)
- 码表 v2（AT 两层码，二轮起启用）：[codebook_v2_proposal.md](../configs/codebook_v2_proposal.md)、[codebook_v2.json](../configs/codebook_v2.json)；
  一轮 P/R 存档：[PR-LABEL-SYSTEM.md](PR-LABEL-SYSTEM.md)、[CODEBOOK-EVOLUTION.md](CODEBOOK-EVOLUTION.md)
- 抖音下载细节：[DOUYIN-DOWNLOAD-PLAYBOOK.md](DOUYIN-DOWNLOAD-PLAYBOOK.md)
- 在线标注入口：<https://banford74.github.io/Gameclip-SNA/>

## 0. 目录约定与总览

| 位置 | 作用 | 是否进仓库 |
| --- | --- | --- |
| `Gameclip-SNA/` | 仓库副本（`src/` AI 预标、`scripts/` 标注系统、`data/` 表格、`docs/` 页面、`portfolio/` 求职切片） | 是 |
| `train/` | 帧抽取、数据集构建、QLoRA 训练、本地评测 | 否（工作区，权重/数据量大） |
| `_probe/` | 抓取、清洗、分层、推送等一次性脚本 | 否 |
| `_push/<日期>_<主题>/` | 推送暂存区；目录内相对路径 **就是** 仓库路径 | 否 |
| `D:/ua_data/` | 原始数据（元数据、预览视频、帧、模型） | 否，绝不入库 |

除特别说明，以下命令都在**工作区根目录**（`Gameclip-SNA/` 的上一级）执行。Python 统一用训练环境
`D:\envs\vlm\Scripts\python.exe`（见阶段 4），或先激活该 venv。

流水线总览：

```
抖音 feed 接口 ──► D:/ua_data/feed_meta_board.jsonl ─┐
                                                     ├─► reselect_target.py ─► Gameclip-SNA/data/clips.csv (2201)
clips.csv + codebook.json ──► make_annotator.py ──► docs/index.html ──► 4 人标注 ──► Google Sheet
                                                                              │
                                                          _sheet_latest.csv ◄─┘
                                                                  │
                    make_gold.py ──► gold.csv / preds.csv        │
                                                                  ▼
D:/ua_data/previews/*.mp4 ──► extract_frames.py ──► D:/ua_data/frames_v2 ──► build_dataset.py
                    ──► train/dataset/{train,test,oos}.jsonl ──► train_qlora.py ──► merge_lora.py
                    ──► eval_local.py ──► train/report/eval/metrics.json
                                                                  │
                    _probe/gh_add_files.js ──► GitHub Pages (banford74.github.io/Gameclip-SNA)
```

当前规模（2026-12-05）：

| 指标 | 数值 |
| --- | --- |
| 总条目 `data/clips.csv` | 2201 |
| 目标集（2026 年 且 feed 赞 ≥1000） | 1319 |
| 长尾（赞 <1000，2026 年） | 729 |
| 范围外（非 2026 / 无关 / 官方 / 重复 / 视频不存在） | 153 |
| 参与标注人数 | 4（`?a=1..4` 分工） |
| 已回收标注（一轮，截至 12-04） | 2304 条（覆盖 2163 个 clip）；二轮 90 条 4 人重叠评测进行中 |
| 数据集切分（全量 `train/dataset`） | train 1679 / test 369 / oos 112（traj 96.7% / comment 81.0%） |
| 数据集切分（目标集 `train/dataset_target`，B 臂训练评测用） | train 1049 / test 232 / oos 112（traj 100% / comment 99.7%） |

---

## A. 数据抓取与清洗

### A1. 抖音视频元数据抓取

```bash
python _probe/fetch_meta_board.py            # 只补缺失的 id，可反复续跑
python _probe/fetch_meta_board.py --all      # 全量重抓
python _probe/fetch_meta_board.py --workers 4
```

- 数据源：aweme feed 接口
  `https://aweme.snssdk.com/aweme/v1/feed/?aweme_id=<aweme_id>&aid=1128&version_code=290100&device_platform=android&os_version=13`
- 请求必须带 Android/浏览器 UA（脚本内置
  `com.ss.android.ugc.aweme/290100 (Linux; U; Android 13; zh_CN)`，并带 Referer），否则部分端点直接 403。
- **最大坑（必须写进代码）**：查询的 `aweme_id` 不存在时，接口不会报错，HTTP 仍然 200，而是返回
  6~7 条**别人的推荐视频**。所以必须校验返回列表里存在 `aweme_id == <查询 id>` 的那条才取字段，否则记为 miss：

  ```python
  hit = next((x for x in j["aweme_list"] if str(x["aweme_id"]) == str(aid)), None)
  ```

- **赞数只信这个 feed 接口的 `digg_count`**。早期抓取把「3.2万」截断成了 3，因此
  `D:/ua_data/results/*/v.json`、`progress.jsonl` 里的 likes/点赞数**不可信**，不能用来做分层。

产物：
- `D:/ua_data/feed_meta_board.jsonl`：每行一条，字段 `aweme_id / create_time / duration_ms / digg / comment / share / collect / desc / author`
- `D:/ua_data/feed_meta_board_miss.txt`：确认拿不到的 id

校验：`feed_meta_board.jsonl` 行数 ≈ 应有 id 数；`miss` 文件里的 id 数就是缺口；随机抽 3 条用
`https://www.douyin.com/video/<id>` 人工核对赞数与日期。

### A2. 发布时间补全（`aweme_id >> 32`）

抖音 `aweme_id` 的高 32 位就是发布 Unix 秒：`publish_time = int(aweme_id) >> 32`。
对没有元数据的条目用它补日期（只补日期精度就够，日级）。已做 2288 条校验：由 id 还原的日期与 feed
返回 `create_time` 的日期**同日中位差 0 天**（最大 5 天，来自时区/跨天），可以作为兜底口径。

```python
from datetime import datetime, timezone, timedelta
ts = int("7xxx") >> 32
print(datetime.fromtimestamp(ts, tz=timezone(timedelta(hours=8))))
```

### A3. 分层口径（目标集 / 长尾 / 范围外）

`_probe/reselect_target.py` 按统一口径重算分层并写回 `clips.csv`（行序不变）：

```bash
python _probe/reselect_target.py                 # dry-run，只打印统计
python _probe/reselect_target.py --floor 1000    # 自定义赞数门槛（默认 1000）
python _probe/reselect_target.py --apply         # 实际写回 clips.csv
```

口径：
- **目标集**：发布时间在 2026 年 且 feed 赞 ≥ `--floor`（默认 1000）
- **长尾**：赞 < 1000 的 2026 年条目（其中逆水寒手游等游戏整体降级）
- **范围外**：非 2026 年、无关内容、官方账号、重复、视频不存在

日期优先级：`board.create_time`（+8h 转为北京时间）→ cross feed 的 `publish_date` → `aweme_id >> 32`。
赞数优先级：board `digg` → manifest `likes` → `results/<id>/v.json`（仅兜底，见 A1 的可信度说明）。

产物：回写的 `Gameclip-SNA/data/clips.csv`；降级条目 `review_status = deprioritized`，
`notes` 写明原因（`降级：非2026（日期）` / `降级：长尾（赞 N < 1000，2026）` / 超 60s 长视频保留）。

校验：复算后应为 **2201 = 目标 1319 + 长尾 729 + 范围外 153**（`portfolio/eval/tiers.py::tier_of`
给出同一口径，可用于断言）。

### A4. 数据质量标记

`_probe/flags_v2.py` 做落盘前的最后一道体检：

```bash
python _probe/flags_v2.py                # dry-run 报告
python _probe/flags_v2.py --apply        # 写回 clips.csv 的 flag 列
python _probe/flags_v2.py --no-network   # 只用本地缓存，不重新探测视频是否还在
```

标记类型（写进 `data/flags.tsv` 和 `clips.csv` 的 `flag` 列）：

| flag | 含义 |
| --- | --- |
| `unrelated` | 与游戏内容无关（生活流、无关搬运等） |
| `official` | 官方账号/官方物料 |
| `duplicate` | 同一条内容重复发布（按 desc + author 判重） |
| `missing` | 视频已不存在/被删 |
| `novideo` | 无可用的视频文件，无法抽帧 |

- 人工可编辑 `Gameclip-SNA/data/flags.tsv`（`clip_id \t flag \t game \t note`）后重跑 `--apply`，
  脚本会保留人工判定并只补新增条目。
- 早期把一批「视频其实还在」的条目误判成 `missing`，`flags_v2` 对 46 条做了复核并从宽处理；
  `--no-network` 跳过多轮探测可避免网络抖动造成误判。

产物：`Gameclip-SNA/data/flags.tsv`、`Gameclip-SNA/data/clips.csv`（`flag` 列）。
校验：`flags.tsv` 行数 = 非空 flag 条目数；当前 `clips.csv` 中 2117 行 flag 为空。

---

## B. 在线标注系统

### B1. 生成标注页（4 人分工）

```bash
python Gameclip-SNA/scripts/make_annotator.py
```

- 读取 `Gameclip-SNA/data/clips.csv` + `portfolio/src/codebook.json`，生成 `Gameclip-SNA/docs/index.html`。
- 分工 `assign(rows, n=4)`：按 `(game, is_hard)` 分层轮转，层内按 `clip_id` 排序后逐条分配给「当前任务数
  最少」的标注员，因此行序稳定、结果可复现（当前约 551/550/550/550）。
  `is_hard` = `review_status == pending_analysis` 或缺少 P 码 或置信度 < 0.6。
- 页面用 `localStorage` 按 `clip_id` 存进度，支持导入/导出 CSV 续标；4 个分工链接为 `?a=1`、`?a=2`、`?a=3`、`?a=4`。
- 常用参数：`--ids <file>`（只标指定 id 列表）、`--out <path>`、`--banner <text>`、`--blind`、`--shared`。

产物：`Gameclip-SNA/docs/index.html`（约 1.4MB，内含全部 clip 数据与图片链接）。
校验：浏览器打开 `docs/index.html?a=1`，顶部显示标注员编号，题目总数与分工一致；刷新后进度仍在。

### B2. 盲标重叠轮（算 κ 用）

`docs/blind.html` 是盲标页：**不显示 AI 预标**，4 个人标同一批 30 条，用来计算机器人-人、人-人一致性。

```bash
python Gameclip-SNA/scripts/pick_blind_overlap.py --n 30 --seed 20261128 --out Gameclip-SNA/data/blind_ids.txt
python Gameclip-SNA/scripts/make_annotator.py --blind --shared \
  --ids Gameclip-SNA/data/blind_ids.txt \
  --banner "盲标轮（30 条，4 人重叠）：本页不显示 AI 预标，请按标注手册独立判断" \
  --out Gameclip-SNA/docs/blind.html
```

- 抽样池：2026 目标集、`review_status=pending`、有预览视频、时长 ≥6s、尚未标注的条目，按游戏比例抽 30 条。
- `--blind` 抹掉页面上的 stance/P/R/conf 预标；`--shared` 让 4 个 `?a=` 都进入同一个共享池（即 4 人标同一批）。
- 当前 `data/blind_ids.txt` 有 30 条 id。

产物：`Gameclip-SNA/docs/blind.html`、`Gameclip-SNA/data/blind_ids.txt`。
校验：`blind.html?a=1` 与 `blind.html?a=4` 显示完全相同的 30 条，且页面上看不到 AI 预标字段。

### B3. 标注回传与导出

- 标注页内置同步端点（Google Apps Script Web App），标注过程中防抖 1.2s 自动 POST 到 `labels` 表；
  断网时会保存在 localStorage，恢复后补传。端点连通性检查：
  `python Gameclip-SNA/scripts/test_sync_endpoint.py <exec URL>`（应返回 `{"ok": true, ...}`）。
- 进度页 `docs/progress.html` 可通过 `?data=<exec URL>?format=csv` 直接读取统计。
- 无外网/End-to-end 调试时可用本机 `python Gameclip-SNA/scripts/sync_server.py`。
- 定期从 Google Sheet「文件 → 下载 → CSV」导出，命名为 `portfolio/eval/_sheet_<日期>.csv`，
  并复制一份为 `portfolio/eval/_sheet_latest.csv`（下游脚本默认读 `_sheet_latest.csv`）。
- 一致性分析：`python portfolio/eval/agreement.py`（默认取 `_sheet_*.csv` 字典序最后一个；
  也可显式传路径）。输出：去重后有效标注数、覆盖条目数、各标注员按游戏分布、盲标回收情况、
  两两 Cohen κ / Fleiss κ、码 Jaccard（一轮 P 码 / 二轮 A 码）、强度绝对差、配对混淆矩阵。

产物：`portfolio/eval/_sheet_latest.csv`（截至 2026-12-04 共 2304 行、覆盖 2163 clip，标注员 1/2/3/4 分别
539/548/663/554 条）、`portfolio/eval/agreement_report.md`；二轮重叠标注（AT 码表）回收于 `portfolio/eval/_r2_live.csv`。
校验：`_sheet_latest.csv` 行数持续增长；`agreement.py` 在盲标回收 ≥2 人时能报出 κ（盲标未回收完全时
头部会明确提示「样本不足」）；历史快照 `agreement_report.md` 只作参考，不作为最新结论。

---

## C. 标注数据清洗与数据集构建

### C1. 标注 → gold/preds

```bash
python portfolio/eval/make_gold.py \
  --labels portfolio/eval/_sheet_latest.csv \
  --clips Gameclip-SNA/data/clips.csv
```

- 剔掉 `test` / `probe` / `e2e` 行与非法 stance；
- 同一条目多人/多次标注时取最新（按 `annotated_at`）；
- `gold.csv`（人工金标）：`clip_id, stance, p_codes, r_codes, annotator, annotated_at`
- `preds.csv`（AI 预标）：来自 `clips.csv` 的 `content_label / pr_p / pr_r / pr_conf`

产物：`portfolio/eval/gold.csv`、`portfolio/eval/preds.csv`。
校验：两文件行数一致；`gold.csv` 中所有 `stance` 都属于
`positive/negative/neutral/mixed`，一轮 P/R 码匹配 `^[PR]\d{3}$`；二轮 CSV（`_r2_live.csv`）列名沿用
`p_codes/r_codes` 但内容为 A 码（`^A\d{3}$`）/ T 码（`^T\d{2}$`），另含 `mixed_type / trace_points / irony_guess` 列。

### C2. 帧抽取

```bash
python train/extract_frames.py                 # 增量：只抽缺失的
python train/extract_frames.py --n 8 --workers 6
python train/extract_frames.py --only-new      # 只处理从未抽过的
python train/extract_frames.py --redo-sparse 4 # 帧数不足的重抽
python train/extract_frames.py --limit 20      # 小批量试跑
```

- 输入：`D:/ua_data/previews/<clip_id>.mp4|.mov`（原始视频已清理，只留预览）；
- 用 `ffprobe` 读**真实时长**，不要信文件大小/预览名——preview mp4 常被截短，直接按 8 帧抽会抽到空白；
- `ffmpeg` 抽帧：`fps = min(n/真实时长, 30)`，长边缩放到 768（短边 -2 保持比例），
  输出 `D:/ua_data/frames_v2/<clip_id>/f_01.jpg ...`；抽帧失败回落单帧 `select=eq(n,5)`。

产物：`D:/ua_data/frames_v2/<clip_id>/`（默认 8 帧，当前平均 7.66 帧/条）。
校验：随机取 10 个目录 `Get-ChildItem -File | Measure-Object`，帧数应为 8；
打开首帧/末帧确认不是黑屏/冻结画面。

### C3. 数据集构建

```bash
python train/build_dataset.py
python train/build_dataset.py --test-ratio 0.18 --seed 20261202 --n-frames 8
```

规则（`train/build_dataset.py` + `train/common.py`）：
1. 读 `portfolio/eval/_sheet_latest.csv`，**不存在直接报错退出**（提示先导出标注）；
2. 剔 test/probe/e2e 行；同一条目按 `annotated_at` 取最新，旧值用于补空；
3. `stance` 必填且合法（4 类之一），否则丢；
4. 码值正则校验：一轮 P/R `^[PR]\d{3}$`，二轮 A `^A\d{3}$` / T `^T\d{2}$`；
5. `flag` 命中 `unrelated / missing / novideo / duplicate / official` → 进 `oos.jsonl`（out-of-scope，不参与训练/测试）；
6. 没有帧的条目丢弃；
7. 帧级 MD5 去重（每帧前 65536 字节 MD5，按 `game + hash`），避免同款视频不同发布者泄漏到 train/test；
8. 按 `(game, stance)` 分层切分，测试集比例 18%（层内样本过少时保证至少 1 条、层内 ≥4 才切）。

产物：`train/dataset/train.jsonl`、`test.jsonl`、`oos.jsonl` + `stats.json`。
当前值（全量 `train/dataset`）：**train 1679 / test 369 / oos 112**；train stance 分布 positive 833 /
neutral 404 / mixed 292 / negative 150；平均 7.65 帧；traj 96.7% / comment 81.0%；丢弃原因：无关内容 81、
视频不存在 13、重复视频 14、官方内容 4、没抽帧 1、重复帧 2。

目标集子集（**B 臂实际训练评测口径**）：`train/dataset_target` = **train 1049 / test 232 / oos 112**
（构建：`--tiers target --out train/dataset_target`，剔非目标档 767 条）；train stance 分布 positive 526 /
neutral 235 / mixed 205 / negative 83；平均 7.61 帧；traj 100% / comment 99.7%。A/B 臂全部指标
（README「当前结果」、docs/REPORT-DRAFT.md §7）都基于这套 test=232。

校验：
```bash
(Get-Content train\dataset\train.jsonl | Measure-Object -Line).Lines          # 1679
(Get-Content train\dataset\test.jsonl  | Measure-Object -Line).Lines          # 369
(Get-Content train\dataset\oos.jsonl   | Measure-Object -Line).Lines          # 112
(Get-Content train\dataset_target\train.jsonl | Measure-Object -Line).Lines   # 1049
(Get-Content train\dataset_target\test.jsonl  | Measure-Object -Line).Lines   # 232
```
另外检查 `stats.json` 里 `n_train/n_test/n_oos` 与行数一致、`test_by_stance` 每类 ≥1。

---

## D. 本地训练（QLoRA）

### D1. 环境

- Python 3.11 venv：`D:\envs\vlm`
- 关键版本：`torch 2.11.0+cu128`、`transformers 5.25.0`、`peft 0.22.0`、`bitsandbytes 0.50.2`
- 底座：`Qwen/Qwen3-VL-4B-Instruct`，已下载到 `D:\ua_data\models\Qwen3-VL-4B-Instruct`
- 显卡：RTX 4060 Laptop 8GB（笔记本 8G 显存也能跑 4bit QLoRA）

```bash
D:\envs\vlm\Scripts\python.exe -V
D:\envs\vlm\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### D2. Windows 上必须知道的三个坑

1. **`USE_HUB_KERNELS`**：Qwen3-VL 默认会去拉 liger kernel，Windows 无 triton 直接
   `No module named 'triton'`。必须 `os.environ["USE_HUB_KERNELS"]="NO"`。
   `train/train_qlora.py`、`train/smoke_test.py`、`train/eval_local.py` 顶部已内置
   `os.environ.setdefault("USE_HUB_KERNELS", "NO")`；自己另写推理脚本时要手动加。
2. **`TrainingArguments` 没有 `warmup_ratio`**：transformers 5.25 移除了该参数，只能用
   `warmup_steps`（脚本默认 40）。写 `warmup_ratio=` 会直接 `TypeError`。
3. **漏装 `torchvision`**：Qwen3VLVideoProcessor 依赖 torchvision，缺了会 `ImportError`。
   `pip install torchvision` 装与 torch 匹配的 cu128 版本。

### D3. 冒烟测试（先跑通再训练）

```bash
D:\envs\vlm\Scripts\python.exe train/smoke_test.py
```

做四件事：4bit（NF4 + 双量化）加载底座、取 `train/dataset/test.jsonl` 第一条单样本推理、
打印显存峰值、把模型输出与 gold 并排打印。
当前实测：4bit 加载显存 2.91GB，输入 2571 token，生成 0.31 s/token。

校验：能打印显存与生成文本即为通过；若 OOM 先降 `--image-max-pixels` 或帧数。

### D4. 训练

```bash
D:\envs\vlm\Scripts\python.exe train/train_qlora.py ^
  --model D:/ua_data/models/Qwen3-VL-4B-Instruct ^
  --data train/dataset/train.jsonl ^
  --out train/ckpt/lora_v1 ^
  --epochs 2 --bs 1 --grad-accum 8 --lr 1e-4 ^
  --max-frames 8 --max-len 4096 ^
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 ^
  --warm-steps 40 --seed 20261202
```

（PowerShell 里 `^` 换成 `` ` ``，或整行写在一行里。）

- LoRA 只挂在语言侧 `q/k/v/o/gate/up/down_proj`（`visual.*` 不挂）；只对 assistant 段算 loss（prompt 部分
  labels=-100）；bf16 + gradient checkpointing；每 200 步存一个 checkpoint（保留 2 个）。
- 其他常用参数：`--limit N` 只跑 N 条试通、`--max-steps N` 限制步数、`--no-4bit`（显存够时全精度）。
- 实测（RTX 4060 Laptop 8GB，8 帧、长边 768）：训练峰值 **7.93GB**，约 **96s/优化步**（grad-accum 8），
  **2 epoch ≈ 7.5 小时**。显存吃紧就减帧数或 `--max-len`。

产物：`train/ckpt/lora_v1/`（adapter + tokenizer 等）。
校验：训练日志 loss 持续下降且出现 `checkpoint-200/400/...`；`adapter_config.json` 里
`r=16, lora_alpha=32`；结束时目录里有 `adapter_model.safetensors`。

### D5. 合并 LoRA

```bash
D:\envs\vlm\Scripts\python.exe train/merge_lora.py ^
  --base D:/ua_data/models/Qwen3-VL-4B-Instruct ^
  --adapter train/ckpt/lora_v1 ^
  --out D:/ua_data/models/Qwen3-VL-4B-lora-v1
```

（`--base / --adapter / --out` 三个都是必填；显存不足可加 `--cpu` 走 CPU 合并。）

产物：合并后完整权重目录 `D:/ua_data/models/Qwen3-VL-4B-lora-v1`。
校验：目录里出现 `model.safetensors`（或分片）+ `config.json`，体积 ≈ 底座大小；用它跑一条推理不报错。

---

## E. 评测

### E1. 本地定量评测

```bash
D:\envs\vlm\Scripts\python.exe train/eval_local.py ^
  --model D:/ua_data/models/Qwen3-VL-4B-Instruct ^
  --adapter train/ckpt/lora_v1 --load-4bit ^
  --data train/dataset_target/test.jsonl ^
  --out train/report/eval_b1
```

- 也可直接评测 adapter（不合并）：`--adapter train/ckpt/lora_v1 --model D:/ua_data/models/Qwen3-VL-4B-Instruct`。
  **B1 终版用的就是这条 + `--load-4bit`**：merged bf16 权重（8.28GB）在 8GB 卡上会 WDDM 换页到 23min/条，
  adapter + 4bit 约 22s/条；
- 长测（232 条）分块跑防中断：`train/run_eval_chunked.ps1 -Model ... -Adapter ... -Load4bit -Chunk 40 -Out train/report/eval_b1`，
  跑完用 `train/merge_eval.py` 合并各块 `*/predictions.csv` → 总 `metrics.json` + `predictions.csv`；
- `--limit 20` 做快速验证；`--max-new-tokens 256`、`--max-frames 8`、`--image-max-pixels` 控制成本。
- 指标：`json_valid_rate`（JSON 合法率）、`schema_complete_rate`（字段完整率）、
  `stance_accuracy` / `stance_macro_f1`（附每类 P/R/F1 与混淆矩阵）、
  强度 MAE / Spearman、trace MAE 与回合准确率、评论分布 JS（终版数字见 E3）。

产物：`train/report/eval_v1/metrics.json` + `predictions.csv`（逐条预测 vs gold）。
校验：`metrics.json` 的 6 个顶层指标齐全；`json_valid_rate` 与 `schema_complete_rate` 是硬门槛，
明显偏低先查 prompt/codebook 是否漂移，而不是继续调参。

### E2. 分层与误差分析

```bash
python portfolio/eval/analyze.py ^
  --gold portfolio/eval/gold.csv ^
  --preds portfolio/eval/preds.csv ^
  --clips Gameclip-SNA/data/clips.csv ^
  --meta D:/ua_data/feed_meta.jsonl ^
  --out portfolio/eval/analysis.md
```

- 分层口径复用 `portfolio/eval/tiers.py`（`tier_of(row)` 返回 `target / long_tail / out_of_scope`），
  所有指标都要分「目标集 / 长尾」两栏报，不要只报总数；
- `analyze.py` 输出：stance 混淆、按游戏准确率、置信度校准分桶、Top 错误案例（`--max-errors` 控制条数）、
  P/R 码集合 micro-F1（一轮口径；二轮重叠集换 A/T 码）；
- 人工信度（κ、码 Jaccard：一轮 P 码 / 二轮 A 码）用 `portfolio/eval/agreement.py`，见 B3；历史快照见 `agreement_report.md`。

产物：`portfolio/eval/analysis.md`、`portfolio/eval/agreement_report.md`。
校验：两份报告都写清口径（日期、样本数、目标集/长尾分栏）与失败案例归因；数字必须能在
`metrics.json` / CSV 里复现，禁止手填。

### E3. 最终结果（2026-12-05，test = 232 条目标集 `train/dataset_target/test.jsonl`）

A 臂（deepseek-v4.1-flash，prompt 四轮迭代，`train/llm_eval.py`）：

| 系统 | Acc | Macro-F1 | UAR | 强度 MAE |
| --- | --- | --- | --- | --- |
| A0 zero-shot | 0.4914 | 0.4187 | 0.4427 | 1.1511 |
| A1 +格式与维度约束 | 0.5259 | 0.4118 | 0.4442 | 1.1467 |
| A2 +分层 few-shot | 0.5474 | 0.4444 | 0.4721 | 0.7644 |
| A3 规则版（样本内上界） | 0.6164 | 0.4924 | 0.4934 | 0.6444 |
| A3-dev（规则 dev 冻结） | 0.5690 | 0.4537 | 0.4536 | 0.6471 |

多模型 zero-shot（A0 prompt，`train/multi_model_zero.py`）：deepseek-v4.1-flash n=232 0.4914；
gpt-6-luna n=232 0.4526；gemini-4-argon n=92 0.5326（配额中断）；glm / hy4 / kimi 因配额未跑。

B 臂（Qwen3-VL-4B + QLoRA，`--adapter --load-4bit` 分块评测）：

| 系统 | Acc | Macro-F1 | UAR | 强度 MAE | Trace MAE | 回合 acc | 评论 JS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 QLoRA | 0.5905（CI 0.526–0.651） | 0.4002 | 0.4101 | 0.6267 | 0.201（人-人 0.203） | 0.685 | 0.0531 |
| B0 无 adapter | 跑测中 | — | — | — | — | — | — |

- Task B（评论 valence，`train/task_b_baselines.py`）：B1 JS 0.0531 / 优势类 acc 0.570，输给
  Audience-Prior Null（JS 0.0432）——负结果如实报告；
- 信度（47 clip 中期）：Fleiss κ(stance) 0.4756；强度人-人 MAE 0.448 / Pearson 0.896；
  mixed_type κ −0.10（mixed 人际不可靠 → 轨迹表示的动机）；
- 主要错误家族：mixed→positive 81.8%（36/44）、neutral→positive、结构头小误差。

完整口径、置信区间与混淆矩阵见 **docs/REPORT-DRAFT.md §7**（论文初稿）；指标实现在
`train/metrics.py`（含 `js_divergence`）。

---

## F. 发布

### F1. 推送到 GitHub Pages

仓库 `banford74/Gameclip-SNA` 的 `main` 分支即 Pages 源（<https://banford74.github.io/Gameclip-SNA/>）。
本地副本 `Gameclip-SNA/` **不是 git 仓库**，不要在里面 `git push`；统一走推送脚本：

```bash
# 1) 把要更新的文件按「仓库相对路径」放进 staging 目录
#    例：_push/20261203_workflow/docs/WORKFLOW.md  →  仓库 docs/WORKFLOW.md
# 2) 推送（token 已放在 _probe/.gh_token.txt，脚本自动读取）
node _probe/gh_add_files.js _push/20261203_workflow banford74/Gameclip-SNA "docs: 补完整数据与训练工作流说明"
```

- 脚本走 GitHub Git Data API：建 blob → 合并 base_tree → commit → 更新 `refs/heads/main`，成功打印
  `commit: <sha> files: N`；
- **只推自己改的文件**，绝不把 `data/` 下的大文件或本地数据带上去；
- 更新已有文件（如 `README.md`）前，先取线上版本再在其上追加，避免覆盖别人的改动：
  `web_fetch https://raw.githubusercontent.com/banford74/Gameclip-SNA/main/README.md`

产物：GitHub 仓库对应文件 + Pages 站点刷新。
校验：`https://raw.githubusercontent.com/banford74/Gameclip-SNA/main/<path>` 能取到新内容；
`https://github.com/banford74/Gameclip-SNA/commits/main` 能看到对应 commit。

### F2. 缓存问题

- GitHub Pages 有 CDN 缓存，推送后页面可能仍是旧的：**强制刷新**（Ctrl+F5）或加查询串
  `<页面>?v=20261203` 绕过；
- `docs/` 体积约 367MB（`index.html` 1.4MB + `media/` 图片），Pages 站点上限 1GB，加媒体前先掂量；
- 标注页数据更新后，提醒标注员重新打开链接（旧页面里的数据是打开时的快照）。

---

## 附录 1：脚本索引

| 脚本 | 用途 | 阶段 |
| --- | --- | --- |
| `_probe/fetch_meta_board.py` | 抓 feed 元数据（含 aweme_id 校验） | A1 |
| `_probe/reselect_target.py` | 分层口径重算/写回 | A3 |
| `_probe/flags_v2.py` | 质量标记 flags.tsv / flag 列 | A4 |
| `Gameclip-SNA/scripts/make_annotator.py` | 生成标注页（4 人分工 / 盲标） | B1 |
| `Gameclip-SNA/scripts/pick_blind_overlap.py` | 抽盲标重叠集 | B2 |
| `Gameclip-SNA/scripts/test_sync_endpoint.py` | 校验 Apps Script 端点 | B3 |
| `Gameclip-SNA/scripts/sync_server.py` | 本地同步服务（兜底） | B3 |
| `portfolio/eval/make_gold.py` | labels+clips → gold/preds | C1 |
| `portfolio/eval/agreement.py` | 人-人 κ / Jaccard | B3 |
| `train/extract_frames.py` | ffmpeg 抽帧 | C2 |
| `train/build_dataset.py` | 清洗、去重、分层切分 | C3 |
| `train/smoke_test.py` | 4bit 加载 + 单样本推理冒烟 | D3 |
| `train/train_qlora.py` | QLoRA 训练 | D4 |
| `train/merge_lora.py` | 合并 LoRA | D5 |
| `train/eval_local.py` | 本地评测 | E1 |
| `train/llm_eval.py` | A 臂 LLM（OpenCode 兼容端点）prompt 迭代评测 | E3 |
| `train/multi_model_zero.py` | 多模型 zero-shot 对比（A0 prompt） | E3 |
| `train/run_eval_chunked.ps1` | 本地评测分块跑（防中断） | E1 |
| `train/merge_eval.py` | 合并分块 predictions → 总 metrics | E1 |
| `train/task_b_baselines.py` | Task B 两基线（Null / Stance-cond） | E3 |
| `train/metrics.py` | 指标库（acc/macro-F1/UAR/MAE/JS 等） | E1/E3 |
| `portfolio/eval/analyze.py` | 分层/误差/校准分析 | E2 |
| `portfolio/eval/tiers.py` | 目标集/长尾/范围外口径（import 用） | A3/E2 |
| `_probe/gh_add_files.js` | 推文件到 GitHub | F1 |

## 附录 2：常见错误速查

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| feed 返回的赞数/内容对不上 | 接口回退到推荐流（HTTP 200） | 校验 `aweme_id == X`，否则记 miss |
| 403 | 缺 UA / Referer | 用脚本内置的 Android UA + Referer |
| `No module named 'triton'` | Qwen3-VL 拉 liger kernel | `USE_HUB_KERNELS=NO` |
| `TypeError: warmup_ratio` | transformers 5.25 移除该参数 | 改用 `warmup_steps` |
| `ImportError: torchvision` | Qwen3VLVideoProcessor 依赖 | 装匹配版本 torchvision |
| 抽帧全黑/重复 | 预览视频被截短 | ffprobe 读真实时长，按真实时长算 fps |
| 训练 OOM（8GB） | 帧数/序列过长 | 减 `--max-frames`、降 `--max-len`、保 `--image-max-pixels` |
| merged bf16 推理 23min/条 | 8.28GB 权重在 8GB 卡 WDDM 换页 | 评测改用 `--adapter` + `--load-4bit`（约 22s/条） |
| Pages 上仍是旧页面 | CDN 缓存 | 硬刷新 / 加 `?v=` |
| 数据集构建报「找不到标注导出」 | 缺 `_sheet_latest.csv` | 先从 Google Sheet 导出 CSV |

## 附录 3：复现检查清单

- [ ] `clips.csv` 2201 行，分层 1319 / 729 / 153 对得上
- [ ] `flags.tsv` 与 `clips.csv` 的 flag 列一致
- [ ] `docs/index.html`、`docs/blind.html` 已重新生成并推送
- [ ] `_sheet_latest.csv` 已导出且 `make_gold.py` 无剔除告警
- [ ] `train/dataset/stats.json` 与三个 jsonl 行数一致（全量 1679/369/112；目标集 `dataset_target` 1049/232/112）
- [ ] `smoke_test.py` 显存峰值可复现（2.91GB 加载 / 7.93GB 训练）
- [ ] `metrics.json` + `analysis.md` 已生成，数字可溯源到 CSV
- [ ] 推送后用 raw.githubusercontent.com 验证线上内容，再硬刷新 Pages

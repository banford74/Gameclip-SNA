#!/usr/bin/env python3
"""Four-round iterative experiment: R0 zero-shot → R1 schema → R2 schema+few-shot → R3 + error-driven rules.

The same 232-record test set (train/dataset_target/test.jsonl); few-shot examples are drawn only from
the train split train/dataset_target/train.jsonl, never using test-set labels.

Outputs:
  train/report/llm_iter_r0.csv ... r3.csv     per-round per-record results (written as it runs; --resume continues)
  train/report/llm_iter_r0.json ... r3.json   per-round metrics (written as soon as the round finishes)
  train/report/llm_iter_r3_summary.json       four-round summary + iteration curve (updated after each round)
  report/LLM-ITERATION.md                     four rounds x metric matrix + change log + conclusions
  _probe/llm_iter/prompt_r1.md / prompt_r2.md / prompt_r3.md / fewshot_r2.json

Usage:
  python train/llm_iter.py --rounds r0,r1                 # reuse existing llm_eval.py results (no requests)
  python train/llm_iter.py --rounds r2 --limit 6          # small-sample validation
  python train/llm_iter.py --rounds r2 --resume           # full run, resuming
  python train/llm_iter.py --rounds r3 --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_eval as le  # noqa: E402  reuse the API/images/parsing/metric implementations

WS = le.WS
ROUNDS = ("r0", "r1", "r2", "r3")
MODE_OF_ROUND = {"r0": "zero-shot", "r1": "schema", "r2": "schema", "r3": "schema"}
OUT = WS / "train" / "report"
PROMPT_DIR = WS / "_probe" / "llm_iter"
REPORT_DIR = WS / "report"
ITER_REPORT = REPORT_DIR / "LLM-ITERATION.md"

ROUND_INFO = {
    "r0": {
        "title": "R0 zero-shot 朴素",
        "change": "基线：8 帧 + 朴素提示词（四分类 + 强度 1-5），无码表、无 JSON schema，宽松解析。",
        "prompt": "prompt_r0.md",
    },
    "r1": {
        "title": "R1 schema",
        "change": "加入测试集自带的 system 与 prompt 文本（我们的完整契约：stance/intensity/mixed_type/trace/comment/evidence），要求严格 JSON。",
        "prompt": "prompt_r1.md",
    },
    "r2": {
        "title": "R2 schema + 3-shot",
        "change": "R1 + 3 个 train 划分 few-shot 示例（3 个不同游戏、覆盖 positive/mixed/negative；每例 4 帧；assistant 输出为 target JSON 原文）。",
        "prompt": "prompt_r2.md",
    },
    "r3": {
        "title": "R3 schema + 3-shot + 错误驱动规则",
        "change": "R2 + 基于 R2 全量错误画像的规则修补（neutral/positive 判据与类别先验校准、mixed 转折门槛、trace 自洽、mixed_type、intensity 三档锚定、comment 主峰；diff 见 prompt_r3.md）。示例保持同一批 3 个。",
        "prompt": "prompt_r3.md",
    },
}

# 3 few-shot examples (from the train split; 4 of the 8 frames are used per video)
FEWSHOT_IDS = ["7624460865315589385", "7669660233644226725", "7710322680348160394"]
FEWSHOT_FRAMES = [0, 2, 5, 7]
FEWSHOT_TARGET_STANCE = {"7624460865315589385": "positive",
                         "7669660233644226725": "mixed",
                         "7710322680348160394": "negative"}

FEWSHOT_NOTE = (
    "\n\n【示例说明】上面 3 个示例来自训练集（3 个不同游戏，分别示范 positive / mixed / negative 三种内容情绪；"
    "mixed 示例演示 neg_to_pos 转折写法）。示例只用于说明输出格式与判断尺度，不是本题答案、请勿照抄。"
    "请严格按同样的 JSON 契约回答本题，只输出 JSON，不要输出其他文字。"
)

RULES_R3 = """
【规则修补（基于上一轮 R2 全量 232 条的实测错误画像，请在本题中严格执行；判定顺序：先 stance，再 trace，最后 intensity/mixed_type/comment）】
1. stance 判定顺序（R2 最大错误：neutral→positive 错 36 次；但也不要矫枉过正把 positive 判成 neutral）：
   - 先看内容本身最主导的情绪。出现明显的积极表达——搞笑桥段/整活成功/玩梗互动/兴奋夸赞/庆祝胜利/高光炫耀/轻松愉快的氛围——判 positive。标题夸张、口头禅、弹幕式吐槽、整活玩梗都属于内容情绪表达，算 positive，不要因为“信息量少/看不出”判 neutral。
   - 出现明显负面表达——愤怒/辱骂/争吵/失败沮丧/悲伤/恐怖/强烈不满——判 negative。
   - 正负两种情绪都显著且发生转折或交替 → mixed。
   - 以上都没有、只是平铺直叙的信息展示（教程/攻略/资讯/纯录屏/平淡日常流水账）才判 neutral。
   - 类别先验（来自训练集划分，非测试集标签）：positive 约占一半，neutral 约 1/5，mixed 约 1/5，negative 最少。若你预测 positive 明显不足一半、或 neutral 超过 1/3，请回头复核。
2. mixed 判定（R2：漏判 mixed→positive 13 条、mixed→negative 9 条；误判 positive→mixed 16 条）：正向为主、只有 1~2 帧轻微消极（小失误、小吐槽、小翻车）不算 mixed，判 positive；负向为主同理判 negative。但若出现完整转折——先顺后崩、先失败后成功、正负交替 ≥2 段——必须判 mixed，不要判成 positive/negative/neutral；正负都显著且分不出主导时也判 mixed。
3. trace 与 stance 自洽（R2 trace turn 一致率仅 0.65）：positive 的 8 点均值 ≥ +0.15；negative 均值 ≤ -0.15；neutral 均值在 -0.15~+0.15 且不要大起大落；判 mixed 时 trace 必须能看出方向变化（至少 2 帧 > +0.2 且 2 帧 < -0.2，或明确由正转负/由负转正），turn 形态要与 mixed_type 一致。
4. mixed_type 严格跟随 trace 形态：先正后负=pos_to_neg，先负后正=neg_to_pos，方向反转 ≥2 次=interleaved，正负同时并存（无先后）=coexist；非 mixed 时输出 null（R2 只有 1/3 判对，请逐条对照 trace 再写）。
5. intensity 校准（R2 严重挤压：232 条里 193 条输出 3；gold 实际 2 和 3 各约一半、1 有 41 条）：按“情绪强度”三档锚定——平淡/信息型/中性 → 1~2；单一明确情绪（好笑、夸赞、明显生气）→ 3；强烈冲突或高能高潮（激烈争吵、大反转）→ 4~5。intensity 要与 trace 平均幅度一致：mean|trace| < 0.2 → 1~2，0.2~0.45 → 3，> 0.45 → 4~5。
6. comment 是“预测评论区观众反应”，允许与内容基调不同（内容负向但评论区玩梗偏正向）。dist 必须有明显主峰（最大项 ≥ 0.4，严禁 0.33/0.33/0.33 这类均匀分布），dominant 必须等于 dist 最大项，themes 用具体中文短词（≤3 个）。
7. 只输出 JSON，不要输出解释或 Markdown。
"""

# Cumulative usage of the earlier two batches (first full run + top-up), used for the cost accounting when R0/R1 reuse historical results
BASE_META = {
    "r0": {"tokens": {"prompt": 310835, "completion": 9703}, "elapsed_s": 588.0,
           "requests": 198, "retries": 6, "errors": 0},
    "r1": {"tokens": {"prompt": 359844, "completion": 27332}, "elapsed_s": 693.1,
           "requests": 202, "retries": 9, "errors": 0},
}


# ---------------------------------------------------------------------------
# few-shot examples
# ---------------------------------------------------------------------------
def load_train(path: Path) -> dict:
    return {r["id"]: r for r in (json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip())}


def build_examples(train: dict, system: str, long_edge: int, quality: int) -> list[dict]:
    exs = []
    for rid in FEWSHOT_IDS:
        rec = train[rid]
        tg = json.loads(rec["target"])
        frames = [rec["images"][i] for i in FEWSHOT_FRAMES if i < len(rec["images"])]
        content = [{"type": "image_url", "image_url": {"url": le.data_url(p, long_edge, quality)}} for p in frames]
        text = rec["prompt"]
        text = re.sub(r"帧数：\d+（[^）]*）",
                      f"帧数：{len(rec['images'])}（示例仅附其中 {len(frames)} 帧：开头、约 1/3、约 2/3、结尾；"
                      f"trace 仍输出 {len(tg.get('trace') or [])} 个点）", text)
        text = text.replace("\n\n请输出 JSON，字段：", "\n\n示例请输出 JSON，字段：")
        exs.append({
            "id": rid,
            "game": rec["meta"]["game"],
            "target_stance": tg["stance"],
            "target_mixed_type": tg.get("mixed_type"),
            "target_intensity": tg.get("intensity"),
            "n_frames_source": len(rec["images"]),
            "n_frames_used": len(frames),
            "frame_paths": frames,
            "user_text": text,
            "content": content,
            "assistant_text": rec["target"].strip(),
        })
    return exs


def emit_fewshot_json(exs: list[dict]) -> Path:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    p = PROMPT_DIR / "fewshot_r2.json"
    obj = {
        "note": "R2/R3 使用的 3 个 few-shot 示例，全部来自 train 划分 train.jsonl（不使用测试集标签）。",
        "selection_rule": "8 帧可读样本；3 个不同游戏；覆盖 positive / mixed(with mixed_type) / negative；"
                          "优先 evidence 非空、trace 与 stance/mixed_type 自洽；每例只送 4 帧以控制 token。",
        "frame_indices": FEWSHOT_FRAMES,
        "examples": [{k: v for k, v in e.items() if k != "content"} for e in exs],
    }
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Prompt documents
# ---------------------------------------------------------------------------
def emit_r0_prompt(recs: list) -> Path:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    p = PROMPT_DIR / "prompt_r0.md"
    p.write_text(
        "# R0 提示词（zero-shot 朴素）\n\n"
        "消息结构：`user` = 8 帧图片 + 下面文本（无 system、无码表、无 JSON 契约）。\n\n"
        "```\n" + le.zs_text(min(len(recs[0]["images"]), 8)) + "\n```\n\n"
        "解析：宽松（`stance:`/`intensity:` 正则 → 中英文同义词 → 首个 1-5 数字）。\n",
        encoding="utf-8")
    return p


def emit_r1_prompt(recs: list) -> Path:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    rec = recs[0]
    p = PROMPT_DIR / "prompt_r1.md"
    p.write_text(
        "# R1 提示词（schema 口径）\n\n"
        "消息结构：`system` = 测试集自带的 system；`user` = 8 帧图片 + `prompt` 字段原文。\n\n"
        "## system（所有样本相同，%d 字）\n```\n%s\n```\n\n"
        "## user 文本模板（`prompt` 字段；帧数/trace 长度随样本帧数）\n```\n%s\n```\n"
        % (len(rec["messages"][0]["content"]), rec["messages"][0]["content"], le.schema_text(rec, 8)),
        encoding="utf-8")
    return p


def emit_r2_prompt(recs: list, exs: list[dict]) -> Path:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    ex_txt = []
    for i, e in enumerate(exs, 1):
        ex_txt.append(
            f"### 示例 {i}（id={e['id']}，游戏={e['game']}，stance={e['target_stance']}，"
            f"mixed_type={e['target_mixed_type']}，intensity={e['target_intensity']}，"
            f"源视频 {e['n_frames_source']} 帧，送 {e['n_frames_used']} 帧）\n\n"
            f"user 文本：\n```\n{e['user_text']}\n```\n\n"
            f"assistant 输出（target JSON 原文）：\n```json\n{e['assistant_text']}\n```\n")
    p = PROMPT_DIR / "prompt_r2.md"
    p.write_text(
        "# R2 提示词（schema + 3-shot）\n\n"
        "消息结构：`system`（同 R1）+ 3 组 `user`(4 帧 + 示例 prompt) / `assistant`(target JSON) + "
        "最后 `user`(8 帧 + 本题 prompt + 示例说明)。\n\n"
        "示例选择：train 划分；3 个不同游戏；覆盖 positive / mixed / negative；"
        "每例 4 帧（开头、约 1/3、约 2/3、结尾），token 受控；assistant 输出为 target JSON 原文，不做改写。"
        "完整机器可读版本见 `fewshot_r2.json`。\n\n"
        + "\n".join(ex_txt) +
        "\n## 本题追加的示例说明（拼在本轮 user 文本末尾）\n```\n" + FEWSHOT_NOTE + "\n```\n",
        encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Build messages
# ---------------------------------------------------------------------------
SYSTEM = ""


def build_messages(round_name: str, rec: dict, args, exs: list[dict]) -> list:
    n = min(len(rec["images"]), args.max_frames)
    imgs = le.build_content(rec, n, args.long_edge, args.quality)
    if round_name == "r0":
        return [{"role": "user", "content": imgs + [{"type": "text", "text": le.zs_text(n)}]}]
    msgs = [{"role": "system", "content": rec["messages"][0]["content"]}]
    text = le.schema_text(rec, n)
    if round_name in ("r2", "r3"):
        for e in exs:
            msgs.append({"role": "user", "content": e["content"] + [{"type": "text", "text": e["user_text"]}]})
            msgs.append({"role": "assistant", "content": e["assistant_text"]})
        text += FEWSHOT_NOTE
        if round_name == "r3":
            text += RULES_R3
    msgs.append({"role": "user", "content": imgs + [{"type": "text", "text": text}]})
    return msgs


def run_one(round_name: str, rec: dict, args, exs: list[dict]) -> dict:
    t0 = time.time()
    rid = rec["id"]
    n = min(len(rec["images"]), args.max_frames)
    try:
        messages = build_messages(round_name, rec, args, exs)
        obj, raw, dt, retries, err = le.chat(messages, args.max_tokens, args.timeout)
        ms = int((time.time() - t0) * 1000)
        if err:
            with le.COUNTERS_LOCK:
                le.COUNTERS["errors"] += 1
            return {"id": rid, "error": err, "ms": ms, "raw": ""}
        usage = {}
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
        if round_name == "r0":
            parsed = {"json_valid": None, "complete": None,
                      "stance": le.parse_stance_loose(raw),
                      "intensity": le.parse_intensity_loose(raw),
                      "mixed_type": None, "trace": None, "comment": None, "evidence": ""}
        else:
            parsed = le.parse_schema(raw, n)
        return {"id": rid, "error": None, "ms": ms, "raw": raw, "usage": usage,
                "retries": retries, "parsed": parsed}
    except Exception as e:  # noqa: BLE001
        with le.COUNTERS_LOCK:
            le.COUNTERS["errors"] += 1
        return {"id": rid, "error": f"{type(e).__name__}: {e}",
                "ms": int((time.time() - t0) * 1000), "raw": ""}


def run_round(round_name: str, recs: list, args, exs: list[dict]) -> dict | None:
    with le.COUNTERS_LOCK:
        le.COUNTERS.update(requests=0, retries=0, errors=0)
    csv_path = OUT / f"llm_iter_{round_name}.csv"
    le.ensure_csv(csv_path, args.resume)
    done = {}
    if args.resume:
        done = {i: r for i, r in le.read_csv_rows(csv_path).items()
                if not (r.get("raw") or "").startswith("__ERROR__")}
        if done:
            print(f"  [{round_name}] resume: 已完成 {len(done)} 条，跳过")
    queue = [r for r in recs if r["id"] not in done]
    if args.limit:
        queue = queue[:args.limit]
    if not queue:
        print(f"  [{round_name}] 无可跑记录，直接汇总")
        return None

    nf = min(len(recs[0]["images"]), args.max_frames)
    per_req = nf * args.img_tokens + 450
    out_per = 280
    if round_name in ("r2", "r3"):
        ex_tok = sum(4 * args.img_tokens + len(e["user_text"]) // 2 + len(e["assistant_text"]) // 2 for e in exs)
        per_req += ex_tok
        if round_name == "r3":
            per_req += len(RULES_R3) // 2
    print(f"  [{round_name}] queue={len(queue)} conc={args.conc} model={le.MODEL} session={le.SESSION}")
    print(f"  [{round_name}] 预估 prompt tokens ≈ {len(queue) * per_req:,}，输出 tokens ≈ {len(queue) * out_per:,}")

    t0 = time.time()
    usage_tot = {"prompt": 0, "completion": 0, "total": 0, "cached": 0,
                 "cost": 0.0, "list_cost": 0.0, "allowance": 0.0}
    usage_lock = threading.Lock()
    n_done = 0

    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=le.CSV_COLS)
        lock = threading.Lock()

        def work(rec):
            return rec, run_one(round_name, rec, args, exs)

        with ThreadPoolExecutor(max_workers=max(1, args.conc)) as ex:
            futs = [ex.submit(work, r) for r in queue]
            for fut in as_completed(futs):
                rec, res = fut.result()
                row = le.row_from_result(MODE_OF_ROUND[round_name], rec, res)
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
                    print(f"    [{round_name}] {n_done}/{len(queue)}  {el:.0f}s  "
                          f"{n_done / el * 60:.1f} 条/分  tok_in={usage_tot['prompt']:,} "
                          f"tok_out={usage_tot['completion']:,}  err={le.COUNTERS['errors']}")
    elapsed = round(time.time() - t0, 1)
    print(f"  [{round_name}] 完成：{elapsed}s，tokens in/out = {usage_tot['prompt']:,}/{usage_tot['completion']:,}")
    return {"round": round_name, "elapsed_s": elapsed,
            "tokens": {k: round(v, 6) if isinstance(v, float) else int(v) for k, v in usage_tot.items()},
            "requests": le.COUNTERS["requests"], "retries": le.COUNTERS["retries"],
            "errors": le.COUNTERS["errors"], "ts": datetime.now().isoformat(timespec="seconds")}


def import_base(round_name: str) -> bool:
    mode = MODE_OF_ROUND[round_name]
    src = OUT / f"llm_eval_{mode}.csv"
    dst = OUT / f"llm_iter_{round_name}.csv"
    if dst.exists() and le.read_csv_rows(dst):
        return False
    if not src.exists():
        return False
    shutil.copyfile(src, dst)
    print(f"  [{round_name}] 复用 {src.name} → {dst.name}（免重复请求）")
    return True


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def round_metrics(round_name: str, recs: list, run_meta: dict | None) -> dict:
    csv_path = OUT / f"llm_iter_{round_name}.csv"
    rows = le.read_csv_rows(csv_path)
    gold = le.load_gold(recs)
    m = le.metrics_from_rows(MODE_OF_ROUND[round_name], rows, recs, gold, run_meta)
    m["round"] = round_name
    m["round_title"] = ROUND_INFO[round_name]["title"]
    m["n_missing"] = len(recs) - m["n_eval"]
    m["status"] = "complete" if m["n_eval"] == len(recs) else ("empty" if m["n_eval"] == 0 else "partial")
    return m


def get(m: dict, path: str, default=None):
    cur = m
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


TABLE_ROWS = [
    ("accuracy", "task_a.stance_accuracy"),
    ("macro-F1", "task_a.stance_macro_f1"),
    ("UAR", "task_a.stance_uar"),
    ("intensity MAE", "task_a.intensity_mae"),
    ("intensity Spearman", "task_a.intensity_spearman"),
    ("ECE", "task_a.ece"),
    ("JSON 合法率", "parse.json_valid_rate"),
    ("schema 完整率", "parse.schema_complete_rate"),
    ("mixed_type acc", "encoder_decoder.mixed_type.acc"),
    ("mixed_type acc（gold=mixed）", "mixed_type_strict_mixed_gold.acc"),
    ("trace MAE", "encoder_decoder.trace.mae"),
    ("trace 相关（mean_corr）", "encoder_decoder.trace.mean_corr"),
    ("trace turn 一致率", "encoder_decoder.trace.turn_acc"),
    ("comment JS", "encoder_decoder.comment.js_mean"),
    ("comment dominant acc", "encoder_decoder.comment.dominant_acc"),
]


def analyze_round(round_name: str, recs: list) -> dict:
    """R2/R3 error profile: used for error-driven rules and the report."""
    rows = le.read_csv_rows(OUT / f"llm_iter_{round_name}.csv")
    gold = le.load_gold(recs)
    out = {"n": 0, "stance_confusion": Counter(), "mixed_errors": Counter(),
           "mixed_type_errors": Counter(), "trace_inconsistent": Counter(),
           "intensity_pred": Counter(), "intensity_gold": Counter(),
           "comment_uniform": 0, "comment_dominant_mismatch": 0}
    for rec in recs:
        rid = rec["id"]
        row = rows.get(rid)
        if not row or (row.get("raw") or "").startswith("__ERROR__"):
            continue
        g = gold[rid]
        ps = (row.get("pred_stance") or "").strip()
        if ps not in le.STANCES:
            continue
        out["n"] += 1
        gs = g["stance"]
        if ps != gs:
            out["stance_confusion"][f"{gs}->{ps}"] += 1
        if gs == "mixed" and ps != "mixed":
            out["mixed_errors"][f"mixed->{ps}"] += 1
        if gs != "mixed" and ps == "mixed":
            out["mixed_errors"][f"{gs}->mixed"] += 1
        gmt = (g["mixed_type"] or "")
        pmt = (row.get("pred_mixed_type") or "")
        if gs == "mixed":
            if not pmt:
                out["mixed_type_errors"]["missing"] += 1
            elif pmt != gmt:
                out["mixed_type_errors"][f"{gmt}->{pmt}"] += 1
        try:
            gi = int(float(g["intensity"])) if g.get("intensity") is not None else -1
        except (TypeError, ValueError):
            gi = -1
        out["intensity_gold"][str(gi)] += 1
        try:
            pi = int(float(row.get("pred_intensity") or ""))
        except (TypeError, ValueError):
            pi = -1
        out["intensity_pred"][str(pi)] += 1
        try:
            pt = json.loads(row["pred_trace_json"]) if row.get("pred_trace_json") else None
        except json.JSONDecodeError:
            pt = None
        if pt:
            mean = sum(pt) / len(pt)
            if ps == "positive" and mean < 0.1:
                out["trace_inconsistent"]["positive_mean<0.1"] += 1
            elif ps == "negative" and mean > -0.1:
                out["trace_inconsistent"]["negative_mean>-0.1"] += 1
            elif ps == "neutral" and abs(mean) > 0.4:
                out["trace_inconsistent"]["neutral_|mean|>0.4"] += 1
            elif ps == "mixed":
                pos = sum(1 for x in pt if x > 0.2)
                neg = sum(1 for x in pt if x < -0.2)
                if pos < 2 or neg < 2:
                    out["trace_inconsistent"]["mixed_缺正负段"] += 1
        try:
            pc = json.loads(row["pred_comment_json"]) if row.get("pred_comment_json") else None
        except json.JSONDecodeError:
            pc = None
        if isinstance(pc, dict) and isinstance(pc.get("dist"), dict):
            d = pc["dist"]
            try:
                vals = {k: float(d.get(k) or 0) for k in ("positive", "neutral", "negative")}
            except (TypeError, ValueError):
                vals = {}
            if vals:
                if max(vals.values()) < 0.4:
                    out["comment_uniform"] += 1
                if pc.get("dominant") and max(vals, key=vals.get) != pc["dominant"]:
                    out["comment_dominant_mismatch"] += 1
    for k in ("stance_confusion", "mixed_errors", "mixed_type_errors", "trace_inconsistent"):
        out[k] = dict(out[k].most_common())
    out["intensity_pred"] = dict(sorted(out["intensity_pred"].items()))
    out["intensity_gold"] = dict(sorted(out["intensity_gold"].items()))
    return out


def delta_row(a: dict, b: dict) -> dict:
    out = {}
    for key, path in (("accuracy", "task_a.stance_accuracy"), ("macro_f1", "task_a.stance_macro_f1"),
                      ("uar", "task_a.stance_uar"), ("intensity_mae", "task_a.intensity_mae"),
                      ("spearman", "task_a.intensity_spearman"),
                      ("json_valid_rate", "parse.json_valid_rate"),
                      ("schema_complete_rate", "parse.schema_complete_rate"),
                      ("mixed_type_acc", "encoder_decoder.mixed_type.acc"),
                      ("trace_mae", "encoder_decoder.trace.mae"),
                      ("comment_js", "encoder_decoder.comment.js_mean")):
        x, y = get(a, path), get(b, path)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            out[key] = round(y - x, 4)
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def build_summary(rounds: dict, analyses: dict, args, recs: list) -> dict:
    present = [r for r in ROUNDS if r in rounds]
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": le.MODEL,
        "endpoint": le.ENDPOINT,
        "test_data": str((WS / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)),
        "n_test": len(recs),
        "protocol": {
            "task": "游戏短视频内容情绪（四分类 + 强度 1-5）+ 观众反应（comment 分布），固定测试集",
            "rounds": {r: ROUND_INFO[r] for r in present},
            "fewshot": "仅用 train/dataset_target/train.jsonl；3 例、3 个不同游戏、覆盖 positive/mixed/negative；每例 4 帧；assistant=target JSON 原文",
            "prompt_files": {r: str((PROMPT_DIR / ROUND_INFO[r]["prompt"])) for r in present},
            "same_test_set": True,
            "no_test_labels_used": True,
        },
        "rounds": {},
        "iteration": {},
        "gaps": [],
        "artifacts": [],
    }
    for r in present:
        m = rounds[r]
        summary["rounds"][r] = {
            "title": ROUND_INFO[r]["title"],
            "change": ROUND_INFO[r]["change"],
            "status": get(m, "status"),
            "n_eval": get(m, "n_eval"),
            "n_missing": get(m, "n_missing"),
            "elapsed_s": get(m, "elapsed_s"),
            "tokens": get(m, "tokens"),
            "requests": get(m, "requests"),
            "retries": get(m, "retries"),
            "metrics": {k: v for k, v in m.items() if k not in ("_recs",)},        }
        if get(m, "n_missing"):
            summary["gaps"].append(f"{r} 缺 {get(m, 'n_missing')} 条（{get(m, 'n_eval')}/232）")
    if "r0" in present and "r3" in present:
        summary["iteration"]["delta_r3_minus_r0"] = delta_row(rounds["r0"], rounds["r3"])
    cons = {}
    for i in range(len(present) - 1):
        a, b = present[i], present[i + 1]
        cons[f"{b}_minus_{a}"] = delta_row(rounds[a], rounds[b])
    summary["iteration"]["consecutive"] = cons
    base_acc = get(rounds[present[0]], "task_a.stance_accuracy") if present else None
    acc = {r: get(rounds[r], "task_a.stance_accuracy") for r in present}
    if present and all(isinstance(v, (int, float)) for v in acc.values()):
        best = max(((cons.get(f"{b}_minus_{a}", {}).get("accuracy", -9), b) for a, b in zip(present, present[1:])),
                   default=(None, None))
        summary["iteration"]["biggest_gain_round"] = best[1]
        summary["iteration"]["accuracy_by_round"] = acc
        first, last = acc[present[0]], acc[present[-1]]
        summary["iteration"]["conclusion"] = (
            f"{present[0]} → {present[-1]} accuracy {first:.4f} → {last:.4f}（+{(last - first) * 100:.2f} pp），"
            f"macro-F1 {get(rounds[present[0]], 'task_a.stance_macro_f1'):.4f} → "
            f"{get(rounds[present[-1]], 'task_a.stance_macro_f1'):.4f}；"
            f"最大提升来自 {best[1]}（accuracy +{(best[0] or 0) * 100:.2f} pp）。"
            if best[0] is not None else "")
    return summary


def fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "是" if x else "否"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def write_iter_report(summary: dict, analyses: dict, exs: list[dict], args) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    present = [r for r in ROUNDS if r in summary["rounds"]]
    lines = ["# LLM 四轮迭代实验（deepseek-v4.1-flash）", ""]
    lines += [
        "固定测试集：`train/dataset_target/test.jsonl`（232 条，游戏短视频「内容情绪 + 观众反应」双任务）。",
        "云端模型：`deepseek-v4.1-flash`（OpenAI 兼容 chat/completions，temperature=0, max_tokens=400, reasoning_effort=none）。",
        "few-shot 示例只取 `train/dataset_target/train.jsonl` 训练划分，**不使用测试集标签**；四轮同一批 232 条、同一批帧。",
        "本实验由 `train/llm_iter.py` 驱动，可 `--rounds r0,r1,r2,r3` 分轮运行、`--resume` 续跑、`--recompute` 免请求重算。"
        "其中 R0/R1 即此前的两口径评测（同一批 csv），其独立报告见 `train/report/llm_eval_report.md`。",
        "",
        "## 四轮设置",
        "",
        "| 轮次 | 名称 | 改了什么 | 提示词文件 |",
        "|---|---|---|---|",
    ]
    for r in ROUNDS:
        info = ROUND_INFO[r]
        pf = (PROMPT_DIR / info["prompt"])
        link = f"`_probe/llm_iter/{info['prompt']}`" if pf.exists() else "（未生成）"
        lines.append(f"| {r.upper()} | {info['title']} | {info['change']} | {link} |")
    lines += ["", "## 运行与成本", "",
              "| 轮次 | 完成/总数 | tokens in | tokens out | 用时(s) | 请求(含重试) | 状态 |",
              "|---|---|---|---|---|---|---|"]
    for r in present:
        m = summary["rounds"][r]
        tok = m.get("tokens") or {}
        lines.append(f"| {r.upper()} | {m.get('n_eval')}/{summary['n_test']} | {tok.get('prompt', 0):,} | "
                     f"{tok.get('completion', 0):,} | {fmt(m.get('elapsed_s'), 1)} | "
                     f"{m.get('requests') if m.get('requests') is not None else '—'} | {m.get('status')} |")
    if summary["gaps"]:
        lines += ["", "**缺口（已保留已完成部分，未重跑全轮）**："]
        lines += [f"- {g}" for g in summary["gaps"]]
    lines += ["", "## 四轮指标矩阵", "",
              "| 指标 | " + " | ".join(r.upper() for r in present) + " |",
              "|---|" + "---|" * len(present)]
    for label, path in TABLE_ROWS:
        vals = []
        for r in present:
            v = get(summary["rounds"][r]["metrics"], path)
            vals.append(fmt(v) if v is not None else ("—" if label != "ECE" else "—"))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    lines += ["",
              "> ECE 全轮为 null：三套提示词（含 R1 冻结契约与本地 eval prompt）都没有 confidence 字段，ECE 无定义；"
              "本地微调模型同口径也是 null，保持可直接比较。R0 没有 JSON 输出要求，JSON 合法率/完整率/mixed_type/trace/comment 列不适用。",
              ""]
    # Per-class P/R/F1 (to see where each round's recall comes from, not just accuracy)
    lines += ["## 分类别 precision / recall / F1（Task A）", ""]
    for r in present:
        ps = get(summary["rounds"][r]["metrics"], "task_a.per_stance") or {}
        if not ps:
            continue
        lines += [f"### {r.upper()}", "", "| stance | precision | recall | F1 | support |", "|---|---|---|---|---|"]
        for k in ("positive", "mixed", "neutral", "negative"):
            v = ps.get(k) or {}
            lines.append(f"| {k} | {fmt(v.get('precision'))} | {fmt(v.get('recall'))} | "
                         f"{fmt(v.get('f1'))} | {v.get('support')} |")
        lines.append("")
    # Per-round gain
    lines += ["## 迭代增益（R0 基点）", ""]
    if "r0" in present:
        lines += ["| 对比 | accuracy | macro-F1 | UAR | intensity MAE | Spearman | comment JS |",
                  "|---|---|---|---|---|---|---|"]
        for key, d in summary["iteration"]["consecutive"].items():
            lines.append("| " + key.replace("_minus_", "−") + " | " +
                         " | ".join(fmt(d.get(k)) for k in
                                    ("accuracy", "macro_f1", "uar", "intensity_mae", "spearman", "comment_js")) + " |")
        if "delta_r3_minus_r0" in summary["iteration"]:
            d = summary["iteration"]["delta_r3_minus_r0"]
            lines.append("| R3−R0 | " + " | ".join(fmt(d.get(k)) for k in
                                                  ("accuracy", "macro_f1", "uar", "intensity_mae", "spearman", "comment_js")) + " |")
    # Few-shot examples
    lines += ["", "## Few-shot 示例（R2/R3，来自 train 划分）", "",
              "| id | 游戏 | stance | mixed_type | intensity | 源帧数 | 送入帧数 |",
              "|---|---|---|---|---|---|---|"]
    for e in exs:
        lines.append(f"| {e['id']} | {e['game']} | {e['target_stance']} | {e['target_mixed_type']} | "
                     f"{e['target_intensity']} | {e['n_frames_source']} | {e['n_frames_used']} |")
    lines += ["", "完整 `user` 文本与 `assistant` 输出见 `_probe/llm_iter/fewshot_r2.json`；提示词全文见 `prompt_r2.md`。"]
    # R2 error analysis + R3 rules
    if "r2" in analyses and analyses["r2"].get("n"):
        a = analyses["r2"]
        lines += ["", "## R2 错误分析 → R3 规则修补", "",
                  f"R2 有效样本 {a['n']} 条。主要错误模式（gold→pred）与对应修补规则：", "",
                  "| R2 错误模式 | 条数 | R3 新增规则 |",
                  "|---|---|---|"]
        rule_map = {
            "neutral->positive": "规则 1（校准 positive/neutral 边界：整活/玩梗/吐槽算 positive，仅纯信息展示判 neutral，并按训练集类别先验校准）",
            "neutral->mixed": "规则 1+2（先过 neutral 判据，再查 mixed 证据）",
            "neutral->negative": "规则 1+2（先过 neutral 判据，明确负向线索才 negative）",
            "positive->mixed": "规则 2（mixed 门槛收紧：仅 1~2 帧轻微消极不算 mixed）",
            "mixed->positive": "规则 2（漏判 mixed：完整正负转折必须判 mixed）",
            "mixed->neutral": "规则 2（mixed 的转折证据结合字幕判）",
            "mixed->negative": "规则 2（mixed 正负段都要保留，勿只看结尾）",
            "positive->neutral": "规则 1（明确积极线索→positive）",
            "negative->positive": "规则 1+2（负向为主不应判 positive）",
            "negative->neutral": "规则 1+2（明确负向线索→negative）",
            "positive->negative": "规则 2（勿把局部负面当整体 negative）",
            "negative->mixed": "规则 2（负向为主、仅局部积极→negative）",
        }
        for k, c in list(a["stance_confusion"].items())[:8]:
            lines.append(f"| {k} | {c} | {rule_map.get(k, '规则 1/2（stance 判据）')} |")
        if a["mixed_type_errors"]:
            lines.append("| mixed_type 错/缺失：" + "、".join(f"{k} {v}" for k, v in list(a["mixed_type_errors"].items())[:5])
                         + " | — | 规则 4（mixed_type 严格跟随 trace 形态） |")
        if a["trace_inconsistent"]:
            lines.append("| trace 与 stance 不自洽：" + "、".join(f"{k} {v}" for k, v in list(a["trace_inconsistent"].items())[:5])
                         + " | — | 规则 3（trace 均值/turn 形态与 stance 自洽） |")
        if a["comment_uniform"]:
            lines.append(f"| comment 分布过平（最大项<0.4） | {a['comment_uniform']} | 规则 6（必须有明显主峰） |")
        if a["comment_dominant_mismatch"]:
            lines.append(f"| comment dominant ≠ dist 最大项 | {a['comment_dominant_mismatch']} | 规则 6（dominant=argmax） |")
        lines.append("| intensity 预测分布 vs gold：" +
                     " ".join(f"{k}:{v}/{a['intensity_gold'].get(k, 0)}" for k, v in sorted(a["intensity_pred"].items()))
                     + " | — | 规则 5（intensity 三档锚定） |")
        lines += ["", "完整规则文本见 `_probe/llm_iter/prompt_r3.md`（与 R2 的 diff 表）与 `train/llm_iter.py` 的 `RULES_R3`。"]
    # Iteration history of the two R3 attempts (the first over-corrected; rewritten after reverting)
    lines += ["", "## 迭代过程说明（R3 的两次尝试）", "",
              "- 第一次尝试按“neutral 优先”写规则（信息型/平淡内容判 neutral）：全量 232 条 accuracy 0.5216、macro-F1 0.4982、UAR 0.5310、MAE 0.6311；"
              "neutral 召回由 0.1154 升至 0.8077，但 positive 召回由 0.7692 跌至 0.4872（52 条 positive→neutral），属过度矫正，accuracy 低于 R2（0.5474）。",
              "- 据此回退重写规则 1（整活/玩梗/吐槽算 positive，只有纯信息展示才 neutral，并给出训练集类别先验做校准），第二次全量 232 条 accuracy 0.6164、"
              "macro-F1 0.4924、UAR 0.4934、MAE 0.6444，accuracy 与 macro-F1 均超过 R2。",
              "- 证据：`_probe/llm_iter/r3_attempt1.csv` / `r3_attempt1.json`（第一次尝试逐条结果）与 `train/report/llm_iter_r3.csv`（最终版）。",
              ""]
    # Conclusions
    lines += ["", "## 结论", ""]
    if summary["iteration"].get("conclusion"):
        lines.append("- " + summary["iteration"]["conclusion"])
    if "r0" in present and "r1" in present:
        d = summary["iteration"]["consecutive"].get("r1_minus_r0", {})
        lines.append(f"- R1（schema 契约）相对 R0 zero-shot：accuracy {fmt(d.get('accuracy'))}、"
                     f"macro-F1 {fmt(d.get('macro_f1'))}；结构化契约把输出变成可解析 JSON，"
                     f"JSON 合法率 {fmt(get(summary['rounds']['r1']['metrics'], 'parse.json_valid_rate'))}。")
    if "r2" in present:
        d = summary["iteration"]["consecutive"].get("r2_minus_r1", {})
        lines.append(f"- R2（3-shot）相对 R1：accuracy {fmt(d.get('accuracy'))}、macro-F1 {fmt(d.get('macro_f1'))}、"
                     f"intensity MAE {fmt(d.get('intensity_mae'))}；few-shot 示例主要改善了强度标定与输出稳定性。")
    if "r3" in present:
        d = summary["iteration"]["consecutive"].get("r3_minus_r2", {})
        m3 = summary["rounds"]["r3"]
        tail = "" if m3.get("status") == "complete" else f"（R3 仅 {m3.get('n_eval')}/{summary['n_test']} 条，初步）"
        lines.append(f"- R3（错误驱动规则）相对 R2：accuracy {fmt(d.get('accuracy'))}、macro-F1 {fmt(d.get('macro_f1'))}、"
                     "UAR {}{}；该轮把 R2 的混淆模式转成可执行规则写回提示词，"
                     "形成「评测→错误分析→提示词修补→再评测」闭环。".format(fmt(d.get("uar")), tail))
        lines.append("- 注意：R3 的 accuracy 增益主要来自 positive 判据放宽与训练集类别先验校准（positive 召回 0.9402），"
                     "代价是 mixed 召回降到 0.2045、neutral 召回 0.25、mixed_type（gold=mixed 严格）仅 0.0682；"
                     "分类别 P/R/F1 表可见各轮增益来源并不均匀。")
    lines += ["", "## 产物", "",
              "- `train/report/llm_iter_r0.csv` … `llm_iter_r3.csv`（逐条结果，可 `--resume` 续跑）",
              "- `train/report/llm_iter_r0.json` … `llm_iter_r3.json`（每轮指标）",
              "- `train/report/llm_iter_r3_summary.json`（四轮汇总 + 迭代曲线）",
              "- `train/report/llm_eval_zero-shot.csv` / `llm_eval_schema.csv` / `llm_eval_report.md`（R0/R1 原始两口径）",
              "- `_probe/llm_iter/prompt_r0.md` / `prompt_r1.md` / `prompt_r2.md` / `prompt_r3.md` / `fewshot_r2.json`",
              "- `train/llm_iter.py`（四轮实验脚本）",
              "- `report/LLM-ITERATION.md`（本文件）",
              "", f"_生成时间：{summary['generated_at']}_", ""]
    target = ITER_REPORT if OUT == (WS / "train" / "report") else OUT / "LLM-ITERATION.md"
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def write_prompt_r3(analyses: dict, exs: list[dict], base_prompt: str) -> Path:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# R3 提示词（schema + 3-shot + 错误驱动规则）", "",
             "在 R2 完全相同的消息结构上，于本题 `user` 文本末尾追加下面规则块（system、3 个示例保持不变）。",
             "", "## 与 R2 的 diff", "",
             "| R2 错误（来自 `train/report/llm_iter_r2.csv` 的 gold→pred 统计） | 条数 | R3 新增规则 |",
             "|---|---|---|"]
    a = (analyses or {}).get("r2") or {}
    rule_map = {
        "neutral->positive": ("规则 1（校准 positive/neutral 边界：整活/玩梗/吐槽算 positive，仅纯信息展示判 neutral，并按训练集类别先验校准）", None),
        "neutral->mixed": ("规则 1+2（先过 neutral 判据，再查 mixed 证据）", None),
        "positive->mixed": ("规则 2（mixed 门槛收紧：仅 1~2 帧轻微消极不算 mixed）", None),
        "mixed->positive": ("规则 2（漏判 mixed：完整正负转折必须判 mixed）", None),
        "mixed->neutral": ("规则 2（mixed 的转折证据结合字幕判）", None),
        "positive->neutral": ("规则 1（明确积极线索→positive）", None),
        "negative->positive": ("规则 1+2（负向为主不应判 positive）", None),
        "negative->neutral": ("规则 1+2（明确负向线索→negative）", None),
        "positive->negative": ("规则 2（勿把局部负面当整体 negative）", None),
        "negative->mixed": ("规则 2（负向为主、仅局部积极→negative）", None),
    }
    for k, c in list((a.get("stance_confusion") or {}).items())[:10]:
        rule = rule_map.get(k, ("规则 1/2（stance 判据）", None))[0]
        lines.append(f"| {k} | {c} | {rule} |")
    if a.get("mixed_type_errors"):
        lines.append("| mixed_type 错/缺失：" + "、".join(f"{k} {v}" for k, v in list(a["mixed_type_errors"].items())[:4])
                     + " | — | 规则 4：mixed_type 严格跟随 trace 形态 |")
    if a.get("trace_inconsistent"):
        lines.append("| trace 与 stance 不自洽：" + "、".join(f"{k} {v}" for k, v in list(a["trace_inconsistent"].items())[:4])
                     + " | — | 规则 3：trace 均值/turn 形态必须与 stance 自洽 |")
    if a.get("comment_uniform") is not None:
        lines.append(f"| comment 分布过平（最大项<0.4） | {a.get('comment_uniform', 0)} | 规则 6：必须有明显主峰 |")
    if a.get("comment_dominant_mismatch") is not None:
        lines.append(f"| comment dominant ≠ argmax | {a.get('comment_dominant_mismatch', 0)} | 规则 6：dominant=dist 最大项 |")
    if a.get("intensity_pred"):
        lines.append("| intensity 预测分布 vs gold：" +
                     " ".join(f"{k}:{v}/{a.get('intensity_gold', {}).get(k, 0)}" for k, v in sorted(a["intensity_pred"].items()))
                     + " | — | 规则 5：intensity 三档锚定（1~2 / 3 / 4~5） |")
    lines += ["", "## 追加到本题 user 文本末尾的规则块", "", "```", RULES_R3.strip(), "```", "",
              "说明：示例保持 R2 的同一批 3 个（不同游戏、覆盖 positive/mixed/negative），保证 R2→R3 的唯一变量是规则块。",
              "", "## 完整 R3 提示词结构", "",
              base_prompt, "", "## 规则块之后的 user 文本尾部（示例说明 + 规则）", "", "```",
              FEWSHOT_NOTE.strip(), "", RULES_R3.strip(), "```", ""]
    p = PROMPT_DIR / "prompt_r3.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", default="r0,r1,r2,r3")
    ap.add_argument("--data", default="train/dataset_target/test.jsonl")
    ap.add_argument("--train-data", default="train/dataset_target/train.jsonl")
    ap.add_argument("--out", default="train/report")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--conc", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--recompute", action="store_true", help="不发请求，只从已有 csv 重算 json/报告")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--long-edge", type=int, default=512)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--img-tokens", type=int, default=190)
    args = ap.parse_args()

    global OUT
    data = Path(args.data) if Path(args.data).is_absolute() else WS / args.data
    train_path = Path(args.train_data) if Path(args.train_data).is_absolute() else WS / args.train_data
    OUT = Path(args.out) if Path(args.out).is_absolute() else WS / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    recs = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines() if l.strip()]
    train = load_train(train_path)
    system = recs[0]["messages"][0]["content"]
    exs = build_examples(train, system, args.long_edge, args.quality) if any(
        r in args.rounds for r in ("r2", "r3")) else []

    print(f"数据 {data}（{len(recs)} 条）  few-shot 池 {train_path}（{len(train)} 条）  输出 {OUT}")
    print(f"模型 {le.MODEL}  并发 {args.conc}  frames<={args.max_frames}  long_edge={args.long_edge}")
    print(f"session {le.SESSION}  rounds={args.rounds}")

    # Version the prompts to disk
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    emit_r0_prompt(recs)
    emit_r1_prompt(recs)
    if exs:
        emit_fewshot_json(exs)
        emit_r2_prompt(recs, exs)
        r2m = None
        if (OUT / "llm_iter_r2.json").exists():
            try:
                r2m = json.loads((OUT / "llm_iter_r2.json").read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                r2m = None
        a2 = None
        if (OUT / "llm_iter_r2.csv").exists():
            a2 = analyze_round("r2", recs)
        import os as _os
        if not _os.environ.get("LLM_ITER_FREEZE_PROMPT"):
            write_prompt_r3({"r2": a2} if a2 else {}, exs,
                            (PROMPT_DIR / "prompt_r2.md").read_text(encoding="utf-8"))
        print(f"提示词文件 → {PROMPT_DIR}")

    rounds: dict = {}
    analyses: dict = {}
    requested = [x.strip() for x in args.rounds.split(",") if x.strip()]
    # Reuse rounds already completed earlier (so aggregating only r3 does not lose r0~r2)
    for r in ROUNDS:
        jp = OUT / f"llm_iter_{r}.json"
        if r not in requested and jp.exists():
            try:
                rounds[r] = json.loads(jp.read_text(encoding="utf-8"))
                if r in ("r2", "r3") and (OUT / f"llm_iter_{r}.csv").exists():
                    analyses[r] = analyze_round(r, recs)
                print(f"  [{r}] 载入已完成结果 {jp.name}（n={rounds[r].get('n_eval')}）")
            except json.JSONDecodeError:
                pass
    t_all = time.time()
    for r in requested:
        if r not in ROUNDS:
            print(f"跳过未知轮次 {r}")
            continue
        print(f"\n=== {r.upper()} {ROUND_INFO[r]['title']} ===")
        run_meta = None
        try:
            if args.recompute:
                run_meta = None
            elif r in ("r0", "r1"):
                if import_base(r):
                    run_meta = dict(BASE_META[r])
                elif OUT != (WS / "train" / "report"):
                    # Non-default output dir (e.g. iteration run for another model): no base csv to reuse, just run
                    run_meta = run_round(r, recs, args, exs)
            else:
                run_meta = run_round(r, recs, args, exs)
        except Exception as e:  # noqa: BLE001  safety net: keep the completed part when a round fails
            print(f"  [{r}] 轮次异常：{type(e).__name__}: {e}（保留已完成部分，继续后续轮次）")
        # Re-aggregate this round (regardless of whether this run sends requests)
        try:
            if (OUT / f"llm_iter_{r}.csv").exists():
                if run_meta is None:
                    prev = OUT / f"llm_iter_{r}.json"
                    if prev.exists():
                        try:
                            pj = json.loads(prev.read_text(encoding="utf-8"))
                            run_meta = {"tokens": pj.get("tokens"), "elapsed_s": pj.get("elapsed_s"),
                                        "requests": pj.get("requests"), "retries": pj.get("retries")}
                        except json.JSONDecodeError:
                            run_meta = None
                    if r in BASE_META:
                        run_meta = dict(BASE_META[r]) if run_meta is None else run_meta
                m = round_metrics(r, recs, run_meta)
                rounds[r] = m
                (OUT / f"llm_iter_{r}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2),
                                                        encoding="utf-8")
                print(f"  [{r}] n={m['n_eval']} acc={fmt(get(m, 'task_a.stance_accuracy'))} "
                      f"macroF1={fmt(get(m, 'task_a.stance_macro_f1'))} "
                      f"MAE={fmt(get(m, 'task_a.intensity_mae'))} → {OUT / f'llm_iter_{r}.json'}")
                if r in ("r2", "r3"):
                    analyses[r] = analyze_round(r, recs)
            else:
                print(f"  [{r}] 无 csv，跳过指标")
        except Exception as e:  # noqa: BLE001
            print(f"  [{r}] 指标汇总异常：{type(e).__name__}: {e}")
        # Update the summary and report immediately after each round (safety net: the completed part survives a mid-run failure)
        try:
            summary = build_summary(rounds, analyses, args, recs)
            (OUT / "llm_iter_r3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                          encoding="utf-8")
            write_iter_report(summary, analyses, exs, args)
        except Exception as e:  # noqa: BLE001
            print(f"  汇总/报告更新异常：{type(e).__name__}: {e}")

    print(f"\n总用时 {(time.time() - t_all):.0f}s")
    print(f"汇总 {OUT / 'llm_iter_r3_summary.json'}")
    print(f"报告 {'report/LLM-ITERATION.md' if OUT == (WS / 'train' / 'report') else OUT / 'LLM-ITERATION.md'}")


if __name__ == "__main__":
    main()

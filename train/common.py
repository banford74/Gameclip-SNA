# -*- coding: utf-8 -*-
"""Shared by training/eval: paths, code tables, prompts, JSON contract.

Task: given several key frames from a short game video plus metadata, output structured JSON:
    stance    four-way emotional tone (positive / mixed / negative / neutral)
    intensity emotional intensity 1-5 (may be empty)
    p_codes   matched positive motivation codes (P codes)
    r_codes   matched negative/risk codes (R codes)
    evidence  a one-sentence Chinese rationale (with frame number/timestamp when possible)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
GAMECLIP = WS / "Gameclip-SNA"
CLIPS_CSV = GAMECLIP / "data" / "clips.csv"
SHEET_CSV = WS / "portfolio" / "eval" / "_sheet_latest.csv"
FRAMES_DIR = Path("D:/ua_data/frames_v2")
PREVIEWS_DIR = Path("D:/ua_data/previews")
OUT_DIR = WS / "train" / "dataset"

STANCES = ("positive", "mixed", "negative", "neutral")
FLAG_DROP = {  # source flags excluded from the training set
    "unrelated": "无关内容",
    "missing": "视频不存在",
    "novideo": "无视频",
    "duplicate": "重复视频",
    "official": "官方内容",
}
CODE_RE = re.compile(r"^[PR]\d{3}$")

SYSTEM_PROMPT = (
    "你是短视频情绪分析 Agent。用户会给你一条手机游戏短视频的关键帧（按时间顺序）"
    "以及标题/作者/时长等元信息。你要做三件事：(1) 判断内容本身的情绪基调与强度；"
    "(2) 给出情绪随时间的轨迹（每帧效价）；(3) 预测观众看完后在评论区的反应。"
    "只输出一个 JSON 对象，不要输出任何解释或 Markdown。"
)

USER_TEMPLATE = """游戏：{game}
标题/描述：{desc}
作者：{author}
时长：{duration}s
帧数：{n_frames}（f_00 为开头，依次到结尾）

请输出 JSON，字段：
- stance: "positive" | "mixed" | "negative" | "neutral"
- intensity: 1-5 的整数（情绪强度，可给 null）
- mixed_type: stance=mixed 时为 "pos_to_neg" | "neg_to_pos" | "interleaved" | "coexist"，否则 null
- p_codes: 命中的正向码数组，元素形如 "P115"，没有就给 []
- r_codes: 命中的风险/负向码数组，元素形如 "R103"，没有就给 []
- trace: 长度为 {n_frames} 的数组，逐帧效价 -1.00~1.00（0=中性，向上正向、向下负向），两位小数
- comment: 预测评论区反应，{{"dist": {{"positive": 0-1, "neutral": 0-1, "negative": 0-1}},
  "dominant": "positive" | "neutral" | "negative", "themes": ["最多3个中文短词"]}}（三个比例和为 1）
- evidence: 一句中文依据，尽量指明帧号或时间段

只输出 JSON。"""

# v1 supervision convention: the legacy P/R codes are deprecated (user m05130: "the old P codes mean nothing"),
# supervision targets keep only stance / intensity / mixed_type / trace / comment / evidence.
USER_TEMPLATE_NC = """游戏：{game}
标题/描述：{desc}
作者：{author}
时长：{duration}s
帧数：{n_frames}（f_00 为开头，依次到结尾）

请输出 JSON，字段：
- stance: "positive" | "mixed" | "negative" | "neutral"
- intensity: 1-5 的整数（情绪强度，可给 null）
- mixed_type: stance=mixed 时为 "pos_to_neg" | "neg_to_pos" | "interleaved" | "coexist"，否则 null
- trace: 长度为 {n_frames} 的数组，逐帧效价 -1.00~1.00（0=中性，向上正向、向下负向），两位小数
- comment: 预测评论区反应，{{"dist": {{"positive": 0-1, "neutral": 0-1, "negative": 0-1}},
  "dominant": "positive" | "neutral" | "negative", "themes": ["最多3个中文短词"]}}（三个比例和为 1）
- evidence: 一句中文依据，尽量指明帧号或时间段

只输出 JSON。"""

COMMENT_KEYS = ("dist", "dominant", "themes")

STANCE_ZH = {"positive": "正向", "mixed": "混合", "negative": "负向", "neutral": "中性"}


def user_content(n_frames: int, text: str) -> list[dict]:
    """Qwen3-VL structured content: one image item per frame + a trailing text item.

    Do NOT concatenate "<image>" strings -- Qwen3-VL's chat template only accepts
    structured items such as {"type": "image"}, otherwise it raises
    "The total number of <|image_pad|> tokens ... 0 tokens and N images".
    """
    items: list[dict] = [{"type": "image"} for _ in range(n_frames)]
    items.append({"type": "text", "text": text})
    return items


def target_json(stance: str, intensity, p_codes: list[str], r_codes: list[str],
                evidence: str, trace: list[float] | None = None,
                mixed_type: str | None = None,
                comment: dict | None = None,
                with_codes: bool = True) -> str:
    obj = {
        "stance": stance,
        "intensity": intensity,
        "mixed_type": mixed_type,
        "p_codes": p_codes,
        "r_codes": r_codes,
        "trace": [round(float(x), 2) for x in (trace or [])] or None,
        "comment": comment,
        "evidence": evidence,
    }
    # Do not write missing supervision targets as null: otherwise the model learns "18% chance of a null comment"
    for k in ("trace", "comment"):
        if obj.get(k) is None:
            obj.pop(k, None)
    if not with_codes:
        obj.pop("p_codes", None)
        obj.pop("r_codes", None)
    return json.dumps(obj, ensure_ascii=False)


def parse_json_block(text: str) -> dict | None:
    """Extract the first JSON object from model output (tolerates ```json fences and surrounding chatter)."""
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


def norm_stance(v: str) -> str | None:
    v = (v or "").strip().lower()
    return v if v in STANCES else None


def split_codes(raw: str) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"[;,、\s]+", str(raw).strip())
    return [p.strip().upper() for p in parts if p and p.strip()]

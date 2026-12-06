# -*- coding: utf-8 -*-
r"""Direct local inference with the 4B model (no API, no token consumption).

Usage (PowerShell, using the D:\envs\vlm env that has torch):

  # B1 (after fine-tuning): standard task -- emit stance JSON for one clip's frames
  D:\envs\vlm\Scripts\python.exe train\local_chat.py --images "D:\ua_data\frames_v2\<clip_id>"

  # B0 (untuned base model)
  D:\envs\vlm\Scripts\python.exe train\local_chat.py --images "..." --adapter none

  # Free-form Q&A (no project prompt; ask anything)
  D:\envs\vlm\Scripts\python.exe train\local_chat.py --images "..." --prompt "Describe the video content in one sentence"

  # Interactive mode: the model is loaded only once (~40s); continuous Q&A afterwards, no repeated reloads
  D:\envs\vlm\Scripts\python.exe train\local_chat.py --images "D:\ua_data\frames_v2\<clip_id>" --chat
  #   In-chat commands: plain text = follow-up on current frames; :img <path> switch clip; :noimg drop frames; :q quit

  # Pure-text chat (no images attached; general tasks work too)
  D:\envs\vlm\Scripts\python.exe train\local_chat.py --chat
  D:\envs\vlm\Scripts\python.exe train\local_chat.py --prompt "Explain what overfitting is in one sentence"

  # Point directly at a few frame files (comma-separated or glob)
  D:\envs\vlm\Scripts\python.exe train\local_chat.py --images "D:\ua_data\frames_v2\xxx\f_00.jpg,D:\ua_data\frames_v2\xxx\f_03.jpg"

Metadata (game/title/author/duration) is passed to the standard template via --game --desc --author --duration.
The model takes ~40s to load once; each query then takes ~20-60s. 4bit is mandatory (same quantization as training/fine-tuning,
NF4 + double quant + bf16 compute): full bf16 at 8.28GB keeps the GPU idle under WDDM on an 8GB card
(measured 23 minutes/sample).
"""
from __future__ import annotations

import argparse
import glob as _glob
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # No triton on this machine; disable hub kernel injection (same as run_eval_chunked.ps1)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SYSTEM_PROMPT, USER_TEMPLATE_NC, parse_json_block, user_content  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_MODEL = r"D:\ua_data\models\Qwen3-VL-4B-Instruct"
DEFAULT_ADAPTER = r"D:\ua_data\models\lora_v1"

CHEATSHEET = r"""
==============================================================================
 本地 Qwen3-VL-4B 攻略（train/local_chat.py）—— 纯本地推理，不消耗 token
==============================================================================
环境（必须用这个 python，别的没有 torch）：
  D:\envs\vlm\Scripts\python.exe train\local_chat.py ...

【三种用法】
 1) 标准 stance 任务（B1 微调版，输出 stance/intensity/trace/comment JSON）：
    ... --images "D:\ua_data\frames_v2\<clip_id>" --game "和平精英" --desc "标题" --author "作者" --duration "342"
 2) 单次自由提问（有图无图都行）：
    ... --images "D:\ua_data\frames_v2\<clip_id>" --prompt "这条视频在讲什么？"
    ... --prompt "用一句话解释什么是过拟合"                      ← 纯文字
 3) 交互模式（推荐：加载一次 ~15s，之后每问只花生成 8~60s）：
    ... --chat                ← 纯文字直入
    ... --images "D:\ua_data\frames_v2\<clip_id>" --chat     ← 挂帧进入
    chat 内命令：直接打字=提问 | :img <目录> 挂帧 | :noimg 摘帧 | :q 退出

【模型选择】
 --adapter D:\ua_data\models\lora_v1   默认。B1 微调版（stance 任务专精，通用问答不受影响）
 --adapter none                        B0 原版基座（做别的正经任务用这个）
 --model <目录>                        换权重（默认 Qwen3-VL-4B-Instruct）

【生成参数】
 --temperature 0.0   默认 0=贪心解码（任务/JSON 用这个，结果稳定）
                    0.7 = 通用聊天更自然；1.0+ 更发散
 --max-new-tokens 384  单次回答长度上限（JSON 任务别低于 300，trace 数组要占位）
 --max-frames 8       最多取几帧（自动均匀抽，与训练口径一致，别改）
 --image-max-pixels 125440  每帧像素上限（512*28*28，与训练/评测一致，别改）
 --system "你是..."   自定义系统提示（设人设/角色，通用任务好用；标准任务自带系统提示会忽略它）

【思考模式】
 不支持。本权重是 Instruct 版（chat 模板无 enable_thinking）。
 想要思考模式需另下 Qwen3-VL-*Thinking 权重，用 --model 指向它。

【硬约束（已写死，勿绕）】
 - 4bit NF4 + double quant + bf16 compute：与训练微调同一量化方案。
   bf16 全量 8.28GB 在 8GB 卡上会 WDDM 空转（实测 23 分钟/条），脚本不提供该选项。
 - device_map={"": 0} 全放 GPU；USE_HUB_KERNELS=NO（本机无 triton）。
 - 纯推理只读：model.eval() + torch.no_grad()，不训练不保存，D 盘权重永不被改。

【常见问题】
 - 找不到图片？帧目录规则：D:\ua_data\frames_v2\<clip_id>\f_00.jpg ... f_07.jpg
 - 想批量跑整个数据集？用 train\run_eval_chunked.ps1（分块断点续跑+自动汇总指标），
   本脚本只做单条/交互。
 - 报 triton/kernels 错？说明用了别的入口，本脚本已内置规避。
==============================================================================
"""


def print_cheatsheet() -> None:
    print(CHEATSHEET)


def collect_images(spec: str) -> list[str]:
    """--images accepts: directory / comma-separated file list / glob. Frames sorted naturally by number."""
    paths: list[str] = []
    for part in spec.split(","):
        part = part.strip().strip('"')
        if not part:
            continue
        p = Path(part)
        if p.is_dir():
            paths += [str(f) for f in p.iterdir() if f.suffix.lower() in IMG_EXT]
        elif p.is_file():
            paths.append(str(p))
        else:
            paths += [str(f) for f in _glob.glob(part) if Path(f).suffix.lower() in IMG_EXT]
    def natkey(s: str):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s.lower())]
    return sorted(set(paths), key=natkey)


def load_model(model_dir: str, adapter: str):
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    from transformers import BitsAndBytesConfig
    m = AutoModelForImageTextToText.from_pretrained(
        model_dir,
        trust_remote_code=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0},  # Put everything on GPU0; auto may offload to CPU and become extremely slow
    )
    if adapter and adapter != "none":
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    print(f"[load]   {time.time() - t0:.0f}s")
    return processor, m


def ask(processor, model, imgs, text, system, max_new_tokens, image_max_pixels, temperature):
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user_content(len(imgs), text)}]
    prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if imgs:
        img_arg = imgs if len(imgs) > 1 else imgs[0]
        try:
            inputs = processor(text=[prompt], images=img_arg,
                               return_tensors="pt", max_pixels=image_max_pixels)
        except TypeError:  # older processor versions do not accept max_pixels
            inputs = processor(text=[prompt], images=img_arg, return_tensors="pt")
    else:  # pure text, no images
        inputs = processor(text=[prompt], return_tensors="pt")
    inputs = inputs.to(model.device)
    t1 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature or None,
        )
    raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                 skip_special_tokens=True)[0].strip()
    print(f"[gen]    {time.time() - t1:.0f}s")
    print("---- RAW ----")
    print(raw)
    obj = parse_json_block(raw)
    if obj is not None:
        print("---- JSON ----")
        print(json.dumps(obj, ensure_ascii=False, indent=2))
    print()


def main() -> None:
    if any(a in ("-?", "/?", "--?", "--cheatsheet", "--攻略", "攻略") for a in sys.argv[1:]):
        print_cheatsheet()
        return
    ap = argparse.ArgumentParser(description="本地 Qwen3-VL-4B 单条推理（不消耗 token）；--? 看攻略")
    ap.add_argument("--images", default="",
                    help="帧目录 / 逗号分隔文件 / 通配符；纯文字对话可省略")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER,
                    help="LoRA 适配器；none = 纯基座（B0）")
    ap.add_argument("--prompt", default="",
                    help="自由问答文本；缺省用项目标准 stance 模板")
    ap.add_argument("--chat", action="store_true",
                    help="交互模式：加载一次后连续问答（:img 换帧，:q 退出）")
    ap.add_argument("--game", default="未知")
    ap.add_argument("--desc", default="（无）")
    ap.add_argument("--author", default="（未知）")
    ap.add_argument("--duration", default="60")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--image-max-pixels", type=int, default=125440,
                    help="每帧像素上限，512*28*28 与训练/评测一致")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = 贪心（默认，与评测一致）；>0 采样")
    ap.add_argument("--system", default="",
                    help="自定义系统提示（人设）；标准 stance 任务会忽略此项")
    args = ap.parse_args()

    def pick_frames(spec: str) -> list[str]:
        if not spec:
            return []
        paths = collect_images(spec)
        if not paths:
            return []
        if len(paths) > args.max_frames:
            step = len(paths) / args.max_frames
            paths = [paths[min(len(paths) - 1, int(i * step))] for i in range(args.max_frames)]
        return paths

    imgs_path = pick_frames(args.images)
    if not imgs_path and not args.chat and not args.prompt:
        print("[error] 需要其一：--images / --prompt / --chat", file=sys.stderr)
        sys.exit(2)
    print(f"[frames] {len(imgs_path)} 张" + (f" <- {args.images}" if imgs_path else "（纯文字模式，无图）"))
    print(f"[model]  {args.model}" + (f" + adapter {args.adapter}" if args.adapter != "none" else " (B0 基座)"))
    processor, model = load_model(args.model, args.adapter)

    def standard_text(n: int) -> str:
        return USER_TEMPLATE_NC.format(game=args.game, desc=args.desc, author=args.author,
                                       duration=args.duration, n_frames=n)

    if args.chat:
        print("[chat]   直接输入文本=提问；:img <目录/文件> 挂帧；:noimg 摘掉帧；:q 退出")
        cur_imgs = [Image.open(p).convert("RGB") for p in imgs_path]
        while True:
            try:
                line = input("Q> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in (":q", ":quit", "exit"):
                break
            if line.startswith(":img "):
                spec = line[5:].strip()
                paths = pick_frames(spec)
                if not paths:
                    print(f"[chat]   没找到图片: {spec}")
                    continue
                imgs_path = paths
                cur_imgs = [Image.open(p).convert("RGB") for p in imgs_path]
                print(f"[chat]   已挂 {len(cur_imgs)} 张帧")
                continue
            if line == ":noimg":
                cur_imgs = []
                print("[chat]   已摘掉帧，回到纯文字")
                continue
            ask(processor, model, cur_imgs, line, args.system, args.max_new_tokens,
                args.image_max_pixels, args.temperature)
        return

    if not imgs_path and not args.prompt:
        print("[error] 无图时需要 --prompt 指定问题文本", file=sys.stderr)
        sys.exit(2)
    imgs = [Image.open(p).convert("RGB") for p in imgs_path]
    if args.prompt:
        text, system = args.prompt, args.system
    else:
        text, system = standard_text(len(imgs)), SYSTEM_PROMPT
    ask(processor, model, imgs, text, system, args.max_new_tokens,
        args.image_max_pixels, args.temperature)


if __name__ == "__main__":
    main()

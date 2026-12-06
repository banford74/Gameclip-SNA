# -*- coding: utf-8 -*-
"""Smoke test: load Qwen3-VL-4B in 4bit -> single-sample forward + generate -> report peak VRAM and latency.

    python train/smoke_test.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
# No triton on Windows: Qwen3-VL would otherwise fetch the liger kernel from HF -> must disable
os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import (AutoModelForImageTextToText, AutoProcessor,  # noqa: E402
                          BitsAndBytesConfig)

MODEL = r"D:\ua_data\models\Qwen3-VL-4B-Instruct"
DATA = Path("train/dataset/test.jsonl")


def vram(tag: str) -> None:
    a = torch.cuda.memory_allocated() / 1e9
    r = torch.cuda.memory_reserved() / 1e9
    p = torch.cuda.max_memory_allocated() / 1e9
    print(f"  [VRAM] {tag}: alloc={a:.2f}GB reserved={r:.2f}GB peak={p:.2f}GB", flush=True)


def main() -> None:
    print("加载 4bit 模型 …", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    print(f"  加载完成 {time.time() - t0:.1f}s", flush=True)
    vram("加载后")

    rec = json.loads(DATA.read_text(encoding="utf-8").splitlines()[0])
    imgs = [Image.open(p).convert("RGB") for p in rec["images"]]
    print(f"样本 {rec['id']} 帧数={len(imgs)} 尺寸={imgs[0].size}", flush=True)

    msgs = rec["messages"][:2]
    try:
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt",
                                          images=imgs, max_pixels=512 * 28 * 28).to("cuda")
    except TypeError:
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=imgs, return_tensors="pt").to("cuda")
    n_tok = inputs["input_ids"].shape[1]
    print(f"  输入 token 数 {n_tok}", flush=True)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    dt = time.time() - t0
    txt = proc.batch_decode(out[:, n_tok:], skip_special_tokens=True)[0]
    print(f"  生成 {out.shape[1] - n_tok} tok / {dt:.1f}s = {dt / max(1, out.shape[1] - n_tok):.2f}s/tok", flush=True)
    print("  --- 输出 ---")
    print("  " + txt.replace("\n", "\n  ")[:900])
    print("  --- gold ---")
    print("  " + rec["target"].replace("\n", "\n  ")[:600])
    vram("推理后")


if __name__ == "__main__":
    main()

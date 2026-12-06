# -*- coding: utf-8 -*-
"""Merge the LoRA adapter into the base weights, producing a directory ready for deployment/eval.

    python train/merge_lora.py --base Qwen/Qwen3-VL-4B-Instruct `
        --adapter D:\\ua_data\\ckpt\\lora_v1 --out D:\\ua_data\\ckpt\\merged_v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true", help="merge on CPU when VRAM is insufficient (slower, less VRAM)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dtype = torch.bfloat16
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, trust_remote_code=True, torch_dtype=dtype,
        device_map={"": "cpu"} if args.cpu else {"": 0},
        low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")

    proc = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)
    proc.save_pretrained(out)

    meta = {"base": args.base, "adapter": args.adapter,
            "dtype": str(dtype), "merged": True}
    (out / "merge_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"merged -> {out}")


if __name__ == "__main__":
    main()

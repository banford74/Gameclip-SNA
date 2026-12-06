# -*- coding: utf-8 -*-
"""QLoRA fine-tuning of Qwen3-VL-4B-Instruct (runs on Windows / a single 8GB GPU).

Design trade-offs
  * Freeze the vision tower; attach LoRA to the language decoder only (--target all-linear auto-excludes visual.*)
  * 4bit NF4-quantized base + bf16 compute + gradient checkpointing, starting from batch=1
  * Cap image pixels (default 512*28*28 upper bound); 8 frames ≈ 8×~370 tokens, avoiding a sequence blow-up

Usage
  python train/train_qlora.py --data train/dataset/train.jsonl --out train/ckpt/lora_v1 \
      --epochs 2 --model Qwen/Qwen3-VL-4B-Instruct

Degradation order when VRAM is insufficient: --max-frames 6 → --image-max-pixels 384*28*28 → --bs 1 --grad-accum 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
# No triton on Windows: Qwen3-VL would otherwise fetch the liger kernel, which must be disabled or ImportError
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402
from transformers import (AutoProcessor, BitsAndBytesConfig, Trainer,  # noqa: E402
                          TrainingArguments, set_seed)

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_records(path: Path, max_frames: int) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r["images"] = r["images"][:max_frames]
        if not r["images"]:
            continue
        # after truncating frames the number of image items in the user message must be fixed too,
        # otherwise the processor raises "Found total 8 <|image_pad|> tokens and 4 images"
        user = r["messages"][1]
        text_item = [c for c in user["content"] if c.get("type") == "text"]
        user["content"] = [{"type": "image"} for _ in r["images"]] + text_item
        out.append(r)
    return out


class VLMDataset(Dataset):
    def __init__(self, records: list[dict], processor, image_max_pixels: int):
        self.records = records
        self.processor = processor
        self.image_max_pixels = image_max_pixels

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        imgs = [Image.open(p).convert("RGB") for p in r["images"]]
        msgs = r["messages"]
        full = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        # supervise the assistant span only: set tokens before the assistant to -100
        prompt_msgs = msgs[:2]
        prefix = self.processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True)
        try:
            enc = self.processor(text=[full], images=imgs[0] if len(imgs) == 1 else imgs,
                                 return_tensors="pt",
                                 max_pixels=self.image_max_pixels)
            pre = self.processor(text=[prefix], images=imgs if len(imgs) > 1 else imgs[0],
                                 return_tensors="pt", max_pixels=self.image_max_pixels)
        except TypeError:
            enc = self.processor(text=[full], images=imgs[0] if len(imgs) == 1 else imgs,
                                 return_tensors="pt")
            pre = self.processor(text=[prefix], images=imgs if len(imgs) > 1 else imgs[0],
                                 return_tensors="pt")
        item = {}
        for k, v in enc.items():
            if not torch.is_tensor(v):
                continue
            # pixel_values / image_grid_thw have no batch dim ((patch, dim) / (n_img, 3)),
            # while the remaining (1, L) tensors need index 0
            item[k] = v if k in ("pixel_values", "image_grid_thw") else v[0]
        labels = item["input_ids"].clone()
        n_pre = int(pre["input_ids"].shape[1])
        labels[:n_pre] = -100
        item["labels"] = labels
        return item


@dataclass
class Collator:
    pad_token_id: int

    def __call__(self, batch: list[dict]) -> dict:
        maxlen = max(x["input_ids"].shape[0] for x in batch)
        out: dict[str, torch.Tensor] = {}
        for key in ("input_ids", "labels", "attention_mask", "mm_token_type_ids"):
            if key not in batch[0]:
                continue
            pad = self.pad_token_id if key != "labels" else -100
            rows = []
            for x in batch:
                pad_n = maxlen - x[key].shape[0]
                rows.append(torch.cat([x[key], torch.full((pad_n,), pad, dtype=x[key].dtype)]))
            out[key] = torch.stack(rows)
        if "pixel_values" in batch[0]:
            out["pixel_values"] = torch.cat([x["pixel_values"] for x in batch], dim=0)
        if "image_grid_thw" in batch[0]:
            out["image_grid_thw"] = torch.cat([x["image_grid_thw"] for x in batch], dim=0)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:\\ua_data\\models\\Qwen3-VL-4B-Instruct")
    ap.add_argument("--data", default="train/dataset/train.jsonl")
    ap.add_argument("--out", default="train/ckpt/lora_v1")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--image-max-pixels", type=int, default=512 * 28 * 28)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--no-4bit", action="store_true", help="do not quantize (needs >12GB VRAM)")
    ap.add_argument("--max-steps", type=int, default=-1, help="when >0, run only this many steps (for smoke speed tests)")
    ap.add_argument("--warm-steps", type=int, default=40, help="number of warmup steps")
    ap.add_argument("--limit", type=int, default=0, help="when >0, use only the first N samples (for speed tests)")
    ap.add_argument("--save-steps", type=int, default=40)
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint under args.out")
    ap.add_argument("--full-logits", action="store_true",
                    help="standard Trainer (full-vocab logits; an 8GB card triggers WDDM paging, "
                         "so by default only the answer-span suffix loss is computed)")
    args = ap.parse_args()

    set_seed(args.seed)
    from transformers import AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    kwargs = dict(trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0})
    if not args.no_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    # attach LoRA to the language side only: exclude the vision tower
    targets = [
        n for n, _ in model.named_modules()
        if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
        and "visual" not in n.lower()
    ]
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                     lora_dropout=args.lora_dropout, bias="none",
                     task_type="CAUSAL_LM", target_modules=sorted(set(targets)))
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    records = load_records(Path(args.data), args.max_frames)
    if args.limit:
        records = records[:args.limit]
    print(f"训练样本 {len(records)} 条，平均帧数 "
          f"{sum(len(r['images']) for r in records) / max(1, len(records)):.1f}")
    ds = VLMDataset(records, processor, args.image_max_pixels)

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(args.warm_steps)),
        logging_steps=5,
        save_steps=int(args.save_steps),
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer_cls = Trainer if args.full_logits else SuffixLossTrainer
    trainer = trainer_cls(model=model, args=targs, train_dataset=ds,
                          data_collator=Collator(pad_token_id=processor.tokenizer.pad_token_id))
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    trainer.save_model(args.out)
    processor.save_pretrained(args.out)
    print(f"LoRA 适配器已保存到 {args.out}")


# ---------------------------------------------------------------- VRAM-optimized trainer
# The bottleneck on an 8GB card is not gradients (LoRA is only 33M) but the **full-vocab logits**:
# sequence 4096 × vocab 151936 × 2 bytes (bfloat16) ≈ 1.2GB, forward+backward needs 2.4GB,
# and on top of the 4bit weights (2.9GB) 8GB is fully saturated → Windows WDDM paging → 50s/step down to 2000s/step.
# Fix: compute the loss only on the "answer span"; use Qwen3-VL's built-in logits_to_keep to compute logits
# only for the last K positions, cutting logits VRAM from 1.2GB to ~90MB (K=300), giving the resolution budget back to images.
LOGITS_KEEP = int(os.environ.get("LOGITS_KEEP", "384"))


class SuffixLossTrainer(Trainer):
    """Compute CE only over the last K positions of the sequence (all our supervision is in the answer span)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels", None)
        if labels is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)
        seq_len = labels.shape[1]
        keep = min(seq_len, LOGITS_KEEP + 1)
        out = model(**inputs, logits_to_keep=keep)
        logits = out.logits                       # (1, keep, V)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[:, -keep:][..., 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return (loss, out) if return_outputs else loss


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()

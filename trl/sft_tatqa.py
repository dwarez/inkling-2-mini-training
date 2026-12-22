"""
SFT of Inkling 2 Mini on TAT-QA with a LoRA on the attention projections, so that vLLM can serve the adapter.

Data: `prepare_tatqa.py` (one prompt-completion conversation per question, the completion being the JSON object the
official evaluation reads).

    accelerate launch --config_file fsdp2.yaml sft_tatqa.py --data_dir data/tatqa
"""

import argparse
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForImageTextToText, AutoProcessor

from inkling_lora import MODEL, MODEL_REVISION, TARGET_MODULES, to_vllm_adapter
from trl import SFTConfig, SFTTrainer



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/tatqa"))
    parser.add_argument("--output_dir", default="inkling-tatqa-sft")
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--report_to", default="none")
    args = parser.parse_args()

    dataset = load_dataset("parquet", data_files=str(args.data_dir / "train.parquet"), split="train")
    dataset = dataset.select_columns(["prompt", "completion", "chat_template_kwargs"])
    config = SFTConfig(
        output_dir=args.output_dir,
        save_strategy="no",
        # The model is loaded in bf16, with routers and convolutions kept in fp32. No autocast or FSDP bf16 policy,
        # which would run those in bf16 (FSDP2 then fails on the router)
        bf16=False,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        max_steps=args.max_steps,
        # The longest example is 4,131 tokens: nothing is truncated
        max_length=None,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        logging_steps=5,
        report_to=args.report_to,
    )
    # Loading on the GPU unpacks the NVFP4 experts in seconds, on the CPU in minutes
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map={"": f"cuda:{os.environ.get('LOCAL_RANK', 0)}"}
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=AutoProcessor.from_pretrained(MODEL, revision=MODEL_REVISION),
        args=config,
        train_dataset=dataset,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=TARGET_MODULES),
    )
    trainer.train()
    adapter_dir = os.path.join(args.output_dir, "adapter")
    trainer.save_model(adapter_dir)
    if trainer.accelerator.is_main_process:
        to_vllm_adapter(adapter_dir)


if __name__ == "__main__":
    main()

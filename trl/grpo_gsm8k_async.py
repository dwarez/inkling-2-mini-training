"""
GRPO on GSM8K for Inkling 2 Mini with AsyncGRPO and a LoRA.

Adapted from Quentin Gallouédec's Inkling 2 Mini Verus AsyncGRPO run: same model loading, LoRA targets and adapter
renaming, with GSM8K and a numeric reward in place of Verus.

vLLM serves the model from a separate process (`vllm serve`, see `run_async_grpo.sh`), and the trainer sends it the
LoRA adapter after each weight sync.

    accelerate launch --config_file fsdp2.yaml grpo_gsm8k_async.py --max_steps 10
"""

import argparse
import os
import re

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForImageTextToText

import trl.trainer.async_grpo_trainer as async_grpo_trainer
from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from inkling_lora import MODEL, MODEL_REVISION, TARGET_MODULES, to_vllm_adapter


GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"

PROMPT = """{question}

Solve the problem, then give the final answer as a number on the last line, in the form `#### <number>`."""


# Reward

NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
FINAL_NUMBER = re.compile(r"####[ \t]*\$?[ \t]*(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)[ \t]*\.?")


def extract_final_answer(text):
    lines = text.strip().splitlines()
    match = FINAL_NUMBER.fullmatch(lines[-1].strip()) if lines else None
    return match.group(1).replace(",", "") if match else None


def extract_answer(text):
    """The number after the last `####`, else the last number in the text."""
    marked = re.findall(rf"####\s*\$?\s*({NUMBER})", text)
    numbers = marked or re.findall(NUMBER, text)
    if not numbers:
        return None
    return numbers[-1].replace(",", "").rstrip(".")


def same_number(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


def gsm8k_reward(completions, answer, **kwargs) -> list[float]:
    return [
        float(same_number(extract_answer(completion[-1]["content"] or ""), gold)) for completion, gold in zip(completions, answer, strict=True)
    ]


# Dataset


def load_gsm8k(split):
    dataset = load_dataset("openai/gsm8k", "main", split=split, revision=GSM8K_REVISION)
    return dataset.map(
        lambda x: {
            "prompt": [{"role": "user", "content": PROMPT.format(question=x["question"])}],
            "answer": x["answer"].split("####")[-1].strip().replace(",", ""),
        },
        remove_columns=dataset.column_names,
    )


# LoRA sync to vLLM: rename each adapter the trainer writes before vLLM loads it
_save_lora_adapter = async_grpo_trainer.save_lora_adapter


def save_lora_adapter(model, accelerator, adapter_name, dest_dir):
    _save_lora_adapter(model, accelerator, adapter_name, dest_dir)
    if accelerator.is_main_process:
        to_vllm_adapter(dest_dir)


async_grpo_trainer.save_lora_adapter = save_lora_adapter


# Training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="inkling-gsm8k-grpo")
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--report_to", default="none")
    args = parser.parse_args()

    config = AsyncGRPOConfig(
        output_dir=args.output_dir,
        save_strategy="no",
        # The model is loaded in bf16, with routers and convolutions kept in fp32. No autocast or FSDP bf16 policy,
        # which would run those in bf16 (FSDP2 then fails on the router); FSDP2 only needs uniform trainable dtypes
        bf16=False,
        dtype="bfloat16",
        model_init_kwargs={"revision": MODEL_REVISION},
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_generations=8,
        max_completion_length=2048,
        chat_template_kwargs={"reasoning_effort": "low"},
        max_steps=args.max_steps,
        learning_rate=1e-5,
        logging_steps=1,
        report_to=args.report_to,
    )
    # From a model id, the trainer loads on the CPU, where unpacking the NVFP4 experts takes 7-12 min; on the GPU it
    # takes 15 s. The device is a string: transformers' kernelize reads an int device_map value as a device and crashes
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=MODEL_REVISION, dtype=torch.bfloat16, device_map={"": f"cuda:{os.environ.get('LOCAL_RANK', 0)}"}
    )
    trainer = AsyncGRPOTrainer(
        model=model,
        args=config,
        train_dataset=load_gsm8k("train"),
        reward_funcs=gsm8k_reward,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=TARGET_MODULES),
    )
    trainer.train()
    adapter_dir = os.path.join(args.output_dir, "adapter")
    trainer.save_model(adapter_dir)
    if trainer.accelerator.is_main_process:
        to_vllm_adapter(adapter_dir)


if __name__ == "__main__":  # the rollout process is spawned and re-imports this module
    main()

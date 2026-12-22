"""Inkling 2 Mini smoke test: one stage per invocation, so vLLM and training never share a process.

    python smoke.py env|sft|vllm|grpo
"""

import re
import sys
import time

import torch
from datasets import load_dataset


MODEL = "thinkingmachines/Inkling-2-Mini"
EFFORT = {"reasoning_effort": "none"}


def stage_env():
    import accelerate
    import peft
    import transformers
    import trl
    import vllm

    for m in (torch, vllm, transformers, trl, peft, accelerate):
        print(f"{m.__name__}=={m.__version__}")
    print("cuda", torch.version.cuda, "nccl", torch.cuda.nccl.version(), "gpus", torch.cuda.device_count())
    print(torch.cuda.get_device_name(0))


def table_md(table):
    rows = [" | ".join(c.replace("\n", " ") for c in r) for r in table]
    return "\n".join(f"| {r} |" for r in rows)


def tatqa_examples(split, n):
    ctx = load_dataset("next-tat/TAT-QA", split=split).select(range(n))
    out = []
    for ex in ctx:
        paras = "\n".join(p["text"] for p in sorted(ex["paragraphs"], key=lambda p: p["order"]))
        for q in ex["questions"]:
            prompt = f"Table:\n{table_md(ex['table']['table'])}\n\nText:\n{paras}\n\nQuestion: {q['question']}\nAnswer with the value and its scale."
            answer = q["answer"] if isinstance(q["answer"], list) else [q["answer"]]
            completion = f"{', '.join(map(str, answer))}" + (f" ({q['scale']})" if q["scale"] else "")
            out.append({"prompt": prompt, "completion": completion})
    return out


def stage_sft():
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    rows = tatqa_examples("train", 40)
    dataset = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": r["prompt"]}],
                "completion": [{"role": "assistant", "content": r["completion"]}],
                "chat_template_kwargs": EFFORT,
            }
            for r in rows
        ]
    )
    args = SFTConfig(
        output_dir="/tmp/sft",
        model_init_kwargs={"dtype": "bfloat16"},
        per_device_train_batch_size=4,
        max_steps=20,
        learning_rate=1e-4,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=MODEL, args=args, train_dataset=dataset, peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear")
    )
    t = time.time()
    trainer.train()
    print(f"SFT ok: {time.time() - t:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def stage_vllm():
    from vllm import LLM, SamplingParams

    llm = LLM(MODEL, max_model_len=16384, gpu_memory_utilization=0.85)
    rows = tatqa_examples("validation", 2)[:8]
    msgs = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    t = time.time()
    outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=64), chat_template_kwargs=EFFORT)
    print(f"vLLM ok: {len(outs)} prompts in {time.time() - t:.1f}s")
    for r, o in zip(rows, outs):
        print(repr(o.outputs[0].text[:120]), "| gold:", r["completion"])


def gsm8k_reward(completions, answer, **kwargs):
    rewards = []
    for c, a in zip(completions, answer):
        nums = re.findall(r"-?\d[\d,]*\.?\d*", c[0]["content"])
        gold = a.split("####")[-1].strip().replace(",", "")
        rewards.append(float(bool(nums) and nums[-1].replace(",", "").rstrip(".") == gold))
    return rewards


def stage_grpo(use_vllm=True):
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    dataset = load_dataset("openai/gsm8k", "main", split="train").select(range(64))
    dataset = dataset.map(lambda ex: {"prompt": [{"role": "user", "content": ex["question"]}]})
    args = GRPOConfig(
        chat_template_kwargs=EFFORT,
        output_dir="/tmp/grpo",
        model_init_kwargs={"dtype": "bfloat16"},
        per_device_train_batch_size=8,
        num_generations=8,
        max_completion_length=256,
        max_steps=5,
        learning_rate=1e-5,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_vllm=use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.3,
        vllm_max_model_length=2048,
    )
    trainer = GRPOTrainer(
        model=MODEL,
        reward_funcs=gsm8k_reward,
        args=args,
        train_dataset=dataset,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
    )
    t = time.time()
    trainer.train()
    print(f"GRPO (use_vllm={use_vllm}) ok: {time.time() - t:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


stages = {"env": stage_env, "sft": stage_sft, "vllm": stage_vllm, "grpo": stage_grpo, "grpo_hf": lambda: stage_grpo(False)}
stages[sys.argv[1]]()

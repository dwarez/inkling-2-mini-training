"""Held-out accuracy of Inkling 2 Mini, or of a LoRA adapter on it, through a running vLLM server.

TAT-QA: exact match and F1 from the official metric (`tatqa_metric.py`), on predictions parsed from the JSON object
the model is asked for. GSM8K: share of test problems whose final number matches the reference.

    python evaluate.py tatqa --split validation --model thinkingmachines/Inkling-2-Mini
    python evaluate.py gsm8k --model inkling-gsm8k-lora
"""

import argparse
import asyncio
import base64
import gzip
import json
import re
import sys
from pathlib import Path

from datasets import load_dataset
from openai import AsyncOpenAI

from grpo_gsm8k_async import extract_answer, extract_final_answer, load_gsm8k, same_number


TATQA_RAW = {"validation": "dev", "test": "test_gold"}


def parse_tatqa(text):
    """The last JSON object in the output as (answer, scale), else the whole text as one span."""
    for match in reversed(list(re.finditer(r"\{.*?\}", text, flags=re.DOTALL))):
        try:
            prediction = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if isinstance(prediction, dict) and "answer" in prediction:
            answer = prediction["answer"]
            if isinstance(answer, (str, int, float)) and not isinstance(answer, bool):
                answer = [answer]
            scale = prediction.get("scale", "")
            if isinstance(answer, list) and all(type(span) in (str, int, float) for span in answer):
                return answer, scale if isinstance(scale, str) else ""
    return [text.strip()] if text.strip() else [], ""


async def generate(client, model, prompts, effort, max_tokens, concurrency):
    slots = asyncio.Semaphore(concurrency)

    async def one(messages):
        async with slots:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=max_tokens,
                extra_body={"chat_template_kwargs": {"reasoning_effort": effort}},
            )
            choice = response.choices[0]
            return {
                "content": choice.message.content or "",
                "finish_reason": choice.finish_reason,
                "usage": response.usage.model_dump() if response.usage else None,
            }

    return await asyncio.gather(*(one(p) for p in prompts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["tatqa", "gsm8k"])
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini", help="served model or LoRA name")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data_dir", type=Path, default=Path("data/tatqa"))
    parser.add_argument("--metric_dir", type=Path, default=Path("tatqa_eval"))
    parser.add_argument("--reasoning_effort", default=None, help="default: none for TAT-QA, low for GSM8K")
    parser.add_argument("--max_tokens", type=int, default=None, help="default: 256 for TAT-QA, 2048 for GSM8K")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--emit-artifact", action="store_true")
    args = parser.parse_args()
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=3600)

    if args.task == "tatqa":
        effort, max_tokens = args.reasoning_effort or "none", args.max_tokens or 256
        dataset = load_dataset("parquet", data_files=str(args.data_dir / f"{args.split}.parquet"), split="train")
        outputs = asyncio.run(generate(client, args.model, dataset["prompt"], effort, max_tokens, args.concurrency))
        predictions = {
            uid: {**output, "prediction": parse_tatqa(output["content"])}
            for uid, output in zip(dataset["uid"], outputs, strict=True)
        }
        sys.path.insert(0, str(args.metric_dir))
        from tatqa_metric import TaTQAEmAndF1

        metric = TaTQAEmAndF1()
        gold = json.loads((args.data_dir / "raw" / f"tatqa_dataset_{TATQA_RAW[args.split]}.json").read_text())
        for context in gold:
            for question in context["questions"]:
                answer, scale = predictions[question["uid"]]["prediction"]
                metric(ground_truth=question, prediction=answer, pred_scale=scale)
        em, f1, scale_acc, _ = metric.get_overall_metric()
        result = {"em": round(em * 100, 2), "f1": round(f1 * 100, 2), "scale": round(scale_acc * 100, 2)}
    else:
        effort, max_tokens = args.reasoning_effort or "low", args.max_tokens or 2048
        dataset = load_gsm8k(args.split)
        outputs = asyncio.run(generate(client, args.model, dataset["prompt"], effort, max_tokens, args.concurrency))
        predictions = {}
        for index, (output, gold) in enumerate(zip(outputs, dataset["answer"], strict=True)):
            text = output["content"]
            final = extract_final_answer(text)
            predictions[index] = {
                **output,
                "gold": gold,
                "correct": same_number(final, gold),
                "legacy_correct": same_number(extract_answer(text), gold),
                "final_answer": final,
            }
        result = {
            "accuracy": round(100 * sum(p["correct"] for p in predictions.values()) / len(dataset), 2),
            "legacy_accuracy": round(100 * sum(p["legacy_correct"] for p in predictions.values()) / len(dataset), 2),
            "missing_final_answer": sum(p["final_answer"] is None for p in predictions.values()),
        }

    result |= {"task": args.task, "split": args.split, "model": args.model, "reasoning_effort": effort,
               "max_tokens": max_tokens, "n": len(dataset)}  # fmt: skip
    result["length_limited"] = sum(output["finish_reason"] == "length" for output in outputs)
    for output in outputs[:3]:
        print("sample:", json.dumps(output["content"][-300:]), file=sys.stderr)
    print(json.dumps(result))
    if args.output:
        args.output.write_text(json.dumps({"result": result, "predictions": predictions}, ensure_ascii=False))
        if args.emit_artifact:
            payload = base64.b64encode(gzip.compress(args.output.read_bytes())).decode("ascii")
            for start in range(0, len(payload), 2048):
                print(f"artifact {args.output.name} {start} {payload[start:start + 2048]}")


if __name__ == "__main__":
    main()

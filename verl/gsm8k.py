"""Pinned GSM8K input and the reference numeric reward for verl."""

import re
from pathlib import Path


REVISION = "740312add88f781978c0658806c59bc2815b9866"
PROMPT = "{question}\n\nSolve the problem, then give the final answer as a number on the last line, in the form `#### <number>`."
NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    marked = re.findall(rf"####\s*\$?\s*({NUMBER})", solution_str)
    numbers = marked or re.findall(NUMBER, solution_str)
    try:
        score = float(bool(numbers) and abs(float(numbers[-1].replace(",", "")) - float(ground_truth)) < 1e-6)
    except ValueError:
        score = 0.0
    return {"score": score, "acc": score}


def prepare(directory):
    from datasets import load_dataset

    directory.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        dataset = load_dataset("openai/gsm8k", "main", revision=REVISION, split=split)
        prepared = dataset.map(
            lambda row: {
                "data_source": "openai/gsm8k",
                "prompt": [{"role": "user", "content": PROMPT.format(question=row["question"])}],
                "reward_model": {"style": "rule", "ground_truth": row["answer"].split("####")[-1].strip().replace(",", "")},
            },
            remove_columns=dataset.column_names,
        )
        prepared.to_parquet(directory / f"{split}.parquet")


if __name__ == "__main__":
    prepare(Path("gsm8k"))

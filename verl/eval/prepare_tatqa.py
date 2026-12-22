# /// script
# requires-python = ">=3.12"
# dependencies = ["datasets>=4.7.0"]
# ///
"""Turn TAT-QA into one prompt-completion conversation per question, for SFT with TRL.

The completion is the JSON object the official TAT-QA evaluation reads, {"answer": ..., "scale": ...}, so the model's
output goes into `tatqa_eval.py` without any other parsing.

    uv run prepare_tatqa.py --output_dir data/tatqa
"""

import argparse
import json
import urllib.request
from pathlib import Path

from datasets import Dataset, DatasetDict


TATQA_COMMIT = "870accc41953dcde885aabeb963d94aabdc0fbc3"
RAW_URL = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{TATQA_COMMIT}/dataset_raw/tatqa_dataset_{{}}.json"
SPLITS = {"train": "train", "validation": "dev", "test": "test_gold"}
INSTRUCTION = (
    "Answer the question using the table and the text from a financial report.\n"
    'Reply with a JSON object {"answer": ..., "scale": ...}. "answer" is a list of spans copied from the table or the '
    'text, or a number when the answer has to be computed. "scale" is one of "", "thousand", "million", "billion", '
    '"percent".'
)


def table_to_markdown(rows):
    width = max(len(row) for row in rows)
    cells = [[cell.replace("\n", " ").replace("|", "\\|").strip() for cell in row] + [""] * (width - len(row)) for row in rows]
    lines = ["| " + " | ".join(cells[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(row) + " |" for row in cells[1:]]
    return "\n".join(lines)


def to_examples(contexts):
    for context in contexts:
        table = table_to_markdown(context["table"]["table"])
        text = "\n\n".join(p["text"] for p in sorted(context["paragraphs"], key=lambda p: p["order"]))
        for question in sorted(context["questions"], key=lambda q: q["order"]):
            prompt = f"{INSTRUCTION}\n\nTable:\n{table}\n\nText:\n{text}\n\nQuestion: {question['question']}"
            target = json.dumps({"answer": question["answer"], "scale": question["scale"]}, ensure_ascii=False)
            yield {
                "uid": question["uid"],
                "prompt": [{"role": "user", "content": prompt}],
                "completion": [{"role": "assistant", "content": target}],
                "chat_template_kwargs": {"reasoning_effort": "none"},
                "answer_type": question["answer_type"],
                "answer_from": question["answer_from"],
                "derivation": question["derivation"],
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, default=Path("data/tatqa"))
    args = parser.parse_args()

    raw_dir = args.output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, name in SPLITS.items():
        raw = urllib.request.urlopen(RAW_URL.format(name)).read()
        # The official evaluation scores predictions against these files
        (raw_dir / f"tatqa_dataset_{name}.json").write_bytes(raw)
        splits[split] = Dataset.from_list(list(to_examples(json.loads(raw))))
    dataset = DatasetDict(splits)
    for split, data in dataset.items():
        data.to_parquet(args.output_dir / f"{split}.parquet")
    print(dataset)


if __name__ == "__main__":
    main()

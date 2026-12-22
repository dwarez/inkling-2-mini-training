"""Export metrics from the verl console training log and optional GSM8K eval log."""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


STEP = re.compile(r"\bstep:(\d+) - (.+)$")
TIMINGS = re.compile(r"Training Progress: 100%.*?\b(\d+)/(\d+) \[([\d:]+)<00:00")
FIELDS = (
    "timing_s/step",
    "timing_s/gen",
    "timing_s/update_actor",
    "timing_s/update_weights",
    "perf/throughput",
    "critic/rewards/mean",
    "training/filter_groups/evicted_samples",
    "training/off_policy/trajectory_staleness/mean",
    "response_length/mean",
)


def log_metrics(path):
    records = {}
    memory = None
    wall_seconds = None
    with path.open(errors="replace") as source:
        for line in source:
            if match := STEP.search(line):
                step, entries = match.groups()
                values = {"step": int(step)}
                for entry in entries.split(" - "):
                    name, _, value = entry.partition(":")
                    values[name] = re.sub(r"^np\.\w+\((.*)\)$", r"\1", value)
                if "timing_s/step" in values:
                    records[int(step)] = values
            if match := TIMINGS.search(line):
                steps, total, timestamp = match.groups()
                if steps == total:
                    wall_seconds = sum(int(part) * 60**i for i, part in enumerate(reversed(timestamp.split(":"))))
            if line.startswith('{"phase": "train"'):
                memory = json.loads(line)
    if not records or not wall_seconds or memory is None:
        raise ValueError("Training log lacks completed steps, elapsed time, or sampled memory")
    if len(records) != int(total) or sorted(records) != list(range(1, len(records) + 1)):
        raise ValueError("Training log does not contain metric records for all optimizer steps")
    return list(records.values()), wall_seconds, memory


def summarize(rows, seconds, memory):
    percentiles = {}
    for field in FIELDS:
        values = [float(row[field]) for row in rows if field in row]
        if len(values) < 2:
            continue
        cuts = statistics.quantiles(values, n=20, method="inclusive")
        percentiles[field] = {"n": len(values), "p05": cuts[0], "p50": statistics.median(values), "p95": cuts[-1]}
    tokens = sum(int(row["perf/total_num_tokens"]) for row in rows)
    return {
        "steps": len(rows),
        "trainer_progress_wall_s": seconds,
        "selected_prompt_and_completion_tokens": tokens,
        "selected_tokens_per_trainer_progress_second": tokens / seconds,
        "memory": memory,
        "step_percentiles": percentiles,
    }


def evaluation_metrics(path):
    with path.open() as source:
        rows = [json.loads(line) for line in source if line.startswith('{"')]
    accuracy, = (row for row in rows if "accuracy" in row)
    memory, = (row for row in rows if row.get("phase") == "inference")
    serving = [row for row in rows if "bench" in row]
    if {row["concurrency"] for row in serving} != {1, 8, 32, 128}:
        raise ValueError("Evaluation log lacks a complete serving sweep")
    return {"accuracy": accuracy, "serving": serving, "memory": memory}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_log", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--eval-log", type=Path)
    args = parser.parse_args()
    rows, seconds, memory = log_metrics(args.train_log)
    summary = {"training": summarize(rows, seconds, memory)}
    if args.eval_log:
        summary["evaluation"] = evaluation_metrics(args.eval_log)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "train_steps.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

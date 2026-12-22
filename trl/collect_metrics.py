"""Export reference metrics from the two training logs and three evaluation logs."""

import argparse
import ast
import csv
import json
import re
import statistics
from pathlib import Path


TRAINER_RECORD = re.compile(r"^\{'[^{}]*\}$")
GRPO_STATS = (
    "perf/step_s",
    "perf/rollout_wait_s",
    "perf/fwd_bwd_s",
    "perf/fwd_s",
    "perf/optimizer_s",
    "perf/weight_sync_s",
    "perf/fwd_bwd_forwarded_tokens_per_s",
    "perf/wall_clock_forwarded_tokens_per_s",
    "perf/wall_clock_trained_tokens_per_s",
    "rollout/generated_tokens_per_s",
    "batch/packing_ratio",
    "sample/staleness_mean",
    "frac_zero_std_groups",
    "reward",
)


def trainer_records(path):
    with path.open(errors="replace") as log:
        for line in log:
            if TRAINER_RECORD.fullmatch(line.strip()):
                yield ast.literal_eval(line)


def json_records(path):
    with path.open(errors="replace") as log:
        for line in log:
            if line.startswith('{"'):
                yield json.loads(line)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def summarize_steps(rows, keys):
    result = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) not in (None, "None")]
        if not values:
            continue
        if len(values) == 1:
            low = high = values[0]
        else:
            cutoffs = statistics.quantiles(values, n=20, method="inclusive")
            low, high = cutoffs[0], cutoffs[-1]
        result[key] = {"n": len(values), "p05": low, "p50": statistics.median(values), "p95": high}
    return result


def export(sft, grpo, evaluations, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    accuracy, serving, memory = [], [], []
    for arm, path, interval in (("sft", sft, 5), ("grpo", grpo, 1)):
        records = list(trainer_records(path))
        steps = [{"step": step, **row} for step, row in enumerate((r for r in records if "loss" in r), start=1)]
        for row in steps:
            row["step"] *= interval
        write_csv(output / f"{arm}_steps.csv", steps)
        final, = (row for row in records if "train_runtime" in row)
        summary[arm] = {"trainer_summary": final, "step_records": len(steps)}
        memory.extend(memory_rows(path, arm, "train"))
        if arm == "grpo":
            trained = sum(float(row["batch/trained_tokens_per_step"]) for row in steps)
            summary[arm].update(
                loss_bearing_tokens_from_steps=trained,
                loss_bearing_tokens_per_trainer_second=trained / float(final["train_runtime"]),
                step_statistics=summarize_steps(steps, GRPO_STATS),
            )

    for arm, path in evaluations.items():
        records = list(json_records(path))
        accuracy.extend({"arm": arm, **row} for row in records if "n" in row and "task" in row)
        serving.extend({"arm": arm, **row} for row in records if "bench" in row)
        memory.extend(memory_rows(path, arm, "inference"))

    write_csv(output / "accuracy.csv", accuracy)
    write_csv(output / "serving.csv", serving)
    write_csv(output / "memory.csv", memory)
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def memory_rows(path, arm, phase):
    record, = (row for row in json_records(path) if row.get("phase") == phase)
    return [
        {
            "arm": arm,
            "phase": phase,
            "gpu": gpu,
            "role": ("rollout" if int(gpu) < 4 else "trainer") if arm == "grpo" and phase == "train" else phase,
            "sampled_peak_mib": peak,
        }
        for gpu, peak in record["per_gpu_mib"].items()
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("sft-train", "grpo-train", "base-eval", "sft-eval", "grpo-eval", "output-dir"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    export(
        args.sft_train,
        args.grpo_train,
        {"base": args.base_eval, "sft": args.sft_eval, "grpo": args.grpo_eval},
        args.output_dir,
    )


if __name__ == "__main__":
    main()

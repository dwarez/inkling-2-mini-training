# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Build training and serving curves from the downloaded experiment bundle."""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

FOLLOWUP = Path(__file__).parent / "trl/results/3648"
SMALL = "TRL ~30"
LARGE = "TRL ~79"
STYLES = {
    "Base": ("#c6cbc6", "^"),
    "TRL": ("#80bff0", "o"),
    SMALL: ("#80bff0", "o"),
    "verl": ("#d5b866", "s"),
    LARGE: ("#b39adc", "D"),
}


def records(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def sft_loss(root):
    for row in records(root / "trl/metrics/sft_steps.csv"):
        yield {"framework": "TRL", "step": int(row["step"]), "loss": float(row["loss"])}
    (log,) = (root / "verl/logs").glob("sft-train-*.log")
    for line in log.read_text().splitlines():
        if match := re.search(r"\bstep:(\d+) .*?train/loss:(\S+)", line):
            yield {"framework": "verl", "step": int(match[1]), "loss": float(match[2])}


def grpo_steps(root):
    for framework, path, timer, reward in (
        (SMALL, FOLLOWUP / "steps.csv", "perf/step_s", "reward_trained"),
        (LARGE, "trl/metrics/grpo_steps.csv", "perf/step_s", "reward_trained"),
        (
            "verl",
            "verl/results/train_steps.csv",
            "timing_s/step",
            "critic/rewards/mean",
        ),
    ):
        elapsed = total = 0
        for row in records(root / path):
            step = int(row["step"])
            if step > 1:
                elapsed += float(row[timer])
            trl = framework != "verl"
            if trl:
                samples = int(float(row["batch/samples_per_step"]))
            else:
                length = float(row["prompt_length/mean"]) + float(
                    row["response_length/mean"]
                )
                samples = round(float(row["perf/total_num_tokens"]) / length)
            total += samples
            yield {
                "framework": framework,
                "step": step,
                "elapsed_s": round(elapsed, 6),
                "selected_reward": float(row[reward]),
                "samples": samples,
                "cumulative_samples": total,
                "step_s": float(row[timer]) if row[timer] else None,
                "rollout_s": float(
                    row["perf/rollout_wait_s" if trl else "timing_s/gen"]
                ),
                "sync_s": float(
                    row["perf/weight_sync_s" if trl else "timing_s/update_weights"]
                ),
            }


def serving_points(root):
    (log,) = (root / "verl/logs").glob("sft-eval-*.log")
    summary = json.loads((root / "verl/results/summary.json").read_text())
    points = {}
    for row in records(root / "trl/metrics/serving.csv"):
        framework = {"base": "Base", "sft": "TRL", "grpo": LARGE}[row["arm"]]
        points.setdefault((row["task"], framework), []).append(row)
    points["gsm8k", SMALL] = [
        row
        for row in json.loads((FOLLOWUP / "eval.json").read_text())
        if "bench" in row
    ]
    for row in summary["evaluation"]["serving"]:
        points.setdefault((row["task"], "verl"), []).append(row)
    for line in log.read_text().splitlines():
        if line.startswith('{"bench":'):
            row = json.loads(line)
            points.setdefault((row["task"], "verl"), []).append(row)

    for task in ("tatqa", "gsm8k"):
        frameworks = (
            ("Base", "TRL", "verl")
            if task == "tatqa"
            else ("Base", SMALL, "verl", LARGE)
        )
        for framework in frameworks:
            series = sorted(
                points[task, framework], key=lambda r: int(r["concurrency"])
            )
            if [int(r["concurrency"]) for r in series] != [1, 8, 32, 128]:
                raise ValueError(f"Incomplete serving sweep for {task} {framework}")
            for row in series:
                yield {
                    "framework": framework,
                    "task": task,
                    "concurrency": int(row["concurrency"]),
                    **{
                        key: float(row[key])
                        for key in (
                            "p50_ttft_ms",
                            "p95_ttft_ms",
                            "p50_itl_ms",
                            "p95_itl_ms",
                            "output_throughput",
                        )
                    },
                }


def check_steps(rows, expected_steps):
    for framework, expected in expected_steps.items():
        if [row["step"] for row in rows if row["framework"] == framework] != list(
            expected
        ):
            raise ValueError(f"Missing or duplicate {framework} steps")


def export(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def panel(ax, rows, title, x, y):
    ax.set_title(title, loc="left", fontsize=13, pad=12, color="#f0f2ef")
    ax.set_facecolor("#141815")
    ax.grid(axis="y", color="#424943", linewidth=0.65)
    ax.spines[:].set_color("#424943")
    ax.tick_params(colors="#c6cbc6", length=0, pad=7)
    ax.set_xlabel(
        {
            "step": "Optimizer step",
            "elapsed_s": "Minutes since first update",
            "concurrency": "Concurrent requests",
        }[x],
        color="#adb5ae",
        labelpad=8,
    )
    for framework, (color, marker) in STYLES.items():
        series = [r for r in rows if r["framework"] == framework and r[y] is not None]
        if not series:
            continue
        xs = [r[x] / 60 if x == "elapsed_s" else r[x] for r in series]
        ax.plot(
            xs,
            [r[y] for r in series],
            color=color,
            label=framework,
            linewidth=1.35,
            marker=marker,
            markersize=4,
            markevery=1 if len(series) <= 20 else 10,
            linestyle="--" if framework in ("Base", LARGE) else "-",
        )
    if x == "concurrency":
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 8, 32, 128], labels=["1", "8", "32", "128"])
    else:
        ax.set_xlim(left=0)
    ax.set_ylim(bottom=0, top=1 if y == "selected_reward" else None)


def figure(path, title, panels):
    height = len(panels) // 2
    fig, axes = plt.subplots(height, 2, figsize=(13, 4 * height), facecolor="#0e100f")
    fig.subplots_adjust(
        left=0.075,
        right=0.97,
        top=1 - 0.28 / height,
        bottom=0.19 / height,
        hspace=0.45,
        wspace=0.23,
    )
    for ax, args in zip(axes.flat, panels, strict=True):
        panel(ax, *args)
    fig.text(0.075, 1 - 0.12 / height, title, fontsize=16, color="#f0f2ef")
    handles = {line.get_label(): line for ax in axes.flat for line in ax.lines}
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="upper right",
        bbox_to_anchor=(0.98, 1 - 0.034 / height),
        ncols=len(handles),
        columnspacing=1.1,
        handlelength=1.6,
        frameon=False,
        labelcolor="#f0f2ef",
        fontsize=10,
    )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def memory_figure(root, output):
    trace = records(FOLLOWUP / "memory.csv")
    (capacity,) = {int(row["capacity_mib"]) for row in trace}
    reference = records(root / "trl/metrics/memory.csv")
    (log,) = (root / "verl/logs").glob("sft-train-*.log")
    (sft,) = (
        json.loads(line)
        for line in log.read_text().splitlines()
        if line.startswith('{"phase": "train"')
    )
    verl = json.loads((root / "verl/results/summary.json").read_text())["training"][
        "memory"
    ]["per_gpu_mib"]
    peaks = []
    for row in reference:
        if row["phase"] == "train":
            role = "SFT" if row["arm"] == "sft" else row["role"]
            peaks.append(
                (role, "TRL" if role == "SFT" else LARGE, int(row["sampled_peak_mib"]))
            )
    peaks.append(("SFT", "verl", sft["peak_gpu_memory_mib"]))
    for gpu in range(8):
        peaks.append(("trainer" if gpu < 4 else "rollout", "verl", verl[str(gpu)]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="#0e100f")
    fig.subplots_adjust(left=0.16, right=0.97, top=0.81, bottom=0.16, wspace=0.23)
    for ax in (left, right):
        ax.set_facecolor("#141815")
        ax.spines[:].set_color("#424943")
        ax.tick_params(colors="#c6cbc6", length=0, pad=6)
    for role, indices, color in (
        ("trainer", range(4, 8), "#80bff0"),
        ("rollout", range(4), "#d5b866"),
    ):
        values = [max(int(row[f"gpu{i}_mib"]) for i in indices) for row in trace]
        peaks.append((role, SMALL, max(values)))
        right.plot(
            [int(row["sample"]) / 60 for row in trace],
            [100 * v / capacity for v in values],
            label=role,
            color=color,
            linewidth=1.5,
        )
    right.legend(
        loc="lower left",
        ncols=2,
        facecolor="#141815",
        framealpha=1,
        edgecolor="#424943",
        labelcolor="#f0f2ef",
    )
    right.set_ylim(0, 103)
    right.set_yticks(range(0, 101, 20), labels=[f"{x}%" for x in range(0, 101, 20)])
    right.set_xlabel(
        "Minutes since monitoring began (approx.)", color="#adb5ae", labelpad=8
    )
    right.set_title("TRL ~30: busiest GPU by role", loc="left", pad=12, color="#f0f2ef")
    rows = []
    for role in ("SFT", "trainer", "rollout"):
        for framework in STYLES:
            values = [v for r, f, v in peaks if (r, f) == (role, framework)]
            if not values:
                continue
            peak = max(values)
            pct = round(100 * peak / capacity, 1)
            rows.append(
                {
                    "role": role,
                    "framework": framework,
                    "peak_mib": peak,
                    "reference_mib": capacity,
                    "pct": pct,
                }
            )
            left.barh(len(rows), pct, color=STYLES[framework][0], height=0.62)
            left.text(pct + 1, len(rows), f"{pct:.1f}%", va="center", color="#f0f2ef")
    export(output / "memory.csv", rows)
    left.set_yticks(
        range(1, len(rows) + 1),
        labels=[f"{r['role']} / {r['framework']}" for r in rows],
    )
    left.invert_yaxis()
    left.set_xlim(0, 114)
    left.set_title("Peak on any one GPU by role", loc="left", pad=12, color="#f0f2ef")
    left.set_xlabel(f"Share of {capacity:,} MiB (%)", color="#adb5ae", labelpad=8)
    fig.text(0.05, 0.92, "H200 memory during training", fontsize=16, color="#f0f2ef")
    fig.savefig(output / "memory.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, default=Path("curves"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    sft = list(sft_loss(args.bundle))
    grpo = list(grpo_steps(args.bundle))
    serving = list(serving_points(args.bundle))
    check_steps(sft, {"TRL": range(5, 101, 5), "verl": range(1, 105)})
    check_steps(grpo, {f: range(1, 101) for f in (SMALL, "verl", LARGE)})
    export(args.output / "sft.csv", sft)
    export(args.output / "grpo.csv", grpo)
    export(args.output / "serving.csv", serving)
    plt.rcParams.update({"font.family": "DejaVu Sans Mono", "font.size": 10})
    memory_figure(args.bundle, args.output)
    figure(
        args.output / "convergence.png",
        "Inkling 2 Mini training on 8× H200",
        [
            (sft, "TAT-QA SFT loss", "step", "loss"),
            (grpo, "GSM8K selected reward", "step", "selected_reward"),
            (grpo, "GSM8K selected reward", "elapsed_s", "selected_reward"),
            (
                grpo,
                "GSM8K cumulative training samples",
                "elapsed_s",
                "cumulative_samples",
            ),
        ],
    )
    figure(
        args.output / "grpo.png",
        "GSM8K GRPO batch size and timing",
        [
            (grpo, "Training samples per update", "step", "samples"),
            (grpo, "Optimizer step (s)", "step", "step_s"),
            (grpo, "Rollout wait / collection (s)", "step", "rollout_s"),
            (grpo, "Adapter synchronization (s)", "step", "sync_s"),
        ],
    )
    figure(
        args.output / "serving.png",
        "Serving on 8× H200, 256 output tokens",
        [
            (
                [r for r in serving if r["task"] == task],
                f"{name}: {metric}",
                "concurrency",
                key,
            )
            for key, metric in (
                ("p95_ttft_ms", "p95 time to first token (ms)"),
                ("p95_itl_ms", "p95 inter-token latency (ms)"),
                ("output_throughput", "output tokens/s"),
            )
            for task, name in (("tatqa", "TAT-QA"), ("gsm8k", "GSM8K"))
        ],
    )


if __name__ == "__main__":
    main()

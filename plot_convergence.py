# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2"]
# ///
"""Build the four reference curves from the downloaded experiment bundle."""

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt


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
        ("TRL", "trl/metrics/grpo_steps.csv", "perf/step_s", "reward_trained"),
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
            if framework == "TRL":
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
            }


def export(path, rows, expected_steps):
    for framework, expected in expected_steps.items():
        if [row["step"] for row in rows if row["framework"] == framework] != list(
            expected
        ):
            raise ValueError(
                f"Missing or duplicate {framework} records for {path.name}"
            )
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
        "Optimizer step" if x == "step" else "Minutes since first update",
        color="#adb5ae",
        labelpad=8,
    )
    for framework, color, marker in (("TRL", "#80bff0", "o"), ("verl", "#d5b866", "s")):
        series = [r for r in rows if r["framework"] == framework]
        xs = [r[x] if x == "step" else r[x] / 60 for r in series]
        ax.plot(
            xs,
            [r[y] for r in series],
            color=color,
            label=framework,
            linewidth=1.35,
            marker=marker,
            markersize=4,
            markevery=1 if len(series) == 20 else 10,
        )
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0, top=1 if y == "selected_reward" else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, default=Path("curves"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    sft = list(sft_loss(args.bundle))
    grpo = list(grpo_steps(args.bundle))
    export(
        args.output / "sft.csv", sft, {"TRL": range(5, 101, 5), "verl": range(1, 105)}
    )
    export(args.output / "grpo.csv", grpo, {f: range(1, 101) for f in ("TRL", "verl")})
    plt.rcParams.update({"font.family": "DejaVu Sans Mono", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), facecolor="#0e100f")
    fig.subplots_adjust(
        left=0.075, right=0.97, top=0.86, bottom=0.095, hspace=0.45, wspace=0.23
    )
    panel(axes[0, 0], sft, "TAT-QA SFT loss", "step", "loss")
    panel(axes[0, 1], grpo, "GSM8K selected reward", "step", "selected_reward")
    panel(axes[1, 0], grpo, "GSM8K selected reward", "elapsed_s", "selected_reward")
    panel(
        axes[1, 1],
        grpo,
        "GSM8K cumulative training samples",
        "elapsed_s",
        "cumulative_samples",
    )
    fig.text(
        0.075, 0.94, "Inkling 2 Mini training on 8× H200", fontsize=16, color="#f0f2ef"
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.983),
        ncols=2,
        frameon=False,
        labelcolor="#f0f2ef",
        fontsize=12,
    )
    fig.savefig(args.output / "convergence.png", dpi=140)


if __name__ == "__main__":
    main()

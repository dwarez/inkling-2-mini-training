# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib"]
# ///
"""Convergence curves from HF Jobs logs: SFT loss and mean GRPO reward per optimizer step, as CSV and PNG.

    uv run plot_curves.py --sft job-<sft>.log --grpo job-<grpo>.log --output_dir results
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from collect_metrics import trainer_records


# Kitchen theme
PAGE, SURFACE, BORDER, TEXT, MUTED, BLUE, GREEN = "#0e100f", "#141815", "#424943", "#f0f2ef", "#adb5ae", "#80bff0", "#70cc8a"
plt.rcParams.update({
    "font.family": "monospace", "font.monospace": ["Berkeley Mono", "SFMono-Regular", "Menlo", "DejaVu Sans Mono"],
    "font.size": 12, "figure.facecolor": PAGE, "axes.facecolor": SURFACE, "axes.edgecolor": BORDER,
    "axes.labelcolor": MUTED, "axes.titlecolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": BORDER, "grid.linewidth": 0.6, "axes.grid": True, "savefig.facecolor": PAGE,
})  # fmt: skip


def write_curve(records, key, step_every, name, title, color, output_dir):
    steps = [step_every * (i + 1) for i in range(len(records))]
    values = [float(r[key]) for r in records]
    with open(output_dir / f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", key])
        writer.writerows(zip(steps, values))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, values, color=color, linewidth=1.8)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel(key)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}.png", dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft", type=Path)
    parser.add_argument("--grpo", type=Path)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True)
    if args.sft:
        records = [r for r in trainer_records(args.sft) if "loss" in r]
        # sft_tatqa.py logs every 5 steps
        write_curve(records, "loss", 5, "sft_loss", "Inkling 2 Mini, TAT-QA SFT loss", BLUE, args.output_dir)
    if args.grpo:
        records = [r for r in trainer_records(args.grpo) if "loss" in r]
        write_curve(records, "reward", 1, "grpo_reward", "Inkling 2 Mini, GSM8K GRPO mean reward", GREEN, args.output_dir)


if __name__ == "__main__":
    main()

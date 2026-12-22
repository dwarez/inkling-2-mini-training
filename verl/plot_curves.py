# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib"]
# ///
"""Plot the verl GRPO training loss and selected-rollout reward from the step CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.family": "monospace", "font.monospace": ["Berkeley Mono", "Menlo", "DejaVu Sans Mono"],
    "figure.facecolor": "#0e100f", "axes.facecolor": "#141815", "axes.edgecolor": "#424943",
    "text.color": "#f0f2ef", "axes.labelcolor": "#adb5ae", "xtick.color": "#adb5ae", "ytick.color": "#adb5ae",
    "grid.color": "#424943", "grid.linewidth": 0.6, "axes.grid": True, "savefig.facecolor": "#0e100f",
})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    with args.step_csv.open() as file:
        rows = list(csv.DictReader(file))
    steps = [int(row["step"]) for row in rows]
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout="constrained")
    for ax, key, label, color in (
        (axes[0], "actor/loss", "Actor loss", "#80bff0"),
        (axes[1], "critic/rewards/mean", "Selected rollout reward", "#70cc8a"),
    ):
        ax.plot(steps, [float(row[key]) for row in rows], color=color)
        ax.set_ylabel(label)
    axes[1].set_xlabel("Optimizer step")
    figure.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()

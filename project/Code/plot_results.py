"""Draw the four project figures from certified predictions and training logs.

python plot_results.py --results ../Results
Requires numpy and matplotlib. The saved evaluation includes the example images.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

MODELS = ("MLP", "Clean CNN", "Masked CNN")
LEVELS = (0, 10, 20, 30, 40)
NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)
COLORS = ("#6b7183", "#b65b22", "#006b70")
INK, GRID = "#202a36", "#d7dfe2"
CMAP = LinearSegmentedColormap.from_list("teal", ["#f4f8f7", "#9bcac5", "#006166"])
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8a959b",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.titleweight": "bold",
    }
)


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def level(value):
    number = float(value)
    return round(number * 100 if 0 < number < 1 else number)


def save(fig, output):
    fig.savefig(output, dpi=220, bbox_inches="tight", pad_inches=0.11)
    plt.close(fig)


def accuracy_plot(rows, output):
    fig, ax = plt.subplots(figsize=(8.15, 3.85))
    markers, lines = ("s", "o", "D"), ("--", "-", "-")
    for model, color, marker, line in zip(MODELS, COLORS, markers, lines):
        vals = {
            level(r["coverage"]): 100 * int(r["correct"]) / int(r["total"])
            for r in rows
            if r["model"] == model
        }
        assert set(vals) == set(LEVELS)
        ax.plot(
            LEVELS,
            [vals[x] for x in LEVELS],
            color=color,
            marker=marker,
            lw=2.35,
            ms=6,
            ls=line,
            label=model,
            clip_on=False,
        )
    floor = 10 * int(min(100 * int(r["correct"]) / int(r["total"]) for r in rows) // 10)
    ax.set(
        xticks=LEVELS,
        xlim=(-1, 41),
        ylim=(max(0, floor - 5), 100),
        xlabel="Nominal image area covered (%)",
        ylabel="Test accuracy (%)",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.75)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=3,
        frameon=False,
        handlelength=2.4,
        columnspacing=2.2,
    )
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.17, top=0.84)
    save(fig, output)


def training_plot(rows, best, output):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.25), sharey=True)
    for ax, model in zip(axes, MODELS):
        sel = sorted(
            (r for r in rows if r["model"] == model), key=lambda r: int(r["epoch"])
        )
        ep = [int(r["epoch"]) for r in sel]
        ax.plot(
            ep,
            [float(r["train_loss"]) for r in sel],
            color="#5f6c83",
            lw=2,
            ls="--",
            label="Training",
        )
        ax.plot(
            ep,
            [float(r["val_loss"]) for r in sel],
            color=COLORS[2],
            lw=2,
            marker="o",
            ms=3,
            label="Validation",
        )
        data = best[model]
        chosen = int(data["epoch"])
        ax.axvline(chosen, color="#9e7233", lw=1.2, ls=":", label="Selected epoch")
        ax.set_title(model, fontsize=12, loc="left", pad=9)
        ticks = sorted({ep[0], ep[-1], *(v for v in ep if v % 2 == 0)})
        ax.set_xticks(ticks)
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", alpha=0.95, color=GRID, lw=0.65)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_ylim(bottom=0)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.50, 1.03),
        fontsize=10,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.76, wspace=0.17)
    save(fig, output)


def confusion_plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 5.0), sharey=True)
    for ax, model in zip(axes, MODELS[1:]):
        data = np.zeros((10, 10), dtype=int)
        for r in rows:
            if r["model"] == model and level(r["coverage"]) == 40:
                data[int(r["true"]), int(r["pred"])] = int(r["count"])
        assert (data.sum(axis=1) == 1000).all()
        pct = data / 10
        ax.imshow(pct, vmin=0, vmax=100, cmap=CMAP, aspect="equal")
        for i in range(10):
            for j in range(10):
                if pct[i, j] >= 5:
                    ax.text(
                        j,
                        i,
                        f"{pct[i, j]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=9.6,
                        color="white" if pct[i, j] >= 55 else INK,
                    )
        ax.set_title(model, fontsize=13, pad=11)
        ax.set_xticks(range(10), NAMES, rotation=50, ha="right", fontsize=9.6)
        ax.set_yticks(range(10), NAMES, fontsize=9.6)
        ax.tick_params(length=0)
        ax.set_xlabel("Predicted class", fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("True class", fontsize=10)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.20, top=0.94, wspace=0.12)
    save(fig, output)


def prediction_plot(result, output):
    case = json.loads((result / "example.json").read_text(encoding="utf-8"))
    target, idx = case["true"], case["test_index"]
    h, w = case["height"], case["width"]
    src, covered = [
        plt.imread(result / case[k]) for k in ("original_file", "covered_file")
    ]
    pairs = case["predictions"]
    fig, axes = plt.subplots(
        1, 3, figsize=(9.3, 2.65), gridspec_kw={"width_ratios": [1, 1, 1.70]}
    )
    for ax, pic, title in zip(
        axes[:2], (src, covered), ("Clean input", "Masked input")
    ):
        ax.imshow(pic, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
        ax.set_title(title, fontsize=12, loc="left")
        ax.axis("off")
    ax = axes[2]
    ax.axis("off")
    ax.text(
        0,
        0.94,
        f"True class  •  {NAMES[target]}",
        fontweight="bold",
        fontsize=12,
        transform=ax.transAxes,
    )
    ax.text(
        0,
        0.76,
        f"Test image {idx}  |  {h} × {w} pixel mask",
        fontsize=10,
        transform=ax.transAxes,
    )
    headers = ("Model", "Clean", "Masked")
    coords = (0, 0.43, 0.70)
    for xpos, word in zip(coords, headers):
        ax.text(
            xpos, 0.53, word, fontweight="bold", fontsize=9.6, transform=ax.transAxes
        )
    for iy, (model, color) in enumerate(zip(MODELS, COLORS)):
        yy = 0.39 - iy * 0.155
        for xpos, word in zip(
            coords,
            (model, NAMES[pairs[model]["clean"]], NAMES[pairs[model]["covered"]]),
        ):
            ax.text(
                xpos,
                yy,
                word,
                fontsize=9.4,
                color=color if xpos == 0 else INK,
                transform=ax.transAxes,
            )
    fig.subplots_adjust(left=0.014, right=0.99, bottom=0.08, top=0.86, wspace=0.15)
    save(fig, output)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=here.parent / "Results")
    args = parser.parse_args()
    result = args.results
    out = result / "figures"
    out.mkdir(parents=True, exist_ok=True)
    accuracy_plot(read_csv(result / "accuracy.csv"), out / "accuracy_by_mask.png")
    best = json.loads((result / "checkpoints.json").read_text(encoding="utf-8"))
    training_plot(
        read_csv(result / "history.csv"), best, out / "training_diagnostics.png"
    )
    confusion_plot(read_csv(result / "confusion.csv"), out / "confusion_matrices.png")
    prediction_plot(result, out / "prediction_example.png")


if __name__ == "__main__":
    main()

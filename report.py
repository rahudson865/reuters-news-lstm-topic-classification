"""Reproduce charts from the original notebook's recorded class counts and epochs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

def main():
    with (ROOT / "results/original_class_counts.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = [r["theme"].title() for r in rows]
    train = [int(r["train"]) for r in rows]
    test = [int(r["test"]) for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(names))
    ax.bar(x - 0.18, train, 0.36, color="#244c72", label="Training")
    ax.bar(x + 0.18, test, 0.36, color="#8c3855", label="Test")
    ax.set(xticks=x, xticklabels=names, ylabel="Articles", title="Reuters newswire · five grouped topics")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "class_distribution.png", dpi=180)
    plt.close(fig)
    with (ROOT / "results/original_completed_epochs.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    epochs = [int(r["epoch"]) for r in rows]
    ax.plot(epochs, [100*float(r["training_accuracy"]) for r in rows],
            color="#244c72", marker="o", label="Training")
    ax.plot(epochs, [100*float(r["validation_accuracy"]) for r in rows],
            color="#8c3855", marker="o", label="Original validation (test split)")
    ax.set(xlabel="Completed epoch", ylabel="Accuracy (%)", ylim=(0, 100),
           xticks=epochs, title="Original training run · incomplete")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "original_learning_curve.png", dpi=180)
    plt.close(fig)
    print("Original-record charts updated in figures/.")


if __name__ == "__main__":
    main()

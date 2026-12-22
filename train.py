"""Train the original stacked LSTM with a separate validation set."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split

from prepare import THEMES, VOCAB_SIZE, MAX_LENGTH, group_labels, pad_sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/retrained"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit("Training requires TensorFlow. Install requirements-training.txt or use Colab.") from exc

    tf.keras.utils.set_random_seed(args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    # Avoid mixing a previous run with a new one.
    if any(out.iterdir()):
        parser.error("output directory is not empty; choose a new --output path")
    (raw_train, raw_y_train), (raw_test, raw_y_test) = (
        tf.keras.datasets.reuters.load_data(num_words=VOCAB_SIZE)
    )
    X = pad_sequences(raw_train)
    y = group_labels(raw_y_train)
    Xt = pad_sequences(raw_test)
    yt = group_labels(raw_y_test)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )
    print(f"Training: {len(y_train)} | Validation: {len(y_val)} | Test: {len(yt)}",
          flush=True)

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(MAX_LENGTH,), dtype="int32"),
        tf.keras.layers.Embedding(VOCAB_SIZE, 64),
        tf.keras.layers.LSTM(128, return_sequences=True),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(len(THEMES), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()
    checkpoint = out / "best.keras"
    model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=args.epochs, batch_size=args.batch_size,
        callbacks=[
            tf.keras.callbacks.CSVLogger(str(out / "training_history.csv")),
            tf.keras.callbacks.ModelCheckpoint(
                str(checkpoint), monitor="val_loss", save_best_only=True
            ),
        ],
        verbose=1,
    )
    best = tf.keras.models.load_model(checkpoint)
    preds = np.argmax(best.predict(Xt, batch_size=args.batch_size, verbose=0), axis=1)
    cm = confusion_matrix(yt, preds, labels=list(range(len(THEMES))))
    report = classification_report(
        yt, preds, labels=list(range(len(THEMES))), target_names=THEMES,
        output_dict=True, zero_division=0,
    )
    with (out / "training_history.csv").open() as f:
        history = list(csv.DictReader(f))
    best_epoch = min(history, key=lambda row: float(row["val_loss"]))
    metrics = {
        "seed": args.seed, "tensorflow_version": tf.__version__,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "best_epoch": int(best_epoch["epoch"]) + 1,
        "train_size": len(y_train), "validation_size": len(y_val),
        "test_size": len(yt), "labels": list(THEMES),
        "test_accuracy": float(accuracy_score(yt, preds)),
        "macro_f1": report["macro avg"]["f1-score"],
        "majority_baseline_test_accuracy": float(np.mean(yt == np.bincount(y_train).argmax())),
        "classification_report": report, "confusion_matrix": cm.tolist(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (out / "test_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_row", "actual_theme", "predicted_theme"])
        writer.writerows((i, THEMES[a], THEMES[p]) for i, (a, p) in enumerate(zip(yt, preds)))

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=THEMES).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
    )
    ax.set_title("Held-out test set · confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    epochs = [int(row["epoch"]) + 1 for row in history]
    for key, label in [("accuracy", "Training"), ("val_accuracy", "Validation")]:
        ax.plot(epochs, [float(row[key]) for row in history], marker="o", label=label)
    ax.set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1), title="Training and validation accuracy")
    ax.set_xticks(epochs)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=180)
    plt.close(fig)
    print(f"Held-out test accuracy: {metrics['test_accuracy']:.2%}")
    print(f"Macro F1: {metrics['macro_f1']:.3f}")
    print(f"Results saved to {out.resolve()}")


if __name__ == "__main__":
    main()

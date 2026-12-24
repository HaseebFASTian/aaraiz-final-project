import argparse
import csv
import hashlib
import json
import os
import platform
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fetch_dataset import PROJECT, read_set, verify_dataset


RESULTS = PROJECT / "Results"
NAMES = {"mlp": "MLP", "clean_cnn": "Clean CNN", "masked_cnn": "Masked CNN", "linear": "Linear"}
KEYS = tuple(NAMES)
CLASSES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
COVERAGES = (0, 10, 20, 30, 40)
DIMS = ((0, 0), (7, 11), (10, 16), (13, 18), (15, 21))
SEEDS = dict(split=4661, initialization=4662, order=4663, train_masks=4664, test_masks=4665)
BATCH = 64
RATE = 0.001


def build_model(key):
    torch.manual_seed(SEEDS["initialization"])

    if key == "linear":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 10)
        )

    if key == "mlp":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    if key in ("clean_cnn", "masked_cnn"):
        return nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    raise ValueError(f"Unknown model: {key}")


def split_indices(labels):
    rng = np.random.default_rng(SEEDS["split"])
    train_groups = []
    validation_groups = []

    for category in range(10):
        image_ids = np.flatnonzero(labels == category)
        shuffled = rng.permutation(image_ids)
        validation_groups.append(shuffled[:1000])
        train_groups.append(shuffled[1000:])

    train = rng.permutation(np.concatenate(train_groups))
    valid = rng.permutation(np.concatenate(validation_groups))

    all_ids = np.concatenate([train, valid])
    if not np.array_equal(np.sort(all_ids), np.arange(60000)):
        raise ValueError("Each training image must be used exactly once.")
    if not np.all(np.bincount(labels[train]) == 5000):
        raise ValueError("Expected 5,000 training images per class.")
    if not np.all(np.bincount(labels[valid]) == 1000):
        raise ValueError("Expected 1,000 validation images per class.")
    return train, valid


def rectangles(levels, rng):
    heights, widths = np.array(DIMS)[levels].T
    rotate = rng.integers(2, size=len(levels)).astype(bool)
    height = np.where(rotate, widths, heights)
    width = np.where(rotate, heights, widths)

    top = rng.integers(28 - height + 1)
    left = rng.integers(28 - width + 1)
    top[levels == 0] = 0
    left[levels == 0] = 0
    return np.column_stack([top, left, height, width])


def training_masks(count, epoch, device):
    rng = np.random.default_rng([SEEDS["train_masks"], epoch])
    levels = rng.integers(1, len(DIMS), size=count)
    leave_clean = rng.random(count) >= 0.5
    levels[leave_clean] = 0
    boxes = rectangles(levels, rng)
    return torch.as_tensor(boxes, device=device)


def mask_pixels(batch, rects):
    boxes = torch.as_tensor(rects, device=batch.device)
    top, left, height, width = boxes.split(1, dim=1)
    pixels = torch.arange(28, device=batch.device)
    rows = (pixels >= top) & (pixels < top + height)
    columns = (pixels >= left) & (pixels < left + width)
    covered = rows.unsqueeze(2) & columns.unsqueeze(1)
    return batch.masked_fill(covered.unsqueeze(1), 0)


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def setup(device, threads):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose --device cpu or a GPU-enabled PyTorch environment.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    return torch.device(device)


def inputs(batch):
    return batch.contiguous(memory_format=torch.channels_last)


def load_model(key, folder, device):
    model = build_model(key)
    weights = torch.load(folder / f"{key}_best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device, memory_format=torch.channels_last).eval()


@torch.inference_mode()
def validation(model, images, labels):
    model.eval()
    loss, correct = 0.0, 0
    for start in range(0, len(labels), 256):
        target = labels[start:start + 256]
        scores = model(inputs(images[start:start + 256]))
        loss += F.cross_entropy(scores, target, reduction="sum").item()
        correct += (scores.argmax(1) == target).sum().item()
    return loss / len(labels), correct / len(labels)


def training_tensors(images, labels, indices, device):
    pixels = torch.tensor(images[indices], dtype=torch.float32, device=device)
    targets = torch.tensor(labels[indices], dtype=torch.long, device=device)
    return pixels / 255, targets


class Trainer:
    def __init__(self, output, device):
        self.output = output
        self.device = device
        images, labels = read_set("train")
        train, valid = split_indices(labels)
        self.x, self.y = training_tensors(images, labels, train, device)
        self.valid_x, self.valid_y = training_tensors(images, labels, valid, device)
        self.history = []
        self.best = {}

    def epoch(self, key, model, optimizer, epoch):
        model.train()
        count = len(self.y)
        rng = np.random.default_rng([SEEDS["order"], epoch])
        order = torch.as_tensor(rng.permutation(count), device=self.device)
        total_loss = torch.zeros((), dtype=torch.float64, device=self.device)

        boxes = None
        if key == "masked_cnn":
            boxes = training_masks(count, epoch, self.device)

        for start in range(0, count, BATCH):
            end = start + BATCH
            indices = order[start:end]
            images = self.x[indices]
            labels = self.y[indices]
            if boxes is not None:
                images = mask_pixels(images, boxes[start:end])

            optimizer.zero_grad(set_to_none=True)
            scores = model(inputs(images))
            loss = F.cross_entropy(scores, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.detach().double() * len(indices)

        return total_loss.item() / count

    def save_best(self, key, model, record):
        path = self.output / f"{key}_best.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(model.state_dict(), temporary)
        temporary.replace(path)
        self.best[key] = {
            "epoch": record["epoch"],
            "val_accuracy": record["val_accuracy"],
            "val_loss": record["val_loss"],
            "file": path.name
        }
        save_json(self.output / "checkpoints.json", self.best)

    def fit(self, key, epochs):
        model = build_model(key).to(self.device, memory_format=torch.channels_last)
        optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
        best_accuracy = -1.0

        for epoch in range(1, epochs + 1):
            start = time.monotonic()
            train_loss = self.epoch(key, model, optimizer, epoch)
            val_loss, accuracy = validation(model, self.valid_x, self.valid_y)
            if not np.isfinite([train_loss, val_loss]).all():
                raise RuntimeError(f"Non-finite loss in {key}, epoch {epoch}")

            record = {
                "model": key, "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, "val_accuracy": accuracy,
                "seconds": round(time.monotonic() - start, 2)
            }
            self.history.append(record)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                self.save_best(key, model, record)

            save_rows(self.output / "history.csv", self.history)
            print(f"{NAMES[key]:11}  {epoch:2}/{epochs}  loss {train_loss:.4f}  "
                  f"validation {accuracy:.2%}", flush=True)

        saved = load_model(key, self.output, self.device)
        _, saved_accuracy = validation(saved, self.valid_x, self.valid_y)
        if saved_accuracy != best_accuracy:
            raise RuntimeError(f"Validation failed for saved {key} weights.")


def read_history(folder, keys):
    path = folder / "history.csv"
    history = []
    if not path.is_file():
        return history

    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["model"] in keys:
                row["epoch"] = int(row["epoch"])
                for field in ("train_loss", "val_loss", "val_accuracy"):
                    row[field] = float(row[field])
                history.append(row)
    return history


def confusion_matrix(labels, predictions):
    counts = np.zeros((10, 10), dtype=int)
    for actual, predicted in zip(labels, predictions):
        counts[actual, predicted] += 1

    correct = int((labels == predictions).sum())
    if counts.trace() != correct or not np.all(counts.sum(axis=1) == 1000):
        raise RuntimeError("Incorrect confusion matrix totals.")
    return counts


def classification_rows(key, coverage, matrix):
    rows = []
    for index, name in enumerate(CLASSES):
        hits = int(matrix[index, index])
        actual = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = hits / predicted if predicted else 0.0
        recall = hits / actual
        f1 = 2 * hits / (actual + predicted)
        rows.append({
            "model": key, "coverage": coverage, "category": name,
            "correct": hits, "total": actual,
            "precision": precision, "recall": recall, "f1": f1
        })
    return rows


class ExperimentLog:
    def __init__(self, folder):
        self.db = sqlite3.connect(folder / "experiment.sqlite3")
        self.db.executescript("""
            CREATE TABLE history (
                model TEXT, epoch INTEGER, train_loss REAL, val_loss REAL, val_accuracy REAL,
                PRIMARY KEY (model, epoch)
            ) WITHOUT ROWID;
            CREATE TABLE masks (
                coverage INTEGER, image_id INTEGER, top INTEGER, left_edge INTEGER,
                height INTEGER, width INTEGER, PRIMARY KEY (coverage, image_id)
            ) WITHOUT ROWID;
            CREATE TABLE predictions (
                model TEXT, coverage INTEGER, image_id INTEGER, truth INTEGER, prediction INTEGER,
                PRIMARY KEY (model, coverage, image_id)
            ) WITHOUT ROWID;
            CREATE VIEW accuracy AS
                SELECT model, coverage, SUM(truth = prediction) AS correct,
                       COUNT(*) AS total, AVG(truth = prediction) AS accuracy
                FROM predictions GROUP BY model, coverage;
        """)

    def record(self, history, masks, guesses, labels):
        with self.db:
            self.db.executemany("INSERT INTO history VALUES "
                                "(:model, :epoch, :train_loss, :val_loss, :val_accuracy)", history)
            for level, boxes in masks.items():
                self.db.executemany("INSERT INTO masks VALUES (?,?,?,?,?,?)",
                                    ((level, i, *box) for i, box in enumerate(boxes.tolist())))
            for (key, level), predicted in guesses.items():
                rows = ((key, level, i, int(labels[i]), int(value)) for i, value in enumerate(predicted))
                self.db.executemany("INSERT INTO predictions VALUES (?,?,?,?,?)", rows)

    def check(self, scores):
        actual = self.db.execute("SELECT model, coverage, correct, total FROM accuracy").fetchall()
        expected = [(s["model"], s["coverage"], s["correct"], s["total"]) for s in scores]
        if sorted(actual) != sorted(expected) or self.db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise RuntimeError("The stored predictions do not reproduce the score table.")


def forward_from_weights(x, weights, key):
    if key == "linear":
        return F.linear(x.flatten(1), weights["1.weight"], weights["1.bias"])
    if key == "mlp":
        first, last = "1", "3"
    else:
        for layer in ("0", "3"):
            x = F.conv2d(x, weights[layer + ".weight"], weights[layer + ".bias"], padding=1)
            x = F.max_pool2d(F.relu(x), 2)
        first, last = "7", "9"
    hidden = F.linear(x.flatten(1), weights[first + ".weight"], weights[first + ".bias"])
    return F.linear(F.relu(hidden), weights[last + ".weight"], weights[last + ".bias"])


def restore_test_batch(db, key, coverage, size, images, labels):
    rows = db.execute("""
        SELECT p.image_id, p.truth, p.prediction, m.top, m.left_edge, m.height, m.width
        FROM predictions p JOIN masks m USING (coverage, image_id)
        WHERE p.model=? AND p.coverage=? ORDER BY p.image_id
    """, (key, coverage)).fetchall()
    if len(rows) != len(labels):
        raise RuntimeError("The prediction log is incomplete.")

    restored = images.copy()
    expected = []
    for i, row in enumerate(rows):
        image_id, truth, prediction, top, left, height, width = row
        if image_id != i or truth != labels[i]:
            raise RuntimeError(f"Invalid label or index at test image {i}.")
        if sorted((height, width)) != list(size):
            raise RuntimeError(f"Wrong mask size at test image {i}.")
        if not (0 <= top <= 28 - height and 0 <= left <= 28 - width):
            raise RuntimeError("Rectangle outside a test image.")
        restored[i, 0, top:top + height, left:left + width] = 0
        expected.append(prediction)
    return restored, expected


@torch.inference_mode()
def replay(log, folder, keys, images, labels, device):
    total = 0
    for key in keys:
        path = folder / f"{key}_best.pt"
        weights = torch.load(path, map_location=device, weights_only=True)
        for coverage, size in zip(COVERAGES, DIMS):
            batch, expected = restore_test_batch(log.db, key, coverage, size, images, labels)
            pixels = torch.tensor(batch, device=device, dtype=torch.float32) / 255
            predictions = []
            for part in pixels.split(256):
                scores = forward_from_weights(inputs(part), weights, key)
                predictions.append(scores.argmax(dim=1))
            observed = torch.cat(predictions).cpu().numpy()
            if not np.array_equal(observed, expected):
                raise RuntimeError(f"Replay disagrees with {key} at {coverage}% coverage.")
            total += len(expected)

        print(f"Replayed {len(labels) * len(COVERAGES):,} predictions for {NAMES[key]}.", flush=True)
    return total


@torch.inference_mode()
def predict_classes(model, images):
    predictions = []
    for batch in images.split(256):
        scores = model(inputs(batch))
        predictions.append(scores.argmax(dim=1))
    return torch.cat(predictions).cpu().numpy()


def compare_cnns(guesses, labels):
    clean = guesses["clean_cnn", 40] == labels
    masked = guesses["masked_cnn", 40] == labels
    return {
        "both_correct": int((clean & masked).sum()),
        "only_clean_cnn_correct": int((clean & ~masked).sum()),
        "only_masked_cnn_correct": int((~clean & masked).sum()),
        "both_incorrect": int((~clean & ~masked).sum())
    }


def test_models(models, images, labels, device):
    original = torch.tensor(images, dtype=torch.float32, device=device) / 255
    rng = np.random.default_rng(SEEDS["test_masks"])
    masks = {}
    guesses = {}
    for level, coverage in enumerate(COVERAGES):
        levels = np.full(len(labels), level)
        masks[coverage] = rectangles(levels, rng)
        batch = original
        if coverage > 0:
            batch = mask_pixels(original, masks[coverage])

        for key, model in models.items():
            predicted = predict_classes(model, batch)
            guesses[key, coverage] = predicted
            correct = int((predicted == labels).sum())
            print(f"{NAMES[key]:11}  mask {coverage:2}%  {correct:5}/{len(labels)}  "
                  f"{correct / len(labels):.2%}", flush=True)
    return masks, guesses


def summarize(guesses, labels):
    scores = []
    classes = []
    matrices = {}
    for (key, coverage), predicted in guesses.items():
        counts = confusion_matrix(labels, predicted)
        matrices[key, coverage] = counts
        correct = int(counts.trace())
        scores.append({
            "model": key, "coverage": coverage, "correct": correct,
            "total": len(labels), "accuracy": correct / len(labels)
        })
        classes.extend(classification_rows(key, coverage, counts))
    return scores, classes, matrices


def evaluate(folder, output, keys, device, history):
    images, labels = read_set("test")
    models = {key: load_model(key, folder, device) for key in keys}
    masks, guesses = test_models(models, images, labels, device)
    scores, classes, matrices = summarize(guesses, labels)

    log = ExperimentLog(output)
    try:
        log.record(history, masks, guesses, labels)
        log.check(scores)
        checked = replay(log, folder, keys, images, labels, device)
    finally:
        log.db.close()

    save_rows(output / "accuracy.csv", scores)
    save_rows(output / "class_metrics.csv", classes)
    if "clean_cnn" in keys and "masked_cnn" in keys:
        save_json(output / "paired_counts_40.json", compare_cnns(guesses, labels))
    plot_results(output, scores, history, matrices)
    save_json(output / "verification.json", {
        "status": "passed", "test_images": len(labels), "conditions": len(scores),
        "predictions_replayed": checked, "disagreements": 0,
        "masks_checked": sum(len(boxes) for boxes in masks.values()),
        "class_rows": len(classes)
    })
    print(f"Verified {checked:,} predictions. Results: {output.resolve()}", flush=True)


PLOT_STYLES = {
    "mlp": ("#405f9f", "s", "--"),
    "clean_cnn": ("#bf551d", "o", "-"),
    "masked_cnn": ("#00786c", "D", "-"),
    "linear": ("#795392", "^", ":"),
}
INK = "#172f43"
GRID = "#dbe3e9"
PLOT_THEME = {
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.axisbelow": True,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
}


def save_figure(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_accuracy(output, models, accuracy):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.set_title("Test accuracy by mask coverage", loc="left", fontsize=15)
    ax.grid(axis="y", color=GRID)
    ax.set_xticks(COVERAGES, [f"{level}%" for level in COVERAGES])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(pad=7)
    ax.margins(x=0.055, y=0.12)

    for index, key in enumerate(models):
        color, marker, line = PLOT_STYLES[key]
        values = [accuracy[key][level] for level in COVERAGES]
        ax.plot(COVERAGES, values, color=color, linestyle=line, linewidth=2.3,
                marker=marker, markersize=7, markeredgecolor="white")

        table_y = -0.19 - index * 0.085
        ax.plot(-0.22, table_y, marker=marker, color=color, transform=ax.transAxes, clip_on=False)
        ax.text(-0.195, table_y, NAMES[key], transform=ax.transAxes,
                va="center", color=color, weight="bold")
        for level, value in zip(COVERAGES, values):
            ax.text(level, table_y, f"{value:.2%}", transform=ax.get_xaxis_transform(),
                    va="center", ha="center")

    save_figure(fig, output / "accuracy_by_mask.png")


def draw_matrix(ax, key, counts, cmap):
    totals = counts.sum(axis=1, keepdims=True)
    percentages = 100 * counts / np.maximum(totals, 1)
    ax.imshow(percentages, vmin=0, vmax=100, cmap=cmap, interpolation="nearest")
    ax.set_title(NAMES[key], color=PLOT_STYLES[key][0])
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=50, ha="right", fontsize=9)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=9)
    ax.set(xlabel="Predicted class", ylabel="True class")
    ax.spines["bottom"].set_visible(False)

    for row, column in np.argwhere(percentages >= 5):
        value = percentages[row, column]
        color = "white" if value >= 65 else INK
        weight = "bold" if row == column else "normal"
        ax.text(column, row, f"{value:.0f}", color=color, weight=weight,
                ha="center", va="center", fontsize=9)


def plot_confusion_matrices(output, models, matrices):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    columns = 2 if len(models) == 4 else len(models)
    rows = len(models) // columns
    height = 5.5 * rows + 0.5
    fig, axes = plt.subplots(rows, columns, figsize=(5.4 * columns, height), squeeze=False)
    level = max(COVERAGES)
    title = "Confusion matrix" if len(models) == 1 else "Confusion matrices"
    fig.suptitle(f"{title} at {level}% mask coverage", fontsize=14, weight="bold",
                 y=1 - 0.12 / height)
    fig.text(0.5, 1 - 0.41 / height, "Each row shows percentages. Values below 5% have no label.",
             ha="center", va="top", fontsize=10)

    cmap = LinearSegmentedColormap.from_list("teal", ["#f3f7f8", "#72b8b2", "#004b54"])
    for ax, key in zip(axes.flat, models):
        draw_matrix(ax, key, matrices[key, level], cmap)

    fig.subplots_adjust(top=1 - 0.98 / height, left=0.13 / columns, right=0.99,
                        bottom=0.17 / rows, hspace=0.39, wspace=0.27)
    save_figure(fig, output / "confusion_matrices.png")


def draw_losses(ax, key, records):
    records.sort(key=lambda row: int(row["epoch"]))
    epochs = [int(row["epoch"]) for row in records]
    train_loss = [float(row["train_loss"]) for row in records]
    validation_loss = [float(row["val_loss"]) for row in records]
    best = max(records, key=lambda row: float(row["val_accuracy"]))

    ax.grid(axis="y", color=GRID)
    ax.plot(epochs, train_loss, "s--", color="#405f9f", linewidth=1.8,
            markersize=4, label="Training")
    ax.plot(epochs, validation_loss, "o-", color="#00786c", linewidth=1.8,
            markersize=5, label="Validation")
    ax.scatter(int(best["epoch"]), float(best["val_loss"]), s=115, facecolors="none",
               edgecolors="#bf551d", linewidths=1.6, zorder=3, label="Selected epoch")
    ax.set_title(NAMES[key], loc="left", pad=25, color=PLOT_STYLES[key][0])
    ax.text(0, 1.035, f"Best validation accuracy {float(best['val_accuracy']):.2%}",
            fontsize=9, transform=ax.transAxes)

    ticks = epochs if len(epochs) <= 10 else np.linspace(epochs[0], epochs[-1], 10, dtype=int)
    ax.set_xticks(ticks)
    ax.set_xlabel("Epoch")
    ax.margins(x=0.07, y=0.12)


def plot_training(output, models, history):
    import matplotlib.pyplot as plt

    records = {key: [] for key in models}
    for row in history:
        if row["model"] in records:
            records[row["model"]].append(row)
    trained = [key for key in models if records[key]]
    if not trained:
        return

    width = max(5.7, 3.5 * len(trained))
    fig, axes = plt.subplots(1, len(trained), figsize=(width, 3.9), sharey=True, squeeze=False)
    for ax, key in zip(axes.flat, trained):
        draw_losses(ax, key, records[key])

    first = axes[0, 0]
    first.set_ylabel("Cross-entropy loss")
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=0.72, bottom=0.15, wspace=0.18)
    save_figure(fig, output / "training_diagnostics.png")


def plot_results(folder, scores, history, matrices):
    import matplotlib

    matplotlib.use("Agg")
    output = folder / "figures"
    output.mkdir(parents=True, exist_ok=True)
    accuracy = {key: {} for key in NAMES}
    for row in scores:
        accuracy[row["model"]][int(row["coverage"])] = float(row["accuracy"])
    models = [key for key in NAMES if accuracy[key]]

    with matplotlib.rc_context(PLOT_THEME):
        plot_accuracy(output, models, accuracy)
        plot_confusion_matrices(output, models, matrices)
        if history:
            plot_training(output, models, history)


def describe_run(args, keys, device, folder):
    return {
        "action": "evaluate" if args.evaluate else "train",
        "models": list(keys), "classes": CLASSES, "coverage": COVERAGES, "rectangle_sizes": DIMS,
        "training_epochs": None if args.evaluate else args.epochs, "seeds": SEEDS,
        "mask_probability_for_masked_cnn": 0.5,
        "train_validation_test": [50000, 10000, 10000],
        "optimizer": "Adam", "learning_rate": RATE, "batch_size": BATCH,
        "loss": "cross entropy", "selection": "Highest clean validation accuracy, earliest on ties",
        "device": str(device), "threads": args.threads, "python": platform.python_version(),
        "torch": str(torch.__version__), "numpy": np.__version__,
        "parameters": {key: sum(p.numel() for p in build_model(key).parameters()) for key in keys},
        "sha256": {key: hashlib.sha256((folder / f"{key}_best.pt").read_bytes()).hexdigest()
                   for key in keys},
    }


def parse_options():
    parser = argparse.ArgumentParser(description="Train Fashion-MNIST classifiers and measure occlusion accuracy.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-only", action="store_true", help="Check data files and Python packages offline.")
    action.add_argument("--evaluate", action="store_true", help="Score saved weights without retraining.")
    parser.add_argument("--model", choices=("all", *KEYS), default="all")
    parser.add_argument("--epochs", type=int, help="Training epochs per model (default 10).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads used by PyTorch.")
    parser.add_argument("--weights-dir", type=Path, help="Checkpoint directory for --evaluate (default Results).")
    parser.add_argument("--output", type=Path, help="New run directory (default a fresh folder under runs).")
    args = parser.parse_args()
    if args.check_only and (args.output or args.model != "all"):
        parser.error("--check-only verifies the installation and does not accept --output or --model.")
    if args.weights_dir and not args.evaluate:
        parser.error("--weights-dir requires --evaluate.")
    if (args.check_only or args.evaluate) and args.epochs is not None:
        parser.error("Use --epochs only when training.")
    if args.epochs is None:
        args.epochs = 10
    if min(args.epochs, args.threads) < 1:
        parser.error("Epoch and thread counts must be positive.")

    return args


def new_run_folder(args):
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        return folder
    runs = PROJECT / "runs"
    runs.mkdir(exist_ok=True)
    prefix = "eval-" if args.evaluate else "train-"
    return Path(tempfile.mkdtemp(prefix=prefix, dir=runs))


def train_models(keys, epochs, output, device):
    trainer = Trainer(output, device)
    for key in keys:
        trainer.fit(key, epochs)
    return trainer.history


def run(args):
    import matplotlib
    import PIL

    device = setup(args.device, args.threads)
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | "
          f"NumPy {np.__version__} | Pillow {PIL.__version__} | Matplotlib {matplotlib.__version__}")
    print(f"Device: {device}")
    verify_dataset()
    if args.check_only:
        return

    keys = KEYS if args.model == "all" else (args.model,)
    if args.evaluate:
        weights = args.weights_dir or RESULTS
        for key in keys:
            if not (weights / f"{key}_best.pt").is_file():
                raise ValueError(f"Missing {key}_best.pt in {weights}.")

    output = new_run_folder(args)
    print(f"New run: {output}", flush=True)
    if args.evaluate:
        history = read_history(weights, keys)
    else:
        history = train_models(keys, args.epochs, output, device)
        weights = output

    save_json(output / "config.json", describe_run(args, keys, device, weights))
    evaluate(weights, output, keys, device, history)


def main():
    args = parse_options()
    try:
        run(args)
    except FileExistsError as error:
        raise SystemExit(f"Output already exists. Choose a new directory: {error.filename}")
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        raise SystemExit(f"Run stopped: {error}")


if __name__ == "__main__":
    main()

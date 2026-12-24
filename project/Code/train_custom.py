"""Train a registered model using the course split and matched test masks."""
import numpy as np
import torch
from torch import nn

from custom_models import CUSTOM_MODELS
from train import (
    BATCH, CLASSES, COVERAGES, RATE, SEEDS, atomic_torch, mask_pixels,
    read_set, rectangles, split_indices, valid_metrics, write_json,
)


def test_checkpoint(model):
    images, labels = read_set("t10k")
    pixels = torch.from_numpy(images.copy()).float().div_(255)
    truth = torch.from_numpy(labels.copy()).long()
    rng = np.random.default_rng(SEEDS["test_masks"])
    rows = []
    model.eval()
    with torch.inference_mode():
        for level, coverage in enumerate(COVERAGES):
            # Draw even the zero-coverage rectangles to match the course RNG sequence.
            rects = rectangles(np.full(len(labels), level), rng)
            inputs = pixels if coverage == 0 else mask_pixels(pixels, rects)
            predictions = torch.cat([model(batch).argmax(1) for batch in inputs.split(256)])
            correct = int((predictions == truth).sum().item())
            accuracy = correct / len(truth)
            rows.append(dict(coverage=coverage, correct=correct, total=len(truth), accuracy=accuracy))
            print(f"Mask {coverage:2d}%: {correct}/{len(truth)} correct ({accuracy:.2%})", flush=True)
    return rows


def train_custom(key, epochs, output):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEEDS["initialization"])
    model = CUSTOM_MODELS[key]()
    if not isinstance(model, nn.Module):
        raise ValueError("The model factory must return a torch.nn.Module.")
    model.eval()
    with torch.inference_mode():
        if model(torch.zeros(2, 1, 28, 28)).shape != (2, len(CLASSES)):
            raise ValueError("The model must output ten class scores for each 28 x 28 grayscale image.")

    images, labels = read_set("train")
    train, validation = split_indices(labels)
    x_train = torch.from_numpy(images[train]).float().div_(255)
    y_train = torch.from_numpy(labels[train]).long()
    x_val = torch.from_numpy(images[validation]).float().div_(255)
    y_val = torch.from_numpy(labels[validation]).long()
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    checkpoint = output / f"{key}_best.pt"
    best_accuracy = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        rng = np.random.default_rng([SEEDS["order"], epoch])
        order = torch.from_numpy(rng.permutation(len(train)))
        loss_sum = 0.0
        for indices in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_train[indices])
            loss = nn.functional.cross_entropy(logits, y_train[indices])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(indices)
        train_loss = loss_sum / len(train)
        val_loss, val_accuracy = valid_metrics(model, key, x_val, y_val)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_accuracy=val_accuracy))
        print(f"Epoch {epoch}/{epochs}: training loss {train_loss:.4f}, validation accuracy {val_accuracy:.2%}", flush=True)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            atomic_torch(checkpoint, model.state_dict())

    # Test the weights a reviewer will load, using the epoch selected on validation.
    selected = CUSTOM_MODELS[key]()
    selected.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    _, replay_accuracy = valid_metrics(selected, key, x_val, y_val)
    if replay_accuracy != best_accuracy:
        raise RuntimeError("Reloaded checkpoint did not reproduce the selected validation accuracy.")
    print(f"Selected epoch {best_epoch} (validation {best_accuracy:.2%}).", flush=True)
    test_rows = test_checkpoint(selected)
    report = dict(
        model=key, epochs=epochs, parameters=sum(p.numel() for p in model.parameters()),
        optimizer="Adam", loss="CrossEntropyLoss", learning_rate=RATE, batch_size=BATCH,
        train_examples=len(train), validation_examples=len(validation), test_examples=test_rows[0]["total"],
        training_images="clean", seeds={name: SEEDS[name] for name in ("split", "initialization", "order", "test_masks")},
        selection="Highest clean validation accuracy; earliest epoch on ties.",
        best_epoch=best_epoch, best_validation_accuracy=best_accuracy, checkpoint=checkpoint.name,
        history=history, test=test_rows,
    )
    write_json(output / "metrics.json", report)
    print(f"Saved checkpoint: {checkpoint}", flush=True)
    print(f"Saved results: {output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=sorted(CUSTOM_MODELS), default="linear")
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    train_custom(args.model, args.epochs, args.output)

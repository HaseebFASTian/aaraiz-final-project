"""Train three Fashion-MNIST classifiers and evaluate their saved best checkpoints."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import struct
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fetch_dataset import DATA, HASHES, PROJECT

RESULTS = Path(os.environ.get("FASHION_RESULTS", PROJECT / "Results"))
SITE = PROJECT.parent / "site" if (PROJECT.parent / "site").is_dir() else PROJECT / "site"
STATUS = Path(os.environ.get("FASHION_STATUS", SITE / "training.json"))
MODELS = ("MLP", "Clean CNN", "Masked CNN")
KEYS = ("mlp", "clean_cnn", "masked_cnn")
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
COVERAGES = (0, 10, 20, 30, 40)
DIMS = ((0, 0), (7, 11), (10, 16), (13, 18), (15, 21))
SEEDS = dict(split=4661, initialization=4662, order=4663, train_masks=4664, test_masks=4665)
EPOCHS, BATCH, RATE = 10, 64, 0.001


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(12):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.05)


def publish(status, model, epoch, history, message, metrics=()):
    state = dict(status=status, model=model, epoch=epoch, epochs=EPOCHS,
                 completed_epochs=len(history), updated_at=datetime.now(timezone.utc).isoformat(),
                 message=message, history=history, test_results=list(metrics))
    write_json(STATUS, state)


def read_set(split):
    arrays = []
    for part, kind in [("images", "idx3"), ("labels", "idx1")]:
        filename = f"{split}-{part}-{kind}-ubyte.gz"
        packed = (DATA / filename).read_bytes()
        if hashlib.md5(packed).hexdigest() != HASHES[filename]:
            raise ValueError(f"Incorrect publisher checksum for {filename}")
        raw = gzip.decompress(packed)
        n = 60000 if split == "train" else 10000
        if part == "images":
            assert struct.unpack_from(">4I", raw) == (2051, n, 28, 28)
            arrays.append(np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n, 1, 28, 28))
        else:
            assert struct.unpack_from(">2I", raw) == (2049, n)
            y = np.frombuffer(raw, dtype=np.uint8, offset=8)
            assert len(y) == n and np.all(np.bincount(y, minlength=10) == n // 10)
            arrays.append(y)
    return arrays


def split_indices(labels):
    rng = np.random.default_rng(SEEDS["split"])
    groups = [rng.permutation(np.flatnonzero(labels == c)) for c in range(10)]
    train = rng.permutation(np.concatenate([g[1000:] for g in groups]))
    valid = rng.permutation(np.concatenate([g[:1000] for g in groups]))
    assert np.array_equal(np.sort(np.r_[train, valid]), np.arange(60000))
    assert np.all(np.bincount(labels[train]) == 5000) and np.all(np.bincount(labels[valid]) == 1000)
    return train, valid


def build_model(name):
    torch.manual_seed(SEEDS["initialization"])
    if name == "MLP":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))


def weight_digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rectangles(levels, rng):
    sizes = np.asarray(DIMS)[levels]
    swap = rng.integers(2, size=len(levels)).astype(bool)
    heights = np.where(swap, sizes[:, 1], sizes[:, 0])
    widths = np.where(swap, sizes[:, 0], sizes[:, 1])
    tops = rng.integers(29 - heights)
    lefts = rng.integers(29 - widths)
    tops[levels == 0] = lefts[levels == 0] = 0
    return np.column_stack((tops, lefts, heights, widths))


def mask_pixels(batch, rects):
    r = torch.from_numpy(rects).to(batch.device)
    axis = torch.arange(28, device=batch.device)
    rows = (axis >= r[:, 0:1]) & (axis < (r[:, 0:1] + r[:, 2:3]))
    cols = (axis >= r[:, 1:2]) & (axis < (r[:, 1:2] + r[:, 3:4]))
    return batch.masked_fill((rows[:, :, None] & cols[:, None, :]).unsqueeze(1), 0)


def format_input(x, name):
    return x if name == "MLP" else x.contiguous(memory_format=torch.channels_last)


def atomic_torch(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def valid_metrics(model, name, x, y):
    total_loss = 0.0
    correct = 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(y), 256):
            ys = y[start:start+256]
            logits = model(format_input(x[start:start+256], name))
            total_loss += nn.functional.cross_entropy(logits, ys, reduction="sum").item()
            correct += (logits.argmax(1) == ys).sum().item()
    return total_loss / len(y), correct / len(y)


def train_models(args):
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cpu")
    images, labels = read_set("train")
    train, valid = split_indices(labels)
    np.savez_compressed(RESULTS / "split_indices.npz", train=train, validation=valid)
    x, vx = [torch.from_numpy(images[ix]).to(device, torch.float32).div_(255) for ix in [train, valid]]
    y, vy = [torch.from_numpy(labels[ix]).to(device, torch.long) for ix in [train, valid]]
    config = dict(seeds=SEEDS, models=list(MODELS), classes=CLASSES, epochs=EPOCHS, batch_size=BATCH,
                  optimizer="Adam", learning_rate=RATE, betas=[0.9,0.999], epsilon=1e-8, weight_decay=0,
                  objective="CrossEntropyLoss", scaling="uint8 divided by 255", initialization="PyTorch defaults with matching manual seed",
                  split_counts=[50000,10000,10000], selection="Highest clean validation accuracy; earliest epoch on ties.",
                  coverage=list(COVERAGES), dimensions=DIMS, fill_original_units=0, mask_probability=0.5,
                  sampling="Independent Bernoulli(0.5) per training image per epoch; if masked, choose one of four nonzero test sizes uniformly, transpose with probability 0.5, choose a uniform in-frame top-left.",
                  test_masks="One independent placement per image and severity. Same saved rectangle is used by every model.",
                  architectures={"MLP":"Flatten, Linear(784,128), ReLU, Linear(128,10)", "CNN":"Conv2d(1,16,3,padding=1), ReLU, MaxPool2d(2), Conv2d(16,32,3,padding=1), ReLU, MaxPool2d(2), Flatten, Linear(1568,128), ReLU, Linear(128,10)"},
                  trainable_parameters={}, initial_weight_sha256={}, cpu_threads=args.threads, device=str(device),
                  torch=torch.__version__, numpy=np.__version__, python=platform.python_version(), platform=platform.platform(),
                  dataset_md5=HASHES, one_seed_pair=True)
    history, best = [], {}
    for name, key in zip(MODELS, KEYS):
        model = build_model(name).to(device)
        config["trainable_parameters"][name] = sum(p.numel() for p in model.parameters())
        config["initial_weight_sha256"][name] = weight_digest(model)
        if name != "MLP":
            model = model.to(memory_format=torch.channels_last)
        if name == "Masked CNN":
            assert config["initial_weight_sha256"][name] == config["initial_weight_sha256"]["Clean CNN"]
        write_json(RESULTS / "config.json", config)
        optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
        resume_file = RESULTS / f"{key}_resume.pt"
        best_file = RESULTS / f"{key}_best.pt"
        records, chosen = [], {"epoch":0, "val_accuracy":-1.0}
        if resume_file.exists():
            saved = torch.load(resume_file, map_location=device, weights_only=True)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            records, chosen = saved["records"], saved["best"]
            history.extend(records)
        for epoch in range(len(records)+1, EPOCHS+1):
            timer = time.perf_counter()
            publish("training", name, epoch, history, f"Epoch {epoch} of 10. Training on 50,000 images.")
            order_rng = np.random.default_rng([SEEDS["order"], epoch])
            order = torch.from_numpy(order_rng.permutation(len(y))).to(device)
            if name == "Masked CNN":
                rng = np.random.default_rng([SEEDS["train_masks"], epoch])
                levels = rng.integers(1, 5, size=len(y)) * (rng.random(len(y)) < 0.5)
                rects = rectangles(levels, rng)
            model.train()
            loss_sum = 0.0
            for start in range(0, len(y), BATCH):
                at = order[start:start + BATCH]
                batch = x[at]
                if name == "Masked CNN":
                    batch = mask_pixels(batch, rects[start:start + BATCH])
                optimizer.zero_grad(set_to_none=True)
                logits = model(format_input(batch, name))
                loss = nn.functional.cross_entropy(logits, y[at])
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(at)
                if start in (125*BATCH, 250*BATCH, 375*BATCH, 500*BATCH, 625*BATCH, 750*BATCH):
                    publish("training", name, epoch, history, f"Epoch {epoch} of 10. Processed {start+len(at):,} of 50,000 training images.")
            vloss, vacc = valid_metrics(model, name, vx, vy)
            row = dict(model=name, epoch=epoch, train_loss=loss_sum/len(y), val_loss=vloss,
                       val_accuracy=vacc, seconds=round(time.perf_counter()-timer,2))
            records.append(row)
            history.append(row)
            if vacc > chosen["val_accuracy"]:
                chosen = {"epoch":epoch, "val_accuracy":vacc, "val_loss":vloss, "file":best_file.name}
                atomic_torch(best_file, model.state_dict())
            atomic_torch(resume_file, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), records=records, best=chosen))
            best[name] = chosen
            write_json(RESULTS / "checkpoints.json", best)
            save_rows(RESULTS / "history.csv", history)
            publish("training", name, epoch, history, f"Finished epoch {epoch}. Clean validation accuracy {vacc:.2%}.")
            print(json.dumps(row), flush=True)
        best[name] = chosen
    write_json(RESULTS / "checkpoints.json", best)
    from evaluate import evaluate_all
    publish("evaluating", "All models", EPOCHS, history, "Training complete. Evaluating saved checkpoints on matched test inputs.")
    evaluate_all(history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    try:
        train_models(parser.parse_args())
    except Exception as exc:
        previous = json.loads(STATUS.read_text(encoding="utf-8-sig")) if STATUS.exists() else {}
        publish("error", previous.get("model",""), previous.get("epoch",0),
                previous.get("history",[]), f"{type(exc).__name__}: {exc}", previous.get("test_results",[]))
        traceback.print_exc()
        sys.exit(1)

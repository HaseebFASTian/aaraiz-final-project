"""Replay the 150,000 published predictions from saved weights and rectangle coordinates."""
import argparse
import csv
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


PROJECT = Path(__file__).resolve().parents[1]
MODELS = {"MLP": "mlp", "Clean CNN": "clean_cnn", "Masked CNN": "masked_cnn"}
LEVELS = (0, 10, 20, 30, 40)


def read_idx(directory):
    image_path = directory / "t10k-images-idx3-ubyte.gz"
    label_path = directory / "t10k-labels-idx1-ubyte.gz"
    assert hashlib.md5(image_path.read_bytes()).hexdigest() == "bef4ecab320f06d8554ea6380940ec79"
    assert hashlib.md5(label_path.read_bytes()).hexdigest() == "bb300cfdad3c16e7a12a480ee83cd310"
    images, labels = (gzip.decompress(p.read_bytes()) for p in (image_path, label_path))
    assert struct.unpack(">4I", images[:16]) == (2051, 10000, 28, 28)
    assert struct.unpack(">2I", labels[:8]) == (2049, 10000)
    return np.frombuffer(images, dtype=np.uint8, offset=16).reshape(10000, 28, 28), np.frombuffer(labels, dtype=np.uint8, offset=8)


def forward(x, weights, cnn):
    if cnn:
        x = x.contiguous(memory_format=torch.channels_last)
        for conv in ("0", "3"):
            x = F.conv2d(x, weights[conv + ".weight"], weights[conv + ".bias"], padding=1)
            x = F.max_pool2d(F.relu(x), 2)
    x = x.flatten(1)
    first, last = ("7", "9") if cnn else ("1", "3")
    x = F.relu(F.linear(x, weights[first + ".weight"], weights[first + ".bias"]))
    return F.linear(x, weights[last + ".weight"], weights[last + ".bias"]).argmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "Data/Fashion-MNIST")
    parser.add_argument("--results", type=Path, default=PROJECT / "Results")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    raw, truth = read_idx(args.data)
    expected = {(m, level): np.full(10000, -1, dtype=np.int8) for m in MODELS for level in LEVELS}
    with gzip.open(args.results / "predictions.csv.gz", "rt", newline="") as file:
        for row in csv.DictReader(file):
            a = expected[row["model"], int(row["coverage"])]
            i = int(row["test_index"])
            assert a[i] == -1 and int(row["true"]) == truth[i]
            a[i] = int(row["pred"])
    rectangles = {level: {} for level in LEVELS}
    with gzip.open(args.results / "masks.csv.gz", "rt", newline="") as file:
        for row in csv.DictReader(file):
            group = rectangles[int(row["coverage"])]
            i = int(row["test_index"])
            assert i not in group and 0 <= i < 10000
            group[i] = tuple(int(row[k]) for k in ("top", "left", "height", "width"))
    weights = {m: torch.load(args.results / (stem + "_best.pt"), weights_only=True, map_location="cpu") for m, stem in MODELS.items()}
    audit = []
    with torch.inference_mode():
        for level in LEVELS:
            assert len(rectangles[level]) == 10000
            images = raw.copy()
            for i, (top, left, h, w) in rectangles[level].items():
                assert 0 <= top <= top + h <= 28 and 0 <= left <= left + w <= 28
                images[i, top:top+h, left:left+w] = 0
            tensor = torch.from_numpy(images[:, None]).float().div_(255)
            for m, state in weights.items():
                observed = torch.cat([forward(batch, state, m != "MLP") for batch in tensor.split(256)]).numpy()
                differences = int(np.count_nonzero(observed != expected[m, level]))
                assert differences == 0, (m, level, differences)
                audit.append({"model":m,"coverage":level,"predictions_matched":len(observed),"correct":int((observed==truth).sum())})
            print("Verified complete test set at", level, "percent coverage", flush=True)
    record = {"status":"passed","predictions_replayed":sum(r["predictions_matched"] for r in audit),"disagreements":0,"conditions":audit}
    (args.results / "full_replay.json").write_text(json.dumps(record,indent=2)+"\n", encoding="utf-8")
    print("All 150,000 predictions matched.",flush=True)


if __name__ == "__main__":
    main()

import argparse
import gzip
import hashlib
import math
import os
import shutil
import struct
import tempfile
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FASHION_DATA") or PROJECT / "Data" / "Fashion-MNIST").expanduser()
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
HASHES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def check_file(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file {path}. Run fetch_dataset.py to download it.")
    actual = hashlib.md5(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Incorrect MD5 for {path}. Expected {expected}, got {actual}.")


def download(target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SOURCE + target.name, headers={"User-Agent": "Fashion-MNIST"})
    stream = tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", delete=False)
    temporary = Path(stream.name)
    try:
        with stream, urllib.request.urlopen(request, timeout=90) as response:
            shutil.copyfileobj(response, stream)
        check_file(temporary, expected)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(dest, check_only):
    dest = Path(dest).expanduser()
    for name, expected in HASHES.items():
        path = dest / name
        if not check_only and not path.exists():
            download(path, expected)
            print(f"Downloaded and verified {name}")
        else:
            check_file(path, expected)
            print(f"Verified {name}")


def verify_dataset():
    prepare(DATA, check_only=True)


def read_idx(name, header, shape):
    import numpy as np

    path = DATA / name
    check_file(path, HASHES[name])
    with gzip.open(path, "rb") as stream:
        header_bytes = stream.read(4 * len(header))
        expected = struct.pack(">" + "I" * len(header), *header)
        if header_bytes != expected:
            raise ValueError(f"Invalid IDX header in {name}")
        payload = stream.read()
    if len(payload) != math.prod(shape):
        raise ValueError(f"Incorrect IDX payload size in {name}")
    return np.frombuffer(payload, dtype=np.uint8).reshape(shape)


def read_set(split):
    import numpy as np

    if split == "test":
        split = "t10k"
    if split not in ("train", "t10k"):
        raise ValueError("Choose 'train', 't10k' or 'test'.")
    count = 60000 if split == "train" else 10000
    image_file = f"{split}-images-idx3-ubyte.gz"
    label_file = f"{split}-labels-idx1-ubyte.gz"
    images = read_idx(image_file, (2051, count, 28, 28), (count, 1, 28, 28))
    labels = read_idx(label_file, (2049, count), (count,))
    counts = np.bincount(labels, minlength=10)
    if len(counts) != 10 or not np.all(counts == count // 10):
        raise ValueError(f"Invalid class counts in the {split} labels")
    return [images, labels]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check Fashion-MNIST files and download missing files.")
    parser.add_argument("--data", type=Path, default=DATA, help="Directory containing the four .gz files.")
    parser.add_argument("--check-only", action="store_true", help="Verify files offline without writing.")
    args = parser.parse_args()
    try:
        prepare(args.data, args.check_only)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

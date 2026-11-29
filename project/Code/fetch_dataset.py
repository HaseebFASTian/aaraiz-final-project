"""Download or check the four original Fashion-MNIST files using only standard Python."""
import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
ORIGINAL = PROJECT.parent / "materials" / "Fashion-MNIST"
PACKAGED = PROJECT / "Data" / "Fashion-MNIST"
DEFAULT = PACKAGED if PACKAGED.is_dir() or not ORIGINAL.is_dir() else ORIGINAL
DATA = Path(os.environ.get("FASHION_DATA", DEFAULT))
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
HASHES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"md5").hexdigest()


def prepare(dest, check_only):
    for name,expected in HASHES.items():
        target = dest / name
        if target.is_file() and checksum(target) == expected:
            print(f"Verified {name}")
            continue
        if check_only:
            raise SystemExit(f"Missing or incorrect checksum: {target}")
        dest.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest,prefix=name+".",delete=False) as stream:
            tmp = Path(stream.name)
        try:
            req = urllib.request.Request(SOURCE+name,headers={"User-Agent":"Fashion-MNIST-course-replication"})
            with urllib.request.urlopen(req,timeout=90) as response, tmp.open("wb") as f:
                while block := response.read(1024*1024):
                    f.write(block)
            if checksum(tmp) != expected:
                raise ValueError(f"Publisher checksum failed for {name}")
            os.replace(tmp,target)
            print(f"Downloaded and verified {name}")
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--check-only",action="store_true",help="Verify existing files offline.")
    args = parser.parse_args()
    prepare(args.data,args.check_only)

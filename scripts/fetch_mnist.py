"""Download the four MNIST IDX files into data/mnist/ and check their MD5.

Usage:  python scripts/fetch_mnist.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {  # MD5 of the original .gz files (as listed in torchvision's MNIST class)
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}

out = Path(__file__).resolve().parent.parent / "data" / "mnist"
out.mkdir(parents=True, exist_ok=True)
for name, digest in FILES.items():
    dst = out / name
    if not dst.exists():
        for m in MIRRORS:
            try:
                print(f"downloading {m + name}")
                urllib.request.urlretrieve(m + name, dst)
                break
            except Exception as e:  # try next mirror
                print(f"  failed: {e}", file=sys.stderr)
        else:
            sys.exit(f"could not download {name}")
    got = hashlib.md5(dst.read_bytes()).hexdigest()
    status = "ok" if got == digest else f"WARNING: md5 mismatch ({got}); check the file"
    print(f"{name}: {status}")

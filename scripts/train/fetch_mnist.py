"""Download the four MNIST files into data/mnist/ and check their MD5.

Files that are already there are only checked, not downloaded again.

    python3 -m scripts.train.fetch_mnist
"""
import hashlib
import sys
import urllib.request

from landscape.paths import DATA_DIR

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
# MD5 of the original .gz files (the same ones torchvision checks)
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def download(name, dst):
    for mirror in MIRRORS:
        try:
            print(f"downloading {mirror + name}")
            urllib.request.urlretrieve(mirror + name, dst)
            return
        except Exception as e:
            print(f"  failed: {e}", file=sys.stderr)  # try the next mirror
    sys.exit(f"could not download {name}")


def main():
    out = DATA_DIR / "mnist"
    out.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        dst = out / name
        if not dst.exists():
            download(name, dst)
        got = hashlib.md5(dst.read_bytes()).hexdigest()
        if got == md5:
            print(f"{name}: ok")
        else:
            print(f"{name}: WARNING, md5 is {got}, check the file")


if __name__ == "__main__":
    main()

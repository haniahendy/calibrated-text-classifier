"""Download the 20 Newsgroups by-date archive and report what arrived.

The 20 Newsgroups collection is a public dataset of Usenet posts; the by-date
split is the standard train/test split used in the literature.
"""
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

URL = "http://qwone.com/~jason/20Newsgroups/20news-bydate.tar.gz"
EXPECTED = "8f1b2514ca22a5ad"


def main(data_dir="data"):
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "20news-bydate.tar.gz"
    if not dest.exists():
        urllib.request.urlretrieve(URL, dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    ok = digest.startswith(EXPECTED)
    with tarfile.open(dest) as tar:
        train = sum(1 for m in tar.getmembers() if m.isfile() and m.name.startswith("20news-bydate-train/"))
        test = sum(1 for m in tar.getmembers() if m.isfile() and m.name.startswith("20news-bydate-test/"))
    print(f"20news-bydate.tar.gz train={train} test={test} sha256={digest[:16]} {'ok' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))

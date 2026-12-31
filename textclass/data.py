"""Read the 20 Newsgroups by-date split straight from the tarball.

The split is the standard one: 11,314 training documents and 7,532 test
documents over 20 newsgroups, with the newsgroup name as the label.
"""
import re
import tarfile
from pathlib import Path

HEADER_BLOCK = re.compile(r"\A(?:[A-Za-z-]+:.*\n)+\n", re.MULTILINE)


def strip_headers(text):
    """Drop the mail headers; the body starts after the first blank line."""
    match = HEADER_BLOCK.match(text)
    if match:
        return text[match.end() :]
    head, sep, body = text.partition("\n\n")
    return body if sep else text


def load_20newsgroups(archive="data/20news-bydate.tar.gz", split="train"):
    """Return (documents, labels) for split in {"train", "test"}."""
    root = f"20news-bydate-{split}"
    docs, labels = [], []
    with tarfile.open(Path(archive)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if len(parts) != 3 or parts[0] != root:
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            raw = fh.read().decode("latin-1")
            docs.append(strip_headers(raw))
            labels.append(parts[1])
    if not docs:
        raise ValueError(f"no documents found for split {split!r}")
    return docs, labels

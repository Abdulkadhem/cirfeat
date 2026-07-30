#!/usr/bin/env python
"""Download public datasets from their canonical release URLs."""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

HPATCHES_URL = (
    "https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip"
)
COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"


class DownloadProgress(tqdm):
    def update_to(
        self, blocks: int = 1, block_size: int = 1, total_size: int | None = None
    ) -> None:
        if total_size is not None:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with DownloadProgress(unit="B", unit_scale=True, miniters=1, desc=destination.name) as progress:
        urllib.request.urlretrieve(url, partial, reporthook=progress.update_to)
    partial.replace(destination)


def download_hpatches(root: Path) -> None:
    archive = root / "downloads" / "hpatches-sequences-release.zip"
    destination = root / "hpatches"
    if not archive.exists():
        download(HPATCHES_URL, archive)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(destination)
    print(f"HPatches ready at {destination}")


def download_coco(root: Path) -> None:
    archive = root / "downloads" / "val2017.zip"
    destination = root / "coco"
    if not archive.exists():
        download(COCO_VAL_URL, archive)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(destination)
    print(f"COCO val2017 ready at {destination / 'val2017'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["hpatches", "coco", "all"])
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args()
    if args.dataset in {"hpatches", "all"}:
        download_hpatches(args.root)
    if args.dataset in {"coco", "all"}:
        download_coco(args.root)


if __name__ == "__main__":
    main()

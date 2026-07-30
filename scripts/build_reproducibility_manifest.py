#!/usr/bin/env python
"""Build content-addressed manifests for the local CIR-Feat evidence package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import scipy
import torch


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate_manifest(rows: list[dict[str, object]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: str(item["path"])):
        record = f"{row['path']}\0{row['size_bytes']}\0{row['sha256']}\n"
        digest.update(record.encode())
    return digest.hexdigest()


def collect_paths(root: Path, patterns: list[str]) -> list[Path]:
    paths: set[Path] = set()
    for pattern in patterns:
        paths.update(path for path in root.glob(pattern) if path.is_file())
    return sorted(paths)


def hash_paths(
    root: Path, paths: list[Path], *, progress_label: str
) -> list[dict[str, object]]:
    rows = []
    total = len(paths)
    for index, path in enumerate(paths, start=1):
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
        if index % 500 == 0 or index == total:
            print(f"{progress_label}: {index}/{total}", flush=True)
    return rows


def git_metadata(root: Path) -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        return {"available": True, "commit": commit, "dirty_entries": status}
    except (OSError, subprocess.CalledProcessError):
        return {
            "available": False,
            "commit": None,
            "note": "Workspace is not a Git working tree; file hashes are authoritative.",
        }


def installed_packages() -> list[dict[str, str]]:
    rows = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            rows.append({"name": name, "version": distribution.version})
    return sorted(rows, key=lambda row: row["name"].lower())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/reproducibility"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    artifact_patterns = [
        "pyproject.toml",
        "README.md",
        "cirfeat_vast_1h_bundle.tar.gz",
        "configs/*.yaml",
        "docs/VAST_ONE_HOUR_RUNBOOK_AR.md",
        "src/cirfeat/**/*.py",
        "tests/*.py",
        "scripts/*.py",
        "scripts/*.sh",
        "scripts/*.conf",
        "paper/main.tex",
        "paper/references.bib",
        "paper/results/results_strict88.tex",
        "paper/results/strict88/*",
        "paper/figures/generated/fig29_noise_severity_calibration.*",
        "paper/figures/generated/fig30_scale_sensitivity_strict88.*",
        "outputs/vast_full_sharded/baseline/xfeat_full_gate.csv",
        "outputs/vast_improvements/evaluation/baseline/xfeat_gate.csv",
        "outputs/vast_scale_calibration_20260727/analysis/*.json",
        "outputs/vast_scale_calibration_20260727/checkpoints/*.pt",
        "outputs/vast_scale_calibration_20260727/evaluation/**/*.csv",
        "outputs/vast_noise_curve_20260727/**/*.csv",
    ]
    artifact_paths = collect_paths(root, artifact_patterns)
    artifact_rows = hash_paths(root, artifact_paths, progress_label="artifacts")
    artifact_payload = {
        "format": "cirfeat-artifact-manifest-v1",
        "file_count": len(artifact_rows),
        "total_size_bytes": sum(int(row["size_bytes"]) for row in artifact_rows),
        "aggregate_sha256": aggregate_manifest(artifact_rows),
        "files": artifact_rows,
    }
    (output / "artifact_manifest.json").write_text(
        json.dumps(artifact_payload, indent=2), encoding="utf-8"
    )

    dataset_paths = collect_paths(root, ["data/hpatches/**/*", "data/coco/**/*"])
    dataset_rows = hash_paths(root, dataset_paths, progress_label="datasets")
    with (output / "dataset_sha256.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "size_bytes", "sha256"]
        )
        writer.writeheader()
        writer.writerows(dataset_rows)
    dataset_payload = {
        "format": "cirfeat-dataset-manifest-v1",
        "file_count": len(dataset_rows),
        "total_size_bytes": sum(int(row["size_bytes"]) for row in dataset_rows),
        "aggregate_sha256": aggregate_manifest(dataset_rows),
        "subsets": {
            "hpatches": sum(
                str(row["path"]).startswith("data/hpatches/")
                for row in dataset_rows
            ),
            "coco": sum(
                str(row["path"]).startswith("data/coco/") for row in dataset_rows
            ),
        },
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(dataset_payload, indent=2), encoding="utf-8"
    )

    environment = {
        "format": "cirfeat-environment-v1",
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "cpu": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "local_cuda_available": torch.cuda.is_available(),
        "versions": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "git": git_metadata(root),
        "installed_packages": installed_packages(),
    }
    (output / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8"
    )

    readme = f"""# CIR-Feat reproducibility package

- Artifact files: {artifact_payload['file_count']}
- Artifact aggregate SHA-256: `{artifact_payload['aggregate_sha256']}`
- Dataset files: {dataset_payload['file_count']}
- Dataset bytes: {dataset_payload['total_size_bytes']}
- Dataset aggregate SHA-256: `{dataset_payload['aggregate_sha256']}`
- Local CUDA available: `{environment['local_cuda_available']}`
- Validation report: `local_validation_report.json`

`artifact_manifest.json` hashes code, configurations, checkpoints, source CSVs,
strict-88 tables, and publication figures. `dataset_sha256.csv` contains a
content hash for every local HPatches and COCO file. Aggregate hashes are
computed from sorted `(relative path, size, content hash)` records.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(
        json.dumps(
            {
                "artifact_aggregate_sha256": artifact_payload[
                    "aggregate_sha256"
                ],
                "dataset_aggregate_sha256": dataset_payload[
                    "aggregate_sha256"
                ],
                "output": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

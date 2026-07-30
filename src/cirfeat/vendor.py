"""Helpers for importing the pinned upstream XFeat implementation."""

from __future__ import annotations

import sys
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def xfeat_root() -> Path:
    root = project_root() / "vendor" / "accelerated_features"
    if not (root / "modules" / "model.py").exists():
        raise FileNotFoundError(
            "Official XFeat checkout not found at "
            f"{root}. Clone https://github.com/verlab/accelerated_features there."
        )
    return root


def enable_xfeat_imports() -> Path:
    root = xfeat_root()
    value = str(root)
    if value not in sys.path:
        sys.path.insert(0, value)
    return root


def default_xfeat_weights() -> Path:
    path = xfeat_root() / "weights" / "xfeat.pt"
    if not path.exists():
        raise FileNotFoundError(f"XFeat weights not found: {path}")
    return path

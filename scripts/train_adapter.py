#!/usr/bin/env python
"""Train one CIR-Feat adapter from a versioned YAML configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

from cirfeat.training import TrainingOverrides, train_adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    checkpoint = train_adapter(
        args.config,
        overrides=TrainingOverrides(
            device=args.device,
            data_root=args.data_root,
            output_directory=args.output_directory,
            batch_size=args.batch_size,
            workers=args.workers,
            max_steps=args.max_steps,
            seed=args.seed,
        ),
    )
    print(f"Best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()

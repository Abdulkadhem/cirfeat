#!/usr/bin/env python
"""Create structured synthetic images solely for pipeline smoke tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/smoke"))
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--size", type=int, default=192)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        rng = np.random.default_rng(index)
        image = np.zeros((args.size, args.size, 3), dtype=np.uint8)
        image[:] = rng.integers(10, 80, size=(1, 1, 3), dtype=np.uint8)
        for _ in range(30):
            color = tuple(int(value) for value in rng.integers(60, 256, size=3))
            point0 = tuple(int(value) for value in rng.integers(0, args.size, size=2))
            point1 = tuple(int(value) for value in rng.integers(0, args.size, size=2))
            cv2.line(image, point0, point1, color, int(rng.integers(1, 4)), cv2.LINE_AA)
        for _ in range(15):
            center = tuple(int(value) for value in rng.integers(0, args.size, size=2))
            cv2.circle(
                image,
                center,
                int(rng.integers(3, 20)),
                tuple(int(value) for value in rng.integers(60, 256, size=3)),
                int(rng.choice([-1, 1, 2])),
                cv2.LINE_AA,
            )
        cv2.putText(
            image,
            f"CIR-{index:03d}",
            (8, args.size - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(args.output / f"{index:04d}.png"), image)
    print(f"Wrote {args.count} smoke images to {args.output}")


if __name__ == "__main__":
    main()

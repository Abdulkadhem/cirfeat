#!/usr/bin/env python
"""Run a reproducible HPatches pilot or full corruption evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import torch

from cirfeat.corruptions import COMPOUND_CORRUPTIONS, SINGLE_CORRUPTIONS
from cirfeat.evaluation import evaluate_hpatches
from cirfeat.extractors import AKAZEExtractor, ORBExtractor, SIFTExtractor, XFeatExtractor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["sift", "akaze", "orb", "xfeat"],
        default=["xfeat"],
    )
    parser.add_argument(
        "--profile",
        choices=["smoke", "gate", "full_gate", "noise_curve", "pilot", "full"],
        default="pilot",
    )
    parser.add_argument("--hpatches-root", type=Path, default=Path("data/hpatches"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--top-k", type=int, default=2048)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--max-edge", type=int, default=1200)
    parser.add_argument("--inference-batch-size", type=int, default=8)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=0)
    args = parser.parse_args()
    if args.cpu_threads > 0:
        cv2.setNumThreads(args.cpu_threads)
        torch.set_num_threads(args.cpu_threads)

    if args.profile == "smoke":
        corruptions = ("gaussian_noise", "jpeg")
        severities = (3,)
        max_sequences = 2
    elif args.profile == "gate":
        corruptions = SINGLE_CORRUPTIONS
        severities = (5,)
        max_sequences = 10
    elif args.profile == "full_gate":
        corruptions = SINGLE_CORRUPTIONS
        severities = (5,)
        max_sequences = None
    elif args.profile == "noise_curve":
        corruptions = ("gaussian_noise", "poisson_noise")
        severities = (1, 2, 3, 4, 5)
        max_sequences = None
    elif args.profile == "pilot":
        corruptions = SINGLE_CORRUPTIONS
        severities = (3, 5)
        max_sequences = 20
    else:
        corruptions = SINGLE_CORRUPTIONS + COMPOUND_CORRUPTIONS
        severities = (1, 2, 3, 4, 5)
        max_sequences = None

    summaries = []
    for method in args.methods:
        if method == "sift":
            extractor = SIFTExtractor(top_k=args.top_k)
        elif method == "akaze":
            extractor = AKAZEExtractor(top_k=args.top_k)
        elif method == "orb":
            extractor = ORBExtractor(top_k=args.top_k)
        else:
            extractor = XFeatExtractor(
                top_k=args.top_k,
                device=args.device,
                checkpoint=args.checkpoint,
                inference_batch_size=args.inference_batch_size,
            )
        output = args.output_root / f"{extractor.name}_{args.profile}.csv"
        summaries.append(
            evaluate_hpatches(
                extractor,
                hpatches_root=args.hpatches_root,
                output_csv=output,
                corruptions=corruptions,
                severities=severities,
                seed=args.seed,
                max_sequences=max_sequences,
                max_edge=args.max_edge,
                num_shards=args.num_shards,
                shard_index=args.shard_index,
            )
        )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

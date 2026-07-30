"""Unified sparse-feature extraction and mutual matching wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from .models import load_cirfeat_checkpoint
from .vendor import default_xfeat_weights, enable_xfeat_imports

enable_xfeat_imports()
from modules.xfeat import XFeat


@dataclass
class Features:
    keypoints: np.ndarray
    descriptors: np.ndarray
    scores: np.ndarray
    elapsed_ms: float


class FeatureExtractor:
    name: str

    def extract(self, image: np.ndarray) -> Features:
        raise NotImplementedError

    def extract_many(self, images: list[np.ndarray]) -> list[Features]:
        return [self.extract(image) for image in images]


class SIFTExtractor(FeatureExtractor):
    name = "sift"

    def __init__(self, top_k: int = 2048) -> None:
        self.top_k = top_k
        self.model = cv2.SIFT_create(nfeatures=top_k)

    def extract(self, image: np.ndarray) -> Features:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        start = perf_counter()
        keypoints, descriptors = self.model.detectAndCompute(gray, None)
        elapsed = (perf_counter() - start) * 1000.0
        if not keypoints or descriptors is None:
            return Features(
                np.empty((0, 2), np.float32),
                np.empty((0, 128), np.float32),
                np.empty((0,), np.float32),
                elapsed,
            )
        order = np.argsort([-point.response for point in keypoints])[: self.top_k]
        points = np.asarray([keypoints[index].pt for index in order], dtype=np.float32)
        scores = np.asarray([keypoints[index].response for index in order], dtype=np.float32)
        return Features(points, descriptors[order].astype(np.float32), scores, elapsed)


class AKAZEExtractor(FeatureExtractor):
    name = "akaze"

    def __init__(self, top_k: int = 2048) -> None:
        self.top_k = top_k
        self.model = cv2.AKAZE_create()

    def extract(self, image: np.ndarray) -> Features:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        start = perf_counter()
        keypoints, descriptors = self.model.detectAndCompute(gray, None)
        elapsed = (perf_counter() - start) * 1000.0
        if not keypoints or descriptors is None:
            return Features(
                np.empty((0, 2), np.float32),
                np.empty((0, 61), np.float32),
                np.empty((0,), np.float32),
                elapsed,
            )
        order = np.argsort([-point.response for point in keypoints])[: self.top_k]
        points = np.asarray([keypoints[index].pt for index in order], dtype=np.float32)
        scores = np.asarray([keypoints[index].response for index in order], dtype=np.float32)
        return Features(points, descriptors[order].astype(np.float32), scores, elapsed)


class ORBExtractor(FeatureExtractor):
    name = "orb"

    def __init__(self, top_k: int = 2048) -> None:
        self.top_k = top_k
        self.model = cv2.ORB_create(nfeatures=top_k)

    def extract(self, image: np.ndarray) -> Features:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        start = perf_counter()
        keypoints, descriptors = self.model.detectAndCompute(gray, None)
        elapsed = (perf_counter() - start) * 1000.0
        if not keypoints or descriptors is None:
            return Features(
                np.empty((0, 2), np.float32),
                np.empty((0, 32), np.float32),
                np.empty((0,), np.float32),
                elapsed,
            )
        order = np.argsort([-point.response for point in keypoints])[: self.top_k]
        points = np.asarray([keypoints[index].pt for index in order], dtype=np.float32)
        scores = np.asarray([keypoints[index].response for index in order], dtype=np.float32)
        return Features(points, descriptors[order].astype(np.float32), scores, elapsed)


class XFeatExtractor(FeatureExtractor):
    name = "xfeat"

    def __init__(
        self,
        *,
        top_k: int = 2048,
        device: str | None = None,
        checkpoint: str | Path | None = None,
        adapter_width: int | None = None,
        inference_batch_size: int = 8,
    ) -> None:
        self.top_k = top_k
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.inference_batch_size = inference_batch_size
        if checkpoint:
            adapted = load_cirfeat_checkpoint(
                checkpoint, adapter_width=adapter_width, device=self.device
            )
            self.model = XFeat(weights=None, top_k=top_k)
            self.model.net = adapted
            self.name = f"cirfeat_{adapted.variant}"
        else:
            self.model = XFeat(weights=str(default_xfeat_weights()), top_k=top_k)
        self.model.dev = self.device
        self.model.net = self.model.net.to(self.device).eval()

    def extract(self, image: np.ndarray) -> Features:
        return self.extract_many([image])[0]

    def extract_many(self, images: list[np.ndarray]) -> list[Features]:
        if not images:
            return []
        outputs: list[Features] = []
        for start_index in range(0, len(images), self.inference_batch_size):
            batch_images = images[start_index : start_index + self.inference_batch_size]
            shapes = {image.shape for image in batch_images}
            if len(shapes) != 1:
                outputs.extend(super().extract_many(batch_images))
                continue
            outputs.extend(self._extract_equal_shape_batch(batch_images))
        return outputs

    def _extract_equal_shape_batch(self, images: list[np.ndarray]) -> list[Features]:
        rgb_images = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]
        tensor = (
            torch.stack(
                [torch.from_numpy(rgb.copy()).permute(2, 0, 1) for rgb in rgb_images]
            ).float()
            / 255.0
        )
        tensor = tensor.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        batch_output = self.model.detectAndCompute(tensor, top_k=self.top_k)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = (perf_counter() - start) * 1000.0
        elapsed_per_image = elapsed / len(images)
        return [
            Features(
                output["keypoints"].detach().cpu().numpy().astype(np.float32),
                output["descriptors"].detach().cpu().numpy().astype(np.float32),
                output["scores"].detach().cpu().numpy().astype(np.float32),
                elapsed_per_image,
            )
            for output in batch_output
        ]


def mutual_match(features0: Features, features1: Features) -> tuple[np.ndarray, np.ndarray]:
    if not len(features0.descriptors) or not len(features1.descriptors):
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    descriptors0 = features0.descriptors.astype(np.float32)
    descriptors1 = features1.descriptors.astype(np.float32)
    descriptors0 /= np.maximum(np.linalg.norm(descriptors0, axis=1, keepdims=True), 1e-12)
    descriptors1 /= np.maximum(np.linalg.norm(descriptors1, axis=1, keepdims=True), 1e-12)
    matches = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(descriptors0, descriptors1)
    matches = sorted(matches, key=lambda match: match.distance)
    points0 = np.asarray([features0.keypoints[match.queryIdx] for match in matches], np.float32)
    points1 = np.asarray([features1.keypoints[match.trainIdx] for match in matches], np.float32)
    return points0, points1

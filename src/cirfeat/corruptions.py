"""Deterministic image corruptions with versioned severity definitions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import cv2
import numpy as np

CORRUPTION_VERSION = "1.1"
SINGLE_CORRUPTIONS = (
    "gaussian_noise",
    "motion_blur",
    "jpeg",
    "downsample",
    "low_light",
    "defocus_blur",
    "poisson_noise",
    "contrast_reduction",
    "brightness_reduction",
    "color_desaturation",
)
COMPOUND_CORRUPTIONS = (
    "downsample+jpeg",
    "low_light+gaussian_noise",
    "motion_blur+jpeg",
    "downsample+motion_blur+gaussian_noise",
    "low_light+motion_blur+jpeg",
)
ALL_CORRUPTIONS = SINGLE_CORRUPTIONS + COMPOUND_CORRUPTIONS


@dataclass(frozen=True)
class CorruptionMetadata:
    name: str
    severity: int
    seed: int
    version: str = CORRUPTION_VERSION

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def _validate(image: np.ndarray, severity: int) -> np.ndarray:
    if severity not in {1, 2, 3, 4, 5}:
        raise ValueError(f"Severity must be in [1, 5], got {severity}")
    if image.ndim not in {2, 3} or image.dtype != np.uint8:
        raise ValueError("Expected uint8 HxW or HxWxC image")
    return image


def gaussian_noise(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    sigmas = (4.0, 8.0, 16.0, 28.0, 40.0)
    noise = rng.normal(0.0, sigmas[severity - 1], size=image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def motion_blur(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    kernels = (3, 5, 9, 13, 17)
    size = kernels[severity - 1]
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0
    angle = float(rng.uniform(-75.0, 75.0))
    rotation = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (size, size))
    kernel /= max(float(kernel.sum()), 1e-8)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT101)


def jpeg(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    del rng
    qualities = (90, 70, 50, 30, 10)
    ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), qualities[severity - 1]]
    )
    if not ok:
        raise RuntimeError("OpenCV failed to JPEG-encode an image")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if decoded.ndim == 2 and image.ndim == 3:
        decoded = decoded[..., None]
    return decoded


def downsample(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    del rng
    scales = (0.90, 0.75, 0.50, 0.33, 0.25)
    scale = scales[severity - 1]
    height, width = image.shape[:2]
    small = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def low_light(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    del rng
    gammas = (1.2, 1.5, 1.9, 2.4, 3.0)
    gains = (0.92, 0.82, 0.70, 0.58, 0.45)
    normalized = image.astype(np.float32) / 255.0
    dark = gains[severity - 1] * np.power(normalized, gammas[severity - 1])
    return np.clip(dark * 255.0, 0, 255).astype(np.uint8)


def defocus_blur(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    del rng
    kernel_sizes = (3, 5, 7, 11, 15)
    sigmas = (0.6, 1.0, 1.5, 2.2, 3.0)
    size = kernel_sizes[severity - 1]
    return cv2.GaussianBlur(
        image,
        (size, size),
        sigmaX=sigmas[severity - 1],
        sigmaY=sigmas[severity - 1],
        borderType=cv2.BORDER_REFLECT101,
    )


def poisson_noise(image: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    peak_levels = (120.0, 80.0, 40.0, 20.0, 10.0)
    normalized = image.astype(np.float32) / 255.0
    peak = peak_levels[severity - 1]
    noisy = rng.poisson(normalized * peak).astype(np.float32) / peak
    return np.clip(noisy * 255.0, 0, 255).astype(np.uint8)


def contrast_reduction(
    image: np.ndarray, severity: int, rng: np.random.Generator
) -> np.ndarray:
    del rng
    factors = (0.85, 0.70, 0.55, 0.40, 0.25)
    values = image.astype(np.float32)
    mean = values.mean(axis=(0, 1), keepdims=True)
    output = mean + factors[severity - 1] * (values - mean)
    return np.clip(output, 0, 255).astype(np.uint8)


def brightness_reduction(
    image: np.ndarray, severity: int, rng: np.random.Generator
) -> np.ndarray:
    del rng
    gains = (0.85, 0.70, 0.55, 0.40, 0.25)
    return np.clip(image.astype(np.float32) * gains[severity - 1], 0, 255).astype(np.uint8)


def color_desaturation(
    image: np.ndarray, severity: int, rng: np.random.Generator
) -> np.ndarray:
    del rng
    color_weights = (0.80, 0.60, 0.40, 0.20, 0.0)
    if image.ndim == 2 or image.shape[2] == 1:
        return image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[..., None]
    weight = color_weights[severity - 1]
    output = weight * image.astype(np.float32) + (1.0 - weight) * gray.astype(np.float32)
    return np.clip(output, 0, 255).astype(np.uint8)


_SINGLE: dict[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]] = {
    "gaussian_noise": gaussian_noise,
    "motion_blur": motion_blur,
    "jpeg": jpeg,
    "downsample": downsample,
    "low_light": low_light,
    "defocus_blur": defocus_blur,
    "poisson_noise": poisson_noise,
    "contrast_reduction": contrast_reduction,
    "brightness_reduction": brightness_reduction,
    "color_desaturation": color_desaturation,
}


def apply_corruption(
    image: np.ndarray,
    name: str,
    severity: int,
    *,
    seed: int,
) -> tuple[np.ndarray, CorruptionMetadata]:
    """Apply one named corruption without changing image geometry."""
    _validate(image, severity)
    if name == "clean":
        return image.copy(), CorruptionMetadata(name=name, severity=0, seed=seed)
    if name not in ALL_CORRUPTIONS:
        raise ValueError(f"Unknown corruption {name!r}; choices: {ALL_CORRUPTIONS}")
    rng = np.random.default_rng(seed)
    output = image.copy()
    for component in name.split("+"):
        output = _SINGLE[component](output, severity, rng)
    if output.shape != image.shape:
        raise AssertionError(f"Corruption changed geometry: {image.shape} -> {output.shape}")
    return output, CorruptionMetadata(name=name, severity=severity, seed=seed)

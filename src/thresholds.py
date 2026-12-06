"""Automatic global threshold pairs for bright-foreground uint8 images.

Threshold estimation and mask construction are deliberately independent.
No dataset, reference labels, morphology or area filtering is used here.
"""
from dataclasses import dataclass
from typing import Literal
import warnings

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_li, threshold_multiotsu, threshold_otsu


@dataclass(frozen=True)
class ThresholdSpec:
    experiment_id: str
    method: str
    parameters: tuple[tuple[str, float], ...] = ()


THRESHOLDS = (
    ThresholdSpec("TH-000", "otsu_control"),
    ThresholdSpec("TH-001", "multi_otsu"),
    ThresholdSpec("TH-002", "otsu_ratio", (("ratio", 0.35),)),
    ThresholdSpec("TH-003", "otsu_ratio", (("ratio", 0.50),)),
    ThresholdSpec("TH-004", "otsu_ratio", (("ratio", 0.75),)),
    ThresholdSpec("TH-005", "li_otsu"),
    ThresholdSpec("TH-006", "percentiles", (("low_q", 90.0), ("high_q", 98.0))),
    ThresholdSpec("TH-007", "background_statistics", (("low_k", 2.0), ("high_k", 4.0))),
    ThresholdSpec("TH-008", "nested_otsu"),
)


@dataclass(frozen=True)
class ThresholdPair:
    low: float
    high: float
    status: Literal["ok", "fallback", "constant"] = "ok"
    reason: str = ""


@dataclass(frozen=True)
class ThresholdMasks:
    background: np.ndarray
    weak: np.ndarray
    strong: np.ndarray
    low_mask: np.ndarray
    high_mask: np.ndarray
    hysteresis: np.ndarray


def validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a non-empty 2-D NumPy image.")
    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image.")


def estimate_thresholds(image: np.ndarray, spec: ThresholdSpec) -> ThresholdPair:
    """Estimate thresholds from this image only; report degenerate fallbacks."""
    validate_image(image)
    if spec not in THRESHOLDS:
        raise ValueError("Unknown threshold configuration.")
    minimum, maximum = float(image.min()), float(image.max())
    if minimum == maximum:
        return ThresholdPair(minimum, maximum, "constant", "no intensity contrast")
    otsu = float(threshold_otsu(image))
    p = dict(spec.parameters)
    method = spec.method
    reason = ""
    if method == "otsu_control":
        return ThresholdPair(otsu, otsu)
    if method == "multi_otsu":
        if np.unique(image).size < 3:
            low, high = minimum, otsu
            reason = "fewer than three unique intensities"
        else:
            low, high = map(float, threshold_multiotsu(image, classes=3))
    elif method == "otsu_ratio":
        high = otsu
        low = minimum + p["ratio"] * (high - minimum)
    elif method == "li_otsu":
        # Li may emit a divide-by-zero warning for a zero-valued class;
        # retain a finite estimate, and record a fallback if it is unusable.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="divide by zero encountered in log", category=RuntimeWarning)
            li = float(threshold_li(image))
        low, high = sorted((li, otsu))
    elif method == "percentiles":
        low, high = map(float, np.percentile(image, [p["low_q"], p["high_q"]]))
    elif method == "background_statistics":
        # This lower-intensity subset is only a background proxy.
        background = image[image <= otsu].astype(np.float64)
        mu, sd = float(background.mean()), float(background.std())
        low = mu + p["low_k"] * sd
        high = mu + p["high_k"] * sd
    elif method == "nested_otsu":
        subset = image[image <= otsu]
        low, high = float(threshold_otsu(subset)), otsu
    else:
        raise ValueError("Unknown method.")
    # Do not silently invent distinct estimates when the method degenerates.
    # Fallback uses the observed minimum and Otsu when possible, otherwise
    # the midpoint of the observed intensity range (including two-level input).
    if reason or not (np.isfinite(low) and np.isfinite(high) and minimum <= low < high < maximum):
        reason = reason or "invalid, coincident or seedless threshold pair"
        high = otsu if minimum < otsu < maximum else (minimum + maximum) / 2.0
        low = minimum
        return ThresholdPair(low, high, "fallback", reason)
    return ThresholdPair(float(low), float(high))


def build_masks(image: np.ndarray, pair: ThresholdPair, connectivity: int = 8) -> ThresholdMasks:
    """Partition intensities and retain low-mask components with strong seeds."""
    validate_image(image)
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    if not (0 <= pair.low <= pair.high <= 255):
        raise ValueError("Expected 0 <= low <= high <= 255.")
    low_mask = image > pair.low
    high_mask = image > pair.high
    weak = low_mask & ~high_mask
    structure = ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    labels, count = ndimage.label(low_mask, structure=structure)
    keep = np.zeros(count + 1, dtype=bool)
    keep[np.unique(labels[high_mask])] = True
    keep[0] = False
    return ThresholdMasks(~low_mask, weak, high_mask, low_mask, high_mask, keep[labels])


def synthetic_image() -> np.ndarray:
    image = np.full((128, 128), 3, dtype=np.uint8)
    image[16:48, 16:48] = 35  # halo attached to strong core
    image[24:40, 24:40] = 150
    image[75:99, 75:99] = 35  # isolated weak object
    return image


def main() -> None:
    image = synthetic_image()
    original = image.copy()
    print("=== THRESHOLD REGISTRY ===")
    print("Configurations:", len(THRESHOLDS))
    print("Single-threshold control: 1")
    print("Dual-threshold configurations: 8")
    assert len({s.experiment_id for s in THRESHOLDS}) == 9
    print("\n=== SYNTHETIC THRESHOLD RESULTS ===")
    for spec in THRESHOLDS:
        pair = estimate_thresholds(image, spec)
        masks = build_masks(image, pair)
        assert pair.low <= pair.high
        if spec.method != "otsu_control":
            assert pair.low < pair.high
        assert np.all(masks.high_mask <= masks.hysteresis)
        assert np.all(masks.hysteresis <= masks.low_mask)
        assert np.all(masks.background.astype(int) + masks.weak + masks.strong == 1)
        print(f"{spec.experiment_id} | {spec.method:22s} | low={pair.low:7.2f} | high={pair.high:7.2f} | status={pair.status} | PASS")
    # Known pair: isolated weak region is deliberately NOT kept by hysteresis.
    masks = build_masks(image, ThresholdPair(10, 80))
    assert masks.low_mask[80, 80] and not masks.hysteresis[80, 80]
    assert masks.hysteresis[18, 18] and masks.strong[30, 30]
    print("\nIndependent weak object: excluded by classical hysteresis — PASS")
    print("Connected weak halo: retained — PASS")
    print("Strong core: retained — PASS")
    for value in (0, 50, 255):
        constant = np.full((16, 16), value, dtype=np.uint8)
        for spec in THRESHOLDS:
            pair = estimate_thresholds(constant, spec)
            assert pair.status == "constant"
            assert not build_masks(constant, pair).low_mask.any()
    print("Constant image handling: PASS")
    two_level = np.zeros((16, 16), dtype=np.uint8)
    two_level[4:8, 4:8] = 100
    for spec in THRESHOLDS:
        pair = estimate_thresholds(two_level, spec)
        masks = build_masks(two_level, pair)
        assert masks.high_mask[5, 5] and not masks.low_mask[0, 0]
    print("Two-level image handling: PASS")
    diagonal = np.zeros((3, 3), dtype=np.uint8)
    diagonal[0, 0], diagonal[1, 1] = 150, 35
    assert build_masks(diagonal, ThresholdPair(10, 80), 8).hysteresis[1, 1]
    assert not build_masks(diagonal, ThresholdPair(10, 80), 4).hysteresis[1, 1]
    print("4/8 connectivity: PASS")
    np.testing.assert_array_equal(image, original)
    print("Original image preserved: PASS")
    print("Ground truth access: Not required")
    print("Threshold smoke tests: PASS")


if __name__ == "__main__":
    main()

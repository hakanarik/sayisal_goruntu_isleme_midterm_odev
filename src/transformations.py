
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class TransformationSpec:
    """Immutable image transformation configuration."""

    experiment_id: str
    method: str
    parameters: tuple = ()

    @property
    def foreground_bright(self) -> bool:
        return self.method != "negative"


TRANSFORMATIONS = (
    TransformationSpec(
        "TR-000", "identity"
    ),
    TransformationSpec(
        "TR-001", "negative"
    ),
    TransformationSpec(
        "TR-002", "gamma",
        (("gamma", 0.25),),
    ),
    TransformationSpec(
        "TR-003", "gamma",
        (("gamma", 0.50),),
    ),
    TransformationSpec(
        "TR-004", "gamma",
        (("gamma", 0.75),),
    ),
    TransformationSpec(
        "TR-005", "gamma",
        (("gamma", 2.00),),
    ),
    TransformationSpec(
        "TR-006", "log",
        (("k", 9.0),),
    ),
    TransformationSpec(
        "TR-007", "log",
        (("k", 255.0),),
    ),
    TransformationSpec(
        "TR-008", "contrast_stretch",
        (
            ("lower_percentile", 0.0),
            ("upper_percentile", 100.0),
        ),
    ),
    TransformationSpec(
        "TR-009", "contrast_stretch",
        (
            ("lower_percentile", 1.0),
            ("upper_percentile", 99.0),
        ),
    ),
    TransformationSpec(
        "TR-010", "histogram_equalization"
    ),
    TransformationSpec(
        "TR-011", "clahe",
        (
            ("clip_limit", 2.0),
            ("grid_size", 8),
        ),
    ),
    TransformationSpec(
        "TR-012", "clahe",
        (
            ("clip_limit", 4.0),
            ("grid_size", 8),
        ),
    ),
)


def validate_image(
    image: np.ndarray,
) -> None:
    """Validate an 8-bit grayscale image."""

    if not isinstance(image, np.ndarray):
        raise TypeError(
            "Expected a NumPy array."
        )

    if image.ndim != 2:
        raise ValueError(
            "Expected a grayscale image."
        )

    if image.size == 0:
        raise ValueError(
            "Image must not be empty."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Expected uint8 image."
        )


def normalize_image(
    image: np.ndarray,
) -> np.ndarray:
    """Convert uint8 intensities to [0, 1]."""

    return image.astype(np.float64) / 255.0


def to_uint8(
    normalized: np.ndarray,
) -> np.ndarray:
    """Convert normalized intensities to uint8."""

    return np.rint(
        np.clip(normalized, 0.0, 1.0) * 255.0
    ).astype(np.uint8)


def identity(
    image: np.ndarray,
) -> np.ndarray:
    validate_image(image)

    return image.copy()


def negative(
    image: np.ndarray,
) -> np.ndarray:
    validate_image(image)

    return 255 - image


def gamma_transform(
    image: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Apply normalized power-law transformation."""

    validate_image(image)

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(
            "Gamma must be finite and positive."
        )

    normalized = normalize_image(image)

    transformed = np.power(
        normalized,
        gamma,
    )

    return to_uint8(transformed)


def log_transform(
    image: np.ndarray,
    k: float,
) -> np.ndarray:
    """Apply normalized logarithmic transformation."""

    validate_image(image)

    if not np.isfinite(k) or k <= 0:
        raise ValueError(
            "Log parameter k must be "
            "finite and positive."
        )

    normalized = normalize_image(image)

    transformed = (
        np.log1p(k * normalized)
        / np.log1p(k)
    )

    return to_uint8(transformed)


def contrast_stretch(
    image: np.ndarray,
    lower_percentile: float,
    upper_percentile: float,
) -> np.ndarray:
    """Stretch a selected intensity interval."""

    validate_image(image)

    if not (
        0 <= lower_percentile
        < upper_percentile <= 100
    ):
        raise ValueError(
            "Invalid percentile interval."
        )

    lower, upper = np.percentile(
        image,
        [
            lower_percentile,
            upper_percentile,
        ],
    )

    if upper <= lower:
        return image.copy()

    transformed = (
        image.astype(np.float64) - lower
    ) / (upper - lower)

    return to_uint8(transformed)


def histogram_equalization(
    image: np.ndarray,
) -> np.ndarray:
    """Apply global histogram equalization."""

    validate_image(image)

    if image.min() == image.max():
        return image.copy()

    return cv2.equalizeHist(image)


def clahe_transform(
    image: np.ndarray,
    clip_limit: float,
    grid_size: int,
) -> np.ndarray:
    """Apply local contrast enhancement."""

    validate_image(image)

    if (
        not np.isfinite(clip_limit)
        or clip_limit <= 0
    ):
        raise ValueError(
            "Clip limit must be finite "
            "and positive."
        )

    if (
        not isinstance(grid_size, int)
        or isinstance(grid_size, bool)
        or grid_size <= 0
    ):
        raise ValueError(
            "Grid size must be a positive integer."
        )

    if image.min() == image.max():
        return image.copy()

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(grid_size, grid_size),
    )

    return clahe.apply(image)


TRANSFORMATION_FUNCTIONS = {
    "identity": identity,
    "negative": negative,
    "gamma": gamma_transform,
    "log": log_transform,
    "contrast_stretch": contrast_stretch,
    "histogram_equalization": histogram_equalization,
    "clahe": clahe_transform,
}


def apply_transformation(
    image: np.ndarray,
    spec: TransformationSpec,
) -> np.ndarray:
    """Apply a registered transformation."""

    if spec.method not in TRANSFORMATION_FUNCTIONS:
        raise ValueError(
            f"Unknown transformation: {spec.method}"
        )

    function = TRANSFORMATION_FUNCTIONS[
        spec.method
    ]

    transformed = function(
        image,
        **dict(spec.parameters),
    )

    if transformed.shape != image.shape:
        raise RuntimeError(
            "Transformation changed image dimensions."
        )

    if transformed.dtype != np.uint8:
        raise RuntimeError(
            "Transformation returned invalid dtype."
        )

    return transformed


def main():
    """Run transformation smoke tests on synthetic data."""

    image = np.tile(
        np.arange(256, dtype=np.uint8),
        (256, 1),
    )

    original = image.copy()

    print("=== TRANSFORMATION REGISTRY ===")
    print(
        "Registered configurations:",
        len(TRANSFORMATIONS),
    )

    print("\n=== SYNTHETIC IMAGE ===")
    print("Shape:", image.shape)
    print("Dtype:", image.dtype)
    print("Minimum:", image.min())
    print("Maximum:", image.max())
    print(f"Mean: {image.mean():.4f}")

    print("\n=== TRANSFORMATION RESULTS ===")

    for spec in TRANSFORMATIONS:

        transformed = apply_transformation(
            image,
            spec,
        )

        np.testing.assert_array_equal(
            image,
            original,
        )

        polarity = (
            "bright"
            if spec.foreground_bright
            else "dark"
        )

        print(
            f"{spec.experiment_id} | "
            f"{spec.method:<24} | "
            f"min={transformed.min():3d} | "
            f"max={transformed.max():3d} | "
            f"mean={transformed.mean():8.4f} | "
            f"foreground={polarity} | "
            "PASS"
        )

    print("\n=== SUMMARY ===")
    print(
        "Processed configurations:",
        len(TRANSFORMATIONS),
    )
    print("Original image preserved: PASS")
    print("Image dimensions preserved: PASS")
    print("Image dtype preserved: PASS")
    print("Transformation smoke tests: PASS")


if __name__ == "__main__":
    main()

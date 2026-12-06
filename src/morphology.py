"""Binary morphology controls; no image files, references or data access.

Fixed radii are experimental controls, not the final adaptive policy.
All operations return independent boolean arrays and preserve the input.
Foreground is True, the exterior is background. Composite operations
are evaluated on a padded domain before cropping to avoid edge artifacts.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class MorphologySpec:
    experiment_id: str
    method: str
    radius: int = 0


MORPHOLOGIES = (
    MorphologySpec("MO-000", "identity"),
    *(MorphologySpec(f"MO-{i:03d}", method, radius)
      for i, (method, radius) in enumerate(
          ((method, radius) for method in ("erosion", "dilation", "opening", "closing")
           for radius in (1, 2, 4)), start=1)),
    MorphologySpec("MO-013", "hole_filling"),
    MorphologySpec("MO-014", "opening_closing", 2),
    MorphologySpec("MO-015", "closing_opening", 2),
)


def validate_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.size == 0:
        raise ValueError("Expected a non-empty 2-D NumPy mask.")
    if mask.dtype != np.bool_:
        raise ValueError("Expected a boolean mask.")


def disk_kernel(radius: int) -> np.ndarray:
    """Euclidean disk of radius r pixels, centered in a (2r+1) square."""
    if isinstance(radius, (bool, np.bool_)) or not isinstance(radius, Integral) or radius < 1:
        raise ValueError("Radius must be a positive integer.")
    r = int(radius)
    y, x = np.ogrid[-r:r+1, -r:r+1]
    return x*x + y*y <= r*r


def _run(mask: np.ndarray, radius: int, operations: tuple[str, ...]) -> np.ndarray:
    validate_mask(mask)
    kernel = disk_kernel(radius)
    # Padding covers the maximum reach of the entire operation sequence.
    pad = int(radius) * len(operations)
    result = np.pad(mask, pad, mode="constant", constant_values=False)
    for op in operations:
        if op == "erosion":
            result = ndi.binary_erosion(result, structure=kernel, border_value=0)
        elif op == "dilation":
            result = ndi.binary_dilation(result, structure=kernel, border_value=0)
        else:
            raise ValueError(f"Unknown primitive: {op}")
    return result[pad:-pad, pad:-pad].copy()


def erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return _run(mask, radius, ("erosion",))


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return _run(mask, radius, ("dilation",))


def opening(mask: np.ndarray, radius: int) -> np.ndarray:
    return _run(mask, radius, ("erosion", "dilation"))


def closing(mask: np.ndarray, radius: int) -> np.ndarray:
    return _run(mask, radius, ("dilation", "erosion"))


def fill_holes(mask: np.ndarray, foreground_connectivity: int = 8) -> np.ndarray:
    """Fill all enclosed background regions, using complementary connectivity."""
    validate_mask(mask)
    if foreground_connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    background_structure = ndi.generate_binary_structure(2, 1 if foreground_connectivity == 8 else 2)
    return ndi.binary_fill_holes(mask, structure=background_structure)


def apply_morphology(mask: np.ndarray, spec: MorphologySpec, connectivity: int = 8) -> np.ndarray:
    validate_mask(mask)
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    if spec not in MORPHOLOGIES:
        raise ValueError("Unknown morphology configuration.")
    if spec.method == "identity":
        return mask.copy()
    if spec.method == "hole_filling":
        return fill_holes(mask, connectivity)
    operations = {
        "erosion": ("erosion",),
        "dilation": ("dilation",),
        "opening": ("erosion", "dilation"),
        "closing": ("dilation", "erosion"),
        "opening_closing": ("erosion", "dilation", "dilation", "erosion"),
        "closing_opening": ("dilation", "erosion", "erosion", "dilation"),
    }
    return _run(mask, spec.radius, operations[spec.method])


def component_count(mask: np.ndarray, connectivity: int = 8) -> int:
    validate_mask(mask)
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    return int(ndi.label(mask, structure=ndi.generate_binary_structure(2, 2 if connectivity == 8 else 1))[1])


def synthetic_mask() -> np.ndarray:
    y, x = np.ogrid[:128, :128]
    mask = ((y-35)**2 + (x-35)**2 <= 18**2) | ((y-80)**2 + (x-80)**2 <= 15**2)
    mask[(y-35)**2 + (x-35)**2 <= 5**2] = False
    mask[10, 100] = True
    mask[115, 15] = True
    mask[0:14, 55:69] = True  # border-touching object
    return mask


def main() -> None:
    mask = synthetic_mask()
    original = mask.copy()
    print("=== MORPHOLOGY REGISTRY ===")
    print("Configurations:", len(MORPHOLOGIES))
    print("Fixed radii: 1, 2, 4 pixels (experimental controls)")
    print("Foreground connectivity: 8")
    print("Background connectivity for hole filling: 4")
    assert len({s.experiment_id for s in MORPHOLOGIES}) == 16
    print("\n=== SYNTHETIC MASK ===")
    print("Shape:", mask.shape)
    print("Foreground pixels:", int(mask.sum()))
    print("Components:", component_count(mask))
    print("\n=== MORPHOLOGY RESULTS ===")
    for spec in MORPHOLOGIES:
        result = apply_morphology(mask, spec)
        assert result.shape == mask.shape and result.dtype == np.bool_
        assert not np.shares_memory(result, mask)
        assert np.array_equal(mask, original)
        print(f"{spec.experiment_id} | {spec.method:17s} | r={spec.radius} | pixels={result.sum():5d} | components={component_count(result):3d} | PASS")
    for r in (1, 2, 4):
        assert np.all(erode(mask, r) <= mask)
        assert np.all(mask <= dilate(mask, r))
        assert np.all(opening(mask, r) <= mask)
        assert np.all(mask <= closing(mask, r))
        assert np.array_equal(opening(opening(mask, r), r), opening(mask, r))
        # Closing idempotence checked on an object with adequate boundary margin.
        interior = np.pad(mask, 16)
        assert np.array_equal(closing(closing(interior, r), r), closing(interior, r))
    print("\nMorphological inclusion and idempotence checks: PASS")
    assert not opening(mask, 1)[10, 100]
    assert opening(mask, 1)[35, 48]
    print("Isolated noise removal: PASS")
    filled = fill_holes(mask)
    assert filled[35, 35] and not filled[0, 0] and np.all(mask <= filled)
    assert np.array_equal(fill_holes(filled), filled)
    print("Hole filling and exterior preservation: PASS")
    border = np.zeros((32, 32), dtype=bool); border[:10, 5:20] = True
    assert np.all(border <= closing(border, 4))
    print("Border-touching foreground preservation by closing: PASS")
    for spec in MORPHOLOGIES:
        assert not apply_morphology(np.zeros((16, 16), dtype=bool), spec).any()
    print("Empty foreground: PASS")
    print("Original mask preserved: PASS")
    print("Ground truth access: Not required")
    print("Morphology smoke tests: PASS")


if __name__ == "__main__":
    main()

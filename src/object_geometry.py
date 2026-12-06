"""Reference-free geometry and provisional robust object-scale estimation.

All coordinates and lengths are in pixels. The scale is a hypothesis derived
from a predicted mask, not a ground-truth measurement or a final filter.
"""
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
import pandas as pd
from skimage.measure import label, regionprops

try:
    from .morphology import validate_mask
except ImportError:  # standalone smoke test when distributed with morphology.py
    from morphology import validate_mask


GEOMETRY_COLUMNS = (
    'label', 'area_px', 'perimeter_px', 'equivalent_diameter_px',
    'equivalent_radius_px', 'circularity', 'solidity', 'extent',
    'eccentricity', 'major_axis_px', 'minor_axis_px', 'aspect_ratio',
    'centroid_y', 'centroid_x', 'border_touching',
)


@dataclass(frozen=True)
class ScaleEstimate:
    status: str
    reason: str
    component_count: int
    eligible_count: int
    support_count: int
    anchor_labels: tuple[int, ...] = ()
    area_px: float | None = None
    radius_px: float | None = None
    log_area_mad: float | None = None
    cluster_score_ratio: float | None = None


@dataclass(frozen=True)
class AdaptiveParameters:
    radii_px: tuple[int, ...]
    minimum_area_px: int
    large_object_review_area_px: int


def measure_components(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, pd.DataFrame]:
    """Label the mask and measure every object, including border objects."""
    validate_mask(mask)
    if connectivity not in (4, 8):
        raise ValueError('Connectivity must be 4 or 8.')
    labels = label(mask, connectivity=2 if connectivity == 8 else 1)
    h, w = mask.shape
    rows = []
    for p in regionprops(labels):
        area = int(p.area)
        perimeter = float(p.perimeter_crofton)
        radius = math.sqrt(area / math.pi)
        major, minor = float(p.axis_major_length), float(p.axis_minor_length)
        y0, x0, y1, x1 = p.bbox
        rows.append((int(p.label), area, perimeter, 2 * radius, radius,
                     4 * math.pi * area / perimeter**2 if perimeter > 0 else 0.,
                     float(p.solidity), float(p.extent), float(p.eccentricity),
                     major, minor, major / minor if minor > 0 else math.inf,
                     float(p.centroid[0]), float(p.centroid[1]),
                     y0 == 0 or x0 == 0 or y1 == h or x1 == w))
    return labels, pd.DataFrame(rows, columns=GEOMETRY_COLUMNS)


def estimate_object_scale(mask: np.ndarray, connectivity: int = 8) -> ScaleEstimate:
    """Find a coherent population of compact interior objects in log-area space.

    Fixed dimensionless gates are exploratory controls. Nine pixels is a
    measurement reliability floor, not a biological minimum size. At least three
    anchors are required. No image or mask is modified. If there are two
    competitive disjoint scale populations, abstain rather than guess.
    """
    _, table = measure_components(mask, connectivity)
    n = len(table)
    if not n:
        return ScaleEstimate('unavailable', 'empty_foreground', 0, 0, 0)
    eligible = table.loc[
        (~table.border_touching) & (table.area_px >= 9) &
        (table.solidity >= .65) & (table.extent >= .35) &
        (table.aspect_ratio <= 3.)
    ].sort_values(['area_px', 'label'], kind='stable')
    m = len(eligible)
    if m < 3:
        return ScaleEstimate('unavailable', 'insufficient_compact_interior_objects', n, m, 0)
    areas = eligible.area_px.to_numpy(dtype=float)
    ids = eligible.label.to_numpy(dtype=int)
    logs = np.log(areas)
    # Each window contains objects within a factor of 2.5 in area.
    # sqrt(area) support reduces the influence of small fragments compared
    # with count-only voting, without weighting by full object area.
    right = np.searchsorted(logs, logs + math.log(2.5) + 1e-12, side='right')
    prefix = np.r_[0., np.cumsum(np.sqrt(areas))]
    windows = [(float(prefix[j] - prefix[i]), i, int(j))
               for i, j in enumerate(right) if j-i >= 3]
    if not windows:
        return ScaleEstimate('unavailable', 'no_coherent_scale_cluster', n, m, 0)
    score, lo, hi = max(windows, key=lambda v: (v[0], v[2]-v[1], -v[1]))
    alternative = max((s for s, a, b in windows if b <= lo or a >= hi), default=0.)
    ratio = alternative / score
    if ratio >= .8:
        return ScaleEstimate('ambiguous', 'competing_scale_clusters', n, m, hi-lo,
                             cluster_score_ratio=ratio)
    chosen = logs[lo:hi]
    median = float(np.median(chosen))
    mad = float(np.median(np.abs(chosen-median)))
    # A narrow tolerance floor handles identical/quantized areas (MAD=0).
    keep = np.abs(chosen-median) <= max(3*1.4826*mad, math.log(1.15)) + 1e-12
    anchors = chosen[keep]
    anchor_ids = tuple(sorted(int(x) for x in ids[lo:hi][keep]))
    if len(anchors) < 3:
        return ScaleEstimate('unavailable', 'insufficient_robust_anchors', n, m, len(anchors),
                             cluster_score_ratio=ratio)
    median = float(np.median(anchors))
    area = math.exp(median)
    mad = float(np.median(np.abs(anchors-median)))
    return ScaleEstimate('ok', 'coherent_compact_population', n, m, len(anchors),
                         anchor_ids, area, math.sqrt(area/math.pi), mad, ratio)


def propose_parameters(estimate: ScaleEstimate) -> AdaptiveParameters | None:
    """Exploratory policies; do not silently fall back to fixed cell sizes.

    A large-object threshold is a review/split flag, never automatic deletion.
    Radius proposals are integer-rounded fractions of the estimated radius.
    """
    if estimate.status != 'ok':
        return None
    area, radius = estimate.area_px, estimate.radius_px
    if area is None or radius is None or not (math.isfinite(area) and math.isfinite(radius) and area > 0 and radius > 0):
        raise ValueError('Invalid successful scale estimate.')
    radii = tuple(sorted({max(1, math.floor(radius*f+.5)) for f in (.05, .10, .20)}))
    return AdaptiveParameters(radii, max(1, math.ceil(.15*area)), math.ceil(3*area))


def synthetic_scale_mask() -> np.ndarray:
    y, x = np.ogrid[:256, :256]
    mask = np.zeros((256, 256), dtype=bool)
    for cy, cx, r in [(40,40,14),(40,100,15),(40,160,16),(100,40,15),
                      (100,100,14),(100,160,16)]:
        mask |= (y-cy)**2 + (x-cx)**2 <= r*r
    mask |= (y-190)**2 + (x-180)**2 <= 32**2  # large outlier
    mask |= (y-0)**2 + (x-120)**2 <= 15**2  # partial border object
    for cy, cx in [(10,10),(15,80),(140,30),(155,80),(220,20),(245,100)]:
        mask[cy,cx] = True
    return mask


def main() -> None:
    mask = synthetic_scale_mask()
    original = mask.copy()
    labels, table = measure_components(mask)
    estimate = estimate_object_scale(mask)
    params = propose_parameters(estimate)
    print('=== OBJECT GEOMETRY ===')
    print(table[['label','area_px','equivalent_radius_px','solidity','border_touching']].to_string(index=False, float_format=lambda v:f'{v:.4f}'))
    print('\n=== ROBUST OBJECT SCALE ===')
    print(estimate)
    print('\n=== PROVISIONAL ADAPTIVE PARAMETERS ===')
    print(params)
    assert estimate.status == 'ok' and estimate.support_count == 6
    assert 14 <= estimate.radius_px <= 16
    assert np.array_equal(mask, original) and np.array_equal(labels > 0, mask)
    assert not table.loc[table.label.isin(estimate.anchor_labels), 'border_touching'].any()
    assert int(table.area_px.sum()) == int(mask.sum())
    scaled = np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)
    scale2 = estimate_object_scale(scaled)
    assert scale2.status == 'ok' and math.isclose(scale2.radius_px, 2*estimate.radius_px, rel_tol=.01)
    assert propose_parameters(estimate_object_scale(np.zeros((32,32), bool))) is None
    small = np.zeros((32,32), bool); small[5:10,5:10] = True
    assert propose_parameters(estimate_object_scale(small)) is None
    # Two disjoint populations with similar sqrt(area) weighted support.
    ambiguous = np.zeros((256,256), bool)
    y,x = np.ogrid[:256,:256]
    for cy,cx in [(25,25),(25,65),(25,105),(65,25),(65,65),(65,105)]:
        ambiguous |= (y-cy)**2+(x-cx)**2 <= 8**2
    for cy,cx in [(160,40),(160,105),(160,170)]:
        ambiguous |= (y-cy)**2+(x-cx)**2 <= 16**2
    assert estimate_object_scale(ambiguous).status == 'ambiguous'
    diagonal = np.eye(2, dtype=bool)
    assert len(measure_components(diagonal,4)[1]) == 2
    assert len(measure_components(diagonal,8)[1]) == 1
    print('\nScale recovery with noise and outliers: PASS')
    print('Scale equivariance (2x): PASS')
    print('Border objects excluded only from scale anchors: PASS')
    print('Empty / insufficient / ambiguous scale abstention: PASS')
    print('4/8 connectivity: PASS')
    print('Original mask preserved: PASS')
    print('Ground truth access: Not required')
    print('Object geometry smoke tests: PASS')


if __name__ == '__main__':
    main()

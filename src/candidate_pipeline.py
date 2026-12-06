"""Commit 11 step 2: reference-free execution of four frozen candidates.

No dataset access, CSV reads, timing, evaluation or parameter search in the
prediction function. Registry verification is a separate pre-run operation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi

from .candidate_registry import BASE, CANDIDATES

REGISTRY_SHA256 = '6ad2c2b38bc696bfd2a47b4521c0847bc24196a91487dfcd562a39f460456d70'
STRUCTURE = ndi.generate_binary_structure(2, 2)


@dataclass(frozen=True)
class Prediction:
    candidate_id: str
    labels: np.ndarray
    cell_count: int
    diagnostics: dict
    fallbacks: tuple[str, ...]


def configuration(candidate_id):
    for c in CANDIDATES:
        if c['candidate_id'] == candidate_id:
            return {**BASE, **{k: v for k, v in c.items() if k != 'expected'}}
    raise ValueError(f'Unknown frozen candidate: {candidate_id!r}')


def verify_registry(path):
    """Verify the frozen bytes and executable configuration, outside timing."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != REGISTRY_SHA256:
        raise ValueError('Frozen registry SHA-256 mismatch.')
    registry = json.loads(payload)
    expected = [configuration(c['candidate_id']) for c in CANDIDATES]
    actual = [{k: v for k, v in c.items() if k != 'development_metrics'}
              for c in registry['candidates']]
    if actual != expected:
        raise ValueError('Executable candidate registry mismatch.')
    return registry


def validate_raw(raw):
    if (not isinstance(raw, np.ndarray) or raw.ndim != 2
            or raw.dtype != np.uint8 or not raw.size):
        raise ValueError('Expected nonempty 2-D uint8 image.')


def _check_mask(mask, shape):
    if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != shape:
        raise ValueError('Expected a boolean mask with the image shape.')


def _policy(registry, ident):
    result = [p for p in registry if p.experiment_id == ident]
    if len(result) != 1:
        raise ValueError(f'Missing or duplicate policy: {ident}')
    return result[0]


def _stage_result(stage, mask, name, allow_abstention, fallbacks):
    status = stage.info.get(name + '_status')
    if stage.mask is None:
        if status != 'abstained' or not allow_abstention:
            raise RuntimeError(f'Unexpected {name} abstention: {stage.info}')
        fallbacks.append(name + ':scale_abstention')
        return mask.copy()
    if status != 'applied':
        raise RuntimeError(f'Unexpected {name} status: {status}')
    _check_mask(stage.mask, mask.shape)
    if np.any(stage.mask & ~mask):
        raise AssertionError(f'{name} unexpectedly added foreground.')
    return stage.mask


def postprocess(raw, recovery_mask, candidate_id):
    """Run the exact existing postprocessing policies; no references.

    This boundary also enables synthetic tests of fallback and label handling.
    No identity-policy preprocessing is executed for disabled WS/AR stages.
    """
    from .morphology_geometry_experiment import morph, geom
    from .object_geometry import estimate_object_scale, measure_components
    from .adaptive_watershed import POLICIES as WS, split_instances
    from .annular_recovery import POLICIES as AR, prepare as annular_prepare, recover as annular_recover

    c = configuration(candidate_id)
    validate_raw(raw)
    _check_mask(recovery_mask, raw.shape)
    original = raw.copy()
    recovery = recovery_mask.copy()
    fallbacks = []
    info = {'recovery_pixels': int(recovery.sum())}
    m = morph(recovery, c['morphology_id'], estimate_object_scale(recovery))
    mask = _stage_result(m, recovery, 'morphology', c['morphology_id'].startswith('MA-'), fallbacks)
    info['morphology'] = dict(m.info)
    info['morphology_pixels'] = int(mask.sum())
    if c['geometry_id'] != 'GF-000':
        g = geom(mask, c['geometry_id'], measure_components(mask), estimate_object_scale(mask))
        mask = _stage_result(g, mask, 'geometry', True, fallbacks)
        info['geometry'] = dict(g.info)
    else:
        info['geometry'] = {'geometry_status': 'not_requested'}
    info['geometry_pixels'] = int(mask.sum())
    if c['watershed_id'] == 'WS-000':
        labels, _ = ndi.label(mask, structure=STRUCTURE)
        info['watershed'] = {'scale_status': 'not_required', 'accepted_splits': 0, 'added_pixels': 0}
    else:
        labels, _, meta = split_instances(mask, recovery, _policy(WS, c['watershed_id']))
        info['watershed'] = dict(meta)
        if meta['scale_status'] != 'ok':
            fallbacks.append('watershed:' + str(meta['scale_status']))
    if c['annular_id'] != 'AR-000':
        before = labels.copy()
        labels, _, meta = annular_recover(annular_prepare(raw, labels), _policy(AR, c['annular_id']))
        info['annular'] = dict(meta)
        if meta['response_status'] != 'ok':
            fallbacks.append('annular:' + str(meta['response_status']))
        if not np.array_equal(labels[before > 0], before[before > 0]):
            raise AssertionError('Annular recovery changed existing instance IDs.')
    else:
        info['annular'] = {'response_status': 'not_requested', 'accepted_objects': 0, 'added_pixels': 0}
    if (labels.shape != raw.shape or labels.dtype.kind not in 'iu' or np.any(labels < 0)
            or int(labels.max()) > np.iinfo(np.int32).max):
        raise AssertionError('Invalid final instance map.')
    labels = labels.astype(np.int32, copy=False)
    count = int(np.unique(labels[labels > 0]).size)
    info['final_foreground_pixels'] = int(np.count_nonzero(labels))
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(recovery_mask, recovery)
    return Prediction(candidate_id, labels, count, info, tuple(fallbacks))


def predict_candidate(raw, candidate_id):
    """One full, uncached execution from raw image to instance map and count."""
    from .dual_threshold_grid import prepare
    from .thresholds import THRESHOLDS, estimate_thresholds, build_masks
    from .weak_cell_recovery import recover

    c = configuration(candidate_id)
    validate_raw(raw)
    original = raw.copy()
    chain = SimpleNamespace(transformation_id=c['transformation_id'], filter_id=c['filter_id'],
                            order=c['preprocessing_order'])
    image = prepare(raw, chain, {})
    pair = estimate_thresholds(image, _policy(THRESHOLDS, c['threshold_id']))
    masks = build_masks(image, pair, connectivity=c['connectivity'])
    variants, _, meta = recover(raw, masks)
    result = postprocess(raw, variants[c['mask_policy']], candidate_id)
    info = {'threshold': {'low': pair.low, 'high': pair.high, 'status': pair.status,
                          'reason': pair.reason}, 'weak_recovery': dict(meta), **result.diagnostics}
    np.testing.assert_array_equal(raw, original)
    return Prediction(result.candidate_id, result.labels, result.cell_count, info, result.fallbacks)


def smoke(full=False):
    from .object_geometry import synthetic_scale_mask
    mask = synthetic_scale_mask()
    raw = np.where(mask, 90, 3).astype(np.uint8)
    original = raw.copy()
    empty = np.zeros_like(mask)
    blank = np.zeros_like(raw)
    # All four real postprocessing paths; no substitutes for missing algorithms.
    for c in CANDIDATES:
        ident = c['candidate_id']
        a = postprocess(raw, mask, ident)
        b = postprocess(raw, mask, ident)
        np.testing.assert_array_equal(a.labels, b.labels)
        assert a.cell_count == np.unique(a.labels[a.labels > 0]).size
        assert a.labels.dtype == np.int32 and a.labels.shape == raw.shape
        z = postprocess(blank, empty, ident)
        assert z.cell_count == 0 and not z.labels.any()
        if ident == 'CP-001':
            assert 'morphology:scale_abstention' in z.fallbacks
        else:
            assert 'geometry:scale_abstention' in z.fallbacks
        if ident in ('CP-003', 'CP-004'):
            assert any(s.startswith('watershed:') for s in z.fallbacks)
        if ident == 'CP-004':
            assert any(s.startswith('annular:') for s in z.fallbacks)
        print(f'{ident}: postprocessing / deterministic labels / empty-mask fallback PASS')
    np.testing.assert_array_equal(raw, original)
    try:
        configuration('CP-999')
    except ValueError:
        pass
    else:
        raise AssertionError('Unknown candidate accepted.')
    print('Postprocessing smoke: PASS')
    if full:
        for c in CANDIDATES:
            ident = c['candidate_id']
            a = predict_candidate(raw, ident)
            b = predict_candidate(raw, ident)
            np.testing.assert_array_equal(a.labels, b.labels)
            assert a.cell_count == b.cell_count and a.fallbacks == b.fallbacks
            print(f'{ident}: full raw-image pipeline PASS | count={a.cell_count} | fallbacks={a.fallbacks}')
        print('Full candidate smoke: PASS')
    print('Dataset access: None | Reference access: None | CSV outputs: None')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--smoke', action='store_true')
    modes.add_argument('--postprocess-smoke', action='store_true')
    args = parser.parse_args()
    verify_registry(Path(__file__).resolve().parents[1] / 'candidate_registry.json')
    print('Frozen candidate registry: PASS')
    smoke(full=args.smoke)


if __name__ == '__main__':
    main()

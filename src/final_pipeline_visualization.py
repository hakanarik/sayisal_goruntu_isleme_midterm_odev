"""Development-only visualization of the frozen CP-004 execution.

Capture actual intermediate returns in a synchronous, single-threaded call.
No frozen source edits, parameter search, validation/test raw images or TRA reads.
The LOW mask is a diagnostic branch, not a sequential pipeline stage.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

from .candidate_registry import read_rows, require
from .candidate_development_replay import label_digest
from .candidate_validation_predictions import sha

FRAME = 11
CANDIDATE = 'CP-004'
FREEZE = 'a516c43'
STAGES = ('RAW', 'NLM', 'LOG', 'LOW', 'HIGH', 'HYSTERESIS', 'RECOVERY',
          'MORPHOLOGY', 'GEOMETRY', 'WATERSHED', 'ANNULAR')
BINARY = STAGES[3:9]
INSTANCE = STAGES[9:]
EXPECTED_LABEL = '4843d24c9fa52899ab19efdf8e76a5acb48f9d79a7548329bbdeb2fc94f34fb7'
FIGURE = 'outputs/figures/final_pipeline/t011_final_pipeline_stages.png'


def one(rows, **keys):
    matches = [r for r in rows if all(r.get(k) == str(v) for k, v in keys.items())]
    require(len(matches) == 1, f'Missing/duplicate historical row: {keys}')
    return matches[0]


def verified_history(root):
    """Check committed algorithm/input bytes before any raw image access."""
    import hashlib
    from .test_prediction_generation import verify_frozen, git
    root = Path(root).resolve()
    verify_frozen(root)
    paths = ['outputs/dataset_inventory.csv', 'outputs/candidate_development_replay_results.csv',
             'outputs/pipeline_error_trace_stages.csv', 'outputs/adaptive_watershed_results.csv',
             'outputs/annular_recovery_results.csv']
    for name in paths:
        require(sha(root/name) == hashlib.sha256(git(root, 'show', FREEZE+':'+name)).hexdigest(),
                f'Historical evidence changed: {name}')
    inv, replay, stages, ws, ar = [read_rows(root/p) for p in paths]
    scope = dict(sequence='01', frame=FRAME, data_group='development', seed=31426)
    history = one(replay, **scope, candidate_id=CANDIDATE)
    require(history['label_sha256'] == EXPECTED_LABEL and history['historical_match'] == 'True'
            and not history['fallbacks'], 'Unexpected historical CP-004 result')
    return dict(inventory=one(inv, sequence='01', frame=FRAME, filename='t011.tif'),
                replay=history, masks={k: one(stages, **scope, stage=k) for k in BINARY},
                watershed=one(ws, **scope, watershed_id='WS-007'),
                annular=one(ar, **scope, annular_id='AR-012'))


def trace(raw):
    """Capture snapshots from the original predictor; wrappers return original values.

    This observer is synchronous and not intended for concurrent predictor calls.
    All patches are restored on exit, including on exception.
    """
    from . import candidate_pipeline as cp
    from . import dual_threshold_grid as grid
    from . import thresholds, weak_cell_recovery as weak
    from . import morphology_geometry_experiment as mg
    from . import adaptive_watershed as ws, annular_recovery as ar
    cp.validate_raw(raw)
    original = raw.copy()
    c = cp.configuration(CANDIDATE)
    snapshots = {'RAW': original}
    calls = []

    def capture(key, array):
        require(key not in snapshots, f'Duplicate stage: {key}')
        require(isinstance(array, np.ndarray) and array.shape == raw.shape, f'Invalid stage: {key}')
        snapshots[key] = array.copy()

    def observe(stack, module, name, after):
        fn = getattr(module, name)
        def wrapper(*args, **kwargs):
            value = fn(*args, **kwargs)
            calls.append(name)
            after(value, args, kwargs)
            return value
        stack.enter_context(patch.object(module, name, wrapper))

    def pre(value, args, kwargs):
        capture('NLM', args[2][c['filter_id']])
        capture('LOG', value)

    def masks(value, args, kwargs):
        for key, name in [('LOW', 'low_mask'), ('HIGH', 'high_mask'), ('HYSTERESIS', 'hysteresis')]:
            capture(key, getattr(value, name))

    with ExitStack() as stack:
        observe(stack, grid, 'prepare', pre)
        observe(stack, thresholds, 'build_masks', masks)
        observe(stack, weak, 'recover', lambda v, a, k: capture('RECOVERY', v[0][c['mask_policy']]))
        observe(stack, mg, 'morph', lambda v, a, k: capture('MORPHOLOGY', v.mask))
        observe(stack, mg, 'geom', lambda v, a, k: capture('GEOMETRY', v.mask))
        observe(stack, ws, 'split_instances', lambda v, a, k: capture('WATERSHED', v[0]))
        observe(stack, ar, 'recover', lambda v, a, k: capture('ANNULAR', v[0]))
        prediction = cp.predict_candidate(raw, CANDIDATE)
    require(calls == ['prepare', 'build_masks', 'recover', 'morph', 'geom', 'split_instances', 'recover'],
            f'Unexpected execution order: {calls}')
    require(tuple(snapshots) == STAGES, 'Unexpected stage coverage')
    require(all(snapshots[k].dtype == np.uint8 for k in STAGES[:3]), 'Intensity dtype mismatch')
    require(all(snapshots[k].dtype == bool for k in BINARY), 'Binary mask dtype mismatch')
    require(all(snapshots[k].dtype.kind in 'iu' and not np.any(snapshots[k] < 0) for k in INSTANCE),
            'Invalid instance labels')
    np.testing.assert_array_equal(snapshots['ANNULAR'], prediction.labels)
    np.testing.assert_array_equal(raw, original)
    require(not prediction.fallbacks, f'Unexpected historical replay fallback: {prediction.fallbacks}')
    return snapshots, prediction


def stage_rows(snapshots):
    rows = []
    for stage in STAGES:
        a = snapshots[stage]
        if stage in STAGES[:3]:
            rows.append(dict(stage=stage, foreground_pixels=None, objects=None, representation='uint8 intensity'))
        elif stage in BINARY:
            count = ndi.label(a, structure=np.ones((3, 3), bool))[1]
            rows.append(dict(stage=stage, foreground_pixels=int(a.sum()), objects=int(count), representation='8-connected components'))
        else:
            rows.append(dict(stage=stage, foreground_pixels=int(np.count_nonzero(a)),
                             objects=int(np.unique(a[a>0]).size), representation='instance IDs'))
    return rows


def verify_trace(snapshots, prediction, history):
    rows = stage_rows(snapshots)
    lookup = {r['stage']: r for r in rows}
    h = history['replay']
    for k in BINARY:
        old = history['masks'][k]
        require(lookup[k]['foreground_pixels'] == int(old['foreground_pixels'])
                and lookup[k]['objects'] == int(old['predicted_count']), f'Historical mask mismatch: {k}')
    for k, prior, old, meta, added_key in (
        ('WATERSHED', 'GEOMETRY', history['watershed'], prediction.diagnostics['watershed'], 'accepted_splits'),
        ('ANNULAR', 'WATERSHED', history['annular'], prediction.diagnostics['annular'], 'accepted_objects')):
        require(lookup[k]['objects'] == int(old['predicted_count'])
                and lookup[k]['foreground_pixels'] - lookup[prior]['foreground_pixels'] == int(old['added_pixels'])
                and int(meta['added_pixels']) == int(old['added_pixels'])
                and int(meta[added_key]) == int(old[added_key]), f'Historical instance stage mismatch: {k}')
    require(label_digest(prediction.labels) == h['label_sha256'] == EXPECTED_LABEL,
            'Historical final label digest mismatch')
    require(prediction.cell_count == lookup['ANNULAR']['objects'] == int(h['predicted_count'])
            and lookup['ANNULAR']['foreground_pixels'] == int(h['foreground_pixels']), 'Historical final count mismatch')
    return rows


def run(root):
    """Read only sequence 01/t011.tif after source and evidence checks."""
    root = Path(root).resolve()
    history = verified_history(root)
    from .dataset import load_image
    path = root/'data'/'Fluo-N2DH-GOWT1'/'01'/'t011.tif'
    require(path.resolve() == path and path.is_file(), 'Development image missing or redirected')
    require(sha(path) == history['inventory']['sha256'], 'Development image digest mismatch')
    raw = load_image(path)
    require(raw.shape == (1024, 1024) and raw.dtype == np.uint8, 'Unexpected development image')
    snapshots, prediction = trace(raw)
    rows = verify_trace(snapshots, prediction, history)
    return snapshots, prediction, rows


def figure(snapshots, prediction, rows):
    """Figure for private academic delivery, not a Git-tracked dataset image."""
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap
    from skimage.segmentation import find_boundaries
    fig = Figure(figsize=(14, 10.8), layout='constrained')
    axes = fig.subplots(3, 4).ravel()
    lookup = {r['stage']: r for r in rows}
    names = ['Ham görüntü', 'NLM (h=12)', 'Log (k=255)', 'Düşük eşik (tanısal dal)',
             'Yüksek eşik', 'Hysteresis', 'Weak Recovery (WR-002)', 'Erozyon (MO-003)',
             'Geometrik filtre (GF-005)', 'Watershed (WS-007)', 'Annular Recovery (AR-012)']
    rng = np.random.default_rng(31426)
    colors = np.vstack([[0, 0, 0], rng.uniform(.3, 1., (int(max(snapshots[k].max() for k in INSTANCE)), 3))])
    cmap = ListedColormap(colors)
    pair = prediction.diagnostics['threshold']
    for ax, key, name in zip(axes, STAGES, names):
        a = snapshots[key]
        if key in INSTANCE:
            ax.imshow(a, cmap=cmap, vmin=0, vmax=len(colors)-1, interpolation='nearest')
        else:
            ax.imshow(a, cmap='gray', vmin=0, vmax=255 if key in STAGES[:3] else 1, interpolation='nearest')
        r = lookup[key]
        detail = '' if r['objects'] is None else f"\n{r['objects']} nesne | {r['foreground_pixels']:,} px"
        if key in ('LOW', 'HIGH'):
            detail += f" | T={pair[key.lower()]:g}"
        ax.set_title(name + detail, fontsize=10)
        ax.axis('off')
    ax = axes[-1]
    raw = snapshots['RAW']
    rgb = np.repeat(raw[..., None], 3, axis=2)
    boundary = find_boundaries(prediction.labels, mode='inner', background=0)
    rgb[ndi.binary_dilation(boundary, iterations=1)] = [0, 255, 110]
    added = (snapshots['ANNULAR']>0) & (snapshots['WATERSHED']==0)
    rgb[ndi.binary_dilation(boundary & added, iterations=1)] = [255, 170, 0]
    ax.imshow(rgb, interpolation='nearest')
    ax.set_title('Nihai sınırlar (yeşil)\nAnnular ekleri (turuncu)', fontsize=10)
    ax.axis('off')
    fig.suptitle('CP-004 | Sequence 01 — t011 | Development örneği\n'
                 'Düşük eşik ayrı tanısal dal; son iki aşama instance ID sayımıdır.', fontsize=15)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.check_only:
        verified_history(root)
        print('Frozen source and historical evidence: PASS | Raw/TRA reads: 0 | Writes: 0')
        return
    snapshots, prediction, rows = run(root)
    for r in rows:
        print(f"{r['stage']}: objects={r['objects']} | foreground_pixels={r['foreground_pixels']}")
    print('Historical label SHA-256:', label_digest(prediction.labels))
    print(f'CP-004 stage trace: PASS | count={prediction.cell_count} | fallbacks={prediction.fallbacks}')
    if not args.preflight:
        import subprocess
        target = root/FIGURE
        require(subprocess.run(['git','-C',str(root),'check-ignore','-q',FIGURE]).returncode == 0,
                'Figure path must be Git-ignored')
        target.parent.mkdir(parents=True, exist_ok=True)
        fig = figure(snapshots, prediction, rows)
        fig.savefig(target, dpi=160)
        print('Private figure:', FIGURE)
    print('Development raw images: 1 | TRA reads: 0 | Validation/test raw images: 0 | Frozen outputs unchanged')


if __name__ == '__main__':
    main()

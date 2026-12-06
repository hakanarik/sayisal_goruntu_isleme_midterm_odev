"""Commit 11 step 3: frozen development replay; no validation or test access."""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from .candidate_registry import (BASE, CANDIDATES, DEV, SEED, integer, metrics,
                                 read_rows, require, select, verify_selection, build_registry)
from .candidate_pipeline import verify_registry, predict_candidate
from .adaptive_watershed import evaluate_instances

IDS = tuple(c['candidate_id'] for c in CANDIDATES)
INT_FIELDS = ('reference_count', 'predicted_count', 'marker_tp', 'marker_fp',
              'marker_fn', 'no_overlap_references', 'error', 'absolute_error')
FLOAT_FIELDS = ('marker_f1', 'mean_reference_coverage_pct')


def historical_records(output):
    """Select exactly 40 historical rows and check the registered metrics."""
    morphology = read_rows(output / 'morphology_geometry_results.csv')
    targeted = read_rows(output / 'targeted_correction_results.csv')
    history = {}
    for c in CANDIDATES:
        cid = c['candidate_id']
        if cid in ('CP-001', 'CP-002'):
            rows = select(morphology, pilot_id=BASE['pilot_id'], preprocessing_id=BASE['preprocessing_id'],
                          threshold_id=BASE['threshold_id'], mask_policy=BASE['mask_policy'],
                          order=c['order'], morphology_id=c['morphology_id'], geometry_id=c['geometry_id'])
            require(all(r['pipeline_status'] == 'applied' for r in rows), f'{cid}: historical abstention')
        else:
            family, policy = ('watershed', 'WS-007') if cid == 'CP-003' else ('annular', 'AR-012')
            rows = select(targeted, family=family, policy_id=policy, role='research_candidate')
        m = metrics(rows)
        require((m['tp'], m['fp'], m['fn'], m['mae']) == c['expected'], f'{cid}: historical totals changed')
        for r in rows:
            key = (cid, integer(r['frame']))
            require(key not in history, f'Duplicate history: {key}')
            history[key] = r
    require(set(history) == {(cid, f) for cid in IDS for f in DEV}, 'Historical key coverage mismatch')
    return history


def compare_row(new, old):
    """Fail closed on any measurable discrepancy; never round integer counts."""
    key = (new['candidate_id'], new['frame'])
    for field in INT_FIELDS:
        require(integer(new[field]) == integer(old[field]),
                f'{key} {field}: actual={new[field]} expected={old[field]}')
    for field in FLOAT_FIELDS:
        require(math.isclose(float(new[field]), float(old[field]), rel_tol=0, abs_tol=1.1e-6),
                f'{key} {field}: actual={new[field]} expected={old[field]}')
    for field in ('foreground_pixels', 'squared_error'):
        if field in old and old[field] != '':
            require(integer(new[field]) == integer(old[field]), f'{key}: {field} mismatch')
    require(not new['fallbacks'], f'{key}: unexpected development fallback {new["fallbacks"]}')


def label_digest(labels):
    """Canonical shape + little-endian int32 bytes, independent of host byte order."""
    a = np.ascontiguousarray(labels, dtype='<i4')
    h = hashlib.sha256()
    h.update(np.asarray(a.shape, dtype='<i8').tobytes())
    h.update(a.tobytes())
    return h.hexdigest()


def score_prediction(prediction, reference, frame, cid, old):
    labels = prediction.labels
    require(prediction.candidate_id == cid, 'Prediction candidate mismatch')
    require(labels.dtype == np.int32 and labels.ndim == 2 and labels.shape == reference.shape,
            'Invalid label map')
    m, _ = evaluate_instances(labels, reference)
    require(prediction.cell_count == m['predicted_count'], 'Engine/evaluator count mismatch')
    error = int(m['predicted_count'] - m['reference_count'])
    row = dict(sequence='01', data_group='development', seed=SEED, frame=frame,
               filename=f't{frame:03d}.tif', candidate_id=cid, **m,
               error=error, absolute_error=abs(error), squared_error=error**2,
               foreground_pixels=int(np.count_nonzero(labels)),
               label_sha256=label_digest(labels), fallbacks=';'.join(prediction.fallbacks),
               historical_match=True)
    compare_row(row, old)
    return row


def summarize(rows, frames, registry):
    require(len(rows) == len(frames)*len(IDS), 'Incomplete replay')
    require({(r['candidate_id'], r['frame']) for r in rows} == {(c,f) for c in IDS for f in frames},
            'Replay key coverage mismatch')
    out = []
    for c in registry['candidates']:
        cid = c['candidate_id']
        group = [r for r in rows if r['candidate_id'] == cid]
        if tuple(frames) == DEV:
            m = metrics(group)
            for k, expected in c['development_metrics'].items():
                require(math.isclose(m[k], expected, rel_tol=0, abs_tol=1e-12), f'{cid}: aggregate {k} mismatch')
        else:
            n = len(group)
            tp,fp,fn = (sum(r[k] for r in group) for k in ('marker_tp','marker_fp','marker_fn'))
            m = dict(tp=tp, fp=fp, fn=fn, reference_total=tp+fn, predicted_total=tp+fp,
                     mae=sum(r['absolute_error'] for r in group)/n,
                     rmse=math.sqrt(sum(r['squared_error'] for r in group)/n),
                     marker_f1_micro=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.,
                     marker_f1_macro=sum(r['marker_f1'] for r in group)/n,
                     bias=sum(r['error'] for r in group)/n,
                     exact_count_accuracy_pct=100*sum(r['error']==0 for r in group)/n)
        out.append(dict(candidate_id=cid, images=len(group), **m,
                        historical_matches=len(group), fallback_images=sum(bool(r['fallbacks']) for r in group)))
    return out


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k: f'{v:.12f}' if isinstance(v, float) else v for k,v in r.items()})


def main(preflight=False, check_only=False):
    root = Path(__file__).resolve().parents[1]
    output = root / 'outputs'
    verify_selection(root / 'selected_frames.csv')
    registry = verify_registry(root / 'candidate_registry.json')
    require(build_registry(output) == registry, 'Historical registry reconstruction mismatch')
    history = historical_records(output)
    print('Frozen registry / selection / historical records (40/40): PASS', flush=True)
    if check_only:
        print('Check-only: PASS | Image/reference files read: 0 | CSV outputs: 0')
        return
    from .dataset import DATASET_PATH, load_image
    from .ground_truth import get_reference_path
    import tifffile
    frames = DEV[:1] if preflight else DEV
    predictions = {}
    # Phase 1: all selected development predictions, before any reference read.
    for frame in frames:
        raw = load_image(DATASET_PATH / '01' / f't{frame:03d}.tif')
        for cid in IDS:
            p = predict_candidate(raw, cid)
            require(not p.fallbacks, f'{cid}/{frame}: unexpected development fallback {p.fallbacks}')
            predictions[cid, frame] = p
        print(f't{frame:03d}.tif: 4 predictions generated', flush=True)
    # Phase 2: development references only; no prediction updates here.
    rows = []
    for frame in frames:
        reference = tifffile.imread(get_reference_path('01', frame, 'development'))
        for cid in IDS:
            rows.append(score_prediction(predictions.pop((cid, frame)), reference, frame, cid, history[cid, frame]))
        print(f't{frame:03d}.tif: 4 historical metric comparisons PASS', flush=True)
    summaries = summarize(rows, frames, registry)
    for s in summaries:
        print(f"{s['candidate_id']}: TP/FP/FN={s['tp']}/{s['fp']}/{s['fn']} | MAE={s['mae']:.6f} | RMSE={s['rmse']:.6f} | F1={s['marker_f1_micro']:.6f}")
    if not preflight:
        write_csv(output / 'candidate_development_replay_results.csv', rows)
        write_csv(output / 'candidate_development_replay_summary.csv', summaries)
    print(f'Development frames: {len(frames)} | Historical matches: {len(rows)}/{len(rows)} | Candidates: {len(summaries)}')
    print('Validation/test images processed: 0 | Validation/test references read: 0')
    print('Preflight: PASS (no CSV written)' if preflight else 'Candidate development replay: PASS | CSV outputs: 2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--preflight', action='store_true')
    modes.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    main(args.preflight, args.check_only)

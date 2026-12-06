"""Commit 08 / step 5A: full preprocessing x threshold development grid.

Only HYSTERESIS is evaluated (TH-000 is the single-threshold control).
TH-000 preserves the historical OpenCV Otsu control; TH-001..008
retain their original threshold estimator.
No ground truth is used in candidate generation. All masks for a frame are
packed before its TRA reference is opened. No validation/test access.
"""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from src.thresholds import THRESHOLDS, ThresholdPair, estimate_thresholds, build_masks
from src.threshold_visualization import (
    PREPROCESSING, PreprocessingSpec, SELECTION_SHA256, preprocess,
)
from src.threshold_mask_experiment import CONTROL_IDS, evaluate_mask, summarize

KEY = ['frame', 'preprocessing_id', 'threshold_id']
CONTROL_FIELDS = ('predicted_count', 'foreground_pixels', 'reference_count',
                  'no_overlap_references', 'single_overlap_references',
                  'multiple_overlap_references', 'components_below_10px')


def validate_registry(registry):
    expected = set()
    for t in range(13):
        for f in range(16):
            tid, fid = f'TR-{t:03d}', f'FL-{f:03d}'
            for order in (('CONTROL',) if t == 0 or f == 0 else ('TF', 'FT')):
                expected.add((f'MX-{tid}-{fid}-{order}', tid, fid, order))
    cols = ['experiment_id', 'transformation_id', 'filter_id', 'order']
    if len(registry) != 388 or registry.duplicated('experiment_id').any() or set(registry[cols].itertuples(index=False, name=None)) != expected:
        raise ValueError('Preprocessing registry does not match Commit 07.')
    return registry.sort_values('experiment_id').reset_index(drop=True)


def operations(row):
    t, f = row.transformation_id, row.filter_id
    return tuple(x for x in ((f, t) if row.order == 'FT' else (t, f))
                 if x not in ('TR-000', 'FL-000'))


def prepare(raw, row, cache):
    ops = operations(row)
    # Reuse only first-stage outputs; do not retain hundreds of full images.
    if len(ops) == 2:
        if ops[0] not in cache:
            cache[ops[0]] = preprocess(raw, PreprocessingSpec('temporary', '', (ops[0],)))
        image = preprocess(cache[ops[0]], PreprocessingSpec('temporary', '', (ops[1],)))
    elif len(ops) == 1:
        if ops[0] not in cache:
            cache[ops[0]] = preprocess(raw, PreprocessingSpec('temporary', '', ops))
        image = cache[ops[0]]
    else:
        image = raw
    # Negative transformation produces dark cells. Normalize polarity after
    # the complete chain, as in the previous bright-oriented Otsu controls.
    return np.uint8(255) - image if row.transformation_id == 'TR-001' else image


def predict_pipeline(image):
    records = []
    for spec in THRESHOLDS:
        start = perf_counter()
        if spec.experiment_id == 'TH-000':
            # Historical Commit 07 control: preserve OpenCV Otsu exactly.
            # Keep the already evaluated dual-threshold methods unchanged.
            if int(image.min()) == int(image.max()):
                pair = estimate_thresholds(image, spec)
            else:
                threshold, _ = cv2.threshold(
                    image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
                )
                pair = ThresholdPair(float(threshold), float(threshold))
        else:
            pair = estimate_thresholds(image, spec)
        masks = build_masks(image, pair, connectivity=8)
        if np.any(masks.high_mask & ~masks.hysteresis) or np.any(masks.hysteresis & ~masks.low_mask):
            raise AssertionError('Mask nesting failed.')
        if spec.experiment_id == 'TH-000' and not np.array_equal(masks.hysteresis, masks.high_mask):
            raise AssertionError('Otsu control mismatch.')
        weak_count = int(masks.weak.sum())
        packed = np.packbits(masks.hysteresis, axis=None)
        records.append((dict(threshold_id=spec.experiment_id, method=spec.method,
            mask_policy='HYSTERESIS', low=pair.low, high=pair.high,
            status=pair.status, reason=pair.reason, weak_pixels=weak_count,
            weak_empty=weak_count == 0, effective_dual=spec.experiment_id != 'TH-000' and weak_count > 0,
            threshold_mask_time_ms=(perf_counter()-start)*1000), packed))
    return records


def compare_control(row, old, fields=CONTROL_FIELDS):
    for field in fields:
        if int(row[field]) != int(old[field]):
            raise ValueError(f'Control mismatch {row["frame"]}/{row["preprocessing_id"]}/{row["threshold_id"]}: {field}: {row[field]} != {old[field]}')
    if abs(float(row['mean_reference_coverage_pct'])-float(old['mean_reference_coverage_pct'])) > 1.1e-6:
        raise ValueError('Control coverage mismatch.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true', help='Only first development frame; no CSV output.')
    parser.add_argument('--preflight-frame', type=int, help='Select a specific development frame for preflight.')
    args = parser.parse_args()
    if args.preflight_frame is not None and not args.preflight:
        parser.error('--preflight-frame requires --preflight')
    from src.dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from src.selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection
    from src.ground_truth import get_reference_path
    import tifffile
    if sha256(SELECTION_PATH.read_bytes()).hexdigest() != SELECTION_SHA256:
        raise RuntimeError('Selection hash mismatch.')
    sel = pd.read_csv(SELECTION_PATH, dtype={'sequence':str,'block_id':str}, keep_default_na=False)
    validate_selection(sel, pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev = sel[sel.data_group.eq('development')].sort_values('frame')
    if len(dev)!=10 or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all():
        raise PermissionError('Development selection mismatch.')
    outputs = PROJECT_ROOT/'outputs'
    registry = validate_registry(pd.read_csv(outputs/'filter_order_registry.csv'))
    old = pd.read_csv(outputs/'filter_order_results.csv', dtype={'sequence':str})
    old8 = pd.read_csv(outputs/'threshold_mask_results.csv', dtype={'sequence':str})
    old8 = old8[old8.mask_policy.eq('HYSTERESIS')]
    for table, keys, expected in ((old, ['frame','experiment_id'], {(f,e) for f in dev.frame for e in registry.experiment_id}),
        (old8, ['frame','preprocessing_id','threshold_id'], {(f,p.experiment_id,t.experiment_id) for f in dev.frame for p in PREPROCESSING for t in THRESHOLDS})):
        if table.duplicated(keys).any() or set(table[keys].itertuples(index=False,name=None)) != expected or not table.sequence.eq('01').all() or not table.data_group.eq('development').all() or not table.seed.eq(31426).all():
            raise ValueError('Previous experiment records mismatch.')
    old = old.set_index(['frame','experiment_id']); old8 = old8.set_index(['frame','preprocessing_id','threshold_id'])
    reverse_controls = {v:k for k,v in CONTROL_IDS.items()}
    records = []; control7 = control8 = 0
    if args.preflight:
        if args.preflight_frame is None:
            dev = dev.head(1)
        else:
            dev = dev[dev.frame.eq(args.preflight_frame)]
            if len(dev) != 1:
                raise PermissionError('Preflight frame must be in the locked development selection.')
    for item in dev.itertuples(index=False):
        frame = int(item.frame)
        raw = load_image(DATASET_PATH/'01'/item.filename)
        original = raw.copy(); cache = {}; pending = []
        for i, row in enumerate(registry.itertuples(index=False),1):
            image = prepare(raw,row,cache)
            for meta, packed in predict_pipeline(image):
                ident = dict(sequence='01',frame=frame,filename=item.filename,data_group='development',seed=31426,
                    preprocessing_id=row.experiment_id,transformation_id=row.transformation_id,filter_id=row.filter_id,order=row.order)
                pending.append((ident | meta, packed))
            if i%50==0 or i==len(registry):
                print(f'{item.filename}: generated {i}/{len(registry)} preprocessing chains',flush=True)
        np.testing.assert_array_equal(raw,original)
        # Reference is accessed only after all candidates for the frame exist.
        ref = tifffile.imread(get_reference_path('01',frame,'development'))
        for row, packed in pending:
            mask = np.unpackbits(packed,count=raw.size).reshape(raw.shape).astype(bool)
            row.update(evaluate_mask(mask,ref))
            eid, tid = row['preprocessing_id'], row['threshold_id']
            if tid=='TH-000':
                prev = old.loc[(frame,eid)]
                if abs(row['high']-prev.threshold_bright)>1.1e-6:
                    raise ValueError(f'Otsu threshold mismatch: {frame}/{eid}: new={row["high"]}, previous={prev.threshold_bright}, new foreground={row["foreground_pixels"]}, previous foreground={prev.foreground_pixels}')
                compare_control(row,prev); control7+=1
            if eid in reverse_controls:
                prev=old8.loc[(frame,reverse_controls[eid],tid)]
                compare_control(row,prev,CONTROL_FIELDS+('marker_tp','marker_fp','marker_fn','components_overlapping_multiple_refs'))
                if abs(row['low']-prev.low)>1.1e-6 or abs(row['high']-prev.high)>1.1e-6 or row['status']!=prev.status:
                    raise ValueError('Step 3 threshold mismatch.')
                control8+=1
            records.append(row)
        del pending, cache
        print(f'{item.filename}: {len(registry)*len(THRESHOLDS)} evaluated — PASS',flush=True)
    results = pd.DataFrame(records)
    expected={(int(f),e,t.experiment_id) for f in dev.frame for e in registry.experiment_id for t in THRESHOLDS}
    if results.duplicated(KEY).any() or set(results[KEY].itertuples(index=False,name=None))!=expected:
        raise ValueError('Missing or duplicate grid records.')
    if not (results.marker_tp+results.marker_fp==results.predicted_count).all() or not (results.marker_tp+results.marker_fn==results.reference_count).all():
        raise AssertionError('Detection accounting mismatch.')
    if control7!=388*len(dev) or control8!=45*len(dev):
        raise AssertionError('Incomplete previous experiment controls.')
    summary=summarize(results).merge(registry[['experiment_id','transformation_id','filter_id','order']],left_on='preprocessing_id',right_on='experiment_id',validate='many_to_one').drop(columns='experiment_id')
    if len(summary)!=3492 or not summary.image_count.eq(len(dev)).all():
        raise AssertionError('Summary count mismatch.')
    print('\n=== BEST BY MARKER F1 (DEVELOPMENT ONLY) ===')
    print(summary.sort_values(['marker_f1_micro','mae','preprocessing_id','threshold_id'],ascending=[False,True,True,True])[['preprocessing_id','threshold_id','mae','marker_f1_micro','total_marker_tp','total_marker_fp','total_marker_fn']].head(15).to_string(index=False))
    if not args.preflight:
        for table,name in ((results,'dual_threshold_grid_results.csv'),(summary,'dual_threshold_grid_summary.csv')):
            path=outputs/name; tmp=path.with_suffix('.csv.tmp')
            table.to_csv(tmp,index=False,float_format='%.6f'); tmp.replace(path); print(path)
    print('\n=== SUMMARY ===')
    print(f'Development images: {len(dev)}\nPreprocessing configurations: 388\nThreshold configurations: 9\nEvaluations: {len(results)}\nSummary records: {len(summary)}\nCommit 07 controls: {control7}/{388*len(dev)}\nStep 3 controls: {control8}/{45*len(dev)}')
    print(f'Fallback records: {results.status.eq("fallback").sum()}\nValidation/test images processed: 0\nTest references read: 0\nWeak recovery: Not applied\nMorphology: None')
    print('Preflight: PASS (no CSV written)' if args.preflight else 'Dual threshold grid: PASS')


if __name__=='__main__':
    main()

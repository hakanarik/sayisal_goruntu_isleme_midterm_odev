"""Commit 11 step 1: pre-validation candidate registry and selection protocol.

Reads only CSV metadata and recorded development metrics. No image or TRA
file is read. Run from the project root via python -m src.candidate_registry.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SELECTION_SHA256 = '8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a'
SEED = 31426
DEV = (11, 12, 15, 43, 46, 53, 54, 55, 59, 61)
VAL = (21, 24, 31, 71, 90)
TEST = (8, 9, 10, 11, 12, 59, 60, 61, 62, 63, 71, 72, 73, 74, 75)
BASE = dict(pilot_id='MP-001', preprocessing_id='MX-TR-007-FL-015-FT',
            transformation_id='TR-007', filter_id='FL-015', preprocessing_order='FT',
            threshold_id='TH-004', mask_policy='WR-002', connectivity=8)
CANDIDATES = (
    dict(candidate_id='CP-001', order='M_ONLY', morphology_id='MA-003', geometry_id='GF-000',
         watershed_id='WS-000', annular_id='AR-000', complexity_rank=1,
         rationale='Lowest development MAE, simpler tied configuration', expected=(213, 12, 9, .7)),
    dict(candidate_id='CP-002', order='MG', morphology_id='MO-003', geometry_id='GF-005',
         watershed_id='WS-000', annular_id='AR-000', complexity_rank=2,
         rationale='Highest pre-Watershed development F1', expected=(213, 7, 9, 1.2)),
    dict(candidate_id='CP-003', order='MG', morphology_id='MO-003', geometry_id='GF-005',
         watershed_id='WS-007', annular_id='AR-000', complexity_rank=3,
         rationale='Highest fixed development F1', expected=(217, 7, 5, .8)),
    dict(candidate_id='CP-004', order='MG', morphology_id='MO-003', geometry_id='GF-005',
         watershed_id='WS-007', annular_id='AR-012', complexity_rank=4,
         rationale='Full development marker recall; geometric disk proposals', expected=(222, 15, 0, 1.5)),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def select(rows, **key):
    return [r for r in rows if all(r.get(k) == v for k,v in key.items())]


def integer(value):
    n = float(value)
    require(math.isfinite(n) and n.is_integer(), f'Non-integral value: {value!r}')
    return int(n)


def verify_selection(path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == SELECTION_SHA256, 'Selection SHA-256 mismatch')
    rows = read_rows(path)
    require(len(rows) == 30, 'Unexpected selection size')
    for group, sequence, frames in (('development','01',DEV), ('validation','01',VAL), ('test','02',TEST)):
        group_rows = select(rows, data_group=group)
        require(tuple(sorted(integer(r['frame']) for r in group_rows)) == frames, f'{group}: unexpected frames')
        require(all(r['sequence']==sequence and integer(r['seed'])==SEED and
                    r['filename']==f"t{integer(r['frame']):03d}.tif" for r in group_rows), f'{group}: invalid metadata')
    return True


def metrics(rows):
    require(len(rows)==len(DEV) and tuple(sorted(integer(r['frame']) for r in rows))==DEV,
            'Historical frame coverage or duplicate error')
    require(all(r['data_group']=='development' and r['sequence']=='01' and integer(r['seed'])==SEED
                for r in rows), 'Non-development historical record')
    tp=fp=fn=0; errors=[]; f1s=[]; denominator=0
    for r in rows:
        a,b,c=(integer(r[k]) for k in ('marker_tp','marker_fp','marker_fn'))
        n,m=integer(r['predicted_count']),integer(r['reference_count'])
        require(min(a,b,c)>=0 and a+b==n and a+c==m, 'Count/matching inconsistency')
        e=n-m
        require(integer(r['error'])==e and integer(r['absolute_error'])==abs(e), 'Count error mismatch')
        f1=2*a/(n+m) if n+m else 0.
        require(math.isclose(float(r['marker_f1']),f1,rel_tol=0,abs_tol=5.1e-7), 'Marker F1 mismatch')
        tp+=a;fp+=b;fn+=c;denominator+=m;errors.append(e);f1s.append(f1)
    require(denominator==222,'Development denominator mismatch')
    return dict(tp=tp, fp=fp, fn=fn, reference_total=denominator, predicted_total=tp+fp,
                mae=sum(map(abs,errors))/len(errors), rmse=math.sqrt(sum(e*e for e in errors)/len(errors)),
                marker_f1_micro=2*tp/(2*tp+fp+fn), marker_f1_macro=sum(f1s)/len(f1s),
                bias=sum(errors)/len(errors), exact_count_accuracy_pct=100*sum(e==0 for e in errors)/len(errors))


def verify_history(output):
    chain=select(read_rows(output/'filter_order_registry.csv'), experiment_id=BASE['preprocessing_id'])
    require(len(chain)==1 and all(chain[0][k]==v for k,v in dict(transformation_id='TR-007',
            filter_id='FL-015', order='FT', transformation_method='log', filter_method='non_local_means').items()),
            'Preprocessing registry mismatch')
    morphology=read_rows(output/'morphology_geometry_results.csv')
    targeted=read_rows(output/'targeted_correction_results.csv')
    records=[]
    ref_counts=None
    for c in CANDIDATES:
        if c['candidate_id'] in ('CP-001','CP-002'):
            rows=select(morphology, pilot_id=BASE['pilot_id'], preprocessing_id=BASE['preprocessing_id'],
                        threshold_id=BASE['threshold_id'], mask_policy=BASE['mask_policy'],
                        order=c['order'], morphology_id=c['morphology_id'], geometry_id=c['geometry_id'])
            require(all(r['pipeline_status']=='applied' for r in rows), 'Historical abstention')
        else:
            family,policy=('watershed','WS-007') if c['candidate_id']=='CP-003' else ('annular','AR-012')
            rows=select(targeted, family=family, policy_id=policy, role='research_candidate')
        m=metrics(rows)
        require((m['tp'],m['fp'],m['fn'],m['mae'])==c['expected'], f"Historical metrics mismatch: {c['candidate_id']}")
        counts={integer(r['frame']):integer(r['reference_count']) for r in rows}
        require(ref_counts is None or counts==ref_counts, 'Cross-candidate reference counts differ')
        ref_counts=counts
        records.append({**BASE,**{k:v for k,v in c.items() if k!='expected'},'development_metrics':m})
    return records


def build_registry(output):
    return dict(schema_version=1, source_commit='ab1d637', selection_sha256=SELECTION_SHA256, seed=SEED,
                development_frames=list(DEV), validation_frames=list(VAL), test_frames=list(TEST),
                candidates=verify_history(output),
                baseline=dict(method='Otsu + 8-connected components', change_allowed=False),
                selection_protocol=dict(primary='MAE', tie_breakers=['RMSE','mean_processing_ms_rounded_1_decimal',
                          'complexity_rank','candidate_id'],
                    supplemental=['marker_f1_micro','marker_f1_macro','precision','recall','bias','exact_count_accuracy_pct'],
                    exact_count_ranking='sum_absolute_errors then sum_squared_errors on same 5 frames',
                    timing=dict(repeats=3, warmup='one full run per candidate on a development frame',
                                scope='from loaded raw image to final instance map including instance labeling/count; no I/O, evaluation, plots or shared cached intermediates',
                                aggregate='arithmetic mean of all 15 runs per candidate', determinism='exact label equality across repetitions'),
                    adaptive_abstention='skip only the explicitly abstaining adaptive morphology or geometry stage, keep its input unchanged; log fallback; WS/AR use their existing identity fallback; unexpected exceptions abort, never replace with zero',
                    dev_replay_required=True, validation_predictions_before_references=True,
                    new_parameter_search=False, test_access_allowed=False,
                    scope_note='Same sequence, temporally separated validation frames; not independent biological samples. TRA marker matching is not full segmentation quality.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Validate selection and historical evidence; do not write')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    verify_selection(root/'selected_frames.csv')
    registry=build_registry(root/'outputs')
    target=root/'candidate_registry.json'
    payload=(json.dumps(registry,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode('utf-8')
    if target.exists():
        require(target.read_bytes()==payload,'Existing registry differs; refusing to overwrite')
    for c in registry['candidates']:
        m=c['development_metrics']
        print(f"{c['candidate_id']}: MAE={m['mae']:.2f} RMSE={m['rmse']:.6f} F1={m['marker_f1_micro']:.6f} TP/FP/FN={m['tp']}/{m['fp']}/{m['fn']}")
    if not args.check_only and not target.exists():
        with target.open('xb') as f: f.write(payload)
    print('Selection integrity: PASS | Historical development records: 40/40 | Candidates: 4')
    print('Image files read: 0 | Reference files read: 0 | Validation/test predictions: 0')
    print('Registry SHA-256:',hashlib.sha256(payload).hexdigest())
    print('Candidate registry: PASS |', 'check-only (no writes)' if args.check_only else str(target))


if __name__=='__main__':
    main()

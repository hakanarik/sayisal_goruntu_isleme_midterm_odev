"""Commit 11 step 6: freeze the winner of the pre-registered validation ranking.

Only stored CSVs, registry, provenance, prediction artifacts and source files
are read. No raw image, marker image, new prediction, or test access.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .candidate_registry import read_rows, integer, require, VAL, TEST, SEED
from .candidate_pipeline import verify_registry
from .candidate_validation_predictions import BUNDLE, PROVENANCE, sha, verify_development
from .candidate_validation_evaluation import (
    RESULTS, SUMMARY, PROVENANCE_SHA256, checked_bundle, summarize,
)

FINAL = 'final_pipeline.json'
# Independently evaluated stored maps; user-produced tables match these bytes.
EVALUATION_HASHES = {
    RESULTS: '6c35a94080a75a63f2e3a2044fe96b0949e0279fd0e020cc4cac40ab4c362df1',
    SUMMARY: '107430ccc932f55aebd1c35745b7d5ee82c009ef61c3ca1a84de327e10cc3095',
}
INT_FIELDS = ('seed','frame','reference_count','predicted_count','marker_tp','marker_fp','marker_fn',
              'no_overlap_references','error','absolute_error','squared_error','foreground_pixels',
              'timing_runs','elapsed_ns_total')
FLOAT_FIELDS = ('marker_f1','mean_reference_coverage_pct','marker_precision','marker_recall','mean_processing_ms')


def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=0,abs_tol=1.1e-12)


def rank_key(row):
    """Exact count error sums; rounded mean timing only as pre-registered."""
    return (integer(row['sum_absolute_errors']), integer(row['sum_squared_errors']),
            float(row['mean_processing_ms_rounded_1_decimal']),
            integer(row['complexity_rank']), row['candidate_id'])


def validate_tables(output, manifest, timings):
    for name,digest in EVALUATION_HASHES.items():
        require(sha(output/name)==digest, f'{name}: independently verified digest mismatch')
    original=read_rows(output/RESULTS)
    by_key={(integer(m['frame']),m['candidate_id']):m for m in manifest}
    require(len(original)==len(by_key)==20, 'Validation coverage mismatch')
    seen=set(); rows=[]
    for r in original:
        key=(integer(r['frame']),r['candidate_id'])
        require(key in by_key and key not in seen, f'Unexpected or duplicate result: {key}')
        seen.add(key); m=by_key[key]
        for field in ('sequence','data_group','filename','candidate_id','raw_sha256','label_sha256',
                      'artifact_sha256','fallbacks'):
            require(r[field]==m[field], f'{key}: {field} mismatch')
        require(r['provenance_sha256']==PROVENANCE_SHA256, 'Evaluation provenance mismatch')
        q={**r, **{k:integer(r[k]) for k in INT_FIELDS}, **{k:float(r[k]) for k in FLOAT_FIELDS}}
        require(q['seed']==SEED and q['data_group']=='validation' and q['sequence']=='01' and q['frame'] in VAL,
                'Evaluation scope mismatch')
        for field in ('predicted_count','foreground_pixels'):
            require(q[field]==integer(m[field]), f'{key}: {field} mismatch')
        tp,fp,fn=(q[k] for k in ('marker_tp','marker_fp','marker_fn'))
        n,ref=q['predicted_count'],q['reference_count']
        require(min(tp,fp,fn,n,ref)>=0 and tp+fp==n and tp+fn==ref,'Matching count mismatch')
        err=n-ref
        require((q['error'],q['absolute_error'],q['squared_error'])==(err,abs(err),err*err),'Count error mismatch')
        require(close(q['marker_f1'],2*tp/(n+ref) if n+ref else 0) and
                close(q['marker_precision'],tp/n if n else 0) and close(q['marker_recall'],tp/ref if ref else 0),
                'Marker metric mismatch')
        require(0<=q['no_overlap_references']<=fn and 0<=q['mean_reference_coverage_pct']<=100,
                'Invalid coverage metrics')
        matched=[integer(x) for x in r['matched_reference_ids'].split(';') if x]
        require(len(matched)==len(set(matched))==tp and all(x>0 for x in matched),'Matched reference IDs mismatch')
        require(len(r['reference_label_sha256'])==64 and all(x in '0123456789abcdef' for x in r['reference_label_sha256']),
                'Invalid reference digest')
        ts=[integer(t['elapsed_ns']) for t in timings if (integer(t['frame']),t['candidate_id'])==key]
        require(len(ts)==q['timing_runs']==3 and sum(ts)==q['elapsed_ns_total'] and
                close(q['mean_processing_ms'],sum(ts)/3/1e6),'Timing mismatch')
        rows.append(q)
    require(seen==set(by_key),'Missing validation result')
    # Reconstruct summaries independently from detailed rows using the existing evaluator.
    summaries=summarize(rows)
    stored=read_rows(output/SUMMARY)
    require(len(stored)==len(summaries)==4 and {r['candidate_id'] for r in stored}=={r['candidate_id'] for r in summaries},
            'Summary coverage mismatch')
    by_id={r['candidate_id']:r for r in stored}
    for expected in summaries:
        actual=by_id[expected['candidate_id']]
        require(set(actual)==set(expected),'Summary schema mismatch')
        for k,v in expected.items():
            require(actual[k]==v if isinstance(v,str) else close(actual[k],v),f'Summary mismatch: {expected["candidate_id"]}/{k}')
        require(expected['reference_total']==114,'Validation denominator mismatch')
    return sorted(summaries,key=rank_key)


def make_record(registry, ranked, provenance, extra_sources):
    require(len(ranked)==4 and ranked==sorted(ranked,key=rank_key),'Invalid ranking')
    best=ranked[0]
    config=next(c for c in registry['candidates'] if c['candidate_id']==best['candidate_id'])
    # Keep decimal values stable at CSV precision (not rounded for ranking).
    def stable(row):
        return {k:round(v,12) if isinstance(v,float) else v for k,v in row.items()}
    reason='lowest_validation_mae' if best['sum_absolute_errors']<ranked[1]['sum_absolute_errors'] else 'preregistered_lexicographic_tie_break'
    return dict(schema_version=1, status='frozen_before_test_predictions', selected_candidate_id=best['candidate_id'],
                selected_configuration=config, selection_reason=reason,
                validation_ranking=[dict(rank=i,**stable(row)) for i,row in enumerate(ranked,1)],
                selection_protocol=registry['selection_protocol'], baseline=registry['baseline'], seed=registry['seed'],
                selection_sha256=registry['selection_sha256'], candidate_registry_sha256=provenance['registry_sha256'],
                validation_provenance_sha256=PROVENANCE_SHA256, validation_evaluation_sha256=dict(EVALUATION_HASHES),
                prediction_input_sha256=provenance['input_sha256'],
                frozen_source_sha256={**provenance['source_sha256'],**extra_sources},
                validation_sequence='01',validation_frames=list(VAL),test_sequence='02',test_frames=list(TEST),
                test_predictions_generated=False,test_references_read=False,
                test_reference_gate='Separate committed test prediction bundle required before test reference access; no parameter changes after selection.')


def encode(record):
    return (json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf-8')


def persist(path, payload, check_only=False):
    if path.exists():
        require(path.read_bytes()==payload,'Existing final pipeline differs; refusing overwrite')
        return 'existing verified'
    if check_only:
        return 'check-only (no writes)'
    with path.open('xb') as f:
        f.write(payload)
    return 'created'


def main(check_only=False):
    root=Path(__file__).resolve().parents[1]
    registry,_=verify_development(root)
    require(registry==verify_registry(root/'candidate_registry.json'),'Registry mismatch')
    output=root/'outputs'; bundle=output/BUNDLE
    manifest,timings=checked_bundle(bundle,root)
    provenance=json.loads((bundle/PROVENANCE).read_text(encoding='utf-8'))
    ranked=validate_tables(output,manifest,timings)
    paths=('src/candidate_validation_evaluation.py','src/final_pipeline_selection.py')
    extra={p:sha(root/p) for p in paths}
    record=make_record(registry,ranked,provenance,extra)
    payload=encode(record)
    state=persist(root/FINAL,payload,check_only)
    import hashlib
    print('Frozen registry / replay / validation bundle / evaluation CSVs: PASS')
    for i,r in enumerate(ranked,1):
        print(f"{i}. {r['candidate_id']}: SAE={r['sum_absolute_errors']} SSE={r['sum_squared_errors']} | MAE={r['mae']:.6f} RMSE={r['rmse']:.6f} | F1={r['marker_f1_micro']:.6f} | mean ms={r['mean_processing_ms_rounded_1_decimal']:.1f}")
    print('Selected:',record['selected_candidate_id'],'| Reason:',record['selection_reason'])
    print('Final pipeline SHA-256:',hashlib.sha256(payload).hexdigest())
    print('Final pipeline selection: PASS |',state)
    print('Raw/reference images read: 0 | New predictions: 0 | Test images/references read: 0/0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    main(parser.parse_args().check_only)

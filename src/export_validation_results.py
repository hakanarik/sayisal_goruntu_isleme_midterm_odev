"""Export the four historically frozen validation candidates; never fit or predict.

The canonical result is one row per candidate in original selection rank order.
Frame-level evidence is retained in JSON and the unchanged source CSVs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from .candidate_registry import read_rows, integer, require, VAL, SEED
from .candidate_pipeline import verify_registry
from .candidate_validation_evaluation import checked_bundle, RESULTS, SUMMARY, PROVENANCE_SHA256
from .final_pipeline_selection import validate_tables, close, EVALUATION_HASHES

FINAL_SHA256 = '9c7fac8ec618294bd342360672de05108dd6569d9c391a37fd9233fa2f9528b9'
REGISTRY_SHA256 = '6ad2c2b38bc696bfd2a47b4521c0847bc24196a91487dfcd562a39f460456d70'
FREEZE_COMMIT = 'a516c43'
TARGET = 'validation_results.csv'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def build(root, verify_git=True):
    root = Path(root)
    if verify_git:
        from .independent_test_evaluation import verify_access_gate
        verify_access_gate(root)
    registry = verify_registry(root / 'candidate_registry.json')
    final_bytes = (root / 'final_pipeline.json').read_bytes()
    require(sha(final_bytes) == FINAL_SHA256, 'Frozen final pipeline changed')
    final = json.loads(final_bytes)
    require(final['candidate_registry_sha256'] == REGISTRY_SHA256 and
            final['validation_evaluation_sha256'] == EVALUATION_HASHES and
            final['validation_provenance_sha256'] == PROVENANCE_SHA256 and
            final['selection_protocol'] == registry['selection_protocol'] and
            final['validation_frames'] == list(VAL) and final['seed'] == SEED,
            'Frozen validation scope or protocol mismatch')
    output = root / 'outputs'
    manifest, timings = checked_bundle(output / 'validation_predictions', root if verify_git else None)
    ranked = validate_tables(output, manifest, timings)
    frozen = final['validation_ranking']
    require(len(ranked) == len(frozen) == 4, 'Invalid frozen ranking length')
    configs = {c['candidate_id']: c for c in registry['candidates']}
    require(final['selected_candidate_id'] == 'CP-004' == ranked[0]['candidate_id'] and
            final['selected_configuration'] == configs['CP-004'] and
            final['selection_reason'] == 'lowest_validation_mae' and
            ranked[0]['sum_absolute_errors'] < ranked[1]['sum_absolute_errors'],
            'Frozen selection mismatch')
    detail = read_rows(output / RESULTS)
    summary = {r['candidate_id']: r for r in read_rows(output / SUMMARY)}
    rows = []
    for rank, (actual, locked) in enumerate(zip(ranked, frozen), 1):
        require(locked['rank'] == rank and set(locked) == set(actual) | {'rank'}, 'Frozen rank/schema mismatch')
        for key, value in actual.items():
            require(locked[key] == value if isinstance(value, str) else close(locked[key], value),
                    f'Frozen metric mismatch: {rank}/{key}')
        cid = actual['candidate_id']
        config = configs[cid]
        frame_rows = sorted((r for r in detail if r['candidate_id'] == cid), key=lambda r: integer(r['frame']))
        require([integer(r['frame']) for r in frame_rows] == list(VAL), 'Invalid frame coverage')
        per_frame = [{k: integer(r[k]) for k in ('frame','reference_count','predicted_count','error',
                     'absolute_error','marker_tp','marker_fp','marker_fn','timing_runs','elapsed_ns_total')}
                     for r in frame_rows]
        chosen = cid == final['selected_candidate_id']
        # Preserve exact decimal strings from the original summary rather than rounding again.
        row = dict(rank=rank, candidate_id=cid, selected=chosen,
                   selection_reason=final['selection_reason'] if chosen else 'higher_validation_mae',
                   sequence='01', data_group='validation', seed=SEED,
                   frames=';'.join(map(str, VAL)),
                   **{k:v for k,v in summary[cid].items() if k not in ('candidate_id','provenance_sha256')},
                   parameters_json=compact({k:v for k,v in config.items() if k not in ('development_metrics','rationale')}),
                   candidate_rationale=config['rationale'],
                   frame_results_json=compact(per_frame),
                   timing_scope=registry['selection_protocol']['timing']['scope'],
                   selection_protocol_json=compact(registry['selection_protocol']),
                   source_detail='outputs/'+RESULTS,
                   source_detail_sha256=EVALUATION_HASHES[RESULTS],
                   source_summary='outputs/'+SUMMARY,
                   source_summary_sha256=EVALUATION_HASHES[SUMMARY],
                   validation_provenance_sha256=PROVENANCE_SHA256,
                   candidate_registry_sha256=REGISTRY_SHA256,
                   final_pipeline_sha256=FINAL_SHA256, freeze_commit=FREEZE_COMMIT)
        rows.append(row)
    require(sum(r['selected'] for r in rows) == 1 and sum(integer(r['images']) for r in rows) == 20,
            'Invalid export coverage')
    return rows


def serialize(rows):
    require(len(rows) == 4 and [r['rank'] for r in rows] == [1,2,3,4], 'Invalid export rows')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode('utf-8')


def persist(path, payload, check_only=False):
    if path.exists():
        require(path.is_file() and path.read_bytes() == payload,
                'Existing validation_results.csv differs; refusing overwrite')
        return 'existing verified'
    if check_only:
        return 'not created (check-only)'
    with path.open('xb') as stream:
        stream.write(payload)
    return 'created'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    rows = build(root)
    payload = serialize(rows)
    state = persist(root / TARGET, payload, args.check_only)
    print('Committed gate / frozen registry / validation maps / evaluation and ranking: PASS')
    for r in rows:
        print(f"{r['rank']}. {r['candidate_id']} | MAE={float(r['mae']):.6f} | RMSE={float(r['rmse']):.6f} | mean ms={float(r['mean_processing_ms']):.3f} | selected={r['selected']}")
    print(f'Validation export: PASS | Candidates: {len(rows)} | Frame records: 20 | Timing runs: 60 | SHA-256: {sha(payload)}')
    print('Check-only: PASS | Writes: 0' if args.check_only else f'Export: PASS | {TARGET} | {state}')
    print('Raw/reference images read: 0 | New predictions: 0 | Historical selection unchanged')


if __name__ == '__main__':
    main()

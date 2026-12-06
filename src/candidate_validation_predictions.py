"""Commit 11 step 4: generate validation predictions before reference access.

No ground_truth import, reference reads, performance scoring or test image reads.
The completed bundle is published once; an existing bundle is never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .candidate_registry import DEV, VAL, SEED, verify_selection, build_registry, require, read_rows, integer
from .candidate_pipeline import predict_candidate, verify_registry, REGISTRY_SHA256
from .candidate_development_replay import IDS, historical_records, compare_row, summarize, label_digest, write_csv

BUNDLE = 'validation_predictions'
MANIFEST = 'manifest.csv'
TIMINGS = 'timings.csv'
PROVENANCE = 'provenance.json'
REPEATS = 3
HEX = re.compile(r'[0-9a-f]{64}')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def raw_digest(raw):
    require(raw.dtype == np.uint8 and raw.ndim == 2 and raw.size > 0, 'Invalid raw image')
    h = hashlib.sha256(np.asarray(raw.shape, dtype='<i8').tobytes())
    h.update(np.ascontiguousarray(raw).tobytes())
    return h.hexdigest()


def verify_development(root):
    """Verify saved replay against history and the registry; no image I/O."""
    output = root / 'outputs'
    verify_selection(root / 'selected_frames.csv')
    registry = verify_registry(root / 'candidate_registry.json')
    require(build_registry(output) == registry, 'Registry reconstruction mismatch')
    history = historical_records(output)
    rows = read_rows(output / 'candidate_development_replay_results.csv')
    require(len(rows) == 40, 'Replay size mismatch')
    keys = set()
    for row in rows:
        frame = integer(row['frame'])
        key = row['candidate_id'], frame
        require(key in history and key not in keys, f'Invalid replay key: {key}')
        keys.add(key)
        require(row['sequence'] == '01' and row['data_group'] == 'development'
                and integer(row['seed']) == SEED and row['filename'] == f't{frame:03d}.tif'
                and row['historical_match'] == 'True' and not row['fallbacks'], 'Replay metadata mismatch')
        require(HEX.fullmatch(row['label_sha256']) is not None, 'Missing replay label digest')
        compare_row({**row, 'frame': frame}, history[key])
        require(integer(row['squared_error']) == integer(row['error'])**2, 'Replay squared error mismatch')
    require(keys == set(history), 'Replay coverage mismatch')
    summaries = summarize([{**r, 'frame': integer(r['frame'])} for r in rows], DEV, registry)
    saved = read_rows(output / 'candidate_development_replay_summary.csv')
    require(len(saved) == len(summaries), 'Replay summary size mismatch')
    for actual, expected in zip(saved, summaries):
        require(set(actual) == set(expected), 'Replay summary schema mismatch')
        for k,v in expected.items():
            require(actual[k] == v if isinstance(v,str) else math.isclose(float(actual[k]), v, rel_tol=0, abs_tol=1e-12),
                    f'Replay summary mismatch: {k}')
    return registry, {(r['candidate_id'], integer(r['frame'])):r for r in rows}


def source_hashes(root):
    return {str(p.relative_to(root)):sha(p) for p in sorted((root/'src').rglob('*.py'))}


def input_hashes(root):
    paths = ('selected_frames.csv','candidate_registry.json','outputs/candidate_development_replay_results.csv',
             'outputs/candidate_development_replay_summary.csv')
    return {p:sha(root/p) for p in paths}


def validate_prediction(p, raw, cid):
    require(p.candidate_id == cid and p.labels.dtype == np.int32 and p.labels.shape == raw.shape,
            'Prediction metadata/shape mismatch')
    require(np.all(p.labels >= 0), 'Negative instance ID')
    require(p.cell_count == np.unique(p.labels[p.labels > 0]).size, 'Instance count mismatch')


def repeat_prediction(raw, cid):
    """Time only predict_candidate, then verify output outside the timed scope."""
    digest = raw_digest(raw)
    first = None
    elapsed = []
    for _ in range(REPEATS):
        start = perf_counter_ns()
        p = predict_candidate(raw, cid)
        duration = perf_counter_ns() - start
        require(duration > 0, 'Invalid elapsed time')
        validate_prediction(p, raw, cid)
        require(raw_digest(raw) == digest, 'Raw image changed')
        if first is None:
            first = p
        else:
            require(np.array_equal(first.labels, p.labels) and first.cell_count == p.cell_count
                    and first.fallbacks == p.fallbacks, f'{cid}: nondeterministic prediction')
        elapsed.append(duration)
    return first, elapsed


def verify_bundle(directory, root=None):
    """Verify stored predictions and all 60 timings without image/reference I/O."""
    directory = Path(directory)
    provenance = json.loads((directory/PROVENANCE).read_text(encoding='utf-8'))
    require(provenance['schema_version'] == 1 and provenance['registry_sha256'] == REGISTRY_SHA256
            and provenance['frames'] == list(VAL) and provenance['sequence'] == '01'
            and provenance['repeats'] == REPEATS and provenance['data_group'] == 'validation', 'Bundle provenance mismatch')
    for name in (MANIFEST, TIMINGS):
        require(sha(directory/name) == provenance['table_sha256'][name], f'{name}: digest mismatch')
    if root is not None:
        require(provenance['input_sha256'] == input_hashes(root), 'Input fingerprint mismatch')
        current = source_hashes(root)
        require(all(current.get(k)==v for k,v in provenance['source_sha256'].items()), 'Prediction source changed')
    rows, timings = read_rows(directory/MANIFEST), read_rows(directory/TIMINGS)
    expected = {(c,f) for c in IDS for f in VAL}
    require(len(rows) == len(expected) and {(r['candidate_id'],integer(r['frame'])) for r in rows} == expected, 'Manifest coverage mismatch')
    require(len(timings) == len(expected)*REPEATS and {(r['candidate_id'],integer(r['frame']),integer(r['repeat'])) for r in timings}
            == {(c,f,i) for c,f in expected for i in range(1,REPEATS+1)}, 'Timing coverage mismatch')
    filenames = {MANIFEST,TIMINGS,PROVENANCE}
    raw_hashes = {}
    for row in rows:
        cid,frame = row['candidate_id'],integer(row['frame'])
        require(row['sequence']=='01' and row['data_group']=='validation' and integer(row['seed'])==SEED
                and row['filename']==f't{frame:03d}.tif', 'Invalid validation metadata')
        name = f't{frame:03d}_{cid}.npz'
        require(row['artifact']==name, 'Invalid artifact path')
        filenames.add(name)
        require(sha(directory/name)==row['artifact_sha256'], f'{name}: file hash mismatch')
        with np.load(directory/name, allow_pickle=False) as archive:
            require(archive.files == ['labels'], 'Unexpected archive members')
            labels=archive['labels']
        require(labels.dtype==np.int32 and labels.ndim==2 and labels.size>0 and np.all(labels>=0), 'Invalid stored labels')
        require(labels.shape==(integer(row['height']),integer(row['width'])) and label_digest(labels)==row['label_sha256'], 'Stored label digest/shape mismatch')
        require(np.unique(labels[labels>0]).size==integer(row['predicted_count']) and np.count_nonzero(labels)==integer(row['foreground_pixels']), 'Stored count mismatch')
        require(HEX.fullmatch(row['raw_sha256']) is not None, 'Invalid raw digest')
        require(raw_hashes.setdefault(frame,row['raw_sha256'])==row['raw_sha256'], 'Different raw input for same frame')
        matched=[t for t in timings if t['candidate_id']==cid and integer(t['frame'])==frame]
        require(all(integer(t['elapsed_ns'])>0 and t['label_sha256']==row['label_sha256'] and t['fallbacks']==row['fallbacks'] for t in matched), 'Timing record mismatch')
    require({p.name for p in directory.iterdir()}==filenames,'Unexpected bundle contents')
    return rows,timings,provenance


def save_bundle(directory, predictions, timing_rows, provenance):
    rows=[]
    for frame,cid,raw_hash,p in predictions:
        name=f't{frame:03d}_{cid}.npz'
        path=directory/name
        np.savez_compressed(path,labels=p.labels)
        rows.append(dict(sequence='01',data_group='validation',seed=SEED,frame=frame,filename=f't{frame:03d}.tif',
                         candidate_id=cid,predicted_count=p.cell_count,foreground_pixels=int(np.count_nonzero(p.labels)),
                         height=p.labels.shape[0],width=p.labels.shape[1],fallbacks=';'.join(p.fallbacks),raw_sha256=raw_hash,
                         label_sha256=label_digest(p.labels),artifact=name,artifact_sha256=sha(path)))
    write_csv(directory/MANIFEST,rows)
    write_csv(directory/TIMINGS,timing_rows)
    provenance={**provenance,'table_sha256':{name:sha(directory/name) for name in (MANIFEST,TIMINGS)}}
    (directory/PROVENANCE).write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    verify_bundle(directory)


def main(check_only=False,preflight=False):
    root=Path(__file__).resolve().parents[1]
    _,replay=verify_development(root)
    print('Frozen registry / selection / development replay: PASS (40/40)',flush=True)
    output=root/'outputs'; final=output/BUNDLE
    if check_only:
        if final.exists():
            rows,timing_rows,_=verify_bundle(final,root)
            print(f'Existing prediction bundle: PASS ({len(rows)} maps / {len(timing_rows)} timings)')
        print('Check-only: PASS | Images/reference files read: 0 | Writes: 0')
        return
    if not preflight:
        require(not final.exists(), 'Validation prediction bundle already exists; refusing overwrite')
    # The only image-reading import and paths in this module.
    from .dataset import DATASET_PATH,load_image
    initial_sources=source_hashes(root); initial_inputs=input_hashes(root)
    raw=load_image(DATASET_PATH/'01'/f't{DEV[0]:03d}.tif')
    for cid in IDS:
        if preflight:
            p,_=repeat_prediction(raw,cid)
        else:
            p=predict_candidate(raw,cid)
            validate_prediction(p,raw,cid)
        old=replay[cid,DEV[0]]
        require(label_digest(p.labels)==old['label_sha256'] and p.cell_count==integer(old['predicted_count']) and not p.fallbacks,
                f'{cid}: warmup/development replay mismatch')
        print(f'{cid}: development {"preflight" if preflight else "warmup"} label hash PASS',flush=True)
    if preflight:
        print('Preflight: PASS | Development runs: 12 | Validation/test images: 0 | References: 0 | Writes: 0')
        return
    predictions=[];timing_rows=[]
    # Fixed frame order; rotate candidate order across frames, same for all repeats.
    for index,frame in enumerate(VAL):
        raw=load_image(DATASET_PATH/'01'/f't{frame:03d}.tif')
        digest=raw_digest(raw)
        for cid in IDS[index%len(IDS):]+IDS[:index%len(IDS)]:
            p,elapsed=repeat_prediction(raw,cid)
            predictions.append((frame,cid,digest,p))
            for i,ns in enumerate(elapsed,1):
                timing_rows.append(dict(frame=frame,candidate_id=cid,repeat=i,elapsed_ns=ns,
                                        label_sha256=label_digest(p.labels),fallbacks=';'.join(p.fallbacks)))
            print(f't{frame:03d}.tif {cid}: count={p.cell_count} | deterministic 3/3 | fallbacks={p.fallbacks}',flush=True)
    require(source_hashes(root)==initial_sources and input_hashes(root)==initial_inputs,'Inputs/source changed during prediction')
    predictions.sort(key=lambda x:(x[0],x[1])); timing_rows.sort(key=lambda r:(r['frame'],r['candidate_id'],r['repeat']))
    provenance=dict(schema_version=1,registry_sha256=REGISTRY_SHA256,frames=list(VAL),sequence='01',data_group='validation',
                    repeats=REPEATS,input_sha256=initial_inputs,source_sha256=initial_sources,
                    python=sys.version,platform=platform.platform(),packages={p:version(p) for p in ('numpy','scipy','scikit-image','pandas','tifffile')},
                    timing_scope='predict_candidate only; perf_counter_ns',execution_order='rotate candidate order by frame index',
                    reference_files_read=0,test_images_processed=0)
    with tempfile.TemporaryDirectory(prefix='.validation-',dir=output) as work:
        staging=Path(work)/BUNDLE;staging.mkdir()
        save_bundle(staging,predictions,timing_rows,provenance)
        verify_bundle(staging,root)
        require(not final.exists(),'Bundle already exists; refusing overwrite')
        staging.rename(final)
    print(f'Validation images: {len(VAL)} | Prediction maps: {len(predictions)} | Timing runs: {len(timing_rows)} | Warmups: 4')
    print('Determinism checks: 20/20 | Validation/test references read: 0 | Test images processed: 0')
    print(f'Validation prediction bundle: PASS | {final}')
    print('Provenance SHA-256:',sha(final/PROVENANCE))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only',action='store_true')
    modes.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    main(args.check_only,args.preflight)

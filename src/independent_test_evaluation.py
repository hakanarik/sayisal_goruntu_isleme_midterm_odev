"""Commit 13: evaluate only the committed independent test predictions.

No predictor calls, new segmentation, threshold fitting or parameter changes.
The assignment's named locked CSV is a byte-identical copy of the manifest
already committed and pushed in Commit 12, not a regenerated prediction file.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .adaptive_watershed import evaluate_instances
from .candidate_registry import integer, require, TEST, SEED
from .candidate_development_replay import label_digest, write_csv
from .candidate_validation_predictions import raw_digest, sha
from .test_prediction_generation import (
    METHODS, BASELINE, FINAL, BUNDLE, MODULE, PROVENANCE, SHAPE,
    git, verify_test_bundle,
)

LOCK_COMMIT = '1d7f881'
PROVENANCE_SHA256 = 'c4ef2273712d8b1cfda709e02f06b4d5f58962c8c4f8de0f0e3c9e7de98119d3'
MANIFEST_SHA256 = '5e9c91610a3f8036fe9394d21e1196d8c24f0a2508e61b2736858640c4dc7841'
LOCKED = 'test_predictions_locked.csv'
RESULTS = 'test_results.csv'
DETAIL = 'independent_test_results.csv'
SUMMARY = 'independent_test_summary.csv'


def checked_bundle(directory, root=None):
    require(sha(directory / PROVENANCE) == PROVENANCE_SHA256, 'Frozen test provenance changed')
    require(sha(directory / 'manifest.csv') == MANIFEST_SHA256, 'Frozen test manifest changed')
    return verify_test_bundle(directory, root)


def verify_access_gate(root):
    """Require original prediction commit, remote-tracking ancestry and exact blobs.

    Does not contact the remote; origin/main is the local remote-tracking ref.
    Push evidence was independently supplied in the student's terminal log.
    """
    root = Path(root)
    commit = git(root, 'rev-parse', '--verify', LOCK_COMMIT+'^{commit}').decode().strip()
    for ref in ('HEAD', 'refs/remotes/origin/main'):
        require(subprocess.run(['git','-C',str(root),'merge-base','--is-ancestor',commit,ref],
                               capture_output=True).returncode == 0,
                f'Prediction commit absent from {ref}')
    directory = root/'outputs'/BUNDLE
    rows, timings, provenance = checked_bundle(directory, root)
    names = {str(p.relative_to(root)) for p in directory.iterdir()}
    committed = set(git(root,'ls-tree','-r','--name-only',commit,'--',f'outputs/{BUNDLE}').decode().splitlines())
    require(len(names)==33 and names==committed, 'Committed prediction coverage mismatch')
    for name in sorted(names | {MODULE}):
        require(hashlib.sha256(git(root,'show',commit+':'+name)).hexdigest()==sha(root/name),
                f'Committed prediction file changed: {name}')
    require(git(root,'diff','HEAD','--',f'outputs/{BUNDLE}',MODULE)==b'', 'Prediction files differ from HEAD')
    alias = root/LOCKED
    if alias.exists():
        require(alias.is_file() and sha(alias)==MANIFEST_SHA256, 'Named locked CSV changed')
    return rows,timings,provenance,commit


def create_locked_alias(root):
    source = root/'outputs'/BUNDLE/'manifest.csv'
    payload = source.read_bytes()
    require(hashlib.sha256(payload).hexdigest()==MANIFEST_SHA256, 'Manifest changed')
    target = root/LOCKED
    if not target.exists():
        with target.open('xb') as stream:
            stream.write(payload)
    require(target.read_bytes()==payload, 'Named locked CSV differs from committed manifest')


def load_labels(directory,row):
    name=f"t{integer(row['frame']):03d}_{row['method_id']}.npz"
    require(row['artifact']==name, 'Wrong artifact path')
    path=directory/name
    require(sha(path)==row['artifact_sha256'], 'Artifact changed')
    with np.load(path,allow_pickle=False) as z:
        require(z.files==['labels'], 'Unexpected archive members')
        labels=z['labels']
    require(labels.shape==SHAPE and labels.dtype==np.int32 and np.all(labels>=0)
            and label_digest(labels)==row['label_sha256'], 'Label map changed')
    return labels


def score(row,labels,reference,elapsed):
    require(len(elapsed)==3 and all(v>0 for v in elapsed),'Invalid timing repetitions')
    m,matched=evaluate_instances(labels,reference)
    require(m['predicted_count']==integer(row['predicted_count']) and
            np.count_nonzero(labels)==integer(row['foreground_pixels']), 'Manifest count/area mismatch')
    error=m['predicted_count']-m['reference_count']
    return dict(sequence='02',data_group='test',seed=SEED,frame=integer(row['frame']),
                filename=row['filename'],method_id=row['method_id'],**m,
                error=error,absolute_error=abs(error),squared_error=error**2,
                marker_precision=m['marker_tp']/m['predicted_count'] if m['predicted_count'] else 0.,
                marker_recall=m['marker_tp']/m['reference_count'] if m['reference_count'] else 0.,
                foreground_pixels=integer(row['foreground_pixels']),fallbacks=row['fallbacks'],
                baseline_threshold=row['baseline_threshold'],raw_sha256=row['raw_sha256'],
                reference_label_sha256=label_digest(reference),label_sha256=row['label_sha256'],
                artifact_sha256=row['artifact_sha256'],matched_reference_ids=';'.join(map(str,sorted(matched))),
                timing_runs=len(elapsed),elapsed_ns_total=sum(elapsed),
                mean_processing_ms=sum(elapsed)/len(elapsed)/1e6,provenance_sha256=PROVENANCE_SHA256)


def summarize(rows):
    require(len(rows)==len(TEST)*len(METHODS) and
            {(r['frame'],r['method_id']) for r in rows}=={(f,m) for f in TEST for m in METHODS},
            'Missing or duplicate evaluation records')
    for f in TEST:
        require(len({(r['reference_count'],r['reference_label_sha256']) for r in rows if r['frame']==f})==1,
                'Reference differs between methods')
    result=[]
    for method in METHODS:
        g=[r for r in rows if r['method_id']==method]; n=len(g)
        tp,fp,fn=(sum(r[k] for r in g) for k in ('marker_tp','marker_fp','marker_fn'))
        ref=sum(r['reference_count'] for r in g); pred=sum(r['predicted_count'] for r in g)
        require(tp+fn==ref and tp+fp==pred,'Object count identity mismatch')
        sa=sum(r['absolute_error'] for r in g); ss=sum(r['squared_error'] for r in g)
        ns=sum(r['elapsed_ns_total'] for r in g); runs=sum(r['timing_runs'] for r in g)
        require(runs==45,'Timing count mismatch')
        result.append(dict(method_id=method,images=n,reference_total=ref,predicted_total=pred,
                           tp=tp,fp=fp,fn=fn,sum_absolute_errors=sa,sum_squared_errors=ss,
                           mae=sa/n,rmse=math.sqrt(ss/n),bias=sum(r['error'] for r in g)/n,
                           exact_count_accuracy_pct=100*sum(r['error']==0 for r in g)/n,
                           marker_precision_micro=tp/pred if pred else 0.,marker_recall_micro=tp/ref if ref else 0.,
                           marker_f1_micro=2*tp/(ref+pred) if ref+pred else 0.,
                           marker_f1_macro=sum(r['marker_f1'] for r in g)/n,
                           no_overlap_references=sum(r['no_overlap_references'] for r in g),
                           mean_reference_coverage_pct=sum(r['mean_reference_coverage_pct'] for r in g)/n,
                           fallback_images=sum(bool(r['fallbacks']) for r in g),timing_runs=runs,
                           mean_processing_ms=ns/runs/1e6,provenance_sha256=PROVENANCE_SHA256))
    return result


def wide_results(rows):
    by={(r['frame'],r['method_id']):r for r in rows}
    out=[]
    for f in TEST:
        b,p=by[f,BASELINE],by[f,FINAL]
        out.append(dict(sequence='02',data_group='test',seed=SEED,frame=f,filename=b['filename'],
                        reference_count=b['reference_count'],baseline_predicted_count=b['predicted_count'],
                        final_predicted_count=p['predicted_count'],baseline_absolute_error=b['absolute_error'],
                        final_absolute_error=p['absolute_error'],baseline_error=b['error'],final_error=p['error'],
                        baseline_mean_processing_ms=b['mean_processing_ms'],final_mean_processing_ms=p['mean_processing_ms'],
                        reference_label_sha256=b['reference_label_sha256'],provenance_sha256=PROVENANCE_SHA256))
    return out


def evaluate_bundle(directory,rows,timings,raw_loader,reference_loader):
    """Check ALL raw images and saved labels before the first reference read."""
    by={(integer(r['frame']),r['method_id']):r for r in rows}
    require(len(rows)==30 and set(by)=={(f,m) for f in TEST for m in METHODS},'Invalid manifest coverage')
    raw_images={}
    for f in TEST:
        raw=raw_loader(f)
        require(raw.shape==SHAPE and all(raw_digest(raw)==by[f,m]['raw_sha256'] for m in METHODS),
                f't{f:03d}: raw fingerprint mismatch')
        raw_images[f]=raw
    # No raw or reference loaders are used by the prediction bundle verifier.
    maps={(f,m):load_labels(directory,by[f,m]) for f in TEST for m in METHODS}
    result=[]
    for f in TEST:
        ref=reference_loader(f)
        require(ref.shape==raw_images[f].shape and ref.dtype.kind in 'iu' and np.all(ref>=0),
                f't{f:03d}: invalid marker image')
        for m in METHODS:
            elapsed=[integer(t['elapsed_ns']) for t in timings if integer(t['frame'])==f and t['method_id']==m]
            result.append(score(by[f,m],maps[f,m],ref,elapsed))
        print(f't{f:03d}.tif: 2 stored predictions scored | reference count={result[-1]["reference_count"]}',flush=True)
    return result,summarize(result),wide_results(result)


def persist(root,detail,summary,wide):
    """Refuse conflicting existing results; never rewrite locked predictions."""
    paths=[root/'outputs'/DETAIL,root/'outputs'/SUMMARY,root/RESULTS]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        temp=Path(tmp)
        for path,rows in zip(paths,(detail,summary,wide)):
            write_csv(temp/path.name,rows)
            require(not path.exists() or path.read_bytes()==(temp/path.name).read_bytes(),
                    f'Existing evaluation differs: {path.name}')
        for path in paths:
            if not path.exists():
                with path.open('xb') as stream:
                    stream.write((temp/path.name).read_bytes())


def main(check_only=False):
    root=Path(__file__).resolve().parents[1]; directory=root/'outputs'/BUNDLE
    rows,timings,_,commit=verify_access_gate(root)
    print(f'Committed test gate {commit[:7]} / frozen inputs / 30 maps / 90 timings: PASS',flush=True)
    if check_only:
        print('Check-only: PASS | Raw/reference images read: 0 | Writes: 0'); return
    create_locked_alias(root)
    print('Named locked CSV: byte-identical to committed manifest',flush=True)
    from .dataset import DATASET_PATH, load_image
    import tifffile
    def raw_loader(f):
        require(f in TEST,'Non-test frame denied')
        return load_image(DATASET_PATH/'02'/f't{f:03d}.tif')
    def reference_loader(f):
        require(f in TEST,'Non-test reference denied')
        # The exact test TRA path is opened only after the committed access gate.
        return tifffile.imread(DATASET_PATH/'02_GT'/'TRA'/f'man_track{f:03d}.tif')
    detail,summary,wide=evaluate_bundle(directory,rows,timings,raw_loader,reference_loader)
    verify_access_gate(root)
    persist(root,detail,summary,wide)
    for s in summary:
        print(f"{s['method_id']}: TP/FP/FN={s['tp']}/{s['fp']}/{s['fn']} | MAE={s['mae']:.6f} | RMSE={s['rmse']:.6f} | Bias={s['bias']:.6f} | Exact={s['exact_count_accuracy_pct']:.2f}% | F1={s['marker_f1_micro']:.6f} | mean ms={s['mean_processing_ms']:.3f}")
    print('Independent test evaluation: PASS | Detail: 30 | Summary: 2 | Frame results: 15')
    print('Test raw/reference images read: 15/15 | New predictions: 0 | Frozen bundle unchanged')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    main(parser.parse_args().check_only)

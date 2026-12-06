"""Commit 12: reference-free predictions for the frozen independent test split.

Only the original baseline and CP-004 are executed. No reference loaders,
metrics, test reference paths, or parameter search are used. A complete
bundle is verified before publication; existing bundles are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .candidate_registry import DEV, TEST, SEED, integer, read_rows, require, verify_selection
from .candidate_pipeline import Prediction, predict_candidate, verify_registry, validate_raw
from .candidate_development_replay import label_digest, write_csv
from .candidate_validation_predictions import raw_digest, sha, verify_bundle as verify_validation_bundle

FREEZE_COMMIT = 'a516c43'
FINAL_SHA256 = '9c7fac8ec618294bd342360672de05108dd6569d9c391a37fd9233fa2f9528b9'
BASELINE = 'BASELINE'
FINAL = 'CP-004'
METHODS = (BASELINE, FINAL)
REPEATS = 3
BUNDLE = 'test_predictions'
TABLES = ('manifest.csv', 'timings.csv')
PROVENANCE = 'provenance.json'
MODULE = 'src/test_prediction_generation.py'
SHAPE = (1024, 1024)
CONTROL = 'outputs/filter_order_results.csv'


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def frozen_inputs(record):
    return {**record['prediction_input_sha256'],
            'final_pipeline.json': FINAL_SHA256,
            'outputs/validation_predictions/provenance.json': record['validation_provenance_sha256'],
            **{'outputs/'+k:v for k,v in record['validation_evaluation_sha256'].items()}}


def verify_frozen(root, generating=False):
    """No image access. Require the committed freeze and unchanged source/input bytes."""
    root = Path(root)
    commit = git(root, 'rev-parse', '--verify', FREEZE_COMMIT+'^{commit}').decode().strip()
    head = git(root, 'rev-parse', 'HEAD').decode().strip()
    require(subprocess.run(['git','-C',str(root),'merge-base','--is-ancestor',commit,head],
                           capture_output=True).returncode == 0, 'Freeze commit is not an ancestor')
    if generating:
        require(head == commit, 'Generate only from Commit 11 HEAD')
        require(not git(root,'status','--porcelain','--untracked-files=no').strip(),
                'Tracked files/index must be clean before generation')
    require(sha(root/'final_pipeline.json') == FINAL_SHA256, 'Final pipeline digest changed')
    import hashlib
    require(hashlib.sha256(git(root,'show',commit+':final_pipeline.json')).hexdigest() == FINAL_SHA256,
            'Committed freeze digest mismatch')
    record=json.loads((root/'final_pipeline.json').read_text(encoding='utf-8'))
    registry=verify_registry(root/'candidate_registry.json')
    verify_selection(root/'selected_frames.csv')
    require(record['selected_candidate_id']==FINAL and record['test_sequence']=='02'
            and record['test_frames']==list(TEST) and record['seed']==SEED
            and record['status']=='frozen_before_test_predictions'
            and record['test_predictions_generated'] is False and record['test_references_read'] is False,
            'Frozen test scope changed')
    require(record['selected_configuration']==next(c for c in registry['candidates'] if c['candidate_id']==FINAL)
            and record['baseline']==registry['baseline'], 'Frozen configuration mismatch')
    require(record['baseline']=={'change_allowed':False,'method':'Otsu + 8-connected components'},
            'Baseline definition changed')
    for name,digest in {**frozen_inputs(record),**record['frozen_source_sha256']}.items():
        require(sha(root/name)==digest, f'Frozen file changed: {name}')
    require(len(record['frozen_source_sha256'])==53,'Frozen source coverage mismatch')
    verify_validation_bundle(root/'outputs/validation_predictions',root)
    # Historical identity control is from Commit 07, and still tracked at the freeze.
    require(hashlib.sha256(git(root,'show',commit+':'+CONTROL)).hexdigest()==sha(root/CONTROL),
            'Historical baseline control changed')
    return record,commit


def predict_method(raw, method):
    """Reuse exact frozen implementations; no new threshold or labeling logic."""
    validate_raw(raw)
    if method==FINAL:
        return predict_candidate(raw,FINAL)
    require(method==BASELINE, 'Unknown test method')
    from .baseline import run_baseline
    result=run_baseline(raw)
    labels=np.asarray(result.labels)
    require(labels.ndim==2 and labels.shape==raw.shape and np.issubdtype(labels.dtype,np.integer)
            and np.all(labels>=0) and int(labels.max(initial=0))<=np.iinfo(np.int32).max,
            'Invalid original baseline labels')
    require(np.array_equal(labels>0,np.asarray(result.binary_mask)>0),'Baseline mask/labels mismatch')
    return Prediction(BASELINE,labels.astype(np.int32,copy=False),int(result.cell_count),
                      {'threshold':float(result.threshold)},())


def validate_result(p,raw,method):
    require(p.candidate_id==method and p.labels.dtype==np.int32 and p.labels.shape==raw.shape
            and np.all(p.labels>=0), 'Invalid prediction')
    require(p.cell_count==np.unique(p.labels[p.labels>0]).size,'Instance count mismatch')
    require(isinstance(p.fallbacks,tuple) and all(isinstance(v,str) and v and ';' not in v for v in p.fallbacks),
            'Invalid fallback metadata')
    if method==BASELINE:
        require(not p.fallbacks and math.isfinite(p.diagnostics['threshold']), 'Invalid baseline diagnostics')


def repeat_method(raw,method,predictor=predict_method,repeats=REPEATS):
    """Time the original method and wrapper; verify exact labels outside timer."""
    before=raw_digest(raw); first=None; elapsed=[]
    for _ in range(repeats):
        start=perf_counter_ns(); p=predictor(raw,method); ns=perf_counter_ns()-start
        require(ns>0,'Invalid duration')
        validate_result(p,raw,method)
        require(raw_digest(raw)==before,'Raw image mutated')
        if first is None:
            # Snapshot prevents mutable/aliased outputs from hiding nondeterminism.
            first=Prediction(p.candidate_id,p.labels.copy(),p.cell_count,dict(p.diagnostics),tuple(p.fallbacks))
        else:
            require(np.array_equal(first.labels,p.labels) and first.cell_count==p.cell_count
                    and first.fallbacks==p.fallbacks, f'{method}: nondeterministic output')
            if method==BASELINE:
                require(first.diagnostics['threshold']==p.diagnostics['threshold'],'Baseline threshold changed')
        elapsed.append(ns)
    return first,elapsed


def development_control(root,raw,repeats):
    """Only t011 development image. No marker reads."""
    frame=DEV[0]
    old=[r for r in read_rows(root/CONTROL) if r['experiment_id']=='MX-TR-000-FL-000-CONTROL'
         and r['sequence']=='01' and r['data_group']=='development' and integer(r['frame'])==frame]
    require(len(old)==1 and integer(old[0]['seed'])==SEED and old[0]['filename']==f't{frame:03d}.tif',
            'Historical baseline control missing')
    old=old[0]
    replay=[r for r in read_rows(root/'outputs/candidate_development_replay_results.csv')
            if r['candidate_id']==FINAL and r['sequence']=='01' and r['data_group']=='development'
            and integer(r['frame'])==frame]
    require(len(replay)==1,'Historical final control missing')
    replay=replay[0]
    for method in METHODS:
        p,_=repeat_method(raw,method,repeats=repeats)
        if method==BASELINE:
            require(p.cell_count==integer(old['predicted_count']) and
                    np.count_nonzero(p.labels)==integer(old['foreground_pixels']) and
                    p.diagnostics['threshold']==float(old['threshold_bright']), 'Baseline development regression')
        else:
            require(p.cell_count==integer(replay['predicted_count']) and
                    label_digest(p.labels)==replay['label_sha256'] and not p.fallbacks,
                    'Final development regression')
        print(f'{method}: development control PASS | count={p.cell_count} | repeats={repeats}',flush=True)


def manifest_row(directory,frame,method,raw_hash,p):
    name=f't{frame:03d}_{method}.npz'; path=directory/name
    np.savez_compressed(path,labels=p.labels)
    return dict(sequence='02',data_group='test',seed=SEED,frame=frame,filename=f't{frame:03d}.tif',
                method_id=method,predicted_count=p.cell_count,foreground_pixels=int(np.count_nonzero(p.labels)),
                height=p.labels.shape[0],width=p.labels.shape[1],fallbacks=';'.join(p.fallbacks),
                baseline_threshold=p.diagnostics['threshold'] if method==BASELINE else '',
                raw_sha256=raw_hash,label_sha256=label_digest(p.labels),artifact=name,artifact_sha256=sha(path))


def hex_digest(v):
    return isinstance(v,str) and len(v)==64 and all(x in '0123456789abcdef' for x in v)


def verify_test_bundle(directory,root=None,shape=SHAPE):
    """Validate all 30 maps and 90 timing records without reading raw/TRA TIFFs."""
    directory=Path(directory)
    p=json.loads((directory/PROVENANCE).read_text(encoding='utf-8'))
    require(p['schema_version']==1 and p['sequence']=='02' and p['data_group']=='test' and p['seed']==SEED
            and p['frames']==list(TEST) and p['methods']==list(METHODS) and p['repeats']==REPEATS
            and p['final_pipeline_sha256']==FINAL_SHA256 and p['reference_files_read']==0
            and p['test_images_processed']==len(TEST) and p['development_warmups']==2,
            'Invalid test provenance')
    require(set(p['table_sha256'])==set(TABLES),'Unexpected table digests')
    for name in TABLES:
        require(sha(directory/name)==p['table_sha256'][name],f'{name}: digest mismatch')
    if root is not None:
        record,commit=verify_frozen(root)
        require(p['freeze_commit']==commit and p['prediction_input_sha256']==frozen_inputs(record),
                'Prediction input provenance changed')
        sources={**record['frozen_source_sha256'],MODULE:sha(root/MODULE)}
        require(p['source_sha256']==sources,'Prediction source provenance changed')
        require(p['baseline_control_sha256']==sha(root/CONTROL),'Baseline provenance changed')
    rows,timings=[read_rows(directory/n) for n in TABLES]
    keys={(f,m) for f in TEST for m in METHODS}
    require(len(rows)==len(keys) and {(integer(r['frame']),r['method_id']) for r in rows}==keys,
            'Manifest coverage mismatch')
    require(len(timings)==len(keys)*REPEATS and
            {(integer(t['frame']),t['method_id'],integer(t['repeat'])) for t in timings}==
            {(f,m,i) for f,m in keys for i in range(1,REPEATS+1)},'Timing coverage mismatch')
    names=set(TABLES)|{PROVENANCE}; raw_hashes={}
    for r in rows:
        f,m=integer(r['frame']),r['method_id']; name=f't{f:03d}_{m}.npz'; names.add(name)
        require(r['sequence']=='02' and r['data_group']=='test' and integer(r['seed'])==SEED
                and r['filename']==f't{f:03d}.tif' and r['artifact']==name,'Manifest scope/path mismatch')
        require(hex_digest(r['raw_sha256']) and raw_hashes.setdefault(f,r['raw_sha256'])==r['raw_sha256'],
                'Raw digest mismatch across methods')
        require(sha(directory/name)==r['artifact_sha256'],'Artifact digest mismatch')
        with np.load(directory/name,allow_pickle=False) as z:
            require(z.files==['labels'],'Unexpected archive members'); a=z['labels']
        require(a.dtype==np.int32 and a.shape==shape and a.shape==(integer(r['height']),integer(r['width']))
                and np.all(a>=0) and label_digest(a)==r['label_sha256'],'Label map mismatch')
        require(integer(r['predicted_count'])==np.unique(a[a>0]).size and
                integer(r['foreground_pixels'])==np.count_nonzero(a),'Manifest count mismatch')
        if m==BASELINE:
            require(not r['fallbacks'] and math.isfinite(float(r['baseline_threshold'])),'Invalid baseline metadata')
        else:
            require(r['baseline_threshold']=='','Unexpected baseline threshold')
        ts=[t for t in timings if (integer(t['frame']),t['method_id'])==(f,m)]
        require(all(integer(t['elapsed_ns'])>0 and t['label_sha256']==r['label_sha256'] and
                    t['fallbacks']==r['fallbacks'] for t in ts),'Timing metadata mismatch')
    require({x.name for x in directory.iterdir()}==names,'Unexpected bundle contents')
    return rows,timings,p


def save_tables(directory,rows,timings,provenance):
    rows.sort(key=lambda r:(r['frame'],r['method_id']))
    timings.sort(key=lambda r:(r['frame'],r['method_id'],r['repeat']))
    for name,data in zip(TABLES,(rows,timings)):
        write_csv(directory/name,data)
    p={**provenance,'table_sha256':{n:sha(directory/n) for n in TABLES}}
    (directory/PROVENANCE).write_text(json.dumps(p,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')


def scope_provenance():
    return dict(schema_version=1,sequence='02',data_group='test',seed=SEED,frames=list(TEST),
                methods=list(METHODS),repeats=REPEATS,final_pipeline_sha256=FINAL_SHA256,
                reference_files_read=0,test_images_processed=len(TEST),development_warmups=2)


def smoke():
    """Synthetic artifact and determinism checks; no real dataset or Git access."""
    raw=np.zeros((16,16),np.uint8); raw[2:6,2:6]=80
    def fake(image,method):
        a=(image>0).astype(np.int32)
        return Prediction(method,a,1,{'threshold':0.},())
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp); rows=[];times=[]
        for f in TEST:
            for m in METHODS:
                p,ns=repeat_method(raw,m,predictor=fake)
                r=manifest_row(d,f,m,raw_digest(raw),p); rows.append(r)
                times.extend(dict(frame=f,method_id=m,repeat=i,elapsed_ns=t,label_sha256=r['label_sha256'],fallbacks=r['fallbacks'])
                             for i,t in enumerate(ns,1))
        save_tables(d,rows,times,scope_provenance())
        a,b,_=verify_test_bundle(d,shape=raw.shape)
        require(len(a)==30 and len(b)==90,'Synthetic coverage failed')
        with (d/rows[0]['artifact']).open('ab') as stream: stream.write(b'tamper')
        try: verify_test_bundle(d,shape=raw.shape)
        except ValueError: pass
        else: raise AssertionError('Tampered map accepted')
    counter=0
    def unstable(image,method):
        nonlocal counter
        counter+=1; p=fake(image,method); p.labels[p.labels>0]=counter
        return p
    try: repeat_method(raw,FINAL,predictor=unstable)
    except ValueError: pass
    else: raise AssertionError('Nondeterministic output accepted')
    print('Synthetic bundle: 30 maps / 90 timings | tamper rejection / nondeterminism: PASS')
    print('Smoke: PASS | Dataset access: 0 | Reference access: 0 | Persistent writes: 0')


def main(check_only=False,preflight=False):
    root=Path(__file__).resolve().parents[1]; output=root/'outputs'; target=output/BUNDLE
    record,commit=verify_frozen(root,generating=not check_only)
    print('Committed freeze / 53 source files / selection / validation bundle: PASS',flush=True)
    if check_only:
        if target.exists():
            a,b,_=verify_test_bundle(target,root)
            print(f'Existing test bundle: PASS ({len(a)} maps / {len(b)} timings)')
            print('Provenance SHA-256:',sha(target/PROVENANCE))
        print('Check-only: PASS | Raw/reference images read: 0 | Writes: 0')
        return
    require(not target.exists(),'Test bundle already exists; refusing overwrite')
    # Single, explicit raw-image loader. No reference access even in preflight.
    from .dataset import DATASET_PATH,load_image
    raw=load_image(DATASET_PATH/'01'/f't{DEV[0]:03d}.tif')
    require(raw.shape==SHAPE,'Development image shape mismatch')
    development_control(root,raw,REPEATS if preflight else 1)
    if preflight:
        print('Preflight: PASS | Development runs: 6 | Test images: 0 | References: 0 | Writes: 0')
        return
    sources={**record['frozen_source_sha256'],MODULE:sha(root/MODULE)}
    provenance={**scope_provenance(),'freeze_commit':commit,'prediction_input_sha256':frozen_inputs(record),
                'source_sha256':sources,'baseline_control_sha256':sha(root/CONTROL),
                'python':sys.version,'platform':platform.platform(),
                'packages':{p:version(p) for p in ('numpy','scipy','scikit-image','pandas','tifffile')},
                'timing_scope':'predict_method only; perf_counter_ns; no I/O or evaluation',
                'execution_order':'alternate method order by frame index'}
    with tempfile.TemporaryDirectory(prefix='.test-',dir=output) as tmp:
        staging=Path(tmp)/BUNDLE;staging.mkdir();rows=[];times=[]
        for index,f in enumerate(TEST):
            raw=load_image(DATASET_PATH/'02'/f't{f:03d}.tif')
            require(raw.shape==SHAPE,'Test image shape mismatch')
            digest=raw_digest(raw)
            for method in (METHODS if index%2==0 else METHODS[::-1]):
                p,ns=repeat_method(raw,method)
                r=manifest_row(staging,f,method,digest,p);rows.append(r)
                times.extend(dict(frame=f,method_id=method,repeat=i,elapsed_ns=t,label_sha256=r['label_sha256'],fallbacks=r['fallbacks'])
                             for i,t in enumerate(ns,1))
                print(f't{f:03d}.tif {method}: count={p.cell_count} | deterministic 3/3 | fallbacks={p.fallbacks}',flush=True)
        save_tables(staging,rows,times,provenance)
        verify_test_bundle(staging,root)
        require(not target.exists(),'Test bundle already exists; refusing overwrite')
        staging.rename(target)
    print('Test images: 15 | Prediction maps: 30 | Timing runs: 90 | Warmups: 2')
    print('Determinism checks: 30/30 | Reference files read: 0')
    print('Test prediction bundle: PASS |',target)
    print('Provenance SHA-256:',sha(target/PROVENANCE))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only',action='store_true')
    modes.add_argument('--preflight',action='store_true')
    modes.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.smoke: smoke()
    else: main(args.check_only,args.preflight)

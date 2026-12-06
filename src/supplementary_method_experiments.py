"""Commit 15: post-test, development-only mandatory method comparisons.
These experiments are NOT candidates for the already frozen final pipeline.
Run as python -m src.supplementary_method_experiments.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import math
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy import ndimage as ndi

from .candidate_registry import DEV, SEED, require, integer, read_rows
from .candidate_development_replay import label_digest
from .candidate_validation_predictions import raw_digest, sha
from .adaptive_watershed import evaluate_instances

PHASE = 'post_test_supplementary_development'
METHODS = ('BASELINE','SH-001','FT-001','FT-002','FT-003','FT-004')
FIXED = dict(zip(METHODS[2:], (16,32,64,128)))
KERNEL = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.int32)
CONTROL = 'outputs/filter_order_results.csv'
INVENTORY = 'outputs/dataset_inventory.csv'
RESULTS = 'supplementary_method_results.csv'
SUMMARY = 'supplementary_method_summary.csv'
FIGURES = 'supplementary_methods'
SHAPE = (1024,1024)


def validate_image(raw):
    require(isinstance(raw,np.ndarray) and raw.ndim==2 and raw.size>0 and raw.dtype==np.uint8,
            'Expected nonempty 2D uint8 image')


def sharpen(raw):
    """Signed convolution, mirror (no repeated edge), clip before uint8 cast."""
    validate_image(raw)
    return np.clip(ndi.convolve(raw.astype(np.int32), KERNEL, mode='mirror'),0,255).astype(np.uint8)


def fixed_labels(raw,threshold):
    validate_image(raw)
    require(type(threshold) is int and 0<=threshold<=255,'Invalid fixed threshold')
    return ndi.label(raw>threshold,structure=np.ones((3,3),dtype=bool))[0].astype(np.int32,copy=False)


def original_otsu(raw):
    from .test_prediction_generation import predict_method
    p=predict_method(raw,'BASELINE')
    return p.labels,p.cell_count,p.diagnostics['threshold']


def predict(raw,method,otsu=original_otsu):
    validate_image(raw)
    require(method in METHODS,'Unknown supplementary method')
    processed=sharpen(raw) if method=='SH-001' else raw
    if method in FIXED:
        threshold=FIXED[method]; labels=fixed_labels(processed,threshold)
        count=int(labels.max(initial=0))
    else:
        labels,count,threshold=otsu(processed)
    return processed,labels,int(count),float(threshold)


def timed_prediction(raw,method,otsu=original_otsu):
    before=raw_digest(raw)
    start=perf_counter_ns(); processed,labels,count,threshold=predict(raw,method,otsu); elapsed=perf_counter_ns()-start
    require(elapsed>0 and raw_digest(raw)==before,'Invalid timing or raw mutation')
    require(labels.dtype==np.int32 and labels.shape==raw.shape and np.all(labels>=0)
            and count==np.unique(labels[labels>0]).size,'Invalid instance output')
    require(math.isfinite(threshold) and 0<=threshold<=255 and np.array_equal(labels>0,processed>threshold),
            'Threshold / foreground mismatch')
    return processed,labels,count,threshold,elapsed


def controls(root):
    historical=[r for r in read_rows(root/CONTROL) if r['experiment_id']=='MX-TR-000-FL-000-CONTROL']
    require(len(historical)==len(DEV) and tuple(sorted(integer(r['frame']) for r in historical))==DEV,
            'Historical control coverage mismatch')
    require(all(r['sequence']=='01' and r['data_group']=='development' and integer(r['seed'])==SEED
                and r['filename']==f"t{integer(r['frame']):03d}.tif" for r in historical),'Historical control scope mismatch')
    inventory=[r for r in read_rows(root/INVENTORY) if r['sequence']=='01' and integer(r['frame']) in DEV]
    require(len(inventory)==len(DEV) and tuple(sorted(integer(r['frame']) for r in inventory))==DEV,
            'Development inventory coverage mismatch')
    require(all(r['filename']==f"t{integer(r['frame']):03d}.tif" and integer(r['width'])==1024
                and integer(r['height'])==1024 and r['dtype']=='uint8' for r in inventory),'Invalid inventory metadata')
    return ({integer(r['frame']):r for r in historical},{integer(r['frame']):r for r in inventory})


def verify_inputs(root):
    from .independent_test_evaluation import verify_access_gate
    from .final_performance_comparison import analyze, checked_tables
    from .test_prediction_generation import git
    verify_access_gate(root)
    analyze(checked_tables(root/'outputs'))
    # Inventory and historical baseline must match the research-closing commit.
    for name in (CONTROL,INVENTORY):
        require(hashlib.sha256(git(root,'show','4d28f63:'+name)).hexdigest()==sha(root/name),
                f'Historical source changed: {name}')
    return controls(root)


def compare_control(labels,count,threshold,old):
    require(count==integer(old['predicted_count']) and np.count_nonzero(labels)==integer(old['foreground_pixels'])
            and threshold==float(old['threshold_bright']),'Historical baseline mismatch')


def score(frame,method,labels,count,threshold,elapsed,reference):
    require(frame in DEV and method in METHODS,'Non-development experiment')
    metrics,_=evaluate_instances(labels,reference)
    require(metrics['predicted_count']==count,'Evaluator count mismatch')
    error=count-metrics['reference_count']
    return dict(sequence='01',data_group='development',seed=SEED,frame=frame,filename=f't{frame:03d}.tif',
                experiment_id=method,experiment_phase=PHASE,eligible_for_final_selection=False,
                preprocessing='laplacian_sharpen_3x3_mirror_clip' if method=='SH-001' else 'none',
                segmentation='fixed' if method in FIXED else 'otsu',connectivity=8,threshold_bright=threshold,
                **{k:(int(v) if isinstance(v,np.integer) else v) for k,v in metrics.items()},
                error=error,absolute_error=abs(error),squared_error=error**2,
                foreground_pixels=int(np.count_nonzero(labels)),processing_time_ms=elapsed/1e6,
                label_sha256=label_digest(labels))


def summarize(rows,frames=DEV):
    require(len(rows)==len(frames)*len(METHODS) and {(r['frame'],r['experiment_id']) for r in rows}==
            {(f,m) for f in frames for m in METHODS},'Unexpected experiment coverage')
    result=[]
    for m in METHODS:
        group=[r for r in rows if r['experiment_id']==m]; n=len(group)
        require(all(r['data_group']=='development' and r['sequence']=='01' and r['experiment_phase']==PHASE
                    and r['eligible_for_final_selection'] is False for r in group),'Unexpected experiment scope')
        tp=sum(r['marker_tp'] for r in group); fp=sum(r['marker_fp'] for r in group); fn=sum(r['marker_fn'] for r in group)
        errors=[r['error'] for r in group]
        result.append(dict(experiment_id=m,experiment_phase=PHASE,eligible_for_final_selection=False,images=n,
            reference_total=tp+fn,predicted_total=tp+fp,tp=tp,fp=fp,fn=fn,mae=sum(map(abs,errors))/n,
            rmse=math.sqrt(sum(e*e for e in errors)/n),bias=sum(errors)/n,exact_count_accuracy_pct=100*sum(e==0 for e in errors)/n,
            marker_precision_micro=tp/(tp+fp) if tp+fp else 0.,marker_recall_micro=tp/(tp+fn) if tp+fn else 0.,
            marker_f1_micro=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,marker_f1_macro=sum(r['marker_f1'] for r in group)/n,
            mean_processing_ms=sum(r['processing_time_ms'] for r in group)/n))
    return result


def read_development(root,frame,inventory):
    require(frame in DEV,'Only selected development frames permitted')
    from .dataset import DATASET_PATH,load_image
    path=DATASET_PATH/'01'/f't{frame:03d}.tif'
    require(sha(path)==inventory[frame]['sha256'],'Development TIFF digest changed')
    raw=load_image(path); validate_image(raw)
    require(raw.shape==SHAPE,'Unexpected development image shape')
    return raw


def read_reference(frame):
    require(frame in DEV,'Only development references permitted')
    import tifffile
    from .ground_truth import get_reference_path
    return tifffile.imread(get_reference_path('01',frame,'development'))


def run_frames(root,frames,historical,inventory,raw_reader=read_development,ref_reader=read_reference,otsu=original_otsu):
    require(tuple(frames) in (DEV,(DEV[0],)),'Unexpected run scope')
    rows=[]; visual=None
    for frame in frames:
        raw=raw_reader(root,frame,inventory); predictions=[]
        for method in METHODS:
            p,l,c,t,ns=timed_prediction(raw,method,otsu)
            if method=='BASELINE':compare_control(l,c,t,historical[frame])
            predictions.append((method,p,l,c,t,ns))
        reference=ref_reader(frame)
        require(reference.shape==raw.shape and np.unique(reference[reference>0]).size==integer(historical[frame]['reference_count']),
                'Development reference mismatch')
        for method,p,l,c,t,ns in predictions:
            rows.append(score(frame,method,l,c,t,ns,reference))
        if frame==DEV[0]:visual=(raw,predictions,reference)
    return rows,summarize(rows,frames),visual


def csv_bytes(rows):
    out=io.StringIO(newline=''); w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader()
    for r in rows:w.writerow({k:f'{v:.12f}' if isinstance(v,float) else v for k,v in r.items()})
    return out.getvalue().encode('utf-8')


def figures(directory,visual,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw,predictions,reference=visual
    fig,axes=plt.subplots(2,4,figsize=(15,8),layout='constrained')
    ax=axes.ravel(); ax[0].imshow(raw,cmap='gray',vmin=0,vmax=255); ax[0].set_title('Raw t011')
    ax[1].imshow(predictions[1][1],cmap='gray',vmin=0,vmax=255); ax[1].set_title('SH-001 sharpened')
    for a,(m,p,l,c,t,ns) in zip(ax[2:],predictions):
        a.imshow(l>0,cmap='gray',vmin=0,vmax=1); a.set_title(f'{m} | T={t:g} | n={c}')
    for a in ax:a.axis('off')
    fig.suptitle('Post-test supplementary methods | development only'); fig.savefig(directory/'t011_method_comparison.png',dpi=140); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    names=[r['experiment_id'] for r in summary]
    axes[0].bar(names,[r['mae'] for r in summary]); axes[0].set_ylabel('MAE (cells/frame)')
    axes[1].bar(names,[r['marker_f1_micro'] for r in summary]); axes[1].set_ylabel('Marker Micro F1'); axes[1].set_ylim(0,1)
    for a in axes:a.tick_params(axis='x',rotation=35)
    fig.suptitle('Development-only supplementary comparisons'); fig.savefig(directory/'supplementary_summary.png',dpi=140); plt.close(fig)


def smoke():
    raw=np.array([[0,0,0],[0,100,0],[0,0,0]],dtype=np.uint8)
    before=raw.copy(); sharp=sharpen(raw)
    require(sharp[1,1]==255 and np.count_nonzero(sharp)==1 and np.array_equal(raw,before),'Signed clipping failed')
    flat=np.full((5,5),42,np.uint8); require(np.array_equal(sharpen(flat),flat),'Constant preservation failed')
    a=np.array([[17,16,0],[0,17,0],[0,0,16]],np.uint8); l=fixed_labels(a,16)
    require(l.max()==1 and np.count_nonzero(l)==2,'Strict threshold / diagonal connectivity failed')
    require(not fixed_labels(flat,128).any(),'Empty foreground failed')
    def fake_otsu(im):
        lab=fixed_labels(im,32); return lab,int(lab.max()),32
    for m in METHODS:timed_prediction(a,m,fake_otsu)
    print('Smoke: PASS | Signed clipping / constant image / strict threshold / 8-connectivity / six methods')
    print('Dataset access: 0 | Reference access: 0 | Writes: 0')


def main():
    parser=argparse.ArgumentParser(description=__doc__); modes=parser.add_mutually_exclusive_group()
    for option in ('smoke','check-only','preflight'):modes.add_argument('--'+option,action='store_true')
    args=parser.parse_args()
    if args.smoke:smoke(); return
    root=Path(__file__).resolve().parents[1]; historical,inventory=verify_inputs(root)
    print('Frozen research / committed test bundle / historical development controls: PASS')
    if args.check_only:
        print('Check-only: PASS | Raw/reference images read: 0 | Writes: 0'); return
    out=root/'outputs'
    if not args.preflight:
        require(not any((out/n).exists() for n in (RESULTS,SUMMARY)),'Supplementary CSV already exists; no overwrite')
    frames=(DEV[0],) if args.preflight else DEV
    rows,summary,visual=run_frames(root,frames,historical,inventory)
    if args.preflight:
        for r in rows:print(f"{r['experiment_id']}: T={r['threshold_bright']:g} | count={r['predicted_count']} | TP/FP/FN={r['marker_tp']}/{r['marker_fp']}/{r['marker_fn']}")
        print('Preflight: PASS | Development images/references: 1/1 | Records: 6 | Validation/test images/references: 0 | Writes: 0'); return
    require(all(r['reference_total']==222 for r in summary),'Unexpected reference denominator')
    verify_inputs(root)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp=Path(tmp); figures(tmp,visual,summary)
        for name,records in ((RESULTS,rows),(SUMMARY,summary)):
            with (out/name).open('xb') as f:f.write(csv_bytes(records))
        dest=out/'figures'/FIGURES; dest.mkdir(parents=True,exist_ok=True)
        for p in tmp.glob('*.png'):p.replace(dest/p.name)
    for r in summary:print(f"{r['experiment_id']}: MAE={r['mae']:.6f} | RMSE={r['rmse']:.6f} | F1={r['marker_f1_micro']:.6f}")
    print('Supplementary experiments: PASS | Records: 60 | Summaries: 6 | Figures: 2')
    print('Development images/references: 10/10 | Validation/test images/references: 0 | Final selection unchanged')

if __name__=='__main__':main()

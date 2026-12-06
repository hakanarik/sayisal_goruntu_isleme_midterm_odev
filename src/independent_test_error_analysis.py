"""Post-lock visual/object audit: never predicts or tunes any algorithm."""
from __future__ import annotations
import argparse
import tempfile
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries
from .candidate_registry import TEST, SEED, integer, require, read_rows
from .candidate_development_replay import label_digest, write_csv
from .candidate_validation_predictions import raw_digest, sha
from .independent_test_evaluation import (verify_access_gate, load_labels, evaluate_instances,
    METHODS, BASELINE, FINAL, BUNDLE, PROVENANCE_SHA256, MANIFEST_SHA256)

EXPECTED = {'test_results.csv':'cc13ba87f911d482bacc1fca49b7045014259a2618b906352cc317419d95441d',
    'outputs/independent_test_results.csv':'1a7c418b87123dc5d804620317715f3e25db1171307a302c83ac9adb847f6730',
    'outputs/independent_test_summary.csv':'bcfc760b62ec6457ca5abaac49b9123df9736277d4962be48e03ac0734951efd',
    'test_predictions_locked.csv':MANIFEST_SHA256}
OBJECTS='independent_test_final_objects.csv'
ERRORS='independent_test_final_errors.csv'
FIGURES='independent_test_errors'

def check_evaluation(root):
    for name,digest in EXPECTED.items():
        require(sha(root/name)==digest, f'Frozen evaluation changed: {name}')
    rows=read_rows(root/'outputs/independent_test_results.csv')
    by={(integer(r['frame']),r['method_id']):r for r in rows}
    require(len(rows)==30 and set(by)=={(f,m) for f in TEST for m in METHODS},'Invalid evaluation coverage')
    return by

def audit_instances(labels, reference, frame):
    """Reproduce the frozen evaluator graph, retaining individual matches and geometry."""
    metrics,matched_ref=evaluate_instances(labels,reference)
    pids=np.unique(labels[labels>0]); n=len(pids)
    marked=reference>0
    rids,inverse,areas=np.unique(reference[marked],return_inverse=True,return_counts=True)
    m=len(rids)
    predicted=labels[marked]; pos=predicted>0
    rows=inverse[pos].astype(np.int64); cols=np.searchsorted(pids,predicted[pos]).astype(np.int64)
    codes,sizes=np.unique(rows*(n+1)+cols,return_counts=True)
    r,c=codes//(n+1),codes%(n+1); eligible=sizes*2>areas[r]
    matches=np.full(m,-1,dtype=np.int64)
    if eligible.any():
        graph=csr_matrix((np.ones(int(eligible.sum()),dtype=np.int8),(r[eligible],c[eligible])),shape=(m,n))
        matches=maximum_bipartite_matching(graph,perm_type='column')
    require(set(map(int,rids[matches>=0]))==matched_ref,'Reference matching disagreement')
    reverse={int(j):i for i,j in enumerate(matches) if j>=0}
    result=[]
    for side,ids,arr in [('reference',rids,reference),('prediction',pids,labels)]:
        # Compact labels for geometry only, preserving all original IDs, including touching instances.
        compact=np.zeros(arr.shape,np.int32); fg=arr>0
        compact[fg]=np.searchsorted(ids,arr[fg])+1
        for prop in regionprops(compact):
            i=prop.label-1; rid=int(ids[i]); area=int(prop.area)
            idx=np.flatnonzero(r==i if side=='reference' else c==i)
            other=(int(matches[i]) if side=='reference' else reverse.get(i,-1))
            matched=other>=0; y0,x0,y1,x1=map(int,prop.bbox)
            overlap=int(sizes[idx].sum()); count=len(idx); ec=int(eligible[idx].sum())
            status='TP' if matched else ('FN' if side=='reference' else 'FP')
            evidence=('matched' if matched else 'no_overlap' if not count else 'eligible_but_unmatched' if ec
                else 'multiple_partial_components' if side=='reference' and count>1
                else 'multiple_reference_overlap_no_eligible_match' if side=='prediction' and count>1
                else 'insufficient_reference_overlap')
            result.append(dict(sequence='02',data_group='test',seed=SEED,frame=frame,method_id=FINAL,
                side=side,object_id=rid,status=status,matched_id=int((pids if side=='reference' else rids)[other]) if matched else '',
                area_px=area,centroid_y=float(prop.centroid[0]),centroid_x=float(prop.centroid[1]),
                y_min=y0,x_min=x0,y_max_exclusive=y1,x_max_exclusive=x1,
                border_touching=y0==0 or x0==0 or y1==arr.shape[0] or x1==arr.shape[1],
                overlap_count=count,eligible_count=ec,overlap_pixels=overlap,coverage_fraction=overlap/area,
                evidence=evidence,provenance_sha256=PROVENANCE_SHA256))
    require(len(result)==m+n and sum(x['status']=='FP' for x in result)==metrics['marker_fp'] and
            sum(x['status']=='FN' for x in result)==metrics['marker_fn'] and
            sum(x['status']=='TP' for x in result)==2*metrics['marker_tp'],'Object audit totals disagree')
    return result

def collect(directory, manifest, details, raw_loader, reference_loader):
    by={(integer(r['frame']),r['method_id']):r for r in manifest}
    raw={}; maps={}; refs={}; objects=[]
    for f in TEST:
        raw[f]=raw_loader(f)
        for method in METHODS:
            row=by[f,method]; detail=details[f,method]
            require(raw_digest(raw[f])==row['raw_sha256']==detail['raw_sha256'],f'Raw hash mismatch: {f}')
            maps[f,method]=load_labels(directory,row)
            require(row['label_sha256']==detail['label_sha256'] and row['artifact_sha256']==detail['artifact_sha256'],'Evaluation map mismatch')
    for f in TEST:
        ref=reference_loader(f); refs[f]=ref
        require(ref.shape==raw[f].shape and ref.dtype.kind in 'iu' and np.all(ref>=0),'Invalid reference')
        for method in METHODS:
            d=details[f,method]; lab=maps[f,method]
            require(label_digest(ref)==d['reference_label_sha256'],'Reference hash mismatch')
            metrics,matched=evaluate_instances(lab,ref)
            for k,v in metrics.items():
                require(abs(float(d[k])-float(v))<=1e-9,f'Evaluation mismatch {f}/{method}/{k}')
            require(';'.join(map(str,sorted(matched)))==d['matched_reference_ids'],'Matched IDs mismatch')
        objects.extend(audit_instances(maps[f,FINAL],ref,f))
    errors=[x for x in objects if x['status']!='TP']
    require(len(objects)==852 and len(errors)==16 and sum(x['status']=='FN' for x in errors)==3,'Frozen object totals disagree')
    return raw,maps,refs,objects,errors

def overlay(raw, layers, limits):
    lo,hi=limits
    gray=np.clip((raw.astype(float)-lo)/max(hi-lo,1),0,1)
    rgb=np.repeat(gray[:,:,None],3,axis=2)
    for labels,color in layers:
        boundary=find_boundaries(labels,mode='inner',background=0)
        rgb[boundary]=color
    return rgb

def render(directory,raw,maps,refs,errors,details):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True,exist_ok=True)
    green=(.2,1,.35); cyan=(0,.85,1); orange=(1,.65,0); red=(1,.18,.2)
    def limits(f): return (float(np.min(raw[f])),float(np.percentile(raw[f],99.8)))
    for f in TEST:
        ref=refs[f]; pred=maps[f,FINAL]; base=maps[f,BASELINE]; lim=limits(f)
        errs=[x for x in errors if x['frame']==f]
        fn=np.where(np.isin(ref,[x['object_id'] for x in errs if x['status']=='FN']),ref,0)
        fp=np.where(np.isin(pred,[x['object_id'] for x in errs if x['status']=='FP']),pred,0)
        d=details[f,FINAL]; b=details[f,BASELINE]
        fig,axes=plt.subplots(2,2,figsize=(10,10),layout='constrained')
        panels=[(raw[f],'Raw image'),(overlay(raw[f],[(ref,cyan)],lim),f'TRA markers: {d["reference_count"]}'),
            (overlay(raw[f],[(base,orange)],lim),f'Baseline: {b["predicted_count"]} | TP {b["marker_tp"]}'),
            (overlay(raw[f],[(pred,green),(fn,red),(fp,orange)],lim),f'CP-004: {d["predicted_count"]} | TP {d["marker_tp"]}, FP {d["marker_fp"]}, FN {d["marker_fn"]}')]
        for ax,(img,title) in zip(axes.flat,panels):
            ax.imshow(img,cmap='gray',vmin=lim[0] if img.ndim==2 else None,vmax=lim[1] if img.ndim==2 else None)
            ax.set_title(title); ax.axis('off')
        fig.suptitle(f'Sequence 02 / t{f:03d} — frozen predictions\nCyan: TRA marker | Green: final | Orange: unmatched prediction (final panel) | Red: missed marker')
        fig.savefig(directory/f't{f:03d}_test_comparison.png',dpi=130); plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(13,13),layout='constrained')
    for ax,e in zip(axes.flat,errors):
        f=e['frame']; ref=refs[f]; pred=maps[f,FINAL]; lim=limits(f)
        highlight=np.where((ref if e['status']=='FN' else pred)==e['object_id'],e['object_id'],0)
        img=overlay(raw[f],[(ref,cyan),(pred,green),(highlight,red if e['status']=='FN' else orange)],lim)
        y,x=e['centroid_y'],e['centroid_x']; radius=max(45,(e['y_max_exclusive']-e['y_min'])//2+15,(e['x_max_exclusive']-e['x_min'])//2+15)
        y0=max(0,int(y)-radius); y1=min(img.shape[0],int(y)+radius+1); x0=max(0,int(x)-radius); x1=min(img.shape[1],int(x)+radius+1)
        ax.imshow(img[y0:y1,x0:x1]); ax.set_title(f"t{f:03d} {e['status']} #{e['object_id']}\n{e['evidence'].replace('_',' ')}",fontsize=9); ax.axis('off')
    fig.suptitle('CP-004: all 16 unmatched observations | cyan TRA / green prediction / orange FP / red FN')
    fig.savefig(directory/'final_error_montage.png',dpi=150); plt.close(fig)

def persist(output,objects,errors):
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        for name,rows in [(OBJECTS,objects),(ERRORS,errors)]:
            p=Path(tmp)/name; write_csv(p,rows)
            dest=output/name
            require(not dest.exists() or dest.read_bytes()==p.read_bytes(),f'Existing audit differs: {name}')
        for name in (OBJECTS,ERRORS):
            dest=output/name
            if not dest.exists():
                with dest.open('xb') as fh: fh.write((Path(tmp)/name).read_bytes())

def main(check_only=False):
    root=Path(__file__).resolve().parents[1]; output=root/'outputs'; directory=output/BUNDLE
    manifest,_,_,commit=verify_access_gate(root); details=check_evaluation(root)
    print(f'Committed gate {commit[:7]} / frozen evaluation CSVs: PASS')
    if check_only:
        print('Check-only: PASS | Raw/reference images read: 0 | Writes: 0'); return
    from .dataset import DATASET_PATH,load_image
    import tifffile
    def raw_loader(f): return load_image(DATASET_PATH/'02'/f't{f:03d}.tif')
    def ref_loader(f): return tifffile.imread(DATASET_PATH/'02_GT'/'TRA'/f'man_track{f:03d}.tif')
    raw,maps,refs,objects,errors=collect(directory,manifest,details,raw_loader,ref_loader)
    verify_access_gate(root); check_evaluation(root)
    persist(output,objects,errors)
    render(output/'figures'/FIGURES,raw,maps,refs,errors,details)
    print('Final object audit: 852 observations | FP=13 | FN=3 | 16 figures | New predictions=0')
    print('Independent test error analysis: PASS')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--check-only',action='store_true'); main(parser.parse_args().check_only)

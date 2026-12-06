"""Commit 10 step 5D: full-image annular matched-filter experiment.

A geometric disk proposal is NOT a measured cell boundary. No references
are inputs to prediction. Development-only runner, WS-007/LC-000/BO-000
frozen control. All pre-existing instance labels remain unchanged.
"""
from dataclasses import dataclass
from itertools import product
import argparse
import hashlib
import math
import numpy as np
import pandas as pd
from scipy import ndimage as ndi, signal
from .object_geometry import estimate_object_scale
from .adaptive_watershed import POLICIES as WS_POLICIES, split_instances, evaluate_instances, STRUCT

@dataclass(frozen=True)
class Policy:
    experiment_id: str
    method: str
    seed_z: float=0.
    minimum_sectors: int=0

POLICIES=(Policy('AR-000','NONE'),)+tuple(Policy(f'AR-{i:03d}',m,z,s) for i,(m,z,s) in enumerate(product(('ANNULAR_BG','ANNULAR_CENTER_BG'),(3.,5.,7.),(5,7)),1))
SCALES=(.75,1.,1.25)
MAX_PEAKS=512

@dataclass
class Prepared:
    raw: np.ndarray
    baseline: np.ndarray
    scale: object
    clearance: np.ndarray
    responses: dict
    radii: tuple
    status: dict


def radial_regions(radius):
    reach=math.ceil(1.5*radius)
    y,x=np.mgrid[-reach:reach+1,-reach:reach+1]
    d=np.hypot(y,x)
    ring=(d>=.45*radius)&(d<=.95*radius)
    center=d<.40*radius
    outer=(d>=1.15*radius)&(d<=1.5*radius)
    disk=d<=radius
    sectors=np.floor((np.arctan2(y,x)+np.pi)*8/(2*np.pi)).astype(int)%8
    if not all(a.any() for a in (ring,center,outer,disk)):
        raise ValueError('Radius too small for annular regions.')
    return reach,ring,center,outer,disk,sectors


def annular_kernel(radius,method):
    _,ring,center,outer,_,_=radial_regions(radius)
    if method not in ('ANNULAR_BG','ANNULAR_CENTER_BG'): raise ValueError('Unknown annular method.')
    k=ring.astype(np.float64)/ring.sum()
    w=1. if method=='ANNULAR_BG' else .5
    k-=w*outer/outer.sum()
    k-=(1-w)*center/center.sum()
    return k.astype(np.float32)


def prepare(raw,labels):
    if not isinstance(raw,np.ndarray) or raw.ndim!=2 or raw.dtype!=np.uint8 or not raw.size: raise ValueError('Expected nonempty uint8 image.')
    if not isinstance(labels,np.ndarray) or labels.shape!=raw.shape or labels.dtype.kind not in 'iu' or np.any(labels<0) or int(labels.max())>np.iinfo(np.int32).max-MAX_PEAKS: raise ValueError('Invalid instance map.')
    base=labels.astype(np.int32,copy=True); image=raw.astype(np.float32)
    scale=estimate_object_scale(base>0); clearance=ndi.distance_transform_edt(base==0)
    p=Prepared(image,base,scale,clearance,{},(),{})
    if scale.status!='ok': return p
    radii=tuple(max(3.,scale.radius_px*f) for f in SCALES);p.radii=radii
    for method in ('ANNULAR_BG','ANNULAR_CENTER_BG'):
        maps=[]
        for radius in radii:
            reach=math.ceil(1.5*radius)
            valid=np.zeros(base.shape,bool)
            if min(base.shape)>2*reach: valid[reach:-reach,reach:-reach]=True
            bg=valid & (clearance>reach)
            if bg.sum()<max(100,math.ceil(scale.area_px)): break
            # Symmetric zero-sum kernel; only valid full-support centers scored.
            response=signal.fftconvolve(image,annular_kernel(radius,method),mode='same')
            vals=response[bg]; center=float(np.median(vals)); sd=1.4826*float(np.median(np.abs(vals-center)))
            if not np.isfinite(sd) or sd<=1e-6: break
            score=((response-center)/sd).astype(np.float32)
            # Candidate disks must not touch existing labels. All template
            # samples must be in-frame; outer ring may contain other objects,
            # but such samples are excluded during sector verification.
            score[~(valid & (clearance>radius+max(1.,.12*scale.radius_px)))]=-np.inf
            maps.append(score)
        if len(maps)==len(radii): p.responses[method]=np.stack(maps);p.status[method]='ok'
        else: p.status[method]='insufficient_or_degenerate_background'
    return p


def recover(p,policy):
    if policy not in POLICIES: raise ValueError('Unknown policy.')
    out=p.baseline.copy(); rows=[]; scale=p.scale
    meta=dict(scale_status=scale.status,scale_area_px=scale.area_px,scale_radius_px=scale.radius_px,response_status='not_required',candidate_peaks=0,accepted_objects=0,added_pixels=0)
    if policy.method=='NONE': return out,rows,meta
    status=p.status.get(policy.method,'scale_unavailable');meta['response_status']=status
    if status!='ok': return out,rows,meta
    stack=p.responses[policy.method];best=stack.max(axis=0);which=stack.argmax(axis=0)
    window=2*max(1,math.ceil(.45*scale.radius_px))+1
    peaks=(best>=policy.seed_z)&(best==ndi.maximum_filter(best,size=window,mode='constant',cval=-np.inf))
    labs,n=ndi.label(peaks,structure=STRUCT);meta['candidate_peaks']=int(n)
    if n>MAX_PEAKS: meta['response_status']='candidate_overflow';return out,rows,meta
    coords=[]
    for k,box in enumerate(ndi.find_objects(labs),1):
        pts=np.argwhere(labs[box]==k)+np.array([a.start for a in box]);y,x=map(int,pts[np.argmax(best[tuple(pts.T)])]);coords.append((float(best[y,x]),y,x))
    coords.sort(key=lambda a:(-a[0],a[1],a[2]))
    gap=max(1.,.12*scale.radius_px);blocked=ndi.distance_transform_edt(out==0)<=gap
    next_id=int(out.max())+1
    for score,y,x in coords:
        radius=p.radii[int(which[y,x])];reach,ring,center,outer,disk,sectors=radial_regions(radius)
        box=(slice(y-reach,y+reach+1),slice(x-reach,x+reach+1)); image=p.raw[box];occupied=out[box]>0
        if image.shape!=disk.shape: raise AssertionError('Invalid support bounds.')
        bg=outer&~occupied;size=int(disk.sum());valid_sectors=positive_sectors=0
        row=dict(seed_y=y,seed_x=x,seed_z=score,radius_px=radius,area_px=size,ring_mean=None,center_mean=None,background_mean=None,ring_background_contrast=None,ring_center_contrast=None,valid_sectors=0,positive_sectors=0,new_id=None,decision='')
        if np.any(disk&blocked[box]): row['decision']='existing_instance_proximity'
        elif bg.sum()<.5*outer.sum(): row['decision']='insufficient_outer_background'
        else:
            rm=float(image[ring].mean(dtype=np.float64));cm=float(image[center].mean(dtype=np.float64));bm=float(image[bg].mean(dtype=np.float64))
            for j in range(8):
                a=ring&(sectors==j);b=bg&(sectors==j);expected=outer&(sectors==j)
                if a.sum()<3 or b.sum()<max(3,math.ceil(.5*expected.sum())): continue
                valid_sectors+=1
                if image[a].mean(dtype=np.float64)>image[b].mean(dtype=np.float64): positive_sectors+=1
            row.update(ring_mean=rm,center_mean=cm,background_mean=bm,ring_background_contrast=rm-bm,ring_center_contrast=rm-cm,valid_sectors=valid_sectors,positive_sectors=positive_sectors)
            if rm<=bm: row['decision']='nonpositive_ring_background'
            elif policy.method=='ANNULAR_CENTER_BG' and rm<=cm: row['decision']='nonpositive_ring_center'
            elif positive_sectors<policy.minimum_sectors: row['decision']='sector_gate'
            else:
                out[box][disk]=next_id;blocked[box] |= ndi.distance_transform_edt(~disk)<=gap
                row.update(new_id=next_id,decision='accepted');next_id+=1;meta['accepted_objects']+=1;meta['added_pixels']+=size
        rows.append(row)
    assert np.array_equal(out[p.baseline>0],p.baseline[p.baseline>0])
    assert np.count_nonzero(out)-np.count_nonzero(p.baseline)==meta['added_pixels']
    assert len(np.unique(out[out>0]))==len(np.unique(p.baseline[p.baseline>0]))+meta['accepted_objects']
    return out,rows,meta


def smoke():
    rng=np.random.default_rng(31426);yy,xx=np.indices((256,256));labels=np.zeros(yy.shape,np.int32)
    raw=np.clip(np.rint(rng.normal(3,1.5,yy.shape)),0,255).astype(np.uint8)
    for i,(y,x) in enumerate(((35,35),(35,110),(35,185),(115,35),(190,35),(190,110)),1):
        mask=(yy-y)**2+(xx-x)**2<=15**2;labels[mask]=i;raw[mask]+=30
    background=raw.copy();dist=np.hypot(yy-135,xx-170);raw[(dist>=7)&(dist<=14)]+=4
    saved=raw.copy();old=labels.copy();p=prepare(raw,labels);assert p.scale.status=='ok'
    for method in ('ANNULAR_BG','ANNULAR_CENTER_BG'):
        kernel=annular_kernel(15,method);assert abs(float(kernel.sum()))<1e-6
        q=next(q for q in POLICIES if q.method==method and q.seed_z==7 and q.minimum_sectors==7)
        out,rows,meta=recover(p,q);assert out[135,170]>6,(method,meta,rows)
        assert np.array_equal(out[labels>0],labels[labels>0]);assert meta['accepted_objects']==1,(method,meta)
        out2,r2,m2=recover(p,q);assert np.array_equal(out,out2) and rows==r2 and meta==m2
        null,_,nullmeta=recover(prepare(background,labels),q);assert np.array_equal(null,labels),(method,nullmeta)
    assert np.array_equal(saved,raw) and np.array_equal(old,labels)
    assert np.array_equal(recover(p,POLICIES[0])[0],labels)
    zero=np.zeros_like(labels);assert recover(prepare(raw,zero),POLICIES[1])[2]['response_status']=='scale_unavailable'
    assert len(POLICIES)==13
    print('Annular kernels / weak ring recovery / no-ring control / existing instances / determinism / scale fallback: PASS')
    print('Policy registry: 13 | Dataset access: None | Annular recovery smoke: PASS')


def main(preflight=False):
    from .dataset import DATASET_PATH,PROJECT_ROOT,load_image
    from .selection import INVENTORY_PATH,OUTPUT_PATH as SELECTION_PATH,validate_selection
    from .ground_truth import get_reference_path
    from .morphology_visualization import validate_registry,SELECTION_SHA256
    from .pipeline_error_trace import FRAMES,PP,predict_stages,history_for,trace_objects,check_stages
    from .object_error_analysis import check_historical_metrics
    import tifffile
    if hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256: raise RuntimeError('Selection hash mismatch.')
    selection=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(selection,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=selection.loc[selection.data_group.eq('development')].sort_values('frame')
    if tuple(dev.frame)!=FRAMES or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all() or not all(r.filename==f't{r.frame:03d}.tif' for r in dev.itertuples()): raise PermissionError('Development selection mismatch.')
    output=PROJECT_ROOT/'outputs';registry=validate_registry(pd.read_csv(output/'filter_order_registry.csv'))
    chain=next(r for r in registry.itertuples(index=False) if r.experiment_id==PP);history=history_for(output)
    prev=pd.read_csv(output/'adaptive_watershed_results.csv',dtype={'sequence':str},keep_default_na=False)
    prev=prev.loc[prev.watershed_id.eq('WS-007')]
    if len(prev)!=10 or tuple(sorted(prev.frame))!=FRAMES or not prev.sequence.eq('01').all() or not prev.data_group.eq('development').all() or not prev.seed.eq(31426).all(): raise ValueError('WS-007 history mismatch.')
    prev=prev.set_index('frame'); ws=next(q for q in WS_POLICIES if q.experiment_id=='WS-007')
    def control(name,col,ident):
        t=pd.read_csv(output/name,dtype={'sequence':str},keep_default_na=False);t=t[t[col].eq(ident)]
        if len(t)!=10 or tuple(sorted(t.frame))!=FRAMES or not t.sequence.eq('01').all() or not t.data_group.eq('development').all() or not t.seed.eq(31426).all(): raise ValueError('Previous control history mismatch.')
        return t.set_index('frame')
    lc=control('low_contrast_results.csv','low_contrast_id','LC-000')
    bo=control('boundary_object_results.csv','boundary_id','BO-000')
    if preflight: dev=dev.iloc[:1]
    records=[];decisions=[]
    for item in dev.itertuples(index=False):
        frame=int(item.frame); raw=load_image(DATASET_PATH/'01'/item.filename);pair,masks=predict_stages(raw,chain)
        baseline,_,wsmeta=split_instances(masks['GEOMETRY'],masks['RECOVERY'],ws)
        prepared=prepare(raw,baseline);candidates=[recover(prepared,q) for q in POLICIES]
        # Evaluation starts only after all predictions for the frame exist.
        ref=tifffile.imread(get_reference_path('01',frame,'development'));audits,_=trace_objects(masks,ref)
        check_stages(audits,masks,ref,{k:v.loc[frame] for k,v in history.items()},pair)
        base,base_ids=evaluate_instances(baseline,ref);old=prev.loc[frame]
        for key,val in (base|{'accepted_splits':wsmeta['accepted_splits'],'added_pixels':wsmeta['added_pixels']}).items():
            if not np.isclose(float(old[key]),float(val),atol=5.1e-7,rtol=0): raise AssertionError(f'WS-007 historical mismatch: {frame} {key}')
        for t in (lc,bo):
            for key,val in base.items():
                if not np.isclose(float(t.loc[frame,key]),float(val),atol=5.1e-7,rtol=0): raise AssertionError(f'Prior control mismatch {frame} {key}')
        for q,(labels,rows,meta) in zip(POLICIES,candidates):
            metrics,matched=evaluate_instances(labels,ref);error=metrics['predicted_count']-metrics['reference_count']
            ctx=dict(sequence='01',data_group='development',seed=31426,frame=frame,annular_id=q.experiment_id,method=q.method,seed_z_threshold=q.seed_z,minimum_sectors=q.minimum_sectors)
            records.append(ctx|meta|metrics|dict(error=error,absolute_error=abs(error),gained_tp=len(matched-base_ids),lost_tp=len(base_ids-matched),
                gained_reference_ids='|'.join(map(str,sorted(matched-base_ids))),lost_reference_ids='|'.join(map(str,sorted(base_ids-matched)))))
            # Keep the reference-free per-candidate decision log unchanged.
            for row in rows:
                decisions.append(ctx|row)
        print(f'{item.filename}: 13 policies | 4 historical + 6 evaluator + WS-007 + LC-000 + BO-000 controls PASS',flush=True)
    table=pd.DataFrame(records);detail=pd.DataFrame(decisions,columns=[*ctx,'seed_y','seed_x','seed_z','radius_px','area_px','ring_mean','center_mean','background_mean','ring_background_contrast','ring_center_contrast','valid_sectors','positive_sectors','new_id','decision'])
    assert len(table)==len(dev)*len(POLICIES) and not table.duplicated(['frame','annular_id']).any()
    summary=[]
    for k,g in table.groupby('annular_id',sort=True):
        tp,fp,fn=map(int,g[['marker_tp','marker_fp','marker_fn']].sum())
        summary.append(dict(annular_id=k,method=g.method.iloc[0],seed_z_threshold=g.seed_z_threshold.iloc[0],minimum_sectors=g.minimum_sectors.iloc[0],images=len(g),
            fallbacks=int((~g.response_status.isin(['ok','not_required'])).sum()),accepted_objects=int(g.accepted_objects.sum()),added_pixels=int(g.added_pixels.sum()),tp=tp,fp=fp,fn=fn,
            marker_f1_micro=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.,mae=g.absolute_error.mean(),gained_tp=int(g.gained_tp.sum()),lost_tp=int(g.lost_tp.sum())))
    summary=pd.DataFrame(summary)
    if not preflight and tuple(summary.loc[summary.annular_id.eq('AR-000'),['tp','fp','fn']].iloc[0])!=(217,7,5): raise AssertionError('Frozen baseline mismatch.')
    print(summary.to_string(index=False))
    if not preflight:
        for name,t in [('results',table),('summary',summary),('candidate_decisions',detail)]: t.to_csv(output/f'annular_recovery_{name}.csv',index=False,float_format='%.6f')
    print(f'Development frames: {len(dev)} | Evaluations: {len(table)} | Summary: {len(summary)} | Candidate decisions: {len(detail)}')
    print('Validation/test images processed: 0 | Test references read: 0')
    print('Preflight: PASS (no CSV written)' if preflight else 'Annular recovery: PASS')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group();group.add_argument('--smoke',action='store_true');group.add_argument('--preflight',action='store_true');args=parser.parse_args();smoke() if args.smoke else main(args.preflight)

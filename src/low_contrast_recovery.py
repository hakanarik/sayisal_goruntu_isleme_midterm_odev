"""Commit 10 step 5B: reference-free multiscale weak-object discovery.

All proposals are generated on full images. Reference IDs and locations are
never inputs to detection. Existing instance IDs and pixels are preserved.
Development-only CLI; WS-007 is a provisional, frozen comparison baseline.
"""
from dataclasses import dataclass
from itertools import product
import argparse
import hashlib
import math

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops

from .object_geometry import estimate_object_scale
from .adaptive_watershed import POLICIES as WS_POLICIES, split_instances, evaluate_instances, STRUCT

@dataclass(frozen=True)
class RecoveryPolicy:
    experiment_id: str
    method: str
    seed_z: float = 0.
    support_fraction: float = 0.

POLICIES = (RecoveryPolicy('LC-000','NONE'),) + tuple(
    RecoveryPolicy(f'LC-{i:03d}', method, z, fraction)
    for i,(method,z,fraction) in enumerate(product(('DOG','LOG'),(3.,5.,7.),(.20,.35)),1)
)
SCALE_RATIOS = (.35,.50,.70)
MAX_PEAKS = 512

@dataclass
class Prepared:
    raw: np.ndarray
    baseline: np.ndarray
    scale: object
    clearance: np.ndarray
    responses: dict
    noise: dict
    status: dict


def prepare(raw, labels):
    """Compute scale and full-image standardized filter responses once."""
    if not isinstance(raw,np.ndarray) or raw.ndim!=2 or raw.dtype!=np.uint8 or not raw.size:
        raise ValueError('Expected nonempty uint8 image.')
    if not isinstance(labels,np.ndarray) or labels.shape!=raw.shape or labels.dtype.kind not in 'iu' or np.any(labels<0):
        raise ValueError('Expected nonnegative integer instance map.')
    if labels.size and int(labels.max()) > np.iinfo(np.int32).max-MAX_PEAKS:
        raise ValueError('Instance IDs too large for new labels.')
    base = labels.astype(np.int32,copy=True)
    image = raw.astype(np.float32)
    scale = estimate_object_scale(base>0)
    clearance = ndi.distance_transform_edt(base==0)
    result = Prepared(image,base,scale,clearance,{}, {}, {})
    if scale.status!='ok': return result
    radius = scale.radius_px
    # Robust noise calibration outside existing objects and their halos.
    bg = clearance >= radius
    if bg.sum() < max(100,math.ceil(scale.area_px)):
        result.status = {m:'insufficient_background' for m in ('DOG','LOG')}
        return result
    for method in ('DOG','LOG'):
        maps=[]; noise=[]
        for f in SCALE_RATIOS:
            sigma=max(1.,f*radius)
            if method=='DOG':
                response=ndi.gaussian_filter(image,sigma,mode='reflect')-ndi.gaussian_filter(image,2*sigma,mode='reflect')
            else:
                response=-(sigma**2)*ndi.gaussian_laplace(image,sigma,mode='reflect')
            vals=response[bg]; center=float(np.median(vals)); mad=float(np.median(np.abs(vals-center)))
            # A degenerate background provides no trustworthy standardization.
            robust_std=1.4826*mad
            if not np.isfinite(robust_std) or robust_std<=1e-6: break
            maps.append(((response-center)/robust_std).astype(np.float32));noise.append((center,robust_std,sigma))
        if len(maps)==len(SCALE_RATIOS):
            result.responses[method]=np.stack(maps);result.noise[method]=noise;result.status[method]='ok'
        else: result.status[method]='degenerate_background_response'
    return result


def recover(prepared, policy):
    """Add independently supported instances, never modifying baseline IDs."""
    if policy not in POLICIES: raise ValueError('Unknown policy.')
    p=prepared; output=p.baseline.copy(); rows=[]; scale=p.scale
    meta=dict(scale_status=scale.status,scale_area_px=scale.area_px,scale_radius_px=scale.radius_px,
              response_status='not_required',candidate_peaks=0,accepted_objects=0,added_pixels=0)
    if policy.method=='NONE': return output,rows,meta
    status=p.status.get(policy.method,'scale_unavailable')
    meta['response_status']=status
    if status!='ok': return output,rows,meta
    area,radius=scale.area_px,scale.radius_px
    stack=p.responses[policy.method]; best=stack.max(axis=0); which=stack.argmax(axis=0)
    # Suppress seeds around already detected objects; no coordinate-specific rules.
    allowed=(p.clearance>=.50*radius)
    margin=max(1,math.ceil(.50*radius))
    allowed[:margin]=False; allowed[-margin:]=False;allowed[:,:margin]=False;allowed[:,-margin:]=False
    # Regional maxima of full-image score, not maxima created by exclusion mask.
    window=2*max(1,math.ceil(.35*radius))+1
    peaks=(best==ndi.maximum_filter(best,size=window,mode='nearest')) & allowed & (best>=policy.seed_z)
    peak_labels,n=ndi.label(peaks,structure=STRUCT)
    meta['candidate_peaks']=int(n)
    if n>MAX_PEAKS:
        meta['response_status']='candidate_overflow';return output,rows,meta
    coords=[]
    for k,box in enumerate(ndi.find_objects(peak_labels),1):
        points=np.argwhere(peak_labels[box]==k);points+=np.array([s.start for s in box]);values=best[tuple(points.T)]
        y,x=map(int,points[np.argmax(values)]);coords.append((float(best[y,x]),y,x))
    coords.sort(key=lambda z:(-z[0],z[1],z[2]))
    next_id=int(output.max())+1
    reach=max(2,math.ceil(1.5*radius)); min_area=math.ceil(.25*area);max_area=math.ceil(1.8*area)
    gap=max(1.,.12*radius)
    # New instances may not overlap or directly touch baseline or prior additions.
    occupied=output>0
    blocked=ndi.distance_transform_edt(~occupied)<=gap
    for score,y,x in coords:
        si=int(which[y,x]);threshold=max(1.,policy.support_fraction*score)
        row=dict(seed_y=y,seed_x=x,seed_z=score,sigma_px=p.noise[policy.method][si][2],support_z=threshold,
                 area_px=0,solidity=None,mean_contrast=None,background_pixels=0,new_id=None,decision='')
        box=(slice(max(0,y-reach),min(output.shape[0],y+reach+1)),slice(max(0,x-reach),min(output.shape[1],x+reach+1)))
        yy,xx=np.ogrid[box[0].start:box[0].stop,box[1].start:box[1].stop]
        disk=(yy-y)**2+(xx-x)**2 <= (1.5*radius)**2
        region=(stack[si][box]>=threshold)&disk
        lab,_=ndi.label(region,structure=STRUCT); seed=lab[y-box[0].start,x-box[1].start]
        support=(lab==seed) if seed>0 else np.zeros(lab.shape,bool)
        size=int(support.sum());row['area_px']=size
        if size<min_area or size>max_area: row['decision']='area_gate'
        elif (np.any(support & ~ndi.binary_erosion(disk,structure=STRUCT,border_value=0))): row['decision']='support_truncated'
        elif np.any(support & blocked[box]): row['decision']='existing_instance_proximity'
        else:
            prop=regionprops(support.astype(np.uint8))[0];row['solidity']=float(prop.solidity)
            if prop.solidity<.65: row['decision']='solidity_gate'
            else:
                # Full support and local annulus are measured on raw intensities.
                ring_reach=reach+math.ceil(.65*radius)+2
                ring_box=(slice(max(0,y-ring_reach),min(output.shape[0],y+ring_reach+1)),slice(max(0,x-ring_reach),min(output.shape[1],x+ring_reach+1)))
                region_support=np.zeros(tuple(s.stop-s.start for s in ring_box),bool)
                sub=tuple(slice(a.start-b.start,a.stop-b.start) for a,b in zip(box,ring_box));region_support[sub]=support
                dist=ndi.distance_transform_edt(~region_support)
                ring=(dist>=.15*radius)&(dist<=.65*radius)&~occupied[ring_box]
                row['background_pixels']=int(ring.sum())
                if ring.sum()<max(20,math.ceil(.25*size)): row['decision']='insufficient_local_background'
                else:
                    contrast=float(p.raw[box][support].mean(dtype=np.float64)-p.raw[ring_box][ring].mean(dtype=np.float64));row['mean_contrast']=contrast
                    if contrast<=0: row['decision']='nonpositive_raw_contrast'
                    else:
                        output[box][support]=next_id;occupied[box][support]=True
                        # Update exclusion in enlarged ROI (exact for this support).
                        blocked[ring_box] |= dist<=gap
                        row.update(new_id=next_id,decision='accepted');next_id+=1
                        meta['accepted_objects']+=1;meta['added_pixels']+=size
        rows.append(row)
    assert np.array_equal(output[p.baseline>0],p.baseline[p.baseline>0])
    assert np.count_nonzero(output)-np.count_nonzero(p.baseline)==meta['added_pixels']
    assert len(np.unique(output[output>0]))==len(np.unique(p.baseline[p.baseline>0]))+meta['accepted_objects']
    return output,rows,meta


def smoke():
    rng=np.random.default_rng(31426);yy,xx=np.indices((256,256));lab=np.zeros(yy.shape,np.int32)
    raw=np.clip(np.rint(rng.normal(3,1.5,yy.shape)),0,255).astype(np.uint8)
    for i,(y,x) in enumerate(((35,35),(35,110),(35,185),(115,35),(190,35),(190,110)),1):
        support=(yy-y)**2+(xx-x)**2<=15**2;lab[support]=i;raw[support]+=30
    weak=(yy-135)**2+(xx-170)**2<=15**2;raw[weak]+=4
    original=raw.copy();saved=lab.copy();prepared=prepare(raw,lab)
    assert prepared.scale.status=='ok'
    for method in ('DOG','LOG'):
        policy=next(q for q in POLICIES if q.method==method and q.seed_z==5 and q.support_fraction==.20)
        out,rows,meta=recover(prepared,policy)
        assert np.any(out[weak]>6), (method,meta,rows)
        assert np.array_equal(out[lab>0],lab[lab>0])
        assert meta['accepted_objects']>=1 and meta['added_pixels']>0
        out2,rows2,meta2=recover(prepared,policy);assert np.array_equal(out,out2) and meta==meta2 and rows==rows2
    assert np.array_equal(raw,original) and np.array_equal(lab,saved)
    empty=np.zeros_like(lab);out,_,meta=recover(prepare(raw,empty),POLICIES[1]);assert not out.any() and meta['response_status']=='scale_unavailable'
    identity,_,_=recover(prepared,POLICIES[0]);assert np.array_equal(identity,lab)
    assert len(POLICIES)==13
    print('DoG / LoG weak blob recovery / baseline instance preservation / deterministic output / identity fallback: PASS')
    print('Policy registry: 13 | Dataset access: None | Low contrast smoke: PASS')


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
        for q,(labels,rows,meta) in zip(POLICIES,candidates):
            metrics,matched=evaluate_instances(labels,ref);error=metrics['predicted_count']-metrics['reference_count']
            ctx=dict(sequence='01',data_group='development',seed=31426,frame=frame,low_contrast_id=q.experiment_id,method=q.method,seed_z_threshold=q.seed_z,support_fraction=q.support_fraction)
            records.append(ctx|meta|metrics|dict(error=error,absolute_error=abs(error),gained_tp=len(matched-base_ids),lost_tp=len(base_ids-matched),
                gained_reference_ids='|'.join(map(str,sorted(matched-base_ids))),lost_reference_ids='|'.join(map(str,sorted(base_ids-matched)))))
            # Keep the reference-free per-candidate decision log unchanged.
            for row in rows:
                decisions.append(ctx|row)
        print(f'{item.filename}: 13 policies | 4 historical + 6 evaluator + WS-007 control PASS',flush=True)
    table=pd.DataFrame(records);detail=pd.DataFrame(decisions,columns=[*ctx,'seed_y','seed_x','seed_z','sigma_px','support_z','area_px','solidity','mean_contrast','background_pixels','new_id','decision'])
    assert len(table)==len(dev)*len(POLICIES) and not table.duplicated(['frame','low_contrast_id']).any()
    summary=[]
    for k,g in table.groupby('low_contrast_id',sort=True):
        tp,fp,fn=map(int,g[['marker_tp','marker_fp','marker_fn']].sum())
        summary.append(dict(low_contrast_id=k,method=g.method.iloc[0],seed_z_threshold=g.seed_z_threshold.iloc[0],support_fraction=g.support_fraction.iloc[0],images=len(g),
            fallbacks=int((~g.response_status.isin(['ok','not_required'])).sum()),accepted_objects=int(g.accepted_objects.sum()),added_pixels=int(g.added_pixels.sum()),tp=tp,fp=fp,fn=fn,
            marker_f1_micro=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.,mae=g.absolute_error.mean(),gained_tp=int(g.gained_tp.sum()),lost_tp=int(g.lost_tp.sum())))
    summary=pd.DataFrame(summary)
    if not preflight and tuple(summary.loc[summary.low_contrast_id.eq('LC-000'),['tp','fp','fn']].iloc[0])!=(217,7,5): raise AssertionError('Frozen baseline mismatch.')
    print(summary.to_string(index=False))
    if not preflight:
        for name,t in [('results',table),('summary',summary),('candidate_decisions',detail)]: t.to_csv(output/f'low_contrast_{name}.csv',index=False,float_format='%.6f')
    print(f'Development frames: {len(dev)} | Evaluations: {len(table)} | Summary: {len(summary)} | Candidate decisions: {len(detail)}')
    print('Validation/test images processed: 0 | Test references read: 0')
    print('Preflight: PASS (no CSV written)' if preflight else 'Low contrast recovery: PASS')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group();group.add_argument('--smoke',action='store_true');group.add_argument('--preflight',action='store_true');args=parser.parse_args();smoke() if args.smoke else main(args.preflight)

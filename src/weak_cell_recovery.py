"""Commit 08 step 4: recover independent weak LOW components, development only.

No ground truth, expected cell count, or reference-derived geometry is used by
recover(). Existing hysteresis components are preserved; this is an additive
ablation, not a method for splitting or deleting erroneous strong components.
"""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from src.thresholds import THRESHOLDS, estimate_thresholds, build_masks
from src.threshold_visualization import PREPROCESSING, SELECTION_SHA256, preprocess
from src.threshold_mask_experiment import evaluate_mask, summarize, STRUCTURE

# Selected from step 3 development results, plus a known failure stress control.
BASES = (('PP-004','TH-007'), ('PP-004','TH-004'), ('PP-003','TH-007'),
         ('PP-002','TH-007'), ('PP-000','TH-008'), ('PP-004','TH-008'))
POLICIES = ('WR-000','WR-001','WR-002','WR-003')


def recover(raw, masks):
    """Return four bool masks, candidate audit and frame-level diagnostics.

    Area scale is median area of plausible hysteresis components, calculated
    from the input only. Area and shape limits are exploratory constants.
    WR-001: area; WR-002: area + bbox extent; WR-003: both + raw local contrast.
    """
    if raw.ndim != 2 or raw.dtype != np.uint8 or not raw.size:
        raise ValueError('Expected nonempty 2D uint8 image.')
    low, high, base = (masks.low_mask, masks.high_mask, masks.hysteresis)
    if any(x.shape != raw.shape or x.dtype != bool for x in (low, high, base)):
        raise ValueError('Expected equally shaped boolean masks.')
    if np.any(high & ~base) or np.any(base & ~low):
        raise ValueError('Mask nesting failed.')
    lab, n = ndi.label(base, structure=STRUCTURE)
    sizes = np.bincount(lab.ravel(), minlength=n+1)[1:]
    # Avoid tiny fragments and enormous background regions when estimating scale.
    calibration = sizes[(sizes >= 64) & (sizes <= .02*raw.size)]
    scale = float(np.median(calibration)) if calibration.size >= 3 else np.nan
    weak_lab, nweak = ndi.label(low & ~base, structure=STRUCTURE)
    weak_sizes = np.bincount(weak_lab.ravel(), minlength=nweak+1)[1:]
    # A valid hysteresis mask must retain complete low connected components.
    if np.any(ndi.binary_dilation(base, structure=STRUCTURE) & (weak_lab > 0)):
        raise ValueError('Weak components unexpectedly touch hysteresis.')
    keep = {p: np.zeros(nweak+1, dtype=bool) for p in POLICIES[1:]}
    audit = []
    if np.isfinite(scale):
        lo, hi = max(16, .15*scale), 2.0*scale
        eligible = np.flatnonzero((weak_sizes >= lo) & (weak_sizes <= hi))+1
        boxes = ndi.find_objects(weak_lab) if eligible.size else []
        for i in eligible:
            box = boxes[i-1]
            area = int(weak_sizes[i-1])
            extent = area / ((box[0].stop-box[0].start)*(box[1].stop-box[1].start))
            radius = int(np.clip(round(.25*np.sqrt(area/np.pi)),3,15))
            region = tuple(slice(max(0,b.start-radius),min(dim,b.stop+radius))
                           for b,dim in zip(box,raw.shape))
            obj = weak_lab[region] == i
            # Exclude other LOW components and accepted foreground from background ring.
            ring = ndi.binary_dilation(obj, structure=STRUCTURE, iterations=radius) & ~low[region]
            pixels = raw[region]
            contrast = snr = np.nan
            if ring.sum() >= 20:
                bg = pixels[ring].astype(float)
                med = float(np.median(bg))
                noise = max(1., 1.4826*float(np.median(np.abs(bg-med))))
                contrast = float(np.median(pixels[obj]))-med
                snr = contrast/noise
            shape_ok = extent >= .35
            contrast_ok = bool(np.isfinite(snr) and contrast >= 2 and snr >= 2)
            keep['WR-001'][i] = True
            keep['WR-002'][i] = shape_ok
            keep['WR-003'][i] = shape_ok and contrast_ok
            audit.append(dict(component_id=int(i),area_px=area,area_ratio=area/scale,
                              bbox_extent=extent,ring_pixels=int(ring.sum()),
                              raw_contrast=contrast,local_robust_contrast=snr,
                              accept_area=True,accept_shape=shape_ok,
                              accept_contrast=shape_ok and contrast_ok))
    out = {'WR-000':base.copy()}
    for p in POLICIES[1:]:
        out[p] = base | keep[p][weak_lab]
    for a,b in zip(POLICIES[1:],POLICIES[:-1]):
        # WR-001 is a superset of control; increasingly strict variants are subsets.
        if (np.any(out[b] & ~out[a]) if a=='WR-001' else np.any(out[a] & ~out[b])):
            raise AssertionError('Recovery nesting failed.')
    if any(np.any(x & ~low) or np.any(base & ~x) for x in out.values()):
        raise AssertionError('Recovery mask invariants failed.')
    meta = dict(base_components=int(n),calibration_components=int(calibration.size),
                area_scale_px=scale,weak_components=int(nweak),area_eligible=len(audit),
                scale_status='ok' if np.isfinite(scale) else 'insufficient_components')
    return out, audit, meta


def validate_old(row, old):
    for k in ('reference_count','predicted_count','foreground_pixels','marker_tp','marker_fp',
              'marker_fn','no_overlap_references','components_overlapping_multiple_refs'):
        if row[k] != old[k]:
            raise ValueError(f'Previous mask mismatch: {k}')


def plot_example(raw, examples, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(examples), 4, figsize=(12,3*len(examples)),layout='constrained')
    for i,(pp,th,variants) in enumerate(examples):
        base=variants['WR-000'][0]
        for j,(p,(mask,row)) in enumerate(variants.items()):
            ax=axes[i,j]
            # Gray original for context, cyan retained, amber newly recovered pixels.
            rgb=np.repeat((np.sqrt(raw.astype(float)/255)*.65)[...,None],3,axis=2)
            rgb[base]=[.1,.72,.8]
            rgb[mask & ~base]=[1.,.65,.1]
            ax.imshow(rgb,interpolation='nearest')
            ax.set_title(f'{pp}/{th} {p}\nN={row["predicted_count"]} F1={row["marker_f1"]:.3f}',fontsize=9)
            ax.axis('off')
    fig.suptitle('t011.tif | cyan: hysteresis | amber: recovered weak components')
    path=directory/'t011_weak_recovery.png'
    fig.savefig(path,dpi=130); plt.close(fig)
    return path


def main():
    from src.dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from src.selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection
    from src.ground_truth import get_reference_path
    import tifffile
    if sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256:
        raise RuntimeError('Selection hash mismatch.')
    sel=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(sel,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=sel[sel.data_group.eq('development')].sort_values('frame')
    if len(dev)!=10 or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all():
        raise PermissionError('Development selection mismatch.')
    outputs=PROJECT_ROOT/'outputs'; directory=outputs/'figures'/'thresholds'
    directory.mkdir(parents=True,exist_ok=True)
    prior=pd.read_csv(outputs/'threshold_mask_results.csv',dtype={'sequence':str})
    keys=['frame','preprocessing_id','threshold_id','mask_policy']
    expected={(int(f),p.experiment_id,t.experiment_id,m) for f in dev.frame
              for p in PREPROCESSING for t in THRESHOLDS for m in ('LOW','HIGH','HYSTERESIS')}
    if (prior.duplicated(keys).any() or set(prior[keys].itertuples(index=False,name=None))!=expected
        or not prior.sequence.eq('01').all() or not prior.data_group.eq('development').all()
        or not prior.seed.eq(31426).all()):
        raise ValueError('Invalid previous results.')
    old=prior.set_index(keys)
    ppmap={p.experiment_id:p for p in PREPROCESSING}; thmap={t.experiment_id:t for t in THRESHOLDS}
    records=[]; candidates=[]
    for item in dev.itertuples(index=False):
        raw=load_image(DATASET_PATH/'01'/item.filename); original=raw.copy()
        processed={p:preprocess(raw,ppmap[p]) for p in dict.fromkeys(p for p,t in BASES)}
        predictions=[]
        for pp,th in BASES:
            image=processed[pp]; pair=estimate_thresholds(image,thmap[th]); masks=build_masks(image,pair,connectivity=8)
            previous=old.loc[(item.frame,pp,th,'HYSTERESIS')]
            if abs(pair.low-previous.low)>1.1e-6 or abs(pair.high-previous.high)>1.1e-6 or pair.status!=previous.status:
                raise ValueError('Threshold mismatch.')
            start=perf_counter(); variants,audit,meta=recover(raw,masks); elapsed=(perf_counter()-start)*1000
            ident=dict(sequence='01',frame=int(item.frame),filename=item.filename,data_group='development',seed=31426,
                       preprocessing_id=pp,threshold_id=th)
            for c in audit: candidates.append(ident | c)
            predictions.append((pp,th,variants,meta,ident,pair,elapsed))
        np.testing.assert_array_equal(raw,original)
        # All 24 candidate predictions for the frame exist before reading GT.
        ref=tifffile.imread(get_reference_path('01',int(item.frame),'development'))
        examples=[]
        for pp,th,variants,meta,ident,pair,elapsed in predictions:
            results={}
            base_metrics=evaluate_mask(variants['WR-000'],ref)
            validate_old(base_metrics,old.loc[(item.frame,pp,th,'HYSTERESIS')])
            for policy,mask in variants.items():
                metrics=evaluate_mask(mask,ref)
                row=ident | meta | dict(method=thmap[th].method,mask_policy=policy,low=pair.low,high=pair.high,
                       status=pair.status,weak_empty=bool(pair.low==pair.high or not np.any(processed[pp]>pair.low) or not np.any((processed[pp]>pair.low)&(processed[pp]<=pair.high))),
                       effective_dual=bool(np.any((processed[pp]>pair.low)&(processed[pp]<=pair.high))),
                       shared_recovery_time_ms=elapsed) | metrics
                row['added_components']=metrics['predicted_count']-base_metrics['predicted_count']
                row['delta_tp']=metrics['marker_tp']-base_metrics['marker_tp']
                row['delta_fp']=metrics['marker_fp']-base_metrics['marker_fp']
                if row['added_components']<0 or row['delta_tp']<0 or row['delta_fp']<0:
                    raise AssertionError('Additive component recovery invariant failed.')
                records.append(row); results[policy]=(mask,row)
            if item.frame==11: examples.append((pp,th,results))
        if examples: plot_example(raw,examples,directory)
        print(f'{item.filename}: 24 recovery evaluations; 6 prior controls — PASS',flush=True)
    r=pd.DataFrame(records)
    if len(r)!=240 or r.duplicated(keys).any(): raise ValueError('Unexpected recovery records.')
    s=summarize(r)
    extra=r.groupby(['preprocessing_id','threshold_id','method','mask_policy'],as_index=False).agg(
        total_added_components=('added_components','sum'),total_delta_tp=('delta_tp','sum'),
        total_delta_fp=('delta_fp','sum'),scale_unavailable=('scale_status',lambda x:int(x.ne('ok').sum())))
    s=s.merge(extra,on=['preprocessing_id','threshold_id','method','mask_policy'],validate='one_to_one')
    cols=['sequence','frame','filename','data_group','seed','preprocessing_id','threshold_id','component_id','area_px','area_ratio','bbox_extent','ring_pixels','raw_contrast','local_robust_contrast','accept_area','accept_shape','accept_contrast']
    for table,name in ((r,'weak_recovery_results.csv'),(s,'weak_recovery_summary.csv'),
                       (pd.DataFrame(candidates,columns=cols),'weak_recovery_candidates.csv')):
        path=outputs/name; table.to_csv(path,index=False,float_format='%.6f'); print(path)
    print(s.sort_values(['marker_f1_micro','mae'],ascending=[False,True])[['preprocessing_id','threshold_id','mask_policy','mae','marker_f1_micro','total_marker_tp','total_marker_fp','total_marker_fn','total_added_components','total_delta_tp','total_delta_fp']].to_string(index=False))
    print('\nPrior hysteresis controls: 60/60 — PASS\nRecovery evaluations: 240\nSummary records: 24')
    print(f'Area-eligible candidate records: {len(candidates)}')
    print('Validation/test images processed: 0\nTest references read: 0\nWeak cell recovery: PASS')


if __name__=='__main__':
    main()

"""Commit 09 step 4: reference-free component filtering, exploratory pilot."""
from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from .object_geometry import measure_components, estimate_object_scale, synthetic_scale_mask

@dataclass(frozen=True)
class GeometryPolicy:
    experiment_id: str
    method: str
    area_fraction: float | None = None
    fixed_area: int | None = None

POLICIES = (
    GeometryPolicy('GF-000','identity'),
    GeometryPolicy('GF-001','fixed_area',fixed_area=10),
    GeometryPolicy('GF-002','adaptive_area',.05),
    GeometryPolicy('GF-003','adaptive_area',.10),
    GeometryPolicy('GF-004','adaptive_area',.15),
    GeometryPolicy('GF-005','adaptive_area',.25),
    GeometryPolicy('GF-006','small_and_irregular',.15),
    GeometryPolicy('GF-007','small_and_irregular',.25),
    GeometryPolicy('GF-008','small_and_irregular',.50),
)


def filter_components(mask, policy, connectivity=8, *, geometry=None, estimate=None):
    """Reject entire components only. Border and scale-anchor objects are protected.

    Large objects are flagged, never rejected for size. Adaptive policies abstain
    when no coherent scale exists. Cached geometry is internal to the pilot.
    """
    if policy not in POLICIES:
        raise ValueError('Unknown geometry policy.')
    labels, table = measure_components(mask, connectivity) if geometry is None else geometry
    scale = estimate_object_scale(mask, connectivity) if estimate is None else estimate
    audit = table.copy()
    n = len(audit)
    ratio = scale.support_count / n if n else 0.
    good = scale.status == 'ok'
    audit['area_ratio'] = audit.area_px / scale.area_px if good else np.nan
    audit['scale_anchor'] = audit.label.isin(scale.anchor_labels)
    audit['large_review'] = audit.area_px >= math.ceil(3*scale.area_px) if good else False
    audit['irregular'] = ((audit.solidity < .65) | (audit.extent < .35) | (audit.aspect_ratio > 3.))
    audit['small'] = False
    audit['removed'] = False
    audit['decision'] = 'retained'
    meta = dict(geometry_status='applied', minimum_area_px=None, scale_status=scale.status,
                scale_area_px=scale.area_px, scale_radius_px=scale.radius_px,
                support_count=scale.support_count, base_components=n, support_fraction=ratio,
                large_review_count=int(audit.large_review.sum()), removed_components=0, removed_pixels=0)
    if policy.area_fraction is not None and not good:
        audit['decision'] = 'abstained'
        meta['geometry_status'] = 'abstained'
        return None, audit, meta
    minimum = (max(1, math.ceil(policy.area_fraction*scale.area_px))
               if policy.area_fraction is not None else policy.fixed_area)
    meta['minimum_area_px'] = minimum
    if minimum is not None:
        audit['small'] = audit.area_px < minimum
        candidate = audit.small.copy()
        if policy.method == 'small_and_irregular':
            candidate &= audit.irregular
        audit.loc[candidate & audit.border_touching,'decision'] = 'protected_border'
        audit.loc[candidate & audit.scale_anchor,'decision'] = 'protected_anchor'
        reject = candidate & ~audit.border_touching & ~audit.scale_anchor & ~audit.large_review
        audit.loc[reject,'decision'] = 'removed'
        audit['removed'] = reject
    rejected = audit.loc[audit.removed,'label'].to_numpy(dtype=int)
    out = mask & ~np.isin(labels,rejected)
    meta['removed_components'] = len(rejected)
    meta['removed_pixels'] = int(np.count_nonzero(mask & ~out))
    if meta['removed_pixels'] != int(audit.loc[audit.removed,'area_px'].sum()):
        raise AssertionError('Removed area mismatch.')
    return out, audit, meta


def smoke_test():
    mask = synthetic_scale_mask(); original = mask.copy()
    geom = measure_components(mask); scale = estimate_object_scale(mask)
    assert scale.status == 'ok'
    for policy in POLICIES:
        out, audit, meta = filter_components(mask,policy,geometry=geom,estimate=scale)
        assert out is not None and out.dtype == bool and out.shape == mask.shape
        assert not np.any(out & ~mask)
        assert not audit.loc[audit.removed,'border_touching'].any()
        assert not audit.loc[audit.removed,'scale_anchor'].any()
        assert not audit.loc[audit.removed,'large_review'].any()
        assert len(measure_components(out)[1]) == len(audit)-meta['removed_components']
        if policy.experiment_id == 'GF-000':
            np.testing.assert_array_equal(out,mask)
        if policy.experiment_id in ('GF-001','GF-002','GF-003','GF-004','GF-005'):
            assert meta['removed_components'] == 6
    empty = np.zeros((32,32),bool)
    for policy in POLICIES:
        out, _, meta = filter_components(empty,policy)
        if policy.area_fraction is not None:
            assert out is None and meta['geometry_status']=='abstained'
        else:
            np.testing.assert_array_equal(out,empty)
    np.testing.assert_array_equal(mask,original)
    # A small border component must survive even under area-only filtering.
    border = mask.copy(); border[0,0] = True
    out,_,_ = filter_components(border,POLICIES[4]); assert out[0,0]
    print('Geometry policy registry: 9')
    print('Whole-component rejection / no added pixels: PASS')
    print('Synthetic isolated noise removal: PASS')
    print('Border / anchor / large-object protection: PASS')
    print('Empty mask adaptive abstention: PASS')
    print('Original mask preserved: PASS')
    print('Ground truth access: Not required')
    print('Geometry filtering smoke tests: PASS')


def pilot():
    import hashlib
    import tifffile
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from .selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection
    from .ground_truth import get_reference_path
    from .morphology_visualization import (FRAMES, BASES, KEY, predict_base, check_control,
        validate_registry, evaluate_mask, SELECTION_SHA256)
    if hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256:
        raise RuntimeError('Selection hash mismatch.')
    sel=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(sel,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=sel.loc[sel.data_group.eq('development') & sel.frame.isin(FRAMES)].sort_values('frame')
    if tuple(dev.frame)!=FRAMES or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all():
        raise PermissionError('Development selection mismatch.')
    output=PROJECT_ROOT/'outputs'
    registry=validate_registry(pd.read_csv(output/'filter_order_registry.csv'))
    chains={r.experiment_id:r for r in registry.itertuples(index=False)}
    histories={}
    for policy,name in [('HYSTERESIS','dual_threshold_grid_results.csv'),('WR','dual_recovery_grid_results.csv')]:
        t=pd.read_csv(output/name,dtype={'sequence':str})
        if t.duplicated(KEY).any() or not t.sequence.eq('01').all() or not t.data_group.eq('development').all() or not t.seed.eq(31426).all():
            raise ValueError('Invalid historical controls.')
        histories[policy]=t.set_index(KEY)
    prev=pd.read_csv(output/'morphology_pilot_results.csv',dtype={'sequence':str})
    prev=prev.loc[prev.morphology_id.eq('MO-000')]
    if len(prev)!=8 or prev.duplicated(['frame','pilot_id']).any() or not prev.sequence.eq('01').all() or not prev.data_group.eq('development').all() or not prev.seed.eq(31426).all():
        raise ValueError('Invalid morphology pilot controls.')
    prev=prev.set_index(['frame','pilot_id'])
    results=[]; audits=[]; plots=[]
    fields=('marker_tp','marker_fp','marker_fn','marker_f1','absolute_error')
    for item in dev.itertuples(index=False):
        frame=int(item.frame); raw=load_image(DATASET_PATH/'01'/item.filename); original=raw.copy()
        cache={}; pending=[]
        for pid,pp,th,policy in BASES:
            pair,base=predict_base(raw,chains[pp],th,policy,cache); unchanged=base.copy()
            geometry=measure_components(base); estimate=estimate_object_scale(base)
            variants=[]
            for gf in POLICIES:
                start=perf_counter(); out,audit,meta=filter_components(base,gf,geometry=geometry,estimate=estimate)
                variants.append((gf,out,audit,meta,(perf_counter()-start)*1000))
            np.testing.assert_array_equal(base,unchanged)
            pending.append((pid,pp,th,policy,pair,base,variants))
        np.testing.assert_array_equal(raw,original)
        # All masks for this frame are generated before reference access.
        ref=tifffile.imread(get_reference_path('01',frame,'development'))
        for pid,pp,th,policy,pair,base,variants in pending:
            control=evaluate_mask(base,ref)
            check_control(control,pair,histories['HYSTERESIS' if policy=='HYSTERESIS' else 'WR'].loc[(frame,pp,th,policy)])
            old=prev.loc[(frame,pid)]
            if any(old[k]!=v for k,v in [('preprocessing_id',pp),('threshold_id',th),('mask_policy',policy)]):
                raise ValueError('Morphology control identity mismatch.')
            for k in ('marker_tp','marker_fp','marker_fn','predicted_count','reference_count','foreground_pixels'):
                if control[k]!=old[k]: raise ValueError(f'Morphology control mismatch: {k}')
            ident=dict(sequence='01',frame=frame,filename=item.filename,data_group='development',seed=31426,pilot_id=pid,preprocessing_id=pp,threshold_id=th,mask_policy=policy)
            scored=[]
            for gf,out,audit,meta,elapsed in variants:
                row=ident|dict(geometry_id=gf.experiment_id,geometry_method=gf.method,area_fraction=gf.area_fraction,geometry_time_ms=elapsed)|meta
                if out is not None:
                    metric=evaluate_mask(out,ref); row.update(metric)
                    if control['predicted_count']-metric['predicted_count']!=meta['removed_components']:
                        raise AssertionError('Component count conservation failed.')
                    row.update({'delta_'+k:metric[k]-control[k] for k in fields})
                results.append(row); scored.append(row)
                audits.append(audit.assign(**ident,geometry_id=gf.experiment_id))
            plots.append((frame,pid,raw,base,variants,scored))
            print(f'{item.filename} | {pid} | 9 policies | historical controls PASS',flush=True)
    table=pd.DataFrame(results); objects=pd.concat(audits,ignore_index=True)
    if len(table)!=72 or table.duplicated(['frame','pilot_id','geometry_id']).any(): raise AssertionError('Pilot record count mismatch.')
    if objects.duplicated(['frame','pilot_id','geometry_id','label']).any(): raise AssertionError('Duplicate object decision.')
    summary=[]
    for (pid,gf),g in table.groupby(['pilot_id','geometry_id']):
        ok=g.loc[g.geometry_status.eq('applied')]; tp=ok.marker_tp.sum(); fp=ok.marker_fp.sum(); fn=ok.marker_fn.sum()
        # Do not rank partial coverage as if it were full coverage.
        full=len(ok)==len(g)
        summary.append(dict(pilot_id=pid,geometry_id=gf,planned_images=len(g),applied_images=len(ok),abstained_images=len(g)-len(ok),mae=ok.absolute_error.mean() if full else np.nan,marker_f1_micro=2*tp/(2*tp+fp+fn) if full and 2*tp+fp+fn else np.nan,total_marker_tp=tp if full else np.nan,total_marker_fp=fp if full else np.nan,total_marker_fn=fn if full else np.nan,removed_components=ok.removed_components.sum(),large_review_count=ok.large_review_count.sum()))
    summary=pd.DataFrame(summary)
    directory=output/'figures'/'geometry'; directory.mkdir(parents=True,exist_ok=True)
    for frame,pid,raw,base,variants,scored in plots:
        fig,axes=plt.subplots(2,5,figsize=(18,8),constrained_layout=True)
        try:
            ax=axes.ravel(); ax[0].imshow(np.sqrt(raw.astype(float)/255),cmap='gray',vmin=0,vmax=1); ax[0].set_title('Original | display gamma 0.5')
            for a,(gf,out,_,meta,_),row in zip(ax[1:],variants,scored):
                if out is None: a.set_title(gf.experiment_id+' | abstained'); continue
                rgb=np.zeros((*base.shape,3),np.uint8); rgb[out]=[225,225,225]; rgb[base & ~out]=[235,70,70]
                a.imshow(rgb); a.set_title(f"{gf.experiment_id} | {gf.method}\nN={row['predicted_count']} F1={row['marker_f1']:.3f}\nΔFP={row['delta_marker_fp']:+d} ΔFN={row['delta_marker_fn']:+d} | Amin={meta['minimum_area_px']}",fontsize=9)
            for a in ax:a.axis('off')
            fig.suptitle(f't{frame:03d} | {pid} | Gray: retained | Red: rejected whole components')
            fig.savefig(directory/f't{frame:03d}_{pid}_geometry.png',dpi=110)
        finally:plt.close(fig)
    for t,name in [(table,'geometry_pilot_results.csv'),(objects,'geometry_pilot_objects.csv'),(summary,'geometry_pilot_summary.csv')]:
        t.to_csv(output/name,index=False,float_format='%.6f'); print(output/name)
    print(summary.to_string(index=False))
    print(f'Planned evaluations: {len(table)} | Summary records: {len(summary)} | Object decisions: {len(objects)}')
    print(table.geometry_status.value_counts().to_string())
    print('Historical controls: 8/8 — PASS | Morphology: None | Figures: 8')
    print('Validation/test images processed: 0 | Test references read: 0')
    print('Geometry filtering pilot: PASS')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    pilot() if args.pilot else smoke_test()

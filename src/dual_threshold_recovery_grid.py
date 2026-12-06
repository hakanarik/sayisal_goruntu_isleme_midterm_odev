"""Commit 08 step 5B: bounded development-only weak recovery experiment.

Candidate selection is exploratory, based on step 5A development outcomes.
The recovery function itself never receives reference data. All candidates for
one frame are generated before that frame's reference is opened.
"""
import argparse
from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd

from src.dual_threshold_grid import prepare, validate_registry, compare_control
from src.thresholds import THRESHOLDS, estimate_thresholds, build_masks
from src.threshold_mask_experiment import CONTROL_IDS, evaluate_mask, summarize
from src.threshold_visualization import SELECTION_SHA256
from src.weak_cell_recovery import BASES, POLICIES, recover

KEY = ['preprocessing_id', 'threshold_id']
FRAME_KEY = ['frame', *KEY]
FRAMES = (11, 12, 15, 43, 46, 53, 54, 55, 59, 61)
METRICS = ('marker_tp', 'marker_fp', 'marker_fn', 'components_overlapping_multiple_refs',
           'single_pixel_components')


def select_candidates(summary):
    """Union of deterministic development rankings and all six prior controls."""
    if summary.duplicated(KEY).any() or len(summary) != 3492:
        raise ValueError('Invalid grid summary.')
    eligible = summary[(summary.threshold_id != 'TH-000') &
                       (summary.fallback_count == 0) & (summary.effective_dual_count == 10)]
    f = eligible.sort_values(['marker_f1_micro', 'mae', *KEY], ascending=[False, True, True, True])
    m = eligible.sort_values(['mae', 'marker_f1_micro', *KEY], ascending=[True, False, True, True])
    reasons = {}
    def add(table, reason):
        for key in table[KEY].itertuples(index=False, name=None):
            reasons.setdefault(key, []).append(reason)
    add(f.head(15), 'top_f1_15')
    add(m.head(10), 'top_mae_10')
    add(f.groupby('threshold_id', sort=True).head(1), 'best_threshold_family')
    for pp, th in BASES:
        reasons.setdefault((CONTROL_IDS[pp], th), []).append('step4_control')
    selected = pd.DataFrame([dict(zip(KEY,k)) | {'selection_reasons': '|'.join(v)}
                             for k,v in sorted(reasons.items())])
    return selected.merge(summary, on=KEY, how='left', validate='one_to_one').pipe(_check_selected)


def _check_selected(table):
    if table.image_count.isna().any() or not table.image_count.eq(10).all():
        raise ValueError('Candidate missing from grid summary.')
    return table


def validate_grid(results, summary, registry):
    expected = {(f,e,t.experiment_id) for f in FRAMES for e in registry.experiment_id for t in THRESHOLDS}
    if (results.duplicated(FRAME_KEY).any() or set(results[FRAME_KEY].itertuples(index=False,name=None)) != expected
        or not results.sequence.eq('01').all() or not results.data_group.eq('development').all()
        or not results.seed.eq(31426).all() or not results.mask_policy.eq('HYSTERESIS').all()):
        raise ValueError('Grid input mismatch.')
    if not ((results.marker_tp+results.marker_fp == results.predicted_count).all()
            and (results.marker_tp+results.marker_fn == results.reference_count).all()
            and (results.predicted_count-results.reference_count == results.error).all()
            and (results.error.abs() == results.absolute_error).all()
            and (results.error**2 == results.squared_error).all()):
        raise ValueError('Grid count invariants failed.')
    # Vectorized reconstruction of ranking inputs from the full grid.
    agg=results.groupby(KEY).agg(image_count=('frame','size'),mae=('absolute_error','mean'),
        tp=('marker_tp','sum'),fp=('marker_fp','sum'),fn=('marker_fn','sum'),
        fallback_count=('status',lambda x:x.eq('fallback').sum()),effective_dual_count=('effective_dual','sum'))
    denom=2*agg.tp+agg.fp+agg.fn
    agg['marker_f1_micro']=np.divide(2*agg.tp,denom,out=np.zeros(len(agg)),where=denom.ne(0))
    if summary.duplicated(KEY).any() or set(summary[KEY].itertuples(index=False,name=None)) != set(agg.index):
        raise ValueError('Summary keys mismatch.')
    old=summary.set_index(KEY).loc[agg.index]
    for field in ('image_count','mae','fallback_count','effective_dual_count','marker_f1_micro'):
        np.testing.assert_allclose(agg[field],old[field],rtol=0,atol=1.1e-6,err_msg=field)


def check_recovery(metrics, old, ident):
    compare_control(ident | metrics, old)
    for field in METRICS:
        if int(metrics[field]) != int(old[field]):
            raise ValueError(f'Recovery regression: {ident}: {field}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true',help='One locked development frame; no output files.')
    args=parser.parse_args()
    from src.dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from src.selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection
    from src.ground_truth import get_reference_path
    import tifffile
    if sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256:
        raise RuntimeError('Selection hash mismatch.')
    sel=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(sel,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=sel[sel.data_group.eq('development')].sort_values('frame')
    if tuple(dev.frame)!=FRAMES or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all():
        raise PermissionError('Development selection mismatch.')
    outputs=PROJECT_ROOT/'outputs'
    registry=validate_registry(pd.read_csv(outputs/'filter_order_registry.csv'))
    grid=pd.read_csv(outputs/'dual_threshold_grid_results.csv',dtype={'sequence':str})
    summary=pd.read_csv(outputs/'dual_threshold_grid_summary.csv')
    validate_grid(grid,summary,registry)
    selected=select_candidates(summary)
    previous=pd.read_csv(outputs/'weak_recovery_results.csv',dtype={'sequence':str})
    keys=['frame',*KEY,'mask_policy']
    expected={(f,p,t,w) for f in FRAMES for p,t in BASES for w in POLICIES}
    if (previous.duplicated(keys).any() or set(previous[keys].itertuples(index=False,name=None))!=expected
        or not previous.sequence.eq('01').all() or not previous.data_group.eq('development').all()
        or not previous.seed.eq(31426).all()):
        raise ValueError('Step 4 controls mismatch.')
    previous=previous.set_index(keys)
    reverse={(CONTROL_IDS[p],t):p for p,t in BASES}
    old=grid.set_index(FRAME_KEY)
    specs={s.experiment_id:s for s in THRESHOLDS}
    chains={r.experiment_id:r for r in registry.itertuples(index=False)}
    records=[]; candidates=[]; controls=prior_controls=0
    if args.preflight: dev=dev.head(1)
    print(f'Selected base pipelines: {len(selected)}',flush=True)
    for item in dev.itertuples(index=False):
        frame=int(item.frame); raw=load_image(DATASET_PATH/'01'/item.filename); original=raw.copy()
        cache={}; images={}; pending=[]
        for pp,th in selected[KEY].itertuples(index=False,name=None):
            if pp not in images: images[pp]=prepare(raw,chains[pp],cache)
            image=images[pp]; pair=estimate_thresholds(image,specs[th]); masks=build_masks(image,pair,connectivity=8)
            prior=old.loc[(frame,pp,th)]
            if (abs(pair.low-prior.low)>1.1e-6 or abs(pair.high-prior.high)>1.1e-6 or pair.status!=prior.status
                or int(masks.weak.sum())!=prior.weak_pixels):
                raise ValueError(f'Threshold regression: {frame}/{pp}/{th}')
            start=perf_counter(); variants,audit,meta=recover(raw,masks); elapsed=(perf_counter()-start)*1000
            ident=dict(sequence='01',frame=frame,filename=item.filename,data_group='development',seed=31426,
                preprocessing_id=pp,threshold_id=th,transformation_id=chains[pp].transformation_id,
                filter_id=chains[pp].filter_id,order=chains[pp].order)
            for c in audit: candidates.append(ident | c)
            info=ident | meta | dict(method=specs[th].method,low=pair.low,high=pair.high,status=pair.status,
                weak_empty=bool(prior.weak_empty),effective_dual=bool(prior.effective_dual),shared_recovery_time_ms=elapsed)
            pending.append((info,{p:np.packbits(mask,axis=None) for p,mask in variants.items()}))
        np.testing.assert_array_equal(raw,original)
        # No reference access until all predictions for this frame have been generated.
        ref=tifffile.imread(get_reference_path('01',frame,'development'))
        for info,variants in pending:
            pp,th=info['preprocessing_id'],info['threshold_id']; base=None
            for policy in POLICIES:
                mask=np.unpackbits(variants[policy],count=raw.size).reshape(raw.shape).astype(bool)
                metrics=evaluate_mask(mask,ref)
                if policy=='WR-000':
                    base=metrics; check_recovery(metrics,old.loc[(frame,pp,th)],info); controls+=1
                row=info | {'mask_policy':policy} | metrics
                row['added_components']=metrics['predicted_count']-base['predicted_count']
                row['delta_tp']=metrics['marker_tp']-base['marker_tp']
                row['delta_fp']=metrics['marker_fp']-base['marker_fp']
                if min(row['added_components'],row['delta_tp'],row['delta_fp'])<0 or row['added_components']!=row['delta_tp']+row['delta_fp']:
                    raise AssertionError('Additive recovery invariant failed.')
                if (pp,th) in reverse:
                    earlier=previous.loc[(frame,reverse[(pp,th)],th,policy)]
                    check_recovery(metrics,earlier,info)
                    for field in ('added_components','delta_tp','delta_fp'):
                        if row[field]!=earlier[field]: raise ValueError(f'Step 4 regression: {field}')
                    prior_controls+=1
                records.append(row)
        print(f'{item.filename}: {len(selected)*len(POLICIES)} evaluations — PASS',flush=True)
    r=pd.DataFrame(records)
    if len(r)!=len(dev)*len(selected)*len(POLICIES) or r.duplicated(keys).any() or controls!=len(dev)*len(selected) or prior_controls!=len(dev)*len(BASES)*len(POLICIES):
        raise ValueError('Unexpected recovery grid coverage.')
    s=summarize(r)
    extra=r.groupby([*KEY,'method','mask_policy'],as_index=False).agg(total_added_components=('added_components','sum'),
        total_delta_tp=('delta_tp','sum'),total_delta_fp=('delta_fp','sum'),scale_unavailable=('scale_status',lambda x:int(x.ne('ok').sum())))
    s=s.merge(extra,on=[*KEY,'method','mask_policy'],validate='one_to_one')
    s=s.merge(selected[[*KEY,'selection_reasons','transformation_id','filter_id','order']],on=KEY,validate='many_to_one')
    if not args.preflight:
        audit_cols=['sequence','frame','filename','data_group','seed',*KEY,'transformation_id','filter_id','order',
                    'component_id','area_px','area_ratio','bbox_extent','ring_pixels','raw_contrast','local_robust_contrast',
                    'accept_area','accept_shape','accept_contrast']
        for table,name in ((selected,'dual_recovery_grid_registry.csv'),(r,'dual_recovery_grid_results.csv'),
                           (s,'dual_recovery_grid_summary.csv'),(pd.DataFrame(candidates,columns=audit_cols),'dual_recovery_grid_candidates.csv')):
            path=outputs/name; table.to_csv(path,index=False,float_format='%.6f'); print(path)
    print(s.sort_values(['marker_f1_micro','mae',*KEY,'mask_policy'],ascending=[False,True,True,True,True])[
          [*KEY,'mask_policy','mae','marker_f1_micro','total_marker_tp','total_marker_fp','total_marker_fn','total_delta_tp','total_delta_fp']].head(15).to_string(index=False))
    print(f'\nDevelopment images: {len(dev)}\nBase pipelines: {len(selected)}\nRecovery evaluations: {len(r)}\nSummary records: {len(s)}')
    print(f'Step 5A controls: {controls}/{len(dev)*len(selected)} — PASS\nStep 4 controls: {prior_controls}/{len(dev)*len(BASES)*len(POLICIES)} — PASS')
    print('Validation/test images processed: 0\nTest references read: 0\nMorphology: None')
    print('Preflight: PASS (no CSV written)' if args.preflight else 'Dual recovery grid: PASS')


if __name__=='__main__':
    main()

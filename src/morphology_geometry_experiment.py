"""Commit 09 step 5: full factorial postprocessing on four frozen development bases.

Predictions are reference-free; only development frames are loaded. Adaptive
scale and anchors are recomputed on the input of each stage, never reused
across changed masks. Identity arms are counted once. No fallback on abstention.
"""
import argparse
import hashlib
import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from .morphology import MORPHOLOGIES, apply_morphology, opening, closing
from .object_geometry import measure_components, estimate_object_scale, synthetic_scale_mask
from .geometry_filtering import POLICIES, filter_components

MIDS = tuple(s.experiment_id for s in MORPHOLOGIES) + tuple(f'MA-{i:03d}' for i in range(1,7))
GIDS = tuple(s.experiment_id for s in POLICIES)
CONFIGS = (('NONE','MO-000','GF-000'),
           *(( 'M_ONLY',m,'GF-000') for m in MIDS[1:]),
           *(( 'G_ONLY','MO-000',g) for g in GIDS[1:]),
           *((order,m,g) for order in ('MG','GM') for m in MIDS[1:] for g in GIDS[1:]))
KEY = ['frame','pilot_id','order','morphology_id','geometry_id']
METRICS = ('predicted_count','reference_count','foreground_pixels','marker_tp','marker_fp','marker_fn',
           'no_overlap_references','single_overlap_references','multiple_overlap_references',
           'components_overlapping_multiple_refs','components_below_10px')

@dataclass
class Stage:
    mask: np.ndarray | None
    info: dict


def scale_info(scale, prefix):
    return {prefix+'_scale_status':scale.status,prefix+'_scale_reason':scale.reason,
            prefix+'_scale_area_px':scale.area_px,prefix+'_scale_radius_px':scale.radius_px,
            prefix+'_support_count':scale.support_count,
            prefix+'_input_components':scale.component_count,
            prefix+'_support_fraction':scale.support_count/scale.component_count if scale.component_count else 0.}


def morph(mask, mid, scale):
    info = scale_info(scale,'morphology')
    info.update(morphology_status='applied',radius_px=None,adaptive_fraction=None)
    if mid.startswith('MA-'):
        i=int(mid[3:])-1
        f=(.05,.10,.20)[i%3]
        info['adaptive_fraction']=f
        if scale.status!='ok':
            info['morphology_status']='abstained'
            return Stage(None,info)
        r=max(1,math.floor(scale.radius_px*f+.5)); info['radius_px']=r
        out=(opening if i<3 else closing)(mask,r)
    else:
        spec=next(s for s in MORPHOLOGIES if s.experiment_id==mid)
        info['radius_px']=spec.radius
        out=apply_morphology(mask,spec)
    return Stage(out,info)


def geom(mask,gid,geometry,scale):
    spec=next(s for s in POLICIES if s.experiment_id==gid)
    out,audit,meta=filter_components(mask,spec,geometry=geometry,estimate=scale)
    if audit.loc[audit.removed,['border_touching','scale_anchor','large_review']].any().any():
        raise AssertionError('Protected geometry component removed.')
    if out is not None and np.any(out & ~mask):
        raise AssertionError('Geometry added pixels.')
    info=scale_info(scale,'geometry')
    info.update(geometry_status=meta['geometry_status'], minimum_area_px=meta['minimum_area_px'],
                geometry_removed_components=meta['removed_components'],geometry_removed_pixels=meta['removed_pixels'],
                geometry_large_review_count=meta['large_review_count'])
    return Stage(out,info)


def predict(base, configs=CONFIGS):
    """Return metadata + packed masks, with exact-mask deduplication per base.

    Intermediate stages are cached. Timing is not a standalone pipeline benchmark.
    """
    original=base.copy()
    # A cache indexed by exact packed bytes, not reference-dependent criteria.
    scale_cache={}
    geometry_cache={}
    mask_pool={}
    def packed(mask): return np.packbits(mask,axis=None).tobytes()
    def get_scale(mask):
        k=packed(mask)
        if k not in scale_cache: scale_cache[k]=estimate_object_scale(mask)
        return scale_cache[k]
    def get_geom(mask):
        k=packed(mask)
        # Keep only one labeled image in memory; no accumulation of full label maps.
        if k not in geometry_cache:
            geometry_cache.clear(); geometry_cache[k]=measure_components(mask)
        return geometry_cache[k]
    base_scale=get_scale(base)
    first_m={}; first_g={}; records=[]
    for order,mid,gid in configs:
        start=perf_counter(); mi={}; gi={}
        if order=='NONE': out=base
        elif order=='M_ONLY':
            if mid not in first_m: first_m[mid]=morph(base,mid,base_scale)
            s=first_m[mid]; out=s.mask; mi=s.info
        elif order=='G_ONLY':
            if gid not in first_g: first_g[gid]=geom(base,gid,get_geom(base),base_scale)
            s=first_g[gid]; out=s.mask; gi=s.info
        elif order=='MG':
            if mid not in first_m: first_m[mid]=morph(base,mid,base_scale)
            s=first_m[mid]; mi=s.info
            if s.mask is None: out=None; gi={'geometry_status':'not_run'}
            else:
                t=geom(s.mask,gid,get_geom(s.mask),get_scale(s.mask)); out=t.mask; gi=t.info
        elif order=='GM':
            if gid not in first_g: first_g[gid]=geom(base,gid,get_geom(base),base_scale)
            s=first_g[gid]; gi=s.info
            if s.mask is None: out=None; mi={'morphology_status':'not_run'}
            else:
                t=morph(s.mask,mid,get_scale(s.mask)); out=t.mask; mi=t.info
        else: raise ValueError('Invalid order.')
        elapsed=(perf_counter()-start)*1000
        info=dict(order=order,morphology_id=mid,geometry_id=gid,morphology_status='not_requested',geometry_status='not_requested',
                  pipeline_status='applied' if out is not None else 'abstained',cached_execution_ms=elapsed)|mi|gi
        if out is None: key=None
        else:
            if out.dtype!=bool or out.shape!=base.shape: raise AssertionError('Invalid output mask.')
            key=packed(out); key=mask_pool.setdefault(key,key)
            info.update(added_pixels=int(np.count_nonzero(out & ~base)),removed_pixels=int(np.count_nonzero(base & ~out)))
        records.append((info,key))
    np.testing.assert_array_equal(base,original)
    return records


def check_metrics(new,old):
    for field in METRICS:
        if int(new[field])!=int(old[field]): raise ValueError(f'Historical mismatch: {field}')
    if abs(new['mean_reference_coverage_pct']-old['mean_reference_coverage_pct'])>1.1e-6:
        raise ValueError('Historical coverage mismatch.')


def summarize(table):
    rows=[]
    for ids,g in table.groupby(['pilot_id','order','morphology_id','geometry_id'],sort=True):
        ok=g[g.pipeline_status.eq('applied')]; full=len(ok)==len(g)
        row=dict(zip(['pilot_id','order','morphology_id','geometry_id'],ids))
        row.update(planned_images=len(g),applied_images=len(ok),abstained_images=len(g)-len(ok))
        if full:
            tp,fp,fn=(int(ok[k].sum()) for k in ('marker_tp','marker_fp','marker_fn'))
            row.update(mae=ok.absolute_error.mean(),rmse=np.sqrt(ok.squared_error.mean()),bias=ok.error.mean(),
                       exact_count_accuracy_pct=100*ok.error.eq(0).mean(),total_marker_tp=tp,total_marker_fp=fp,total_marker_fn=fn,
                       marker_precision_micro=tp/(tp+fp) if tp+fp else 0.,marker_recall_micro=tp/(tp+fn) if tp+fn else 0.,
                       marker_f1_micro=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,marker_f1_macro=ok.marker_f1.mean(),
                       total_no_overlap_references=int(ok.no_overlap_references.sum()),mean_reference_coverage_pct=ok.mean_reference_coverage_pct.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def historical_table(path, keys, expected_frames, expected_rows):
    t=pd.read_csv(path,dtype={'sequence':str})
    if len(t)!=expected_rows or t.duplicated(keys).any() or set(t.frame)!=set(expected_frames) or not t.sequence.eq('01').all() or not t.data_group.eq('development').all() or not t.seed.eq(31426).all():
        raise ValueError(f'Invalid historical table: {path.name}')
    return t.set_index(keys)


def main(preflight=False):
    from .dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from .selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection
    from .ground_truth import get_reference_path
    from .morphology_visualization import BASES, KEY as BASE_KEY, predict_base, check_control, validate_registry, evaluate_mask, SELECTION_SHA256
    import tifffile
    if hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256: raise RuntimeError('Selection hash mismatch.')
    sel=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(sel,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=sel[sel.data_group.eq('development')].sort_values('frame')
    frames=(11,12,15,43,46,53,54,55,59,61)
    if tuple(dev.frame)!=frames or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all(): raise PermissionError('Development selection mismatch.')
    if preflight: dev=dev.iloc[:1]
    output=PROJECT_ROOT/'outputs'
    registry=validate_registry(pd.read_csv(output/'filter_order_registry.csv'))
    chains={r.experiment_id:r for r in registry.itertuples(index=False)}
    histories={}
    for policy,name in [('HYSTERESIS','dual_threshold_grid_results.csv'),('WR','dual_recovery_grid_results.csv')]:
        t=pd.read_csv(output/name,dtype={'sequence':str})
        if t.duplicated(BASE_KEY).any() or not t.sequence.eq('01').all() or not t.data_group.eq('development').all() or not t.seed.eq(31426).all(): raise ValueError('Invalid historical controls.')
        histories[policy]=t.set_index(BASE_KEY)
    mh=historical_table(output/'morphology_pilot_results.csv',['frame','pilot_id','morphology_id'],(11,61),176)
    gh=historical_table(output/'geometry_pilot_results.csv',['frame','pilot_id','geometry_id'],(11,61),72)
    rows=[]; base_checks=0; m_checks=0; g_checks=0; distinct_total=0
    print(f'Configurations per base: {len(CONFIGS)} | Total planned: {len(dev)*len(BASES)*len(CONFIGS)}')
    for item in dev.itertuples(index=False):
        frame=int(item.frame); raw=load_image(DATASET_PATH/'01'/item.filename); original=raw.copy(); cache={}; pending=[]
        for pid,pp,th,policy in BASES:
            pair,base=predict_base(raw,chains[pp],th,policy,cache)
            predictions=predict(base)
            pending.append((pid,pp,th,policy,pair,base.shape,predictions))
            print(f'{item.filename} | {pid}: {len(predictions)} predictions generated',flush=True)
        np.testing.assert_array_equal(raw,original)
        # No reference is read until every candidate for this frame is generated.
        ref=tifffile.imread(get_reference_path('01',frame,'development'))
        for pid,pp,th,policy,pair,shape,predictions in pending:
            scores={}; control=None
            ident=dict(sequence='01',frame=frame,filename=item.filename,data_group='development',seed=31426,
                       pilot_id=pid,preprocessing_id=pp,threshold_id=th,mask_policy=policy)
            for info,key in predictions:
                row=ident|info
                if key is not None:
                    if key not in scores:
                        mask=np.unpackbits(np.frombuffer(key,dtype=np.uint8),count=shape[0]*shape[1]).reshape(shape).astype(bool)
                        scores[key]=evaluate_mask(mask,ref)
                    metric=scores[key]; row.update(metric)
                    if info['order']=='NONE':
                        control=metric; check_control(metric,pair,histories['HYSTERESIS' if policy=='HYSTERESIS' else 'WR'].loc[(frame,pp,th,policy)]); base_checks+=1
                    if control is None: raise AssertionError('Missing base control.')
                    row.update({'delta_'+k:metric[k]-control[k] for k in ('marker_tp','marker_fp','marker_fn','marker_f1','absolute_error')})
                if frame in (11,61):
                    for arm,history,idcol,statuscol in [('M_ONLY',mh,'morphology_id','morphology_status'),('G_ONLY',gh,'geometry_id','geometry_status')]:
                        if info['order'] not in ('NONE',arm): continue
                        old=history.loc[(frame,pid,info[idcol])]
                        if any(old[k]!=ident[k] for k in ('preprocessing_id','threshold_id','mask_policy')): raise ValueError('Pilot identity mismatch.')
                        if (key is not None)!=(old[statuscol]=='applied'): raise ValueError('Pilot status mismatch.')
                        if key is not None: check_metrics(metric,old)
                        if arm=='M_ONLY': m_checks+=1
                        else: g_checks+=1
                rows.append(row)
            distinct_total+=len(scores)
        print(f'{item.filename}: all historical checks PASS',flush=True)
    table=pd.DataFrame(rows); expected=len(dev)*len(BASES)*len(CONFIGS)
    if len(table)!=expected or table.duplicated(KEY).any(): raise AssertionError('Experiment cardinality mismatch.')
    ok=table[table.pipeline_status.eq('applied')]
    if not ((ok.marker_tp+ok.marker_fp==ok.predicted_count)&(ok.marker_tp+ok.marker_fn==ok.reference_count)).all(): raise AssertionError('Marker accounting mismatch.')
    summary=summarize(table)
    expected_m=(1 if preflight else 2)*len(BASES)*len(MIDS); expected_g=(1 if preflight else 2)*len(BASES)*len(GIDS)
    if base_checks!=len(dev)*len(BASES) or m_checks!=expected_m or g_checks!=expected_g: raise AssertionError('Historical control count mismatch.')
    if len(summary)!=len(BASES)*len(CONFIGS): raise AssertionError('Summary count mismatch.')
    print(summary.sort_values(['marker_f1_micro','mae'],ascending=[False,True]).head(15).to_string(index=False))
    print('Applied / abstained:',table.pipeline_status.value_counts().to_dict())
    print(f'Base controls: {base_checks} | Morphology pilot controls: {m_checks} | Geometry pilot controls: {g_checks} — PASS')
    print(f'Planned evaluations: {len(table)} | Distinct scored masks (per base/frame): {distinct_total} | Summary records: {len(summary)}')
    if not preflight:
        for t,name in [(table,'morphology_geometry_results.csv'),(summary,'morphology_geometry_summary.csv')]:
            t.to_csv(output/name,index=False,float_format='%.6f'); print(output/name)
    print('Validation/test images processed: 0 | Test references read: 0')
    print('Preflight: PASS (no CSV written)' if preflight else 'Morphology geometry experiment: PASS')


def smoke_test():
    assert len(CONFIGS)==366 and len(set(CONFIGS))==366
    mask=synthetic_scale_mask(); original=mask.copy()
    cfg=(('NONE','MO-000','GF-000'),('M_ONLY','MO-015','GF-000'),('G_ONLY','MO-000','GF-002'),('MG','MA-001','GF-002'),('GM','MA-001','GF-002'))
    result=predict(mask,cfg)
    assert len(result)==5 and all(k is not None for _,k in result)
    np.testing.assert_array_equal(mask,original)
    assert result[0][1]==np.packbits(mask,axis=None).tobytes()
    empty=np.zeros((32,32),bool)
    r=predict(empty,cfg)
    assert r[3][0]['pipeline_status']=='abstained' and r[3][0]['geometry_status']=='not_run'
    assert r[4][0]['pipeline_status']=='abstained' and r[4][0]['morphology_status']=='not_run'
    print('Registry, identity, input preservation, stage-local scale and abstention smoke checks: PASS')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(); group.add_argument('--preflight',action='store_true'); group.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    smoke_test() if args.smoke else main(args.preflight)

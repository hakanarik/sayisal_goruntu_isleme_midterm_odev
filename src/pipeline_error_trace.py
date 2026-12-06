"""Commit 10 step 2: object-level development-only stage tracing.

No tuning or correction. LOW is an independent diagnostic branch. Prediction
labels are local to each mask; final FP antecedents are spatial intersections,
not asserted biological identities. TRA is a detection reference, not SEG.
"""
import argparse
import hashlib
import numpy as np
import pandas as pd

from .object_error_analysis import audit_objects, check_historical_metrics

FRAMES = (11, 12, 15, 43, 46, 53, 54, 55, 59, 61)
PILOT = 'MP-001'
PP = 'MX-TR-007-FL-015-FT'
TH = 'TH-004'
WR = 'WR-002'
MO = 'MO-003'
GF = 'GF-005'
STAGES = ('LOW', 'HIGH', 'HYSTERESIS', 'RECOVERY', 'MORPHOLOGY', 'GEOMETRY')
CHAIN = STAGES[1:]


def predict_stages(raw, chain):
    """Generate every mask before access to the reference."""
    from .morphology_visualization import predict_base
    from .dual_threshold_grid import prepare
    from .thresholds import THRESHOLDS, estimate_thresholds, build_masks
    from .weak_cell_recovery import recover
    from .object_geometry import measure_components, estimate_object_scale
    from .morphology_geometry_experiment import morph, geom, predict
    original = raw.copy()
    cache = {}
    image = prepare(raw, chain, cache)
    spec = next(s for s in THRESHOLDS if s.experiment_id == TH)
    pair = estimate_thresholds(image, spec)
    masks = build_masks(image, pair, connectivity=8)
    variants, _, _ = recover(raw, masks)
    base = variants[WR]
    m = morph(base, MO, estimate_object_scale(base))
    if m.mask is None:
        raise RuntimeError('Frozen morphology abstained.')
    g = geom(m.mask, GF, measure_components(m.mask), estimate_object_scale(m.mask))
    if g.mask is None:
        raise RuntimeError('Frozen geometry abstained.')
    # Compare against the actual Commit 09 entry points, pixel for pixel.
    old_pair, old_base = predict_base(raw, chain, TH, WR, cache)
    if (pair.low, pair.high, pair.status) != (old_pair.low, old_pair.high, old_pair.status):
        raise AssertionError('Threshold reproduction mismatch.')
    np.testing.assert_array_equal(base, old_base)
    [(info, packed)] = predict(old_base, configs=(('MG', MO, GF),))
    if info['pipeline_status'] != 'applied' or packed is None:
        raise AssertionError('Historical prediction abstained.')
    expected = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=raw.size).reshape(raw.shape).astype(bool)
    np.testing.assert_array_equal(g.mask, expected)
    np.testing.assert_array_equal(raw, original)
    return pair, dict(zip(STAGES, (masks.low_mask, masks.high_mask, masks.hysteresis, base, m.mask, g.mask)))


def trace_objects(masks, reference, context=None):
    """Evaluation only. Return five tables with frame/stage-qualified IDs."""
    if tuple(masks) != STAGES:
        raise ValueError('Unexpected stage registry or order.')
    context = {} if context is None else dict(context)
    audits = {stage: audit_objects(mask, reference) for stage, mask in masks.items()}
    metrics, refs, preds, pairs, lineage = [], [], [], [], []
    final = audits['GEOMETRY']
    final_status = final.references.set_index('object_id').status
    previous = None
    for stage, audit in audits.items():
        r = audit.references.copy()
        r['final_status'] = r.object_id.map(final_status)
        r['previous_status'] = r.object_id.map(previous) if stage in CHAIN and previous is not None else None
        r['status_transition'] = [f'{p}->{q}' if pd.notna(p) else 'not_applicable' for p,q in zip(r.previous_status,r.status)]
        if stage in CHAIN:
            previous = r.set_index('object_id').status
        p = audit.predictions.copy()
        for t, dest in ((r,refs),(p,preds),(audit.overlaps.copy(),pairs)):
            dest.append(t.assign(**context,stage=stage))
        metrics.append(context | {'stage':stage,'foreground_pixels':int(masks[stage].sum()), **audit.metrics})
    # Direct spatial antecedents of every final FP in every stage. Keep all
    # intersections, not a forced one-to-one match; explicit no-overlap rows.
    for obj in final.predictions.loc[final.predictions.status.eq('FP')].itertuples(index=False):
        region = (slice(obj.y_min,obj.y_max_exclusive),slice(obj.x_min,obj.x_max_exclusive))
        support = final.labels[region] == obj.object_id
        for stage, audit in audits.items():
            ids, sizes = np.unique(audit.labels[region][support], return_counts=True)
            positive = ids > 0
            lookup = audit.predictions.set_index('object_id')
            if not positive.any():
                lineage.append(context | dict(final_prediction_id=obj.object_id,stage=stage,stage_prediction_id=None,
                    stage_status=None,intersection_px=0,final_fraction=0.,stage_fraction=0.))
            for i,n in zip(ids[positive],sizes[positive]):
                prior = lookup.loc[i]
                lineage.append(context | dict(final_prediction_id=obj.object_id,stage=stage,stage_prediction_id=int(i),
                    stage_status=prior.status,intersection_px=int(n),final_fraction=float(n/obj.area_px),
                    stage_fraction=float(n/prior.area_px)))
    lineage_columns = [*context, 'final_prediction_id','stage','stage_prediction_id','stage_status','intersection_px','final_fraction','stage_fraction']
    return audits, (pd.DataFrame(metrics),pd.concat(refs,ignore_index=True),pd.concat(preds,ignore_index=True),
                    pd.concat(pairs,ignore_index=True),pd.DataFrame(lineage,columns=lineage_columns))


def check_stages(audits, masks, reference, history, pair):
    from .threshold_mask_experiment import evaluate_mask
    from .morphology_visualization import check_control
    from .morphology_geometry_experiment import check_metrics
    for stage in STAGES:
        measured = evaluate_mask(masks[stage], reference)
        check_historical_metrics(audits[stage], measured)
        if stage in history:
            check_historical_metrics(audits[stage], history[stage])
            check_metrics(measured, history[stage])
            if stage in ('HYSTERESIS','RECOVERY'):
                check_control(measured, pair, history[stage])


def history_for(output):
    """Strictly select historical records; reject missing or duplicate keys."""
    specs = (
        ('HYSTERESIS','dual_threshold_grid_results.csv',{'preprocessing_id':PP,'threshold_id':TH,'mask_policy':'HYSTERESIS'}),
        ('RECOVERY','dual_recovery_grid_results.csv',{'preprocessing_id':PP,'threshold_id':TH,'mask_policy':WR}),
        ('MORPHOLOGY','morphology_geometry_results.csv',{'pilot_id':PILOT,'order':'M_ONLY','morphology_id':MO,'geometry_id':'GF-000'}),
        ('GEOMETRY','morphology_geometry_results.csv',{'pilot_id':PILOT,'order':'MG','morphology_id':MO,'geometry_id':GF}),
    )
    out = {}
    for stage,name,filters in specs:
        table = pd.read_csv(output/name,dtype={'sequence':str})
        for k,v in filters.items():
            table = table.loc[table[k].eq(v)]
        if (len(table)!=len(FRAMES) or tuple(sorted(table.frame))!=FRAMES or not table.sequence.eq('01').all()
                or not table.data_group.eq('development').all() or not table.seed.eq(31426).all()):
            raise ValueError(f'Invalid historical records: {stage}')
        if 'pipeline_status' in table and not table.pipeline_status.eq('applied').all():
            raise ValueError(f'Historical abstention: {stage}')
        if not table.preprocessing_id.eq(PP).all() or not table.threshold_id.eq(TH).all():
            raise ValueError(f'Historical identity mismatch: {stage}')
        if stage in ('MORPHOLOGY','GEOMETRY') and not table.mask_policy.eq(WR).all():
            raise ValueError(f'Historical base mismatch: {stage}')
        out[stage] = table.set_index('frame')
    return out


def main(preflight=False):
    from .dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from .selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection
    from .ground_truth import get_reference_path
    from .morphology_visualization import validate_registry, SELECTION_SHA256
    import tifffile
    if hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256:
        raise RuntimeError('Selection hash mismatch.')
    selection = pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(selection,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev = selection.loc[selection.data_group.eq('development')].sort_values('frame')
    if (tuple(dev.frame)!=FRAMES or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all()
            or not all(r.filename==f't{r.frame:03d}.tif' for r in dev.itertuples())):
        raise PermissionError('Development selection mismatch.')
    output = PROJECT_ROOT/'outputs'
    registry = validate_registry(pd.read_csv(output/'filter_order_registry.csv'))
    chain = next(r for r in registry.itertuples(index=False) if r.experiment_id==PP)
    historical = history_for(output)
    if preflight: dev = dev.iloc[:1]
    tables = [[] for _ in range(5)]
    for item in dev.itertuples(index=False):
        raw = load_image(DATASET_PATH/'01'/item.filename)
        pair, masks = predict_stages(raw,chain)
        reference = tifffile.imread(get_reference_path('01',int(item.frame),'development'))
        ctx = dict(sequence='01',frame=int(item.frame),filename=item.filename,data_group='development',seed=31426,
                   pilot_id=PILOT,preprocessing_id=PP,threshold_id=TH,mask_policy=WR,morphology_id=MO,geometry_id=GF,order='MG')
        audits, records = trace_objects(masks,reference,ctx)
        check_stages(audits,masks,reference,{k:v.loc[item.frame] for k,v in historical.items()},pair)
        for dest,record in zip(tables,records): dest.append(record)
        final = audits['GEOMETRY'].metrics
        print(f'{item.filename}: 6 audits | FP={final["marker_fp"]} FN={final["marker_fn"]} | 4 historical controls PASS',flush=True)
    results = [pd.concat(t,ignore_index=True) for t in tables]
    metrics,refs,preds,pairs,lineage = results
    totals = metrics.groupby('stage')[['marker_tp','marker_fp','marker_fn']].sum().reindex(STAGES)
    if not preflight and tuple(totals.loc['GEOMETRY']) != (213,7,9):
        raise AssertionError('Frozen final totals mismatch.')
    if len(metrics)!=6*len(dev) or metrics.duplicated(['frame','stage']).any():
        raise AssertionError('Stage cardinality mismatch.')
    if len(refs)!=6*int(metrics.loc[metrics.stage.eq('GEOMETRY'),'reference_count'].sum()):
        raise AssertionError('Reference cardinality mismatch.')
    print('\n=== STAGE TOTALS ===\n'+totals.to_string())
    print('\n=== FINAL FALSE NEGATIVES: REFERENCE STAGE HISTORY ===')
    print(refs.loc[refs.final_status.eq('FN')].pivot(index=['frame','object_id'],columns='stage',values='status').reindex(columns=STAGES).to_string())
    print('\n=== SUMMARY ===')
    print(f'Development images: {len(dev)} | Stage audits: {len(metrics)} | Historical controls: {4*len(dev)} | Evaluator checks: {6*len(dev)}')
    print(f'Reference records: {len(refs)} | Prediction records: {len(preds)} | Overlap records: {len(pairs)} | FP lineage records: {len(lineage)}')
    if not preflight:
        for t,name in zip(results,('stages','references','predictions','overlaps','fp_lineage')):
            path=output/f'pipeline_error_trace_{name}.csv'; t.to_csv(path,index=False,float_format='%.6f'); print(path)
    print('Validation/test images processed: 0 | Test references read: 0 | Corrections: None')
    print('Preflight: PASS (no CSV written)' if preflight else 'Pipeline error trace: PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    main(parser.parse_args().preflight)

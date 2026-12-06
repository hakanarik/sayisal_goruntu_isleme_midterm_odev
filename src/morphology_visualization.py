"""Commit 09 step 3: controlled visual morphology pilot, development only."""
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2

from src.morphology import MORPHOLOGIES, apply_morphology, opening, closing
from src.object_geometry import estimate_object_scale, propose_parameters
from src.dual_threshold_grid import prepare, validate_registry
from src.thresholds import THRESHOLDS, ThresholdPair, estimate_thresholds, build_masks
from src.threshold_mask_experiment import evaluate_mask
from src.threshold_visualization import SELECTION_SHA256
from src.weak_cell_recovery import recover

FRAMES = (11, 61)
# Fixed exploratory panel; not selected separately for each frame.
BASES = (
    ('MP-000', 'MX-TR-000-FL-000-CONTROL', 'TH-000', 'HYSTERESIS'),
    ('MP-001', 'MX-TR-007-FL-015-FT', 'TH-004', 'WR-002'),
    ('MP-002', 'MX-TR-003-FL-002-FT', 'TH-005', 'WR-002'),
    ('MP-003', 'MX-TR-012-FL-015-FT', 'TH-007', 'HYSTERESIS'),
)
KEY = ['frame', 'preprocessing_id', 'threshold_id', 'mask_policy']
CHECKS = ('predicted_count','reference_count','foreground_pixels','marker_tp','marker_fp','marker_fn',
          'no_overlap_references','single_overlap_references','multiple_overlap_references',
          'components_overlapping_multiple_refs','components_below_10px')


def predict_base(raw, chain, threshold_id, policy, cache):
    image = prepare(raw, chain, cache)
    spec = next(s for s in THRESHOLDS if s.experiment_id == threshold_id)
    if threshold_id == 'TH-000' and image.min() != image.max():
        t, _ = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        pair = ThresholdPair(float(t), float(t))
    else:
        pair = estimate_thresholds(image, spec)
    masks = build_masks(image, pair, connectivity=8)
    if policy == 'HYSTERESIS':
        mask = masks.hysteresis.copy()
    else:
        variants, _, _ = recover(raw, masks)
        mask = variants[policy].copy()
    return pair, mask


def predict_variants(mask):
    """Freeze the scale from the untouched base; never use reference information."""
    estimate = estimate_object_scale(mask)
    params = propose_parameters(estimate)
    records = []
    for spec in MORPHOLOGIES:
        start = perf_counter()
        out = apply_morphology(mask, spec)
        records.append((spec.experiment_id, spec.method, spec.radius, None, 'applied', out,
                        (perf_counter()-start)*1000))
    for k, (method, func) in enumerate((('opening', opening), ('closing', closing))):
        for j, fraction in enumerate((.05, .10, .20)):
            ident = f'MA-{k*3+j+1:03d}'
            if params is None:
                records.append((ident, method, None, fraction, 'abstained', None, None))
                continue
            radius = max(1, math.floor(estimate.radius_px*fraction + .5))
            start = perf_counter()
            out = func(mask, radius)
            records.append((ident, method, radius, fraction, 'applied', out,
                            (perf_counter()-start)*1000))
    return estimate, params, records


def check_control(metrics, pair, previous):
    for field in CHECKS:
        if int(metrics[field]) != int(previous[field]):
            raise ValueError(f'Historical control mismatch: {field}: {metrics[field]} != {previous[field]}')
    for field, value in [('low',pair.low),('high',pair.high),
                         ('mean_reference_coverage_pct', metrics['mean_reference_coverage_pct'])]:
        if abs(float(value)-float(previous[field])) > 1.1e-6:
            raise ValueError(f'Historical control mismatch: {field}')
    if pair.status != previous['status']:
        raise ValueError('Historical threshold status mismatch')


def score_variants(base, variants, ref):
    rows = []
    control = evaluate_mask(base, ref)
    for ident, method, radius, fraction, status, mask, elapsed in variants:
        info = dict(morphology_id=ident, morphology_method=method, radius_px=radius,
                    adaptive_fraction=fraction, morphology_status=status,
                    morphology_time_ms=elapsed)
        if mask is not None:
            metrics = evaluate_mask(mask, ref)
            info.update(metrics)
            info.update(added_pixels=int(np.count_nonzero(mask & ~base)),
                        removed_pixels=int(np.count_nonzero(base & ~mask)))
            for field in ('marker_tp','marker_fp','marker_fn','marker_f1','absolute_error'):
                info['delta_'+field] = metrics[field]-control[field]
        rows.append(info)
    return rows


def plot_comparison(raw, base, variants, rows, title, path):
    fig, axes = plt.subplots(4,6,figsize=(19,13), constrained_layout=True)
    try:
        axes = axes.ravel()
        axes[0].imshow(raw, cmap='gray', vmin=0, vmax=255)
        axes[0].set_title('Original | fixed scale 0–255', fontsize=10)
        axes[1].imshow(np.sqrt(raw.astype(float)/255),cmap='gray',vmin=0,vmax=1)
        axes[1].set_title('Original | display gamma 0.5', fontsize=10)
        for ax, variant, row in zip(axes[2:], variants, rows):
            ident, method, radius, fraction, status, mask, _ = variant
            heading = f'{ident} | {method}' + (f' r={radius}' if radius else '')
            if fraction is not None:
                heading += f' ({fraction:.0%})'
            if mask is None:
                ax.text(.5,.5,'Scale abstained',ha='center',va='center',transform=ax.transAxes)
                ax.set_title(heading,fontsize=9)
                continue
            # Gray: retained mask; cyan: added; red: removed. All relative to MO-000.
            rgb=np.zeros((*base.shape,3),dtype=np.uint8)
            rgb[base & mask]=[225,225,225]
            rgb[mask & ~base]=[0,190,215]
            rgb[base & ~mask]=[235,70,70]
            ax.imshow(rgb, interpolation='nearest')
            ax.set_title(heading+f"\nN={row['predicted_count']} | F1={row['marker_f1']:.3f} | ΔFP={row['delta_marker_fp']:+d} | ΔFN={row['delta_marker_fn']:+d}", fontsize=9)
        for ax in axes: ax.axis('off')
        fig.suptitle(title+'\nGray: retained | Cyan: added | Red: removed (relative to base)',fontsize=15)
        fig.savefig(path,dpi=130)
    finally:
        plt.close(fig)


def main():
    from src.dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from src.selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection
    from src.ground_truth import get_reference_path
    import tifffile
    if sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256:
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
    for policy, name in [('HYSTERESIS','dual_threshold_grid_results.csv'),('WR','dual_recovery_grid_results.csv')]:
        table=pd.read_csv(output/name,dtype={'sequence':str})
        if (table.duplicated(KEY).any() or not table.sequence.eq('01').all()
            or not table.data_group.eq('development').all() or not table.seed.eq(31426).all()):
            raise ValueError('Invalid historical controls.')
        histories[policy]=table.set_index(KEY)
    directory=output/'figures'/'morphology'
    all_rows=[]; scales=[]; plots=[]
    for item in dev.itertuples(index=False):
        frame=int(item.frame); raw=load_image(DATASET_PATH/'01'/item.filename); original=raw.copy()
        cache={}; pending=[]
        for pilot, pp, th, policy in BASES:
            pair,base=predict_base(raw,chains[pp],th,policy,cache)
            unchanged=base.copy()
            estimate,params,variants=predict_variants(base)
            np.testing.assert_array_equal(base,unchanged)
            pending.append((pilot,pp,th,policy,pair,base,estimate,params,variants))
        np.testing.assert_array_equal(raw,original)
        # References are first opened after every candidate for this frame is generated.
        ref=tifffile.imread(get_reference_path('01',frame,'development'))
        for pilot,pp,th,policy,pair,base,estimate,params,variants in pending:
            previous=histories['HYSTERESIS' if policy=='HYSTERESIS' else 'WR'].loc[(frame,pp,th,policy)]
            check_control(evaluate_mask(base,ref),pair,previous)
            ident=dict(sequence='01',frame=frame,filename=item.filename,data_group='development',seed=31426,
                       pilot_id=pilot,preprocessing_id=pp,threshold_id=th,mask_policy=policy)
            scale=dict(scale_status=estimate.status,scale_reason=estimate.reason,
                       base_components=estimate.component_count,eligible_count=estimate.eligible_count,
                       support_count=estimate.support_count,area_px=estimate.area_px,radius_px=estimate.radius_px,
                       log_area_mad=estimate.log_area_mad,cluster_score_ratio=estimate.cluster_score_ratio,
                       anchor_labels='|'.join(map(str,estimate.anchor_labels)),
                       proposed_minimum_area_px=params.minimum_area_px if params else None,
                       large_object_review_area_px=params.large_object_review_area_px if params else None)
            scales.append(ident | scale)
            rows=score_variants(base,variants,ref)
            all_rows.extend(ident | {'scale_status':estimate.status} | r for r in rows)
            plots.append((raw,base,variants,rows,f'{item.filename} | {pilot} | {pp} / {th} / {policy} | scale={estimate.status}',directory/f't{frame:03d}_{pilot}_morphology.png'))
            print(f'{item.filename} | {pilot} | scale={estimate.status} | radius={estimate.radius_px} | anchors={estimate.support_count} | control PASS',flush=True)
    table=pd.DataFrame(all_rows); scale_table=pd.DataFrame(scales)
    if len(table)!=176 or len(scale_table)!=8 or table.duplicated(['frame','pilot_id','morphology_id']).any():
        raise AssertionError('Pilot record count mismatch.')
    directory.mkdir(parents=True,exist_ok=True)
    for args in plots: plot_comparison(*args)
    table.to_csv(output/'morphology_pilot_results.csv',index=False,float_format='%.6f')
    scale_table.to_csv(output/'morphology_pilot_scales.csv',index=False,float_format='%.6f')
    print('\n=== SCALE DIAGNOSTICS ===')
    print(scale_table[['frame','pilot_id','scale_status','base_components','support_count','area_px','radius_px']].to_string(index=False))
    print('\n=== APPLIED / ABSTAINED ===')
    print(table.morphology_status.value_counts().to_string())
    print('Historical controls: 8/8 — PASS')
    print('Development frames: 2 | Base pipelines: 4 | Planned records: 176 | Figures: 8')
    print('Validation/test images processed: 0 | Test references read: 0')
    print('Area filtering: None | Geometry rejection: None | Morphology pilot: PASS')


if __name__=='__main__':
    main()

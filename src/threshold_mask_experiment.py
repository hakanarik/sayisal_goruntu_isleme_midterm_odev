"""Commit 08 / step 3. Compare raw low, high and hysteresis masks.

Development only. Predictions are constructed before opening each frame's TRA
reference. TRA regions are detection markers, not exact segmentation contours.
"""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from src.thresholds import THRESHOLDS, estimate_thresholds, build_masks
from src.threshold_visualization import PREPROCESSING, SELECTION_SHA256, preprocess

POLICIES = ('LOW', 'HIGH', 'HYSTERESIS')
STRUCTURE = ndimage.generate_binary_structure(2, 2)
CONTROL_IDS = dict(zip([p.experiment_id for p in PREPROCESSING], (
    'MX-TR-000-FL-000-CONTROL', 'MX-TR-003-FL-000-CONTROL',
    'MX-TR-000-FL-006-CONTROL', 'MX-TR-004-FL-003-TF',
    'MX-TR-007-FL-015-FT',
)))


def evaluate_mask(mask, reference):
    """One-to-one marker detection and component statistics; no mask modification."""
    if mask.dtype != bool or mask.ndim != 2 or mask.shape != reference.shape:
        raise ValueError('Expected a 2-D boolean mask and equally shaped reference.')
    if reference.ndim != 2 or reference.dtype.kind not in 'ui' or np.any(reference < 0):
        raise ValueError('Expected nonnegative integer reference labels.')
    labels, count = ndimage.label(mask, structure=STRUCTURE)
    sizes = np.bincount(labels.ravel(), minlength=count+1)[1:]
    marked = reference > 0
    ids, inverse, areas = np.unique(reference[marked], return_inverse=True, return_counts=True)
    nref = len(ids)
    predicted = labels[marked]
    positive = predicted > 0
    covered = np.bincount(inverse[positive], minlength=nref)
    # Count distinct overlapping pairs without allocating a dense label matrix.
    codes, intersections = np.unique(inverse[positive].astype(np.int64)*(count+1)
                                     + predicted[positive], return_counts=True)
    r = codes // (count+1)
    c = codes % (count+1) - 1
    per_ref = np.bincount(r, minlength=nref)
    per_pred = np.bincount(c, minlength=count)
    # A marker is eligible only if a single predicted component covers >50%
    # of its annotated region. Maximum cardinality enforces one-to-one matching.
    eligible = intersections*2 > areas[r]
    if nref and count and eligible.any():
        graph = csr_matrix((np.ones(int(eligible.sum()), dtype=np.int8),
                            (r[eligible], c[eligible])), shape=(nref,count))
        tp = int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type='column') >= 0))
    else:
        tp = 0
    fp, fn = count-tp, nref-tp
    pixels = int(mask.sum())
    error = count-nref
    return dict(reference_count=nref, predicted_count=count, error=error,
                absolute_error=abs(error), squared_error=error**2,
                foreground_pixels=pixels, foreground_ratio_pct=100*pixels/mask.size,
                single_pixel_components=int((sizes==1).sum()),
                components_below_10px=int((sizes<10).sum()),
                no_overlap_references=int((per_ref==0).sum()),
                single_overlap_references=int((per_ref==1).sum()),
                multiple_overlap_references=int((per_ref>1).sum()),
                components_overlapping_multiple_refs=int((per_pred>1).sum()),
                mean_reference_coverage_pct=float(100*np.mean(covered/areas)) if nref else 0.0,
                marker_tp=tp, marker_fp=fp, marker_fn=fn,
                marker_precision=tp/count if count else 0.0,
                marker_recall=tp/nref if nref else 0.0,
                marker_f1=2*tp/(count+nref) if count+nref else 0.0)


def predict(image, spec, diagnostics):
    """Generate all predictions for one preprocessing configuration without GT."""
    records = []
    for th in THRESHOLDS:
        start = perf_counter()
        pair = estimate_thresholds(image, th)
        masks = build_masks(image, pair, connectivity=8)
        elapsed = (perf_counter()-start)*1000
        old = diagnostics.loc[th.experiment_id]
        if (abs(pair.low-old.low)>1.1e-6 or abs(pair.high-old.high)>1.1e-6
                or pair.status!=old.status):
            raise ValueError(f'Threshold diagnostics mismatch: {spec.experiment_id}/{th.experiment_id}')
        for name in ('background','weak','strong'):
            if int(getattr(masks,name).sum()) != int(old[name+'_pixels']):
                raise ValueError(f'Pixel partition mismatch: {spec.experiment_id}/{th.experiment_id}/{name}')
        if np.any(masks.high_mask & ~masks.hysteresis) or np.any(masks.hysteresis & ~masks.low_mask):
            raise ValueError('Mask nesting invariant failed.')
        for policy, mask in zip(POLICIES,(masks.low_mask,masks.high_mask,masks.hysteresis)):
            if th.experiment_id=='TH-000' and not np.array_equal(mask,masks.high_mask):
                raise ValueError('Single-threshold control masks must be identical.')
            records.append((dict(preprocessing_id=spec.experiment_id, threshold_id=th.experiment_id,
                method=th.method, mask_policy=policy, low=pair.low, high=pair.high,
                status=pair.status, reason=pair.reason, weak_pixels=int(old.weak_pixels),
                weak_empty=bool(old.weak_pixels==0),
                effective_dual=bool(th.experiment_id!='TH-000' and old.weak_pixels>0),
                shared_threshold_mask_time_ms=elapsed), np.packbits(mask,axis=None)))
    return records


def summarize(results):
    keys=['preprocessing_id','threshold_id','method','mask_policy']
    records=[]
    for key,g in results.groupby(keys,sort=True):
        tp,fp,fn = (int(g[k].sum()) for k in ('marker_tp','marker_fp','marker_fn'))
        records.append(dict(zip(keys,key)) | dict(image_count=len(g),
            mae=g.absolute_error.mean(), rmse=np.sqrt(g.squared_error.mean()), bias=g.error.mean(),
            exact_count_accuracy_pct=100*g.error.eq(0).mean(),
            total_reference_count=int(g.reference_count.sum()), total_predicted_count=int(g.predicted_count.sum()),
            total_no_overlap_references=int(g.no_overlap_references.sum()),
            mean_reference_coverage_pct=g.mean_reference_coverage_pct.mean(),
            mean_foreground_ratio_pct=g.foreground_ratio_pct.mean(),
            total_small_components=int(g.components_below_10px.sum()),
            total_marker_tp=tp,total_marker_fp=fp,total_marker_fn=fn,
            marker_precision_micro=tp/(tp+fp) if tp+fp else 0.,
            marker_recall_micro=tp/(tp+fn) if tp+fn else 0.,
            marker_f1_micro=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
            fallback_count=int(g.status.eq('fallback').sum()),
            empty_weak_count=int(g.weak_empty.sum()),
            effective_dual_count=int(g.effective_dual.sum())))
    return pd.DataFrame(records)


def check_controls(results, old):
    for pp,mx in CONTROL_IDS.items():
        a=results[(results.preprocessing_id==pp)&(results.threshold_id=='TH-000')]
        b=old[old.experiment_id==mx]
        if len(a)!=30 or len(b)!=10 or b.frame.duplicated().any():
            raise ValueError('Missing control records.')
        merged=a.merge(b,on='frame',suffixes=('_new','_old'),validate='many_to_one')
        for k in ('predicted_count','reference_count','foreground_pixels','no_overlap_references'):
            if not merged[k+'_new'].eq(merged[k+'_old']).all():
                raise ValueError(f'Previous control mismatch: {pp}/{k}')
        if not np.allclose(merged.high,merged.threshold_bright,atol=1e-6,rtol=0):
            raise ValueError(f'Previous threshold mismatch: {pp}')
        if not np.allclose(merged.mean_reference_coverage_pct_new,merged.mean_reference_coverage_pct_old,atol=1.1e-6,rtol=0):
            raise ValueError(f'Previous coverage mismatch: {pp}')
    print('Prior Otsu controls: 50/50 (150 policy records) — PASS')


def plot_masks(records, shape, spec, directory):
    fig, axes=plt.subplots(9,3,figsize=(10,25),layout='constrained')
    try:
        for ax,(row, packed) in zip(axes.flat,records):
            mask=np.unpackbits(packed,count=shape[0]*shape[1]).reshape(shape)
            ax.imshow(mask,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            ax.set_title(f"{row['threshold_id']} | {row['mask_policy']} | N={row['predicted_count']}\n"
                         f"FG={row['foreground_ratio_pct']:.2f}% | F1={row['marker_f1']:.3f}",fontsize=8)
            ax.axis('off')
        fig.suptitle(f"t011.tif | {spec.experiment_id} | {spec.label}\nRaw masks; no morphology or area filtering")
        path=directory/f't011_{spec.experiment_id}_masks.png'
        fig.savefig(path,dpi=120)
        return path
    finally:
        plt.close(fig)


def main():
    from src.dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from src.selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection
    from src.ground_truth import get_reference_path
    import tifffile

    if sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256:
        raise RuntimeError('Selection hash mismatch.')
    selection=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(selection,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=selection[selection.data_group.eq('development')].sort_values('frame')
    if len(dev)!=10 or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all():
        raise PermissionError('Development selection mismatch.')
    outputs=PROJECT_ROOT/'outputs'
    directory=outputs/'figures'/'thresholds'
    directory.mkdir(parents=True,exist_ok=True)
    diag=pd.read_csv(outputs/'threshold_diagnostics.csv',dtype={'sequence':str},keep_default_na=False)
    keys=['frame','preprocessing_id','threshold_id']
    expected={(int(f),p.experiment_id,t.experiment_id) for f in dev.frame for p in PREPROCESSING for t in THRESHOLDS}
    if (diag.duplicated(keys).any() or set(diag[keys].itertuples(index=False,name=None))!=expected
        or not diag.sequence.eq('01').all() or not diag.data_group.eq('development').all()
        or not diag.seed.eq(31426).all()):
        raise ValueError('Invalid diagnostics input.')
    if not diag.filename.eq(diag.frame.map(lambda f:f't{f:03d}.tif')).all():
        raise ValueError('Diagnostics filename mismatch.')
    old=pd.read_csv(outputs/'filter_order_results.csv',dtype={'sequence':str})
    if not old.sequence.eq('01').all() or not old.data_group.eq('development').all() or not old.seed.eq(31426).all():
        raise PermissionError('Unexpected prior experiment group.')
    records=[]
    figures=[]
    for item in dev.itertuples(index=False):
        image=load_image(DATASET_PATH/'01'/item.filename)
        original=image.copy()
        predictions=[]
        for spec in PREPROCESSING:
            processed=preprocess(image,spec)
            np.testing.assert_array_equal(image,original)
            rows=diag[(diag.frame==item.frame)&(diag.preprocessing_id==spec.experiment_id)].set_index('threshold_id')
            predictions.append((spec,predict(processed,spec,rows)))
        # All 135 candidate masks for this image exist before any reference read.
        reference=tifffile.imread(get_reference_path('01',int(item.frame),'development'))
        for spec,candidates in predictions:
            for row,packed in candidates:
                mask=np.unpackbits(packed,count=image.size).reshape(image.shape).astype(bool)
                row.update(sequence='01',frame=int(item.frame),filename=item.filename,data_group='development',seed=31426)
                row.update(evaluate_mask(mask,reference))
                records.append(row)
            if item.frame==11:
                figures.append(plot_masks(candidates,image.shape,spec,directory))
        print(f'{item.filename}: 135 mask evaluations — PASS',flush=True)
    results=pd.DataFrame(records)
    if len(results)!=1350 or results.duplicated(keys+['mask_policy']).any():
        raise ValueError('Invalid evaluation count.')
    check_controls(results,old)
    summary=summarize(results)
    if len(summary)!=135 or not summary.image_count.eq(10).all():
        raise ValueError('Invalid summary count.')
    for table,name in ((results,'threshold_mask_results.csv'),(summary,'threshold_mask_summary.csv')):
        path=outputs/name
        table.to_csv(path,index=False,float_format='%.6f')
        print(path)
    print('\n=== BEST BY MARKER F1 (DEVELOPMENT ONLY) ===')
    cols=['preprocessing_id','threshold_id','mask_policy','mae','marker_precision_micro','marker_recall_micro','marker_f1_micro','total_no_overlap_references']
    print(summary.sort_values(['marker_f1_micro','mae'],ascending=[False,True])[cols].head(10).to_string(index=False))
    print('\n=== SUMMARY ===')
    print('Development images: 10\nThreshold pairs: 450\nMask evaluations: 1350\nSummary records: 135')
    print('Figures:',len(figures))
    print('Validation/test images processed: 0\nTest references read: 0\nMorphology: None\nArea filtering: None')
    print('Threshold mask experiment: PASS')


if __name__=='__main__':
    main()

"""Commit 10 step 5A: conservative, reference-free instance splitting.

Development experiment only. No ground truth enters split_instances. The
RECOVERY policy replaces only a single unambiguously mapped final component
when a split passes all gates. Failed gates preserve the original prediction.
Instance labels, not their binary union, are the prediction for evaluation.
"""
from dataclasses import dataclass
from itertools import product
import argparse
import hashlib
import math

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from .object_geometry import estimate_object_scale

STRUCT = ndi.generate_binary_structure(2, 2)

@dataclass(frozen=True)
class SplitPolicy:
    experiment_id: str
    source: str
    area_ratio: float = 0.0
    prominence_ratio: float = 0.0

POLICIES = (SplitPolicy('WS-000', 'NONE'),) + tuple(
    SplitPolicy(f'WS-{i:03d}', source, area, prominence)
    for i, (source, area, prominence) in enumerate(product(
        ('GEOMETRY', 'RECOVERY'), (.8, 1.2, 1.6), (.08, .16)), 1)
)


def _check_mask(mask):
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != bool or not mask.size:
        raise ValueError('Expected nonempty 2-D boolean mask.')


def _touches(box, shape):
    return any(s.start == 0 or s.stop == n for s, n in zip(box, shape))


def _split_parent(parent, area, radius, policy):
    """Two-marker split on a crop. Filled holes affect seeds only, not output."""
    if parent.sum() < math.ceil(policy.area_ratio * area):
        return None, 'area_gate', 0
    p = np.pad(parent, 1, constant_values=False)
    # Fill holes for seed geometry only (background 4-connected).
    solid = ndi.binary_fill_holes(p, structure=ndi.generate_binary_structure(2, 1))
    distance = ndi.distance_transform_edt(solid)
    distance = ndi.gaussian_filter(distance, sigma=max(.5, .04*radius))
    distance[~solid] = 0
    maxima = h_maxima(distance, max(.5, policy.prominence_ratio*radius), footprint=STRUCT) & solid
    peak_labels, n = ndi.label(maxima, structure=STRUCT)
    if n != 2:
        return None, 'peak_count_not_two', int(n)
    coords = []
    valid = np.argwhere(p)
    for k in (1, 2):
        points = np.argwhere(peak_labels == k)
        v = distance[tuple(points.T)]
        # Stable row-major tie handling. Project seed from an interior hole
        # onto nearest original foreground if necessary.
        point = points[np.argmax(v)]
        if not p[tuple(point)]:
            point = valid[np.argmin(np.sum((valid-point)**2, axis=1))]
        coords.append(point)
    if np.linalg.norm(coords[0]-coords[1]) < .65*radius:
        return None, 'seed_distance_gate', 2
    seeds = np.zeros(p.shape, np.int32)
    for i, point in enumerate(coords, 1):
        seeds[tuple(point)] = i
    result = watershed(-distance, markers=seeds, mask=p, connectivity=STRUCT, watershed_line=False)[1:-1,1:-1]
    if not np.array_equal(result > 0, parent):
        raise AssertionError('Watershed must partition complete parent support.')
    for i in (1,2):
        child = result == i
        if child.sum() < max(1, math.ceil(.20*area)):
            return None, 'child_area_gate', 2
        if ndi.label(child, structure=STRUCT)[1] != 1:
            return None, 'child_connectivity_gate', 2
    return result.astype(np.int32), 'split', 2


def split_instances(final_mask, recovery_mask, policy):
    """Return label map, per-parent evidence and metadata; no reference input."""
    _check_mask(final_mask); _check_mask(recovery_mask)
    if final_mask.shape != recovery_mask.shape or np.any(final_mask & ~recovery_mask):
        raise ValueError('Final mask must be a subset of recovery mask.')
    if policy not in POLICIES:
        raise ValueError('Unknown policy.')
    final, count = ndi.label(final_mask, structure=STRUCT)
    output = final.copy()
    if policy.source == 'NONE':
        return output, [], dict(scale_status='not_required', scale_area_px=None, scale_radius_px=None, accepted_splits=0, added_pixels=0)
    recovery, _ = ndi.label(recovery_mask, structure=STRUCT)
    source = final if policy.source == 'GEOMETRY' else recovery
    scale = estimate_object_scale(source > 0)
    meta = dict(scale_status=scale.status, scale_area_px=scale.area_px, scale_radius_px=scale.radius_px, accepted_splits=0, added_pixels=0)
    decisions = []
    if scale.status != 'ok':
        return output, decisions, meta  # explicit identity fallback
    final_boxes = ndi.find_objects(final)
    source_boxes = ndi.find_objects(source)
    recovery_boxes = ndi.find_objects(recovery)
    next_id = count + 1
    for parent_id, final_box in enumerate(final_boxes, 1):
        prior_ids = np.unique(recovery[final_box][final[final_box] == parent_id])
        if len(prior_ids) != 1 or prior_ids[0] <= 0:
            raise AssertionError('Final component has no unique recovery ancestor.')
        ancestor_id = int(prior_ids[0])
        ancestor_box = recovery_boxes[ancestor_id-1]
        source_id = parent_id if policy.source == 'GEOMETRY' else ancestor_id
        box = source_boxes[source_id-1]
        parent = source[box] == source_id
        row = dict(parent_id=parent_id, recovery_ancestor_id=ancestor_id, source_id=source_id,
                   source_area_px=int(parent.sum()), peak_count=0, child1_area_px=0, child2_area_px=0,
                   added_pixels=0, decision='')
        if _touches(ancestor_box, recovery.shape):
            row['decision'] = 'border_ancestor_protected'
        elif policy.source == 'RECOVERY' and set(np.unique(final[box][parent])) - {0,parent_id}:
            row['decision'] = 'multiple_final_descendants'
        else:
            parts, reason, peaks = _split_parent(parent, scale.area_px, scale.radius_px, policy)
            row.update(decision=reason, peak_count=peaks)
            if parts is not None:
                target = output[box]
                if np.any((target[parent] != 0) & (target[parent] != parent_id)):
                    raise AssertionError('Attempt to overwrite another instance.')
                if not np.all(parent[final[box] == parent_id]):
                    raise AssertionError('Parent replacement lost baseline pixels.')
                added = int(np.count_nonzero(parent & ~final_mask[box]))
                target[parts == 1] = parent_id
                target[parts == 2] = next_id
                next_id += 1
                row.update(child1_area_px=int((parts==1).sum()), child2_area_px=int((parts==2).sum()), added_pixels=added)
                meta['accepted_splits'] += 1
                meta['added_pixels'] += added
        decisions.append(row)
    assert not np.any(final_mask & (output == 0))
    assert not np.any((output > 0) & ~recovery_mask)
    assert np.count_nonzero(output) - np.count_nonzero(final_mask) == meta['added_pixels']
    assert len(np.unique(output[output>0])) == count + meta['accepted_splits']
    return output, decisions, meta


def evaluate_instances(labels, reference):
    """Same strict >50% marker and maximum-cardinality matching as Commit 09.

    Unlike binary evaluation, adjacent positive IDs remain distinct instances.
    No assumptions about sequential external IDs or background presence.
    """
    if (not isinstance(labels,np.ndarray) or labels.ndim!=2 or not labels.size or labels.dtype.kind not in 'iu' or np.any(labels<0)
            or not isinstance(reference,np.ndarray) or reference.shape!=labels.shape or reference.dtype.kind not in 'iu' or np.any(reference<0)):
        raise ValueError('Expected equally shaped nonnegative integer label maps.')
    pids = np.unique(labels[labels>0]); n = len(pids)
    marked = reference>0
    rids, inverse, areas = np.unique(reference[marked], return_inverse=True, return_counts=True)
    m = len(rids)
    predicted = labels[marked]; pos = predicted>0
    rows = inverse[pos].astype(np.int64)
    cols = np.searchsorted(pids,predicted[pos]).astype(np.int64)
    codes, sizes = np.unique(rows*(n+1)+cols, return_counts=True)
    r, c = codes//(n+1), codes%(n+1)
    eligible = sizes*2>areas[r]
    matches = np.full(m,-1,dtype=np.int64)
    if eligible.any():
        graph = csr_matrix((np.ones(int(eligible.sum()),dtype=np.int8),(r[eligible],c[eligible])),shape=(m,n))
        matches = maximum_bipartite_matching(graph,perm_type='column')
    tp = int((matches>=0).sum())
    covered = np.bincount(rows,minlength=m)
    return dict(reference_count=m,predicted_count=n,marker_tp=tp,marker_fp=n-tp,marker_fn=m-tp,
                marker_f1=2*tp/(m+n) if m+n else 0.,no_overlap_references=int((covered==0).sum()),
                mean_reference_coverage_pct=float(100*np.mean(covered/areas)) if m else 0.), set(map(int,rids[matches>=0]))


def smoke():
    from .object_error_analysis import audit_objects
    yy,xx = np.indices((240,240))
    mask = np.zeros(yy.shape,bool)
    for y,x in ((35,35),(35,105),(35,175),(115,35),(185,35),(185,105)):
        mask |= (yy-y)**2+(xx-x)**2<=15**2
    pair = ((yy-115)**2+(xx-110)**2<=17**2)|((yy-115)**2+(xx-139)**2<=17**2)
    mask |= pair
    mask |= (yy-180)**2+(xx-0)**2<=15**2
    saved = mask.copy()
    out, rows, meta = split_instances(mask,mask,POLICIES[1])
    assert meta['accepted_splits']==1 and np.array_equal(out>0,mask)
    assert any(r['decision']=='border_ancestor_protected' for r in rows)
    assert np.array_equal(mask,saved)
    # Touching labels must count as two, even though binary union counts one.
    lab=np.zeros((8,8),np.int32); lab[2:6,1:4]=7;lab[2:6,4:7]=99
    ref=lab.astype(np.uint16)
    m,_=evaluate_instances(lab,ref); assert (m['marker_tp'],m['marker_fp'],m['marker_fn'])==(2,0,0)
    binary=audit_objects(lab>0,ref); assert binary.metrics['predicted_count']==1
    cc,_=ndi.label(mask,structure=STRUCT)
    assert evaluate_instances(cc,cc)[0]==audit_objects(mask,cc).metrics
    half=np.zeros((4,4),np.int32); half[:2]=3; ref=np.ones((4,4),np.uint16)
    assert evaluate_instances(half,ref)[0]['marker_tp']==0
    empty=np.zeros((20,20),bool)
    fallback,_,meta=split_instances(empty,empty,POLICIES[1]);assert not fallback.any() and meta['scale_status']!='ok'
    assert len(POLICIES)==13
    print('Automatic two-marker split / border ancestry / pixel conservation / input integrity: PASS')
    print('Instance-aware matching / binary compatibility / strict 50% rule / identity fallback: PASS')
    print('Policy registry: 13 | Dataset access: None | Watershed smoke: PASS')


def main(preflight=False):
    from .dataset import DATASET_PATH,PROJECT_ROOT,load_image
    from .selection import INVENTORY_PATH,OUTPUT_PATH as SELECTION_PATH,validate_selection
    from .ground_truth import get_reference_path
    from .morphology_visualization import validate_registry,SELECTION_SHA256
    from .pipeline_error_trace import FRAMES,PP,predict_stages,history_for,trace_objects,check_stages
    import tifffile
    if hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256:
        raise RuntimeError('Selection hash mismatch.')
    selection=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(selection,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=selection.loc[selection.data_group.eq('development')].sort_values('frame')
    if tuple(dev.frame)!=FRAMES or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all() or not all(r.filename==f't{r.frame:03d}.tif' for r in dev.itertuples()):
        raise PermissionError('Development selection mismatch.')
    if preflight: dev=dev.iloc[:1]
    output=PROJECT_ROOT/'outputs'
    registry=validate_registry(pd.read_csv(output/'filter_order_registry.csv'))
    chain=next(r for r in registry.itertuples(index=False) if r.experiment_id==PP)
    history=history_for(output)
    records=[]; decisions=[]
    for item in dev.itertuples(index=False):
        frame=int(item.frame);raw=load_image(DATASET_PATH/'01'/item.filename)
        pair,masks=predict_stages(raw,chain)
        # Generate all predictions before reading this frame's reference.
        candidates=[split_instances(masks['GEOMETRY'],masks['RECOVERY'],p) for p in POLICIES]
        ref=tifffile.imread(get_reference_path('01',frame,'development'))
        audits,_=trace_objects(masks,ref)
        check_stages(audits,masks,ref,{k:v.loc[frame] for k,v in history.items()},pair)
        base,base_ids=evaluate_instances(candidates[0][0],ref)
        from .object_error_analysis import check_historical_metrics
        check_historical_metrics(audits['GEOMETRY'],base)
        for p,(labels,rows,meta) in zip(POLICIES,candidates):
            metrics,matched=evaluate_instances(labels,ref)
            ctx=dict(sequence='01',data_group='development',seed=31426,frame=frame,watershed_id=p.experiment_id,source=p.source,
                     area_ratio=p.area_ratio,prominence_ratio=p.prominence_ratio)
            error=metrics['predicted_count']-metrics['reference_count']
            records.append(ctx|meta|metrics|dict(error=error,absolute_error=abs(error),gained_tp=len(matched-base_ids),lost_tp=len(base_ids-matched),
                                gained_reference_ids='|'.join(map(str,sorted(matched-base_ids))),
                                lost_reference_ids='|'.join(map(str,sorted(base_ids-matched)))))
            decisions.extend(ctx|r for r in rows)
        print(f'{item.filename}: {len(POLICIES)} policies | 4 historical + 6 evaluator checks PASS',flush=True)
    table=pd.DataFrame(records); detail=pd.DataFrame(decisions)
    if len(table)!=len(dev)*len(POLICIES) or table.duplicated(['frame','watershed_id']).any(): raise AssertionError('Invalid registry coverage.')
    summary=[]
    for k,g in table.groupby('watershed_id',sort=True):
        tp,fp,fn=(int(g[c].sum()) for c in ('marker_tp','marker_fp','marker_fn'))
        summary.append(dict(watershed_id=k,source=g.source.iloc[0],area_ratio=g.area_ratio.iloc[0],prominence_ratio=g.prominence_ratio.iloc[0],images=len(g),
                            scale_fallbacks=int((~g.scale_status.isin(['ok','not_required'])).sum()),splits=int(g.accepted_splits.sum()),added_pixels=int(g.added_pixels.sum()),
                            tp=tp,fp=fp,fn=fn,marker_f1_micro=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.,mae=g.absolute_error.mean(),
                            gained_tp=int(g.gained_tp.sum()),lost_tp=int(g.lost_tp.sum())))
    summary=pd.DataFrame(summary)
    if not preflight and tuple(summary.loc[summary.watershed_id.eq('WS-000'),['tp','fp','fn']].iloc[0])!=(213,7,9): raise AssertionError('Baseline mismatch.')
    print(summary.to_string(index=False))
    if not preflight:
        for name,t in [('results',table),('parent_decisions',detail),('summary',summary)]:
            t.to_csv(output/f'adaptive_watershed_{name}.csv',index=False,float_format='%.6f')
    print(f'Development frames: {len(dev)} | Evaluations: {len(table)} | Summary: {len(summary)} | Parent decisions: {len(detail)}')
    print('Validation/test images processed: 0 | Test references read: 0')
    print('Preflight: PASS (no CSV written)' if preflight else 'Adaptive watershed: PASS')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group();group.add_argument('--smoke',action='store_true');group.add_argument('--preflight',action='store_true')
    args=parser.parse_args();smoke() if args.smoke else main(args.preflight)

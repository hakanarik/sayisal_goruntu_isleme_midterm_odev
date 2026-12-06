"""Object-level audit of binary predictions against GT/TRA detection markers.

Evaluation only: never use these records as inputs to prediction. TRA markers
are not exact cell boundaries. Evidence categories describe overlap topology,
not biological identities or verified causal explanations.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

STRUCTURE = ndimage.generate_binary_structure(2, 2)
OBJECT_COLUMNS = (
    'object_id', 'status', 'matched_id', 'area_px', 'centroid_y', 'centroid_x',
    'y_min', 'x_min', 'y_max_exclusive', 'x_max_exclusive', 'border_touching',
    'overlap_count', 'eligible_count', 'overlap_pixels', 'coverage_fraction',
    'evidence',
)
PAIR_COLUMNS = ('reference_id', 'predicted_id', 'intersection_px',
                'reference_fraction', 'prediction_fraction', 'eligible', 'matched')


@dataclass
class ObjectAudit:
    references: pd.DataFrame
    predictions: pd.DataFrame
    overlaps: pd.DataFrame
    labels: np.ndarray
    metrics: dict


def _geometry(mask, object_id, box, origin_shape):
    y, x = np.nonzero(mask)
    y0, x0 = box[0].start, box[1].start
    y1, x1 = box[0].stop, box[1].stop
    return dict(object_id=int(object_id), area_px=int(y.size),
                centroid_y=float(y.mean()+y0), centroid_x=float(x.mean()+x0),
                y_min=y0, x_min=x0, y_max_exclusive=y1, x_max_exclusive=x1,
                border_touching=bool(y0==0 or x0==0 or y1==origin_shape[0] or x1==origin_shape[1]))


def _table(rows, columns):
    out = pd.DataFrame(rows, columns=columns)
    if 'matched_id' in out:
        out['matched_id'] = pd.array([row['matched_id'] for row in rows], dtype='UInt64')
    return out


def _evidence(matched, count, eligible, side):
    if matched:
        return 'matched'
    if count == 0:
        return 'no_overlap'
    if eligible:
        return 'eligible_but_unmatched'
    if side == 'reference' and count > 1:
        return 'multiple_partial_components'
    if side == 'prediction' and count > 1:
        return 'multiple_reference_overlap_no_eligible_match'
    return 'insufficient_reference_overlap'


def audit_objects(mask, reference):
    """Reproduce historical marker matching, retaining the actual match IDs.

    Eligibility: intersection > 50% of a reference marker, not IoU.
    Matching: maximum cardinality, same row/column ordering as evaluate_mask.
    Bounding boxes use exclusive upper coordinates; centroids are (y, x).
    Multiple equally valid matchings may exist: identities in ambiguous cases
    describe this matching, not an independently verified biological identity.
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.ndim != 2 or mask.size == 0:
        raise ValueError('Expected a nonempty 2-D boolean mask.')
    if not isinstance(reference, np.ndarray) or reference.shape != mask.shape or reference.dtype.kind not in 'ui' or np.any(reference < 0):
        raise ValueError('Expected equally shaped nonnegative integer reference labels.')
    labels, count = ndimage.label(mask, structure=STRUCTURE)
    sizes = np.bincount(labels.ravel(), minlength=count+1)[1:]
    marked = reference > 0
    ids, inverse, areas = np.unique(reference[marked], return_inverse=True, return_counts=True)
    nref = len(ids)
    predicted = labels[marked]
    positive = predicted > 0
    codes, intersections = np.unique(inverse[positive].astype(np.int64)*(count+1)+predicted[positive], return_counts=True)
    r = codes // (count+1)
    c = codes % (count+1) - 1
    eligible = intersections*2 > areas[r]
    ref_to_pred = np.full(nref, -1, dtype=np.int64)
    if nref and count and eligible.any():
        graph = csr_matrix((np.ones(int(eligible.sum()), dtype=np.int8),
                            (r[eligible], c[eligible])), shape=(nref,count))
        ref_to_pred = maximum_bipartite_matching(graph, perm_type='column')
    pred_to_ref = np.full(count, -1, dtype=np.int64)
    matched_refs = np.flatnonzero(ref_to_pred >= 0)
    pred_to_ref[ref_to_pred[matched_refs]] = matched_refs
    ref_count = np.bincount(r, minlength=nref)
    pred_count = np.bincount(c, minlength=count)
    ref_eligible = np.bincount(r[eligible], minlength=nref)
    pred_eligible = np.bincount(c[eligible], minlength=count)
    ref_pixels = np.bincount(inverse[positive], minlength=nref)
    pred_pixels = np.bincount(predicted[positive], minlength=count+1)[1:]
    # Remap sparse reference IDs to compact labels, avoiding huge find_objects lists.
    compact = np.zeros(mask.shape, dtype=np.int32)
    compact[marked] = inverse+1
    ref_boxes = ndimage.find_objects(compact, max_label=nref) if nref else []
    pred_boxes = ndimage.find_objects(labels, max_label=count) if count else []
    references, predictions, overlaps = [], [], []
    for i, box in enumerate(ref_boxes):
        matched = ref_to_pred[i] >= 0
        row = _geometry(compact[box]==i+1, ids[i], box, mask.shape)
        row.update(status='TP' if matched else 'FN', matched_id=int(ref_to_pred[i])+1 if matched else None,
                   overlap_count=int(ref_count[i]), eligible_count=int(ref_eligible[i]),
                   overlap_pixels=int(ref_pixels[i]), coverage_fraction=float(ref_pixels[i]/areas[i]),
                   evidence=_evidence(matched, ref_count[i], ref_eligible[i], 'reference'))
        references.append(row)
    for j, box in enumerate(pred_boxes):
        matched = pred_to_ref[j] >= 0
        row = _geometry(labels[box]==j+1, j+1, box, mask.shape)
        row.update(status='TP' if matched else 'FP', matched_id=int(ids[pred_to_ref[j]]) if matched else None,
                   overlap_count=int(pred_count[j]), eligible_count=int(pred_eligible[j]),
                   overlap_pixels=int(pred_pixels[j]), coverage_fraction=float(pred_pixels[j]/sizes[j]),
                   evidence=_evidence(matched, pred_count[j], pred_eligible[j], 'prediction'))
        predictions.append(row)
    for i, j, n, ok in zip(r,c,intersections,eligible):
        overlaps.append(dict(reference_id=int(ids[i]), predicted_id=int(j)+1, intersection_px=int(n),
                             reference_fraction=float(n/areas[i]), prediction_fraction=float(n/sizes[j]),
                             eligible=bool(ok), matched=bool(ref_to_pred[i]==j)))
    tp = int(matched_refs.size)
    metrics = dict(reference_count=nref, predicted_count=count, marker_tp=tp,
                   marker_fp=count-tp, marker_fn=nref-tp,
                   marker_f1=2*tp/(count+nref) if count+nref else 0.0,
                   no_overlap_references=int((ref_count==0).sum()),
                   mean_reference_coverage_pct=float(100*np.mean(ref_pixels/areas)) if nref else 0.0)
    return ObjectAudit(_table(references, OBJECT_COLUMNS), _table(predictions, OBJECT_COLUMNS),
                       _table(overlaps, PAIR_COLUMNS), labels, metrics)


def check_historical_metrics(audit, expected):
    """Fail closed when the audit disagrees with the existing evaluator/CSV."""
    for key, value in audit.metrics.items():
        if key in ('marker_f1', 'mean_reference_coverage_pct'):
            same = np.isclose(value, expected[key], rtol=0, atol=1.1e-6)
        else:
            same = value == expected[key]
        if not same:
            raise AssertionError(f'Historical mismatch: {key}: {value} != {expected[key]}')


def main():
    reference = np.zeros((32,32), dtype=np.uint16)
    reference[2:8,2:8] = 101
    reference[12:18,12:18] = 205
    mask = np.zeros(reference.shape, dtype=bool)
    mask[2:8,2:8] = True
    mask[25:28,25:28] = True
    audit = audit_objects(mask, reference)
    expected = dict(reference_count=2, predicted_count=2, marker_tp=1,
                    marker_fp=1, marker_fn=1, marker_f1=.5,
                    no_overlap_references=1, mean_reference_coverage_pct=50.)
    check_historical_metrics(audit, expected)
    print('=== OBJECT ERROR AUDIT (SYNTHETIC) ===')
    print(audit.references.to_string(index=False))
    print(audit.predictions.to_string(index=False))
    print(audit.overlaps.to_string(index=False))
    print(audit.metrics)
    print('Equal count with FP/FN: PASS')
    print('Dataset access: None | CSV outputs: None')
    print('Object error analysis smoke test: PASS')


if __name__ == '__main__':
    main()

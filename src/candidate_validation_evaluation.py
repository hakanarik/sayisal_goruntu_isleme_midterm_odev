"""Commit 11 step 5: score the frozen validation bundle without new predictions.

Only sequence 01's five registered validation images and TRA markers are read.
No parameter changes, prediction generation or test access.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .adaptive_watershed import evaluate_instances
from .candidate_registry import CANDIDATES, SEED, VAL, integer, require
from .candidate_development_replay import IDS, label_digest, write_csv
from .candidate_validation_predictions import (
    BUNDLE, PROVENANCE, raw_digest, sha, verify_bundle, verify_development,
)

# Digest independently recorded before validation marker evaluation.
PROVENANCE_SHA256 = '8b7d1eeef293aa6fe4c4b446775089e58755fc35875b2cc0f66a7b6b4208fb97'
RESULTS = 'candidate_validation_results.csv'
SUMMARY = 'candidate_validation_summary.csv'
FIGURE_DIR = 'candidate_validation'


def checked_bundle(directory, root=None):
    require(sha(directory / PROVENANCE) == PROVENANCE_SHA256,
            'Frozen validation provenance digest mismatch')
    rows, timings, provenance = verify_bundle(directory, root)
    require(provenance['reference_files_read'] == 0 and provenance['test_images_processed'] == 0,
            'Prediction provenance scope mismatch')
    return rows, timings


def load_labels(directory, row):
    name = f"t{integer(row['frame']):03d}_{row['candidate_id']}.npz"
    require(row['artifact'] == name, 'Invalid artifact name')
    path = directory / name
    require(sha(path) == row['artifact_sha256'], 'Prediction artifact changed')
    with np.load(path, allow_pickle=False) as archive:
        require(archive.files == ['labels'], 'Unexpected archive members')
        labels = archive['labels']
    require(labels.dtype == np.int32 and labels.ndim == 2 and np.all(labels >= 0)
            and label_digest(labels) == row['label_sha256'], 'Prediction labels changed')
    return labels


def score(row, labels, reference, elapsed):
    require(len(elapsed) == 3 and all(n > 0 for n in elapsed), 'Invalid timing repeats')
    m, matched = evaluate_instances(labels, reference)
    require(m['predicted_count'] == integer(row['predicted_count']), 'Count mismatch')
    require(np.count_nonzero(labels) == integer(row['foreground_pixels']), 'Foreground mismatch')
    error = int(m['predicted_count'] - m['reference_count'])
    return dict(sequence='01', data_group='validation', seed=SEED,
                frame=integer(row['frame']), filename=row['filename'], candidate_id=row['candidate_id'],
                **m, error=error, absolute_error=abs(error), squared_error=error**2,
                marker_precision=m['marker_tp']/m['predicted_count'] if m['predicted_count'] else 0.,
                marker_recall=m['marker_tp']/m['reference_count'] if m['reference_count'] else 0.,
                foreground_pixels=integer(row['foreground_pixels']),
                raw_sha256=row['raw_sha256'], label_sha256=row['label_sha256'],
                reference_label_sha256=label_digest(reference),
                artifact_sha256=row['artifact_sha256'], fallbacks=row['fallbacks'],
                matched_reference_ids=';'.join(map(str, sorted(matched))),
                mean_processing_ms=sum(elapsed)/len(elapsed)/1e6,
                timing_runs=len(elapsed), elapsed_ns_total=sum(elapsed),
                provenance_sha256=PROVENANCE_SHA256)


def summarize(rows):
    require(len(rows) == len(VAL)*len(IDS) and
            {(r['candidate_id'],r['frame']) for r in rows} == {(c,f) for c in IDS for f in VAL},
            'Incomplete or duplicate validation rows')
    for frame in VAL:
        group = [r for r in rows if r['frame'] == frame]
        require(len({(r['reference_count'],r['reference_label_sha256']) for r in group}) == 1,
                'Different reference within frame')
    out = []
    for c in CANDIDATES:
        cid = c['candidate_id']
        g = [r for r in rows if r['candidate_id'] == cid]
        n = len(g)
        tp,fp,fn = (sum(int(r[k]) for r in g) for k in ('marker_tp','marker_fp','marker_fn'))
        sa = sum(r['absolute_error'] for r in g)
        ss = sum(r['squared_error'] for r in g)
        runs = sum(r['timing_runs'] for r in g)
        ns = sum(r['elapsed_ns_total'] for r in g)
        require(runs == 15, 'Timing count mismatch')
        mean_ms = ns/runs/1e6
        out.append(dict(candidate_id=cid, images=n, reference_total=tp+fn, predicted_total=tp+fp,
                        tp=tp, fp=fp, fn=fn, sum_absolute_errors=sa, sum_squared_errors=ss,
                        mae=sa/n, rmse=math.sqrt(ss/n), bias=sum(r['error'] for r in g)/n,
                        exact_count_accuracy_pct=100*sum(r['error']==0 for r in g)/n,
                        marker_precision_micro=tp/(tp+fp) if tp+fp else 0.,
                        marker_recall_micro=tp/(tp+fn) if tp+fn else 0.,
                        marker_f1_micro=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                        marker_f1_macro=sum(r['marker_f1'] for r in g)/n,
                        no_overlap_references=sum(r['no_overlap_references'] for r in g),
                        mean_reference_coverage_pct=sum(r['mean_reference_coverage_pct'] for r in g)/n,
                        fallback_images=sum(bool(r['fallbacks']) for r in g), timing_runs=runs,
                        mean_processing_ms=mean_ms, mean_processing_ms_rounded_1_decimal=round(mean_ms,1),
                        complexity_rank=c['complexity_rank'], provenance_sha256=PROVENANCE_SHA256))
    return out


def evaluate_bundle(directory, rows, timings, raw_loader, reference_loader):
    """All raw fingerprints checked before first reference read. No prediction calls."""
    by_key = {(integer(r['frame']),r['candidate_id']):r for r in rows}
    by_time = {(f,c):[integer(t['elapsed_ns']) for t in timings
                       if integer(t['frame']) == f and t['candidate_id'] == c]
               for f in VAL for c in IDS}
    raw_images = {}
    for f in VAL:
        raw = raw_loader(f)
        require(all(raw_digest(raw) == by_key[f,c]['raw_sha256'] for c in IDS),
                f't{f:03d}: raw image changed')
        raw_images[f] = raw
    # Load only fixed validation references after the entire bundle is verified.
    results, panels = [], {}
    for f in VAL:
        ref = reference_loader(f)
        require(ref.shape == raw_images[f].shape and ref.dtype.kind in 'iu' and np.all(ref >= 0),
                f't{f:03d}: invalid marker image')
        maps = {}
        for c in IDS:
            row = by_key[f,c]
            labels = load_labels(directory,row)
            results.append(score(row,labels,ref,by_time[f,c]))
            maps[c] = labels
        panels[f] = (raw_images[f],ref,maps)
        print(f't{f:03d}.tif: 4 stored predictions scored | reference count={results[-1]["reference_count"]}',flush=True)
    return results, summarize(results), panels


def render_figures(directory, results, summaries, panels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries
    directory.mkdir(parents=True,exist_ok=True)
    for f,(raw,ref,maps) in panels.items():
        # Display stretch only, never fed back to prediction/evaluation.
        low,high = np.percentile(raw,[1,99.8]); high=max(high,low+1)
        fig, axes = plt.subplots(2,3,figsize=(12,8),layout='constrained')
        for ax in axes.flat:
            ax.imshow(raw,cmap='gray',vmin=low,vmax=high)
            ax.axis('off')
        axes[0,0].set_title('Raw (display stretch)')
        ref_edge = find_boundaries(ref,mode='inner') & (ref>0)
        axes[0,1].imshow(np.ma.masked_where(~ref_edge,ref_edge),cmap='cool',vmin=0,vmax=1,alpha=.9)
        axes[0,1].set_title(f'TRA markers | n={np.unique(ref[ref>0]).size}')
        for ax,c in zip([axes[0,2],*axes[1]],IDS):
            lab=maps[c]; edge=find_boundaries(lab,mode='inner') & (lab>0)
            rgba=np.zeros((*lab.shape,4),np.float32)
            rgba[edge]=(.2,1.,.3,.85); rgba[ref_edge]=(1.,.2,1.,.8)
            ax.imshow(rgba)
            r=next(r for r in results if r['frame']==f and r['candidate_id']==c)
            ax.set_title(f"{c} | n={r['predicted_count']} | TP/FP/FN={r['marker_tp']}/{r['marker_fp']}/{r['marker_fn']}")
        fig.suptitle(f't{f:03d} — green: prediction boundary; magenta: TRA marker boundary')
        fig.savefig(directory/f't{f:03d}_validation_comparison.png',dpi=140)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    x=np.arange(len(VAL)); width=.18
    for i,c in enumerate(IDS):
        g=[next(r for r in results if r['frame']==f and r['candidate_id']==c) for f in VAL]
        axes[0].bar(x+(i-1.5)*width,[r['absolute_error'] for r in g],width,label=c)
    axes[0].set_xticks(x,[f't{f:03d}' for f in VAL]); axes[0].set_ylabel('Absolute count error'); axes[0].legend()
    axes[1].bar([s['candidate_id'] for s in summaries],[s['mae'] for s in summaries]); axes[1].set_ylabel('Validation MAE')
    fig.savefig(directory/'validation_count_comparison.png',dpi=160); plt.close(fig)


def main(check_only=False):
    root=Path(__file__).resolve().parents[1]; output=root/'outputs'; bundle=output/BUNDLE
    verify_development(root)
    rows,timings=checked_bundle(bundle,root)
    print('Frozen registry / development replay / validation provenance / bundle: PASS (20 maps / 60 timings)')
    if check_only:
        print('Check-only: PASS | Raw/reference images read: 0 | Writes: 0'); return
    from .dataset import DATASET_PATH, load_image
    from .ground_truth import get_reference_path
    import tifffile
    def raw_loader(f):
        require(f in VAL,'Non-validation frame denied')
        return load_image(DATASET_PATH/'01'/f't{f:03d}.tif')
    def reference_loader(f):
        require(f in VAL,'Non-validation reference denied')
        return tifffile.imread(get_reference_path('01',f,'validation'))
    results,summaries,panels=evaluate_bundle(bundle,rows,timings,raw_loader,reference_loader)
    checked_bundle(bundle,root)
    render_figures(output/'figures'/FIGURE_DIR,results,summaries,panels)
    write_csv(output/RESULTS,results); write_csv(output/SUMMARY,summaries)
    for s in summaries:
        print(f"{s['candidate_id']}: TP/FP/FN={s['tp']}/{s['fp']}/{s['fn']} | MAE={s['mae']:.6f} | RMSE={s['rmse']:.6f} | F1={s['marker_f1_micro']:.6f} | mean ms={s['mean_processing_ms']:.1f}")
    print('Validation evaluation: PASS | Records: 20 | Summary: 4 | Figures: 6')
    print('Validation images/references read: 5/5 | New predictions: 0 | Test images/references read: 0/0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    main(parser.parse_args().check_only)

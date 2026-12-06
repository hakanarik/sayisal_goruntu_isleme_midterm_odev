"""Commit 08 / step 2: descriptive threshold diagnostics, development only."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.thresholds import THRESHOLDS, estimate_thresholds


@dataclass(frozen=True)
class PreprocessingSpec:
    experiment_id: str
    label: str
    operations: tuple[str, ...]


PREPROCESSING = (
    PreprocessingSpec('PP-000', 'Original', ()),
    PreprocessingSpec('PP-001', 'Gamma 0.5', ('TR-003',)),
    PreprocessingSpec('PP-002', 'Gaussian 9x9', ('FL-006',)),
    PreprocessingSpec('PP-003', 'Gamma 0.75 -> Mean 9x9', ('TR-004', 'FL-003')),
    PreprocessingSpec('PP-004', 'NLM h=12 -> Log k=255', ('FL-015', 'TR-007')),
)
SELECTION_SHA256 = '8a19b7dbbf5fe25bfbc88440e9f7cabcb42fcf99760ab853d47d8b9aef8d3c7a'


def preprocess(image, spec):
    # Import the existing committed implementations, not new approximations.
    from src.transformations import TRANSFORMATIONS, apply_transformation
    from src.filters import FILTERS, apply_filter

    transformations = {s.experiment_id: s for s in TRANSFORMATIONS}
    filters = {s.experiment_id: s for s in FILTERS}
    result = image.copy()
    for operation in spec.operations:
        if operation in transformations:
            result = apply_transformation(result, transformations[operation])
        elif operation in filters:
            result = apply_filter(result, filters[operation])
        else:
            raise ValueError(f'Unknown operation: {operation}')
    if result.shape != image.shape or result.dtype != np.uint8:
        raise ValueError('Preprocessing must preserve shape and uint8 dtype.')
    return result


def describe_thresholds(image, pair):
    """Count intensity classes without connected components or reference masks."""
    histogram = np.bincount(image.ravel(), minlength=256)
    levels = np.arange(256)
    counts = [int(histogram[m].sum()) for m in (
        levels <= pair.low,
        (levels > pair.low) & (levels <= pair.high),
        levels > pair.high,
    )]
    if sum(counts) != image.size or not 0 <= pair.low <= pair.high <= 255:
        raise ValueError('Invalid intensity partition.')
    bg, weak, strong = counts
    return dict(background_pixels=bg, weak_pixels=weak, strong_pixels=strong,
                background_pct=100*bg/image.size, weak_pct=100*weak/image.size,
                strong_pct=100*strong/image.size, low_mask_pct=100*(weak+strong)/image.size)


def analyze_image(image, spec, frame, filename):
    records = []
    for threshold in THRESHOLDS:
        pair = estimate_thresholds(image, threshold)
        records.append(dict(sequence='01', frame=frame, filename=filename,
            data_group='development', seed=31426,
            preprocessing_id=spec.experiment_id, preprocessing_label=spec.label,
            threshold_id=threshold.experiment_id, method=threshold.method,
            low=pair.low, high=pair.high, gap=pair.high-pair.low,
            status=pair.status, reason=pair.reason,
            image_min=int(image.min()), image_max=int(image.max()),
            **describe_thresholds(image, pair)))
    return records


def validate_results(results, frames):
    expected = {(int(f), p.experiment_id, t.experiment_id)
                for f in frames for p in PREPROCESSING for t in THRESHOLDS}
    keys = ['frame','preprocessing_id','threshold_id']
    if results.duplicated(keys).any() or set(results[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError('Missing or duplicated diagnostic records.')
    if not results.sequence.eq('01').all() or not results.data_group.eq('development').all():
        raise PermissionError('Only sequence 01 development images are permitted.')
    if not np.isfinite(results.select_dtypes(include=np.number).to_numpy()).all():
        raise ValueError('Nonfinite diagnostic values.')
    if not (results.low.between(0,255) & results.high.between(0,255) & (results.low <= results.high)).all():
        raise ValueError('Invalid threshold bounds.')
    if not results.status.isin(['ok','fallback','constant']).all():
        raise ValueError('Invalid threshold status.')
    dual = results.threshold_id.ne('TH-000') & results.status.ne('constant')
    if not (results.loc[dual,'low'] < results.loc[dual,'high']).all():
        raise ValueError('Nonconstant dual threshold must be distinct.')
    control = results.threshold_id.eq('TH-000')
    if not (results.loc[control,'low'] == results.loc[control,'high']).all() or not results.loc[control,'weak_pixels'].eq(0).all():
        raise ValueError('Single threshold control inconsistency.')
    np.testing.assert_allclose(results[['background_pct','weak_pct','strong_pct']].sum(axis=1), 100)
    np.testing.assert_allclose(results.low_mask_pct, results.weak_pct + results.strong_pct)
    if not results[['background_pixels','weak_pixels','strong_pixels']].sum(axis=1).eq(1024*1024).all():
        raise ValueError('Unexpected pixel count.')


def summarize(results):
    return (results.groupby(['preprocessing_id','threshold_id','method'], sort=True)
        .agg(image_count=('frame','size'), low_mean=('low','mean'), low_min=('low','min'), low_max=('low','max'),
             high_mean=('high','mean'), high_min=('high','min'), high_max=('high','max'),
             gap_mean=('gap','mean'), background_mean_pct=('background_pct','mean'),
             weak_mean_pct=('weak_pct','mean'), strong_mean_pct=('strong_pct','mean'),
             low_mask_mean_pct=('low_mask_pct','mean'),
             fallback_count=('status',lambda x:int(x.eq('fallback').sum())),
             constant_count=('status',lambda x:int(x.eq('constant').sum())))
        .reset_index())


def plot_histograms(image, spec, records, directory, filename):
    histogram = np.bincount(image.ravel(), minlength=256)
    levels = np.arange(256)
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), sharex=True, sharey=True, layout='constrained')
    try:
        for ax, row in zip(axes.flat, records):
            low, high = row['low'], row['high']
            ax.axvspan(0, low, color='#888888', alpha=.13)
            ax.axvspan(low, high, color='#e69f00', alpha=.18)
            ax.axvspan(high, 255, color='#009e73', alpha=.12)
            nonzero = histogram > 0
            ax.vlines(levels[nonzero], 0.8, histogram[nonzero], color='#46688b', linewidth=.8)
            ax.axvline(low, color='#b87800', linestyle='--', label=f'Low = {low:.2f}')
            ax.axvline(high, color='#007c59', linestyle=':', label=f'High = {high:.2f}')
            ax.set(yscale='log', xlim=(0,255), ylim=(.8,2*image.size),
                   title=f"{row['threshold_id']} | {row['method']} | {row['status']}")
            ax.legend(loc='upper right', fontsize=8)
            ax.text(.98,.06,f"Weak: {row['weak_pct']:.2f}% | Strong: {row['strong_pct']:.2f}%",
                    transform=ax.transAxes, ha='right', fontsize=9)
            ax.grid(alpha=.15)
        fig.supxlabel('Pixel intensity (0-255)')
        fig.supylabel('Frequency (log scale)')
        fig.suptitle(f'{filename} | {spec.experiment_id} | {spec.label}\nGray: background | Amber: weak | Green: strong', fontsize=15)
        path = directory / f'{Path(filename).stem}_{spec.experiment_id}_histograms.png'
        fig.savefig(path, dpi=150)
        return path
    finally:
        plt.close(fig)


def plot_overview(images, directory, filename):
    fig, axes = plt.subplots(1, len(images), figsize=(17,4), layout='constrained')
    try:
        for ax, (spec, image) in zip(axes, images):
            ax.imshow(image,cmap='gray',vmin=0,vmax=255)
            ax.set_title(f'{spec.experiment_id}\n{spec.label}',fontsize=10)
            ax.axis('off')
        fig.suptitle(f'{filename} | Preprocessing comparison | Fixed display scale 0-255')
        path = directory / f'{Path(filename).stem}_preprocessing.png'
        fig.savefig(path,dpi=150)
        return path
    finally:
        plt.close(fig)


def main():
    from src.dataset import DATASET_PATH, PROJECT_ROOT, load_image
    from src.selection import INVENTORY_PATH, OUTPUT_PATH as SELECTION_PATH, validate_selection

    if sha256(SELECTION_PATH.read_bytes()).hexdigest() != SELECTION_SHA256:
        raise RuntimeError('Committed selection hash mismatch.')
    selection = pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    inventory = pd.read_csv(INVENTORY_PATH,dtype={'sequence':str})
    validate_selection(selection, inventory)
    development = selection.loc[selection.data_group.eq('development')].sort_values('frame')
    if len(development)!=10 or not development.sequence.eq('01').all():
        raise PermissionError('Expected 10 development frames from sequence 01.')
    if not development.seed.eq(31426).all():
        raise ValueError('Unexpected experiment seed.')
    outputs = PROJECT_ROOT / 'outputs'
    directory = outputs / 'figures' / 'thresholds'
    directory.mkdir(parents=True,exist_ok=True)
    records, figures = [], []
    for index, row in enumerate(development.itertuples(index=False)):
        image = load_image(DATASET_PATH / '01' / row.filename)
        original = image.copy()
        visual_images = []
        for spec in PREPROCESSING:
            processed = preprocess(image,spec)
            np.testing.assert_array_equal(image,original)
            current = analyze_image(processed,spec,row.frame,row.filename)
            records.extend(current)
            if index == 0:
                visual_images.append((spec,processed.copy()))
                figures.append(plot_histograms(processed,spec,current,directory,row.filename))
                for item in current:
                    print(f"{spec.experiment_id} | {item['threshold_id']} | low={item['low']:7.2f} | high={item['high']:7.2f} | weak={item['weak_pct']:6.2f}% | strong={item['strong_pct']:6.2f}% | {item['status']}")
        if index == 0:
            figures.append(plot_overview(visual_images,directory,row.filename))
        print(f'{row.filename}: {len(PREPROCESSING)*len(THRESHOLDS)} threshold pairs — PASS',flush=True)
    results = pd.DataFrame(records)
    validate_results(results,development.frame)
    summary = summarize(results)
    if len(summary)!=45 or not summary.image_count.eq(10).all():
        raise ValueError('Invalid summary groups.')
    for table,name in [(results,'threshold_diagnostics.csv'),(summary,'threshold_diagnostics_summary.csv')]:
        path = outputs / name
        table.to_csv(path,index=False,float_format='%.6f')
        print(path)
    for figure in figures:
        print(figure)
    print('\n=== THRESHOLD DIAGNOSTICS SUMMARY ===')
    print(summary[['preprocessing_id','threshold_id','low_mean','high_mean','weak_mean_pct','strong_mean_pct','fallback_count','constant_count']].round(3).to_string(index=False))
    print('\n=== SUMMARY ===')
    print('Development images:', len(development))
    print('Preprocessing configurations:', len(PREPROCESSING))
    print('Threshold configurations:', len(THRESHOLDS))
    print('Threshold diagnostics:',len(results))
    print('Summary records:',len(summary))
    print('Figures:',len(figures))
    print('Fallback records:',int(results.status.eq('fallback').sum()))
    print('Constant records:',int(results.status.eq('constant').sum()))
    print('Validation/test images processed: 0')
    print('Ground truth access: Not required')
    print('Connected components: Not performed')
    print('Original images preserved: PASS')
    print('Threshold diagnostics: PASS')


if __name__=='__main__':
    main()

"""Commit 10 step 3: development-only error atlas, no corrections.
Replays frozen predictions before reading TRA, verifies all five trace tables,
then visualizes final errors with aligned crops across all six stages.
TRA outlines are detection markers, not exact biological cell boundaries.
"""
import argparse
import hashlib
import io
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .pipeline_error_trace import (
    FRAMES, PILOT, PP, TH, WR, MO, GF, STAGES,
    predict_stages, trace_objects, check_stages, history_for,
)

NAMES = ('stages', 'references', 'predictions', 'overlaps', 'fp_lineage')
KEYS = (['frame','stage'], ['frame','stage','object_id'],
        ['frame','stage','object_id'], ['frame','stage','reference_id','predicted_id'],
        ['frame','stage','final_prediction_id','stage_prediction_id'])
COLORS = {'TP':'#55ce91', 'FN':'#ffc04a', 'FP':'#f35f70'}


def read_trace(output):
    tables = []
    for name, keys in zip(NAMES, KEYS):
        t = pd.read_csv(output/f'pipeline_error_trace_{name}.csv', dtype={'sequence':str})
        if (not t.sequence.eq('01').all() or not t.data_group.eq('development').all()
                or not t.seed.eq(31426).all() or not t.frame.isin(FRAMES).all()
                or not t.stage.isin(STAGES).all() or t.duplicated(keys).any()):
            raise ValueError(f'Invalid trace: {name}')
        for col, value in dict(pilot_id=PILOT, preprocessing_id=PP, threshold_id=TH,
                               mask_policy=WR, morphology_id=MO, geometry_id=GF, order='MG').items():
            if not t[col].eq(value).all():
                raise ValueError(f'Unexpected configuration: {name}/{col}')
        tables.append(t)
    if set(map(tuple,tables[0][['frame','stage']].to_numpy())) != {(f,s) for f in FRAMES for s in STAGES}:
        raise ValueError('Incomplete stage table.')
    return tables


def verify_frame(records, tables, frame):
    """Round trip at historical CSV precision; compare every column and key."""
    for name, keys, actual, historical in zip(NAMES, KEYS, records, tables):
        old = historical.loc[historical.frame.eq(frame)].copy()
        new = pd.read_csv(io.StringIO(actual.to_csv(index=False,float_format='%.6f')),
                          dtype={'sequence':str})
        if set(old.columns) != set(new.columns):
            raise AssertionError(f'Columns differ: {frame}/{name}')
        old = old.sort_values(keys).reset_index(drop=True)
        new = new[old.columns].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(old,new,check_dtype=False,check_exact=False,
                                      rtol=0,atol=1.1e-6)


def crop_box(obj, shape, related=(), padding=32):
    boxes = [obj,*related]
    return (max(0,min(int(x.y_min) for x in boxes)-padding),
            max(0,min(int(x.x_min) for x in boxes)-padding),
            min(shape[0],max(int(x.y_max_exclusive) for x in boxes)+padding),
            min(shape[1],max(int(x.x_max_exclusive) for x in boxes)+padding))


def display_image(raw):
    # Fixed display-only gamma, no per-crop contrast stretch.
    return np.sqrt(raw.astype(np.float32)/255.)


def outline(ax, mask, color, width=1.1):
    # Pad so contours at crop/image boundaries are also visible.
    if mask.any():
        padded = np.pad(mask.astype(np.uint8),1)
        ax.contour(np.arange(-1,mask.shape[1]+1),np.arange(-1,mask.shape[0]+1),
                   padded,levels=[.5],colors=[color],linewidths=width)


def draw_panel(ax, gray, ref, mask=None, focus=None, kind='FN'):
    ax.imshow(gray,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    if mask is not None:
        overlay = np.zeros((*mask.shape,4),dtype=np.float32)
        overlay[mask] = (.08,.76,.94,.30)
        ax.imshow(overlay,interpolation='nearest')
        outline(ax,mask,'#30cce6',.8)
    # Draw all individual markers, including neighboring touching labels.
    for ident in np.unique(ref):
        if ident:
            outline(ax,ref==ident,'#55ce91',.9)
    if focus is not None:
        outline(ax,focus,COLORS[kind],1.8)
    ax.set(xlim=(-.5,gray.shape[1]-.5),ylim=(gray.shape[0]-.5,-.5))
    ax.axis('off')


def errors_for(audit):
    for kind, table in [('FN',audit.references),('FP',audit.predictions)]:
        for obj in table.loc[table.status.eq(kind)].sort_values('object_id').itertuples(index=False):
            yield kind,obj


def error_figure(raw, reference, masks, audits, frame, kind, obj):
    final = audits['GEOMETRY']
    related = []
    if kind == 'FN':
        ids = final.overlaps.loc[final.overlaps.reference_id.eq(obj.object_id),'predicted_id']
        related = list(final.predictions.loc[final.predictions.object_id.isin(ids)].itertuples(index=False))
    y0,x0,y1,x1 = crop_box(obj,raw.shape,related)
    roi = np.s_[y0:y1,x0:x1]
    gray, ref = display_image(raw[roi]), reference[roi]
    focus = (ref==obj.object_id) if kind=='FN' else (final.labels[roi]==obj.object_id)
    fig, axes = plt.subplots(2,4,figsize=(16,9),layout='constrained')
    flat = axes.ravel()
    flat[0].imshow(gray,cmap='gray',vmin=0,vmax=1,interpolation='nearest'); flat[0].axis('off')
    flat[0].set_title('Original | display gamma 0.5')
    draw_panel(flat[1],gray,ref,focus=focus,kind=kind)
    flat[1].set_title('TRA markers + final error location')
    for ax,stage in zip(flat[2:],STAGES):
        draw_panel(ax,gray,ref,masks[stage][roi],focus,kind)
        if kind=='FN':
            row = audits[stage].references.set_index('object_id').loc[obj.object_id]
            subtitle = f'{row.status} | marker coverage {row.coverage_fraction:.1%}'
        else:
            fraction = np.count_nonzero(masks[stage][roi]&focus)/np.count_nonzero(focus)
            subtitle = f'Final FP footprint covered: {fraction:.1%}'
        ax.set_title(f'{stage}'+(' (diagnostic branch)' if stage=='LOW' else '')+'\n'+subtitle,fontsize=11)
    fig.suptitle(f't{frame:03d} | {kind} ID {obj.object_id} | {obj.evidence} | '
                 f'ROI x=[{x0},{x1}), y=[{y0},{y1}) | area={obj.area_px} px',fontsize=14)
    fig.legend(handles=[Line2D([0],[0],color='#55ce91',label='TRA marker'),
                        Line2D([0],[0],color='#30cce6',label='Stage foreground'),
                        Line2D([0],[0],color=COLORS[kind],label='Final error footprint (constant)')],
               loc='outside lower center',ncol=3,frameon=False)
    return fig, (y0,x0,y1,x1)


def overview_panel(ax, raw, reference, final, frame):
    draw_panel(ax,display_image(raw),reference,final.labels>0)
    for kind,obj in errors_for(final):
        c = COLORS[kind]
        ax.add_patch(Rectangle((obj.x_min-.5,obj.y_min-.5),obj.x_max_exclusive-obj.x_min,
                               obj.y_max_exclusive-obj.y_min,fill=False,edgecolor=c,linewidth=1.4))
        ax.annotate(f'{kind} {obj.object_id}',(obj.centroid_x,obj.centroid_y),xytext=(5,-10),
                    textcoords='offset points',color=c,fontsize=8,weight='bold',
                    bbox=dict(facecolor='#111820',edgecolor='none',alpha=.8,pad=1))
    ax.set_title(f't{frame:03d} | FP={final.metrics["marker_fp"]} FN={final.metrics["marker_fn"]}')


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
    tables = read_trace(output)
    historical = history_for(output)
    registry = validate_registry(pd.read_csv(output/'filter_order_registry.csv'))
    chain = next(r for r in registry.itertuples(index=False) if r.experiment_id==PP)
    if preflight: dev=dev.iloc[:1]
    overview, axes = plt.subplots(1 if preflight else 2,1 if preflight else 5,
                                  figsize=(6,6) if preflight else (20,9),layout='constrained')
    manifest=[]
    # Nothing published until all checks pass; preflight writes no persistent files.
    with tempfile.TemporaryDirectory(prefix='error_atlas_', dir=output) as tmp:
        temp=Path(tmp)
        for ax,item in zip(np.atleast_1d(axes).ravel(),dev.itertuples(index=False)):
            frame=int(item.frame)
            raw=load_image(DATASET_PATH/'01'/item.filename)
            pair,masks=predict_stages(raw,chain)
            reference=tifffile.imread(get_reference_path('01',frame,'development'))
            ctx=dict(sequence='01',frame=frame,filename=item.filename,data_group='development',seed=31426,
                     pilot_id=PILOT,preprocessing_id=PP,threshold_id=TH,mask_policy=WR,morphology_id=MO,geometry_id=GF,order='MG')
            audits,records=trace_objects(masks,reference,ctx)
            check_stages(audits,masks,reference,{k:v.loc[frame] for k,v in historical.items()},pair)
            verify_frame(records,tables,frame)
            final=audits['GEOMETRY']
            overview_panel(ax,raw,reference,final,frame)
            for kind,obj in errors_for(final):
                fig,box=error_figure(raw,reference,masks,audits,frame,kind,obj)
                name=f't{frame:03d}_{kind}_{obj.object_id:03d}.png'
                if preflight: fig.canvas.draw()
                else: fig.savefig(temp/name,dpi=135)
                plt.close(fig)
                manifest.append(ctx|dict(error_type=kind,object_id=obj.object_id,evidence=obj.evidence,
                    area_px=obj.area_px,centroid_y=obj.centroid_y,centroid_x=obj.centroid_x,
                    roi_y_min=box[0],roi_x_min=box[1],roi_y_max_exclusive=box[2],roi_x_max_exclusive=box[3],
                    figure=f'outputs/figures/object_errors/{name}'))
            print(f'{item.filename}: five trace tables verified | FP={final.metrics["marker_fp"]} FN={final.metrics["marker_fn"]}',flush=True)
        overview.suptitle('Final errors | amber FN | red FP | green TRA | cyan prediction')
        counts=pd.DataFrame(manifest).error_type.value_counts().to_dict()
        expected={'FN':2} if preflight else {'FN':9,'FP':7}
        if counts!=expected: raise AssertionError(f'Error counts: {counts}')
        if preflight: overview.canvas.draw()
        else:
            overview.savefig(temp/'error_overview.png',dpi=150)
            pd.DataFrame(manifest).to_csv(temp/'object_error_visualization_index.csv',index=False,float_format='%.6f')
            dest=output/'figures'/'object_errors'; dest.mkdir(parents=True,exist_ok=True)
            for p in temp.glob('*.png'): p.replace(dest/p.name)
            (temp/'object_error_visualization_index.csv').replace(output/'object_error_visualization_index.csv')
        plt.close(overview)
    print(f'Development images: {len(dev)} | Error panels: {len(manifest)} | Overview: 1')
    print(f'Trace table checks: {5*len(dev)} | Evaluator checks: {6*len(dev)} | Historical controls: {4*len(dev)}')
    print(f'FP: {counts.get("FP",0)} | FN: {counts.get("FN",0)}')
    print('Validation/test images processed: 0 | Test references read: 0 | Corrections: None')
    print('Preflight: PASS (no persistent outputs)' if preflight else 'Object error visualization: PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true')
    main(parser.parse_args().preflight)

"""Commit 10 step 4: development-only intensity and boundary evidence.
Diagnostic use of TRA is explicit. No prediction or correction is performed.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

FRAMES = (11,12,15,43,46,53,54,55,59,61)
STAGES = ('LOW','HIGH','HYSTERESIS','RECOVERY','MORPHOLOGY','GEOMETRY')
CONFIG = dict(pilot_id='MP-001',preprocessing_id='MX-TR-007-FL-015-FT',threshold_id='TH-004',mask_policy='WR-002',morphology_id='MO-003',geometry_id='GF-005',order='MG')


def local_intensity(raw, reference, ident, gap=5, outer=20):
    """Raw uint8 intensities inside TRA and in a clipped local annulus.
    Other TRA regions are excluded from background; unlabeled structures may remain.
    """
    if raw.ndim != 2 or raw.shape != reference.shape or raw.dtype != np.uint8 or not 0 <= gap < outer:
        raise ValueError('Invalid image, reference or annulus.')
    yy,xx=np.nonzero(reference==ident)
    if ident<=0 or not len(yy): raise ValueError('Missing positive reference ID.')
    y0,x0=max(0,int(yy.min())-outer),max(0,int(xx.min())-outer)
    y1,x1=min(raw.shape[0],int(yy.max())+outer+1),min(raw.shape[1],int(xx.max())+outer+1)
    r=reference[y0:y1,x0:x1]; im=raw[y0:y1,x0:x1]; target=r==ident
    dist=ndi.distance_transform_edt(~target)
    bg=(dist>gap)&(dist<=outer)&(r==0)
    fg=im[target].astype(float); b=im[bg].astype(float)
    result=dict(marker_pixels=len(fg),background_pixels=len(b),marker_mean=fg.mean(),marker_median=np.median(fg),marker_p90=np.percentile(fg,90),marker_std=fg.std(),background_mean=np.nan,background_median=np.nan,background_std=np.nan,mean_contrast=np.nan,median_contrast=np.nan,contrast_to_background_std=np.nan,background_status='insufficient')
    if len(b)>=30:
        std=b.std(); diff=fg.mean()-b.mean()
        result.update(background_mean=b.mean(),background_median=np.median(b),background_std=std,mean_contrast=diff,median_contrast=np.median(fg)-np.median(b),contrast_to_background_std=diff/std if std>0 else np.nan,background_status='ok' if std>0 else 'zero_variance')
    return result


def validate_table(t,keys):
    if t.duplicated(keys).any() or not t.frame.isin(FRAMES).all() or not t.sequence.eq('01').all() or not t.data_group.eq('development').all() or not t.seed.eq(31426).all():
        raise ValueError('Invalid development trace.')
    for k,v in CONFIG.items():
        if not t[k].eq(v).all(): raise ValueError(f'Configuration mismatch: {k}')
    return t


def load_tables(output):
    def read(name,keys): return validate_table(pd.read_csv(output/name,dtype={'sequence':str}),keys)
    r=read('pipeline_error_trace_references.csv',['frame','stage','object_id'])
    p=read('pipeline_error_trace_predictions.csv',['frame','stage','object_id'])
    l=read('pipeline_error_trace_fp_lineage.csv',['frame','stage','final_prediction_id','stage_prediction_id'])
    i=read('object_error_visualization_index.csv',['frame','error_type','object_id'])
    if not r.stage.isin(STAGES).all() or not p.stage.isin(STAGES).all() or not l.stage.isin(STAGES).all(): raise ValueError('Invalid stage.')
    if (len(r),len(p),len(l),len(i))!=(1332,1385,47,16): raise ValueError('Unexpected trace cardinality.')
    final_r=r[r.stage.eq('GEOMETRY')]; final_p=p[p.stage.eq('GEOMETRY')]
    if len(final_r)!=222 or len(final_p)!=220: raise ValueError('Final count mismatch.')
    errors=pd.concat([final_r[final_r.status.eq('FN')],final_p[final_p.status.eq('FP')]])
    k=['frame','object_id','evidence','area_px','centroid_y','centroid_x']
    a=errors[k+['status']].rename(columns={'status':'error_type'}).sort_values(['frame','error_type','object_id']).reset_index(drop=True)
    b=i[k+['error_type']].sort_values(['frame','error_type','object_id']).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=0,atol=1.1e-6)
    return r,p,l


def boundary_evidence(p,l):
    out=[]
    final=p[(p.stage=='GEOMETRY')&(p.status=='FP')]
    for obj in final.itertuples(index=False):
        q=l[(l.frame==obj.frame)&(l.final_prediction_id==obj.object_id)]
        if set(q.stage)!=set(STAGES): raise ValueError('Incomplete FP lineage.')
        for stage in STAGES:
            a=q[q.stage==stage]; prev=p[(p.frame==obj.frame)&(p.stage==stage)]
            j=a[a.intersection_px>0].merge(prev,left_on='stage_prediction_id',right_on='object_id',validate='many_to_one')
            if len(j)!=int((a.intersection_px>0).sum()): raise ValueError('Unresolved FP ancestor.')
            covered=int(j.intersection_px.sum()); border=int(j.loc[j.border_touching,'intersection_px'].sum())
            if not 0<=border<=covered<=obj.area_px: raise ValueError('Invalid lineage coverage.')
            out.append(dict(frame=obj.frame,final_prediction_id=obj.object_id,stage=stage,final_area_px=obj.area_px,final_border_touching=obj.border_touching,ancestor_count=len(j),ancestor_border_count=int(j.border_touching.sum()),covered_fraction=covered/obj.area_px,border_ancestor_fraction=border/obj.area_px))
    return pd.DataFrame(out)


def analyze_frame(raw,ref,rows,frame):
    ids=set(int(v) for v in np.unique(ref) if v>0)
    if ids!=set(rows.object_id) or rows.object_id.duplicated().any(): raise ValueError('Reference identities differ from trace.')
    result=[]
    for obj in rows.itertuples(index=False):
        m=local_intensity(raw,ref,int(obj.object_id))
        if m['marker_pixels']!=obj.area_px: raise ValueError('Reference area mismatch.')
        result.append(dict(frame=frame,reference_id=int(obj.object_id),status=obj.status,evidence=obj.evidence,**m))
    return pd.DataFrame(result)


def classify(r):
    out=[]
    for (frame,ident),g in r.groupby(['frame','object_id']):
        g=g.set_index('stage')
        if set(g.index)!=set(STAGES) or not g.index.is_unique: raise ValueError('Incomplete reference history.')
        final=g.loc['GEOMETRY']
        if final.status!='FN': continue
        if final.evidence=='no_overlap' and g.loc['LOW','status']=='FN': category='no_final_overlap_low_not_matched'
        elif final.evidence=='eligible_but_unmatched': category='eligible_assignment_conflict'
        elif g.loc['RECOVERY','status']=='TP' and g.loc['MORPHOLOGY','status']=='FN': category='morphology_match_loss'
        else: category='other_unresolved'
        out.append(dict(frame=frame,reference_id=ident,category=category,**{s.lower()+'_coverage':g.loc[s,'coverage_fraction'] for s in STAGES},**{s.lower()+'_status':g.loc[s,'status'] for s in STAGES}))
    return pd.DataFrame(out)


def smoke():
    r=np.zeros((80,80),np.uint16); r[30:40,30:40]=9; r[45:50,30:35]=11
    im=np.full(r.shape,5,np.uint8); im[r==9]=15; im[r==11]=200
    m=local_intensity(im,r,9)
    assert m['marker_pixels']==100 and m['mean_contrast']==10 and m['background_mean']==5 and np.isnan(m['contrast_to_background_std'])
    r=np.zeros((80,80),np.uint16); r[:5,:5]=3
    assert local_intensity(im,r,3)['background_pixels']>30
    print('Local intensity, neighbor exclusion, border clipping, zero variance: PASS')


def main(preflight=False):
    from .dataset import DATASET_PATH,PROJECT_ROOT,load_image
    from .selection import INVENTORY_PATH,OUTPUT_PATH as SELECTION_PATH,validate_selection
    from .ground_truth import get_reference_path
    from .morphology_visualization import SELECTION_SHA256
    import tifffile
    if hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256: raise ValueError('Selection hash mismatch.')
    s=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(s,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=s[s.data_group.eq('development')].sort_values('frame')
    if tuple(dev.frame)!=FRAMES or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all() or not all(x.filename==f't{x.frame:03d}.tif' for x in dev.itertuples()): raise PermissionError('Development selection mismatch.')
    output=PROJECT_ROOT/'outputs'; r,p,l=load_tables(output)
    boundaries=boundary_evidence(p,l); cases=classify(r)
    if preflight: dev=dev.iloc[:1]
    tables=[]
    for item in dev.itertuples(index=False):
        frame=int(item.frame); raw=load_image(DATASET_PATH/'01'/item.filename)
        ref=tifffile.imread(get_reference_path('01',frame,'development'))
        tables.append(analyze_frame(raw,ref,r[(r.frame==frame)&(r.stage=='GEOMETRY')],frame))
    intensity=pd.concat(tables,ignore_index=True)
    boundaries=boundaries[boundaries.frame.isin(dev.frame)]; cases=cases[cases.frame.isin(dev.frame)]
    for table in (intensity,boundaries,cases):
        table.insert(0,'sequence','01'); table.insert(1,'data_group','development'); table.insert(2,'seed',31426)
    print(intensity.groupby('status')[['marker_mean','background_mean','mean_contrast','contrast_to_background_std']].median().to_string())
    print(intensity[(intensity.status=='FN')][['frame','reference_id','marker_mean','background_mean','mean_contrast','contrast_to_background_std']].to_string(index=False))
    print(cases.category.value_counts().to_string())
    print(boundaries.groupby('stage').ancestor_border_count.apply(lambda x:int((x>0).sum())).to_string())
    if not preflight:
        if (len(intensity),len(boundaries),len(cases))!=(222,42,9): raise AssertionError('Diagnostic cardinality mismatch.')
        for name,t in [('reference_intensity',intensity),('fp_boundary',boundaries),('fn_cases',cases)]: t.to_csv(output/f'object_error_diagnostics_{name}.csv',index=False,float_format='%.6f')
    print(f'Reference intensity rows: {len(intensity)} | FP boundary rows: {len(boundaries)} | FN cases: {len(cases)}')
    print('Validation/test images processed: 0 | New segmentations: 0 | Corrections: None')
    print('Preflight: PASS (no CSV written)' if preflight else 'Object error diagnostics: PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--preflight',action='store_true'); args=parser.parse_args()
    if args.smoke: smoke()
    else: main(args.preflight)

"""Commit 10 step 6: CSV-only controlled comparison of completed experiments.
No new segmentation, image access, reference access or parameter selection.
The arms are conditional experiments, NOT a full factorial interaction study.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

FRAMES=(11,12,15,43,46,53,54,55,59,61)
REF_COUNTS=dict(zip(FRAMES,(23,23,23,24,24,21,21,21,21,21)))
FAMILIES=(('watershed','adaptive_watershed','watershed_id','WS',13),
          ('low_contrast','low_contrast','low_contrast_id','LC',13),
          ('boundary','boundary_object','boundary_id','BO',3),
          ('annular','annular_recovery','annular_id','AR',13))
METRICS=['reference_count','predicted_count','marker_tp','marker_fp','marker_fn','marker_f1','no_overlap_references','mean_reference_coverage_pct','error','absolute_error']
TOL=5.1e-7


def require(condition,message):
    if not condition: raise ValueError(message)


def read_csv(path):
    return pd.read_csv(path,dtype={'sequence':str},keep_default_na=False)


def numeric(frame,cols):
    for c in cols:
        frame[c]=pd.to_numeric(frame[c],errors='raise')
        require(np.isfinite(frame[c]).all(),f'Nonfinite values: {c}')


def equal(a,b,message):
    require(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=TOL,rtol=0),message)


def scope(t):
    require(t.sequence.eq('01').all() and t.data_group.eq('development').all() and t.seed.eq(31426).all() and t.frame.isin(FRAMES).all(),'Non-development records or selection mismatch')


def ids(value):
    parts=str(value).split('|') if str(value) else []
    require(all(p.isdigit() and int(p)>0 for p in parts),'Invalid reference ID list')
    result={int(p) for p in parts}
    require(len(result)==len(parts),'Duplicate reference IDs')
    return result


def validate_results(t,col,prefix,count):
    scope(t);expected={(f,f'{prefix}-{i:03d}') for f in FRAMES for i in range(count)}
    require(len(t)==len(expected) and set(zip(t.frame,t[col]))==expected,'Incomplete or duplicate experiment registry: '+prefix)
    numeric(t,METRICS+['gained_tp','lost_tp'])
    counts=['reference_count','predicted_count','marker_tp','marker_fp','marker_fn','no_overlap_references','absolute_error','gained_tp','lost_tp']
    require((t[counts]>=0).all().all() and (t[counts]%1==0).all().all(),'Invalid counts')
    require(t.reference_count.eq(t.frame.map(REF_COUNTS)).all(),'Reference denominator mismatch')
    require((t.marker_tp+t.marker_fp).eq(t.predicted_count).all(),'TP+FP mismatch')
    require((t.marker_tp+t.marker_fn).eq(t.reference_count).all(),'TP+FN mismatch')
    equal(t.error,t.predicted_count-t.reference_count,'Signed error mismatch')
    equal(t.absolute_error,t.error.abs(),'Absolute error mismatch')
    equal(t.marker_f1,2*t.marker_tp/(2*t.marker_tp+t.marker_fp+t.marker_fn),'F1 mismatch')
    require(t.no_overlap_references.le(t.marker_fn).all() and t.mean_reference_coverage_pct.between(0,100).all(),'Invalid coverage')
    base=t[t[col].eq(f'{prefix}-000')].set_index('frame')
    for row in t.itertuples(index=False):
        gained,lost=ids(row.gained_reference_ids),ids(row.lost_reference_ids)
        require(not gained.intersection(lost) and len(gained)==row.gained_tp and len(lost)==row.lost_tp,'Transition ID counts mismatch')
        require(row.marker_tp==base.loc[row.frame,'marker_tp']+row.gained_tp-row.lost_tp,'TP transition mismatch')
        if getattr(row,col)==f'{prefix}-000': require(not gained and not lost,'Identity transition mismatch')
    return t


def validate_details(root,family,t,col):
    key=['frame',col];target=t.set_index(key)
    if family=='boundary':
        d=read_csv(root/'boundary_object_instances.csv');scope(d)
        require(len(d)==224 and not d.duplicated(['frame','instance_id']).any(),'Boundary instance registry mismatch')
        for row in t.itertuples(index=False):
            g=d[d.frame.eq(row.frame)]
            b=g.iloc[:0] if row.boundary_id=='BO-000' else g[g['current_border' if row.boundary_id=='BO-001' else 'recovery_border'].eq(True)]
            require(len(g)==int(target.loc[(row.frame,'BO-000'),'predicted_count']),'Boundary instance count mismatch')
            require(len(b)==row.removed_objects and b.area_px.sum()==row.removed_pixels,'Boundary removal mismatch')
            require(ids(row.removed_instance_ids)==set(b.instance_id.astype(int)),'Boundary removed ID mismatch')
            require(row.predicted_count==len(g)-len(b),'Boundary prediction count mismatch')
        return len(d)
    if family=='watershed':
        d=read_csv(root/'adaptive_watershed_parent_decisions.csv');scope(d)
        require(not d.duplicated(key+['parent_id']).any(),'Duplicate watershed parent')
        a=d[d.decision.eq('split')];ncol='accepted_splits';pixels='added_pixels'
    else:
        stem='low_contrast' if family=='low_contrast' else 'annular_recovery'
        d=read_csv(root/f'{stem}_candidate_decisions.csv');scope(d)
        require(not d.duplicated(key+['seed_y','seed_x']).any(),'Duplicate candidate')
        a=d[d.decision.eq('accepted')];ncol='accepted_objects';pixels='area_px'
        require(not a.duplicated(key+['new_id']).any() and a.new_id.ne('').all(),'Invalid accepted IDs')
        equal(d.groupby(key).size().reindex(target.index,fill_value=0),target.candidate_peaks,'Candidate peak count mismatch')
    require(set(zip(d.frame,d[col])).issubset(set(target.index)),'Unknown detail policy/frame')
    counts=a.groupby(key).size().reindex(target.index,fill_value=0)
    areas=a.groupby(key)[pixels].sum().reindex(target.index,fill_value=0)
    equal(counts,target[ncol],'Accepted count mismatch: '+family)
    equal(areas,target.added_pixels,'Added pixels mismatch: '+family)
    return len(d)


def summarize(g):
    tp,fp,fn=map(int,g[['marker_tp','marker_fp','marker_fn']].sum())
    return dict(images=len(g),tp=tp,fp=fp,fn=fn,predicted_total=int(g.predicted_count.sum()),reference_total=int(g.reference_count.sum()),
                marker_precision_micro=tp/(tp+fp) if tp+fp else 0.,marker_recall_micro=tp/(tp+fn),marker_f1_micro=2*tp/(2*tp+fp+fn),
                marker_f1_macro=float((2*g.marker_tp/(2*g.marker_tp+g.marker_fp+g.marker_fn)).mean()),mae=float(g.absolute_error.mean()),
                rmse=float(np.sqrt((g.error**2).mean())),bias=float(g.error.mean()),exact_count_accuracy_pct=float(100*g.error.eq(0).mean()),
                gained_tp=int(g.gained_tp.sum()),lost_tp=int(g.lost_tp.sum()),mean_reference_coverage_pct=float(g.mean_reference_coverage_pct.mean()))


def load(root):
    rows=[];summaries=[];paired=[];controls={};detail_counts={}
    for family,stem,col,prefix,count in FAMILIES:
        t=validate_results(read_csv(root/f'{stem}_results.csv'),col,prefix,count)
        detail_counts[family]=validate_details(root,family,t,col)
        hist=read_csv(root/f'{stem}_summary.csv').set_index(col)
        require(hist.index.is_unique and set(hist.index)==set(t[col]),'Summary registry mismatch')
        base=t[t[col].eq(prefix+'-000')].sort_values('frame').set_index('frame')
        controls[prefix]=base
        for ident,g in t.groupby(col,sort=True):
            g=g.sort_values('frame');s=summarize(g);h=hist.loc[ident]
            extra={'watershed':{'splits':int(g.accepted_splits.sum()),'added_pixels':int(g.added_pixels.sum()),'scale_fallbacks':int((~g.scale_status.isin(['ok','not_required'])).sum())},
                   'boundary':{}} if family=='watershed' else {}
            if family in ('low_contrast','annular'): extra={family:{'accepted_objects':int(g.accepted_objects.sum()),'added_pixels':int(g.added_pixels.sum()),'fallbacks':int((~g.response_status.isin(['ok','not_required'])).sum())}}
            if family=='boundary': extra={family:{'removed_objects':int(g.removed_objects.sum()),'removed_pixels':int(g.removed_pixels.sum())}}
            for k in ('images','tp','fp','fn','marker_f1_micro','mae','gained_tp','lost_tp'):
                equal(s[k],h[k],f'Summary mismatch {ident}: {k}')
            for k,v in extra.get(family,{}).items(): equal(v,h[k],f'Summary mismatch {ident}: {k}')
            is_control=ident.endswith('-000');role='control' if is_control else ('sensitivity_only' if family=='boundary' else 'research_candidate')
            meta=dict(family=family,policy_id=ident,control_id=prefix+'-000',role=role)
            for row in g.itertuples(index=False):
                b=base.loc[row.frame];f1=2*row.marker_tp/(2*row.marker_tp+row.marker_fp+row.marker_fn);bf1=2*b.marker_tp/(2*b.marker_tp+b.marker_fp+b.marker_fn)
                record=meta|dict(sequence='01',data_group='development',seed=31426,frame=row.frame)|{k:getattr(row,k) for k in METRICS+['gained_tp','lost_tp','gained_reference_ids','lost_reference_ids']}
                rows.append(record)
                if not is_control:
                    # Exact integer cross-products avoid ties caused by CSV rounding.
                    diff=int(row.marker_tp)*(2*int(b.marker_tp)+int(b.marker_fp)+int(b.marker_fn))-int(b.marker_tp)*(2*int(row.marker_tp)+int(row.marker_fp)+int(row.marker_fn))
                    ae=int(row.absolute_error-b.absolute_error)
                    paired.append(meta|dict(frame=row.frame,delta_tp=int(row.marker_tp-b.marker_tp),delta_fp=int(row.marker_fp-b.marker_fp),delta_fn=int(row.marker_fn-b.marker_fn),delta_f1=f1-bf1,delta_absolute_error=ae,f1_outcome='win' if diff>0 else 'loss' if diff<0 else 'tie',count_outcome='win' if ae<0 else 'loss' if ae>0 else 'tie',gained_reference_ids=row.gained_reference_ids,lost_reference_ids=row.lost_reference_ids))
            bs=summarize(base);summaries.append(meta|s|dict(delta_f1=s['marker_f1_micro']-bs['marker_f1_micro'],delta_mae=s['mae']-bs['mae'],delta_tp=s['tp']-bs['tp'],delta_fp=s['fp']-bs['fp'],delta_fn=s['fn']-bs['fn']))
        if prefix=='WS': ws7=t[t[col].eq('WS-007')].sort_values('frame').set_index('frame')
        else: equal(base[METRICS],ws7[METRICS],f'{prefix} control vs WS-007 mismatch')
    stage=read_csv(root/'pipeline_error_trace_stages.csv');scope(stage)
    stage=stage[stage.stage.eq('GEOMETRY')].sort_values('frame').set_index('frame')
    require(tuple(stage.index)==FRAMES,'Geometry trace frames mismatch')
    common=[k for k in METRICS if k in stage]
    equal(stage[common],controls['WS'][common],'WS-000 vs GEOMETRY trace mismatch')
    frame=pd.DataFrame(rows);summary=pd.DataFrame(summaries);pairs=pd.DataFrame(paired)
    require(len(frame)==420 and len(summary)==42 and len(pairs)==380,'Comparison registry mismatch')
    return frame,summary,pairs,detail_counts


def ablation(summary,pairs):
    rows=[]
    for family,g in summary.groupby('family',sort=False):
        control=g[g.role.eq('control')].iloc[0]
        active=g[~g.role.eq('control')].sort_values(['marker_f1_micro','mae','policy_id'],ascending=[False,True,True]).iloc[0]
        best=g.sort_values(['marker_f1_micro','mae','policy_id'],ascending=[False,True,True]).iloc[0]
        for role,x in [('control',control),('best_active',active)]:
            p=pairs[pairs.policy_id.eq(x.policy_id)]
            row=x.to_dict();row.update(comparison_role=role,best_in_family=bool(x.policy_id==best.policy_id),f1_wins=int(p.f1_outcome.eq('win').sum()),f1_losses=int(p.f1_outcome.eq('loss').sum()),f1_ties=int(p.f1_outcome.eq('tie').sum()),count_wins=int(p.count_outcome.eq('win').sum()),count_losses=int(p.count_outcome.eq('loss').sum()),count_ties=int(p.count_outcome.eq('tie').sum()))
            rows.append(row)
    return pd.DataFrame(rows)


def main(input_dir,output_dir,check_only=False):
    frames,summary,pairs,details=load(input_dir);arms=ablation(summary,pairs)
    print('CSV cross-validation and chained controls: PASS')
    print('Detail records:',details)
    print(arms[['family','comparison_role','policy_id','tp','fp','fn','marker_f1_micro','mae','delta_f1','f1_wins','f1_losses','f1_ties']].to_string(index=False))
    print(f'Frame records: {len(frames)} | Configurations: {len(summary)} | Paired active comparisons: {len(pairs)} | Ablation rows: {len(arms)}')
    if not check_only:
        output_dir.mkdir(parents=True,exist_ok=True)
        for name,t in [('results',frames),('summary',summary),('paired',pairs),('ablation',arms)]:
            t.to_csv(output_dir/f'targeted_correction_{name}.csv',index=False,float_format='%.6f')
    print(f'CSV outputs: {0 if check_only else 4} | New segmentations: 0 | Images / references read: 0')
    print('Targeted correction comparison: PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parents[1]/'outputs')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();main(args.input_dir,args.output_dir or args.input_dir,args.check_only)

"""Commit 08 step 6: development-only CSV analysis; no image or GT access."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

KEY = ['preprocessing_id', 'threshold_id', 'mask_policy']
BASE = KEY[:2]
FRAME = [*BASE, 'frame']
FRAMES = {11,12,15,43,46,53,54,55,59,61}
POLICIES = ['WR-000','WR-001','WR-002','WR-003']
COUNTS = dict(zip(sorted(FRAMES), [23,23,23,24,24,21,21,21,21,21]))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1.1e-6)

def validate_rows(r, n):
    require(len(r)==n and not r.duplicated(KEY+['frame']).any(), 'Invalid result keys')
    require(r.sequence.astype(str).str.zfill(2).eq('01').all() and r.data_group.eq('development').all() and r.seed.eq(31426).all(), 'Non-development data')
    require(set(r.frame)==FRAMES and r.groupby(KEY).frame.nunique().eq(10).all(), 'Invalid frame coverage')
    require(r.reference_count.eq(r.frame.map(COUNTS)).all(), 'Reference counts mismatch')
    for col in ['marker_tp','marker_fp','marker_fn','predicted_count']:
        require(r[col].ge(0).all() and r[col].mod(1).eq(0).all(), 'Invalid count: '+col)
    require((r.marker_tp+r.marker_fp).eq(r.predicted_count).all() and (r.marker_tp+r.marker_fn).eq(r.reference_count).all(), 'Marker count mismatch')
    require((r.predicted_count-r.reference_count).eq(r.error).all() and r.error.abs().eq(r.absolute_error).all() and (r.error**2).eq(r.squared_error).all(), 'Error mismatch')
    close(r.marker_f1,2*r.marker_tp/(2*r.marker_tp+r.marker_fp+r.marker_fn))

def summarize(r):
    a=r.groupby(KEY).agg(image_count=('frame','size'),mae=('absolute_error','mean'),rmse=('squared_error',lambda x:np.sqrt(x.mean())),bias=('error','mean'),exact_count_accuracy_pct=('error',lambda x:100*x.eq(0).mean()),total_marker_tp=('marker_tp','sum'),total_marker_fp=('marker_fp','sum'),total_marker_fn=('marker_fn','sum'),mean_reference_coverage_pct=('mean_reference_coverage_pct','mean'),total_no_overlap_references=('no_overlap_references','sum'),mean_foreground_ratio_pct=('foreground_ratio_pct','mean'),fallback_count=('status',lambda x:x.eq('fallback').sum()),effective_dual_count=('effective_dual','sum'),marker_f1_macro=('marker_f1','mean')).reset_index()
    a['marker_precision_micro']=a.total_marker_tp.div(a.total_marker_tp+a.total_marker_fp).fillna(0)
    a['marker_recall_micro']=a.total_marker_tp/(a.total_marker_tp+a.total_marker_fn)
    a['marker_f1_micro']=2*a.total_marker_tp/(2*a.total_marker_tp+a.total_marker_fp+a.total_marker_fn)
    return a

def validate_summary(r,s):
    a=summarize(r).set_index(KEY); b=s.set_index(KEY)
    require(b.index.is_unique and set(a.index)==set(b.index),'Summary key mismatch')
    cols=[c for c in a if c in b and c!='marker_f1_macro']
    close(a[cols],b.loc[a.index,cols])

def validate_recovery(g,r,reg,c):
    require(len(reg)==34 and not reg.duplicated(BASE).any(), 'Invalid registry')
    expected={(a,b,w,f) for a,b in reg[BASE].itertuples(index=False,name=None) for w in POLICIES for f in FRAMES}
    require(set(r[KEY+['frame']].itertuples(index=False,name=None))==expected,'Recovery registry mismatch')
    base=r[r.mask_policy.eq('WR-000')].set_index(FRAME)
    old=g.set_index(FRAME).loc[base.index]
    for col in ['predicted_count','marker_tp','marker_fp','marker_fn','foreground_pixels','low','high','mean_reference_coverage_pct']:
        close(base[col],old[col])
    require(len(c)==600 and not c.duplicated(FRAME+['component_id']).any(),'Candidate keys mismatch')
    require(c.data_group.eq('development').all() and c.sequence.astype(str).str.zfill(2).eq('01').all() and c.seed.eq(31426).all(),'Candidate data leak')
    require(set(c[FRAME].itertuples(index=False,name=None)).issubset(set(base.index)),'Unknown candidate frame')
    for w,col in zip(POLICIES,[None,'accept_area','accept_shape','accept_contrast']):
        t=r[r.mask_policy.eq(w)].set_index(FRAME).loc[base.index]
        for delta,metric in [('added_components','predicted_count'),('delta_tp','marker_tp'),('delta_fp','marker_fp')]:
            require(t[delta].eq(t[metric]-base[metric]).all() and t[delta].ge(0).all(),'Recovery delta mismatch')
        if col:
            require(t.added_components.eq(c.groupby(FRAME)[col].sum().reindex(t.index,fill_value=0)).all(),'Candidate acceptance mismatch')
    require((~c.accept_contrast | c.accept_shape).all() and (~c.accept_shape | c.accept_area).all(),'Non-nested acceptance')

def pareto(s):
    # Minimize absolute counting error, false positives and false negatives.
    # Keep tied objective vectors; they may correspond to different masks.
    v=s[['mae','total_marker_fp','total_marker_fn']].to_numpy(); keep=np.ones(len(v),dtype=bool)
    for i,x in enumerate(v):
        keep[i]=not np.any(np.all(v<=x,axis=1)&np.any(v<x,axis=1))
    return s.loc[keep].sort_values(['marker_f1_micro','mae',*KEY],ascending=[False,True,True,True,True])

def oracle(r):
    rows=[]
    for f,t in r.groupby('frame'):
        count=t.sort_values(['absolute_error','marker_f1',*KEY],ascending=[True,False,True,True,True]).iloc[0]
        detect=t.sort_values(['marker_f1','absolute_error',*KEY],ascending=[False,True,True,True,True]).iloc[0]
        rows.append(dict(frame=f,count_oracle_error=count.absolute_error,count_oracle_pipeline='/'.join(count[KEY]),count_oracle_ties=int(t.absolute_error.eq(count.absolute_error).sum()),f1_oracle_value=detect.marker_f1,f1_oracle_pipeline='/'.join(detect[KEY]),f1_oracle_ties=int(t.marker_f1.eq(detect.marker_f1).sum())))
    return pd.DataFrame(rows)

def policy_comparison(s):
    b=s[s.mask_policy.eq('WR-000')].set_index(BASE); rows=[]
    for w in POLICIES:
        t=s[s.mask_policy.eq(w)].set_index(BASE).loc[b.index]; d=t.marker_f1_micro-b.marker_f1_micro
        rows.append(dict(mask_policy=w,improved=int((d>1e-7).sum()),unchanged=int((d.abs()<=1e-7).sum()),worsened=int((d< -1e-7).sum()),mean_f1=t.marker_f1_micro.mean(),added=int(t.total_added_components.sum()),delta_tp=int(t.total_delta_tp.sum()),delta_fp=int(t.total_delta_fp.sum())))
    return pd.DataFrame(rows)

def analyze(root):
    out=root/'outputs'; read=lambda n:pd.read_csv(out/(n+'.csv'))
    g=read('dual_threshold_grid_results'); gs=read('dual_threshold_grid_summary'); r=read('dual_recovery_grid_results'); rs=read('dual_recovery_grid_summary'); reg=read('dual_recovery_grid_registry'); c=read('dual_recovery_grid_candidates')
    validate_rows(g,34920); validate_rows(r,1360); validate_summary(g,gs); validate_summary(r,rs); validate_recovery(g,r,reg,c)
    require(g.mask_policy.eq('HYSTERESIS').all() and len(gs)==3492 and len(rs)==136,'Grid configuration mismatch')
    print('CSV cross-validation: PASS')
    # WR-000 is identical to HYSTERESIS. Preserve only one copy of these controls.
    union=pd.concat([g,r[r.mask_policy.ne('WR-000')]],ignore_index=True)
    validate_rows(union,35940); s=summarize(union); require(len(s)==3594,'Union size mismatch')
    p=pareto(s); o=oracle(union); pc=policy_comparison(rs)
    comparison=[]
    for name,t in [('hysteresis_grid',g),('recovery_grid',r),('combined_unique',union)]:
        a=summarize(t); q=oracle(t)
        comparison.append(dict(scope=name,configurations=len(a),evaluations=len(t),best_fixed_mae=a.mae.min(),best_fixed_f1_micro=a.marker_f1_micro.max(),best_fixed_f1_macro=a.marker_f1_macro.max(),count_oracle_mae=q.count_oracle_error.mean(),f1_oracle_macro=q.f1_oracle_value.mean()))
    comp=pd.DataFrame(comparison)
    for name,table in [('dual_analysis_summary',s),('dual_analysis_pareto',p),('dual_analysis_oracle',o),('dual_analysis_oracle_summary',comp),('dual_analysis_recovery_policies',pc)]:
        table.to_csv(out/(name+'.csv'),index=False,float_format='%.6f')
    figdir=out/'figures'/'thresholds'; figdir.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,6)); ax.scatter(s.mae+0.01,s.marker_f1_micro*100,s=9,alpha=.35,label='Unique configurations'); ax.scatter(p.mae+0.01,p.marker_f1_micro*100,facecolors='none',edgecolors='black',s=45,label='Pareto (MAE, FP, FN)'); ax.set(xscale='log',xlabel='MAE + 0.01 (log scale)',ylabel='Marker F1 (%)',title='Development: counting error vs detection quality'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'dual_analysis_pareto.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); bottom=np.zeros(len(pc));
    for col in ['improved','unchanged','worsened']:
        ax.bar(pc.mask_policy,pc[col],bottom=bottom,label=col); bottom+=pc[col].to_numpy()
    ax.set(ylabel='Base pipelines',title='Recovery policy: F1 change vs WR-000'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'dual_analysis_policies.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5)); ax.bar(o.frame.astype(str),o.f1_oracle_value*100,label='Per-frame F1 oracle'); ax.set(ylim=(0,100),xlabel='Development frame',ylabel='Marker F1 (%)',title='Combined oracle (reference-informed; not deployable)'); fig.tight_layout(); fig.savefig(figdir/'dual_analysis_oracle.png',dpi=160); plt.close(fig)
    print(comp.to_string(index=False)); print(pc.to_string(index=False)); print(f'Unique configurations: {len(s)}\nUnique evaluations: {len(union)}\nPareto configurations: {len(p)}\nCSV outputs: 5\nFigures: 3\nNew segmentations: 0\nReference masks read: 0\nValidation/test images processed: 0\nDual threshold analysis: PASS')
    return s,p,o,pc,comp

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); analyze(parser.parse_args().root)

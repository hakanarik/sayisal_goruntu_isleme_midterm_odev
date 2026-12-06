"""Commit 09 step 6. CSV-only analysis; never loads images or reference masks."""
from pathlib import Path
import argparse
import itertools
import numpy as np
import pandas as pd

KEY = ['pilot_id','order','morphology_id','geometry_id']
FRAMES = (11,12,15,43,46,53,54,55,59,61)
PILOTS = tuple(f'MP-{i:03d}' for i in range(4))
MIDS = tuple(f'MO-{i:03d}' for i in range(16)) + tuple(f'MA-{i:03d}' for i in range(1,7))
GIDS = tuple(f'GF-{i:03d}' for i in range(9))
CONFIGS = [('NONE',MIDS[0],GIDS[0])] + [('M_ONLY',m,GIDS[0]) for m in MIDS[1:]] + [('G_ONLY',MIDS[0],g) for g in GIDS[1:]] + list(itertools.product(('MG','GM'),MIDS[1:],GIDS[1:]))

def require(ok, message):
    if not bool(ok):
        raise ValueError(message)

def ratio(n,d):
    return n/d if d else 0.0

def summarize(r):
    rows=[]
    for ids,g in r.groupby(KEY,sort=True):
        a=g[g.pipeline_status.eq('applied')]
        row=dict(zip(KEY,ids),planned_images=len(g),applied_images=len(a),abstained_images=len(g)-len(a))
        if len(a)==len(g):
            tp,fp,fn=(int(a[c].sum()) for c in ('marker_tp','marker_fp','marker_fn'))
            row.update(mae=a.absolute_error.mean(),rmse=np.sqrt(a.squared_error.mean()),bias=a.error.mean(),exact_count_accuracy_pct=100*a.error.eq(0).mean(),total_marker_tp=tp,total_marker_fp=fp,total_marker_fn=fn,marker_precision_micro=ratio(tp,tp+fp),marker_recall_micro=ratio(tp,tp+fn),marker_f1_micro=ratio(2*tp,2*tp+fp+fn),marker_f1_macro=a.marker_f1.mean(),total_no_overlap_references=int(a.no_overlap_references.sum()),mean_reference_coverage_pct=a.mean_reference_coverage_pct.mean())
        rows.append(row)
    return pd.DataFrame(rows)

def validate(r,s):
    require(len(r)==14640 and len(s)==1464,'Unexpected record counts')
    require(not r.duplicated(KEY+['frame']).any() and not s.duplicated(KEY).any(),'Duplicate keys')
    expected={(p,*c,f) for p in PILOTS for c in CONFIGS for f in FRAMES}
    require(set(r[KEY+['frame']].itertuples(index=False,name=None))==expected,'Experiment registry mismatch')
    require(r.sequence.eq('01').all() and r.data_group.eq('development').all() and r.seed.eq(31426).all(),'Non-development input rejected')
    require(r.filename.eq(r.frame.map(lambda x:f't{x:03d}.tif')).all(),'Filename mismatch')
    require(r.pipeline_status.isin(['applied','abstained']).all(),'Unexpected status')
    a=r[r.pipeline_status.eq('applied')]; b=r[r.pipeline_status.eq('abstained')]
    metrics=['reference_count','predicted_count','marker_tp','marker_fp','marker_fn','error','absolute_error','squared_error','marker_f1','no_overlap_references','mean_reference_coverage_pct']
    require(a[metrics].notna().all().all() and np.isfinite(a[metrics]).all().all(),'Missing applied metrics')
    require(b[metrics].isna().all().all(),'Abstained rows contain scores')
    for c in ['reference_count','predicted_count','marker_tp','marker_fp','marker_fn','no_overlap_references']:
        require((a[c]>=0).all() and a[c].eq(np.floor(a[c])).all(),f'Invalid count: {c}')
    require(a.marker_tp.add(a.marker_fp).eq(a.predicted_count).all(),'TP+FP mismatch')
    require(a.marker_tp.add(a.marker_fn).eq(a.reference_count).all(),'TP+FN mismatch')
    require(a.predicted_count.sub(a.reference_count).eq(a.error).all() and a.error.abs().eq(a.absolute_error).all() and a.error.pow(2).eq(a.squared_error).all(),'Count error mismatch')
    require(a.groupby('frame').reference_count.nunique().eq(1).all() and a.groupby('frame').reference_count.first().sum()==222,'Reference counts mismatch')
    f1=2*a.marker_tp/(2*a.marker_tp+a.marker_fp+a.marker_fn).replace(0,np.nan)
    require(np.allclose(f1.fillna(0),a.marker_f1,atol=1.1e-6,rtol=0),'Marker F1 mismatch')
    calc=summarize(r).set_index(KEY).sort_index(); old=s.set_index(KEY).sort_index()
    require(calc.index.equals(old.index) and set(calc.columns)==set(old.columns),'Summary schema mismatch')
    for c in calc.columns:
        require(np.allclose(calc[c],old[c],equal_nan=True,atol=1.1e-6,rtol=0),f'Summary mismatch: {c}')
    return calc.reset_index()

def pareto(full):
    x=full[['mae','total_marker_fp','total_marker_fn']].to_numpy()
    keep=[not np.any(np.all(x<=v,axis=1)&np.any(x<v,axis=1)) for v in x]
    return full.loc[keep].sort_values(['marker_f1_micro','mae']+KEY,ascending=[False,True]+[True]*4)

def analyze(r,s):
    s=validate(r,s)
    full=s[s.abstained_images.eq(0)].copy()
    a=r[r.pipeline_status.eq('applied')].merge(full[KEY],on=KEY,how='inner',validate='many_to_one')
    # Use exact rational F1 from counts for oracle and paired comparison.
    a['exact_f1']=2*a.marker_tp/(2*a.marker_tp+a.marker_fp+a.marker_fn).replace(0,np.nan)
    a['exact_f1']=a.exact_f1.fillna(0)
    ranked=full.sort_values(['marker_f1_micro','mae']+KEY,ascending=[False,True]+[True]*4)
    best=ranked.groupby(['pilot_id','order'],sort=True).head(1).copy()
    controls=full[full.order.eq('NONE')][['pilot_id','mae','marker_f1_micro','total_marker_fp','total_marker_fn']].rename(columns={c:'base_'+c for c in ['mae','marker_f1_micro','total_marker_fp','total_marker_fn']})
    best=best.merge(controls,on='pilot_id',validate='many_to_one')
    for c in ['mae','marker_f1_micro','total_marker_fp','total_marker_fn']:
        best['delta_'+c]=best[c]-best['base_'+c]
    # Pair all jointly applied records, including applied frames of incomplete configs;
    # separately flag full-configuration pairs for a sensitivity analysis.
    all_a=r[r.pipeline_status.eq('applied')].copy()
    all_a['exact_f1']=(2*all_a.marker_tp/(2*all_a.marker_tp+all_a.marker_fp+all_a.marker_fn).replace(0,np.nan)).fillna(0)
    all_a=all_a.merge(s[KEY+['abstained_images']],on=KEY,validate='many_to_one')
    pairkey=['frame','pilot_id','morphology_id','geometry_id']
    fields=pairkey+['absolute_error','exact_f1','marker_fp','marker_fn','abstained_images']
    pairs=all_a[all_a.order.eq('MG')][fields].merge(all_a[all_a.order.eq('GM')][fields],on=pairkey,suffixes=('_mg','_gm'),validate='one_to_one')
    pairs['both_full']=pairs.abstained_images_mg.eq(0)&pairs.abstained_images_gm.eq(0)
    for c,sign in [('exact_f1',1),('absolute_error',-1)]:
        d=sign*(pairs[c+'_mg']-pairs[c+'_gm']); pairs[c+'_winner']=np.where(d>1e-12,'MG',np.where(d< -1e-12,'GM','TIE'))
    wins=[]
    for scope,t in [('jointly_applied',pairs),('both_full',pairs[pairs.both_full])]:
        for p,g in [('ALL',t),*t.groupby('pilot_id')]:
            for metric in ['exact_f1','absolute_error']:
                counts=g[metric+'_winner'].value_counts(); wins.append(dict(scope=scope,pilot_id=p,metric=metric,comparisons=len(g),MG=int(counts.get('MG',0)),GM=int(counts.get('GM',0)),TIE=int(counts.get('TIE',0))))
    wins=pd.DataFrame(wins)
    oracle=[]
    for f,g in a.groupby('frame'):
        fbest=g.sort_values(['exact_f1','absolute_error','marker_fp']+KEY,ascending=[False,True,True]+[True]*4).iloc[0]
        cbest=g.sort_values(['absolute_error','exact_f1','marker_fp']+KEY,ascending=[True,False,True]+[True]*4).iloc[0]
        row={'frame':f,'reference_count':int(fbest.reference_count),'count_oracle_mae':cbest.absolute_error,'f1_oracle':fbest.exact_f1}
        for prefix,w in [('count',cbest),('f1',fbest)]:
            row.update({prefix+'_'+c:w[c] for c in KEY+['absolute_error','marker_tp','marker_fp','marker_fn']})
        oracle.append(row)
    oracle=pd.DataFrame(oracle)
    abstain=r[r.pipeline_status.eq('abstained')].groupby(['pilot_id','order','frame','morphology_id','geometry_scale_reason'],dropna=False).size().rename('records').reset_index()
    return {'ablation':best,'paired':pairs,'order_wins':wins,'pareto':pareto(full),'oracle':oracle,'abstentions':abstain},full

def main(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=pd.read_csv(output/'morphology_geometry_results.csv',dtype={'sequence':str}); s=pd.read_csv(output/'morphology_geometry_summary.csv')
    tables,full=analyze(r,s)
    print('CSV cross-validation: PASS')
    for name,t in tables.items():
        t.to_csv(output/f'morphology_analysis_{name}.csv',index=False,float_format='%.6f')
    figs=output/'figures'/'morphology'; figs.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,6)); ax.scatter(full.mae+.01,100*full.marker_f1_micro,s=14,alpha=.4,label='Full configurations'); p=tables['pareto']; ax.scatter(p.mae+.01,100*p.marker_f1_micro,facecolors='none',edgecolors='black',label='Pareto (MAE, FP, FN)'); ax.set(xscale='log',xlabel='MAE + 0.01 (log scale)',ylabel='Marker Micro F1 (%)',title='Development: morphology and geometry'); ax.legend(); fig.tight_layout(); fig.savefig(figs/'morphology_analysis_pareto.png',dpi=160); plt.close(fig)
    b=tables['ablation'].pivot(index='pilot_id',columns='order',values='marker_f1_micro')[['NONE','M_ONLY','G_ONLY','MG','GM']]; ax=(100*b).plot.bar(figsize=(10,6)); ax.set(ylabel='Best Marker Micro F1 (%)',title='Development ablation: best fixed configuration per arm',ylim=(0,105)); ax.figure.tight_layout(); ax.figure.savefig(figs/'morphology_analysis_ablation.png',dpi=160); plt.close(ax.figure)
    w=tables['order_wins']; w=w[(w.scope=='jointly_applied')&(w.pilot_id!='ALL')&(w.metric=='exact_f1')].set_index('pilot_id'); ax=w[['MG','GM','TIE']].plot.bar(stacked=True,figsize=(9,5)); ax.set(ylabel='Paired evaluations',title='Order comparison: Marker F1'); ax.figure.tight_layout(); ax.figure.savefig(figs/'morphology_analysis_order.png',dpi=160); plt.close(ax.figure)
    o=tables['oracle']; fig,ax=plt.subplots(figsize=(10,5)); ax.bar(o.frame.astype(str),100*o.f1_oracle); ax.set(ylim=(0,100),ylabel='Marker F1 (%)',xlabel='Development frame',title='Reference-informed F1 oracle (not deployable)'); fig.tight_layout(); fig.savefig(figs/'morphology_analysis_oracle.png',dpi=160); plt.close(fig)
    print(tables['ablation'][KEY+['mae','marker_f1_micro']].to_string(index=False)); print(tables['order_wins'].to_string(index=False))
    print(f'Full configurations: {len(full)} | Pareto: {len(p)} | Distinct Pareto objective triples: {len(p[["mae","total_marker_fp","total_marker_fn"]].drop_duplicates())}')
    print(f'Count oracle MAE: {o.count_oracle_mae.mean():.6f} | F1 oracle macro: {o.f1_oracle.mean():.6f}')
    print('CSV outputs: 6 | Figures: 4 | New segmentations: 0 | Reference masks read: 0 | Validation/test images processed: 0')
    print('Morphology geometry analysis: PASS')

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parents[1]/'outputs'); main(parser.parse_args().output_dir)

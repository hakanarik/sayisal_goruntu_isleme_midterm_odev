"""Commit 13: descriptive, post-lock comparisons of existing experiment CSVs.
No image loading, prediction, tuning, or statistical independence assumption.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import math
import tempfile
from pathlib import Path

DEV=(11,12,15,43,46,53,54,55,59,61)
VAL=(21,24,31,71,90)
TEST=(8,9,10,11,12,59,60,61,62,63,71,72,73,74,75)
FINAL='CP-004'; BASELINE='BASELINE'
PROVENANCE='c4ef2273712d8b1cfda709e02f06b4d5f58962c8c4f8de0f0e3c9e7de98119d3'
HASHES={
 'candidate_development_replay_results.csv':'72c61bc39d1b46dc1074f1a1ea02fc5df623ba0c8b2a9512ec77426fe8d4a2ab',
 'candidate_development_replay_summary.csv':'6a1217ca2ca167f5c3d48125dbd875d23303a06fc10ce02bb146b809cfdccfaa',
 'candidate_validation_results.csv':'6c35a94080a75a63f2e3a2044fe96b0949e0279fd0e020cc4cac40ab4c362df1',
 'candidate_validation_summary.csv':'107430ccc932f55aebd1c35745b7d5ee82c009ef61c3ca1a84de327e10cc3095',
 'independent_test_results.csv':'1a7c418b87123dc5d804620317715f3e25db1171307a302c83ac9adb847f6730',
 'independent_test_summary.csv':'bcfc760b62ec6457ca5abaac49b9123df9736277d4962be48e03ac0734951efd',
 'independent_test_temporal_transitions.csv':'a9bc50c371d0cabdeefc050fc2a47b4fed7b198ade04779feec47bd1d9cf8e4d',
 'independent_test_temporal_summary.csv':'3d7fefe6e4097e33db1ed3a94a593873f3925acbc93018b8b8107c0e4341fd8e',
}
GROUPS='final_performance_by_group.csv'
IMPROVEMENTS='final_baseline_improvements.csv'
PAIRED='final_test_paired_comparison.csv'
FIGURES='final_performance'


def require(ok,message):
    if not ok: raise ValueError(message)


def checked_tables(out):
    result={}
    for name,digest in HASHES.items():
        data=(out/name).read_bytes()
        require(hashlib.sha256(data).hexdigest()==digest,f'Frozen input changed: {name}')
        result[name]=list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
    return result


def aggregate(rows, group, method, frames):
    sequence='02' if group=='test' else '01'
    idkey='method_id' if group=='test' else 'candidate_id'
    require(len(rows)==len(frames) and {int(r['frame']) for r in rows}==set(frames),'Invalid frame coverage')
    errors=[]; f1=[]; tp=fp=fn=gt=pred=ns=runs=0
    for r in rows:
        require(r[idkey]==method and r['data_group']==group and r['sequence']==sequence and int(r['seed'])==31426,'Invalid record scope')
        a,b,c,d,e=(int(r[k]) for k in ('marker_tp','marker_fp','marker_fn','reference_count','predicted_count'))
        require(min(a,b,c,d,e)>=0 and a+c==d and a+b==e and d>0,'Invalid marker counts')
        err=e-d; ff=2*a/(d+e)
        require(err==int(r['error']) and abs(err)==int(r['absolute_error']) and err**2==int(r['squared_error']) and math.isclose(ff,float(r['marker_f1']),rel_tol=0,abs_tol=1e-11),'Invalid frame metrics')
        errors.append(err); f1.append(ff); tp+=a; fp+=b; fn+=c; gt+=d; pred+=e
        if group!='development':
            require(int(r['timing_runs'])==3 and int(r['elapsed_ns_total'])>0,'Invalid timing')
            ns+=int(r['elapsed_ns_total']); runs+=int(r['timing_runs'])
    n=len(rows)
    return dict(data_group=group,sequence=sequence,method_id=method,images=n,reference_total=gt,predicted_total=pred,tp=tp,fp=fp,fn=fn,
        sum_absolute_errors=sum(map(abs,errors)),sum_squared_errors=sum(x*x for x in errors),mae=sum(map(abs,errors))/n,
        rmse=math.sqrt(sum(x*x for x in errors)/n),bias=sum(errors)/n,exact_count_accuracy_pct=100*sum(x==0 for x in errors)/n,
        marker_precision_micro=tp/pred if pred else 0.,marker_recall_micro=tp/gt,marker_f1_micro=2*tp/(gt+pred),marker_f1_macro=sum(f1)/n,
        fallback_images=sum(bool(r['fallbacks']) for r in rows),timing_runs=runs,mean_processing_ms=ns/runs/1e6 if runs else '',
        source_detail='candidate_development_replay_results.csv' if group=='development' else 'candidate_validation_results.csv' if group=='validation' else 'independent_test_results.csv')


def compare_summary(a, rows, idkey):
    found=[r for r in rows if r[idkey]==a['method_id']]
    require(len(found)==1,'Invalid summary coverage')
    r=found[0]
    for k,v in a.items():
        if k in r and v!='' and isinstance(v,(int,float)):
            require(math.isclose(float(r[k]),v,rel_tol=0,abs_tol=2e-10),f'Summary differs: {k}')


def analyze(tables):
    groups=[]; testrows={}
    for group,frames,stem,methods in [('development',DEV,'candidate_development_replay',(FINAL,)),('validation',VAL,'candidate_validation',(FINAL,)),('test',TEST,'independent_test',(BASELINE,FINAL))]:
        idkey='method_id' if group=='test' else 'candidate_id'
        rows=tables[stem+'_results.csv']; summary=tables[stem+'_summary.csv']
        require(len(rows)==len(frames)*(2 if group=='test' else 4),'Unexpected source detail size')
        for m in methods:
            selected=[r for r in rows if r[idkey]==m]
            a=aggregate(selected,group,m,frames); compare_summary(a,summary,idkey); groups.append(a)
            if group=='test': testrows[m]={int(r['frame']):r for r in selected}
    b,p=groups[-2:]; require(b['reference_total']==p['reference_total'],'Reference totals disagree')
    paired=[]
    for f in TEST:
        x,y=testrows[BASELINE][f],testrows[FINAL][f]
        require(x['reference_count']==y['reference_count'] and x['reference_label_sha256']==y['reference_label_sha256'],'Reference differs between methods')
        ae,be=int(x['absolute_error']),int(y['absolute_error'])
        paired.append(dict(frame=f,reference_count=int(x['reference_count']),baseline_predicted_count=int(x['predicted_count']),final_predicted_count=int(y['predicted_count']),baseline_absolute_error=ae,final_absolute_error=be,absolute_error_reduction=ae-be,outcome='improved' if ae>be else 'tied' if ae==be else 'worse',provenance_sha256=PROVENANCE))
    require(sum(r['absolute_error_reduction'] for r in paired)==b['sum_absolute_errors']-p['sum_absolute_errors'],'Paired totals differ')
    temporal=tables['independent_test_temporal_summary.csv']; tr=tables['independent_test_temporal_transitions.csv']
    require(len(temporal)==8 and len(tr)==24,'Invalid temporal coverage')
    tv={}
    for m in (BASELINE,FINAL):
        s=[r for r in temporal if r['block_id']=='ALL' and r['method_id']==m]; q=[r for r in tr if r['method_id']==m]
        expected={(i,i+1) for start in (8,59,71) for i in range(start,start+4)}
        require(len(s)==1 and len(q)==12 and {(int(r['previous_frame']),int(r['current_frame'])) for r in q}==expected,'Invalid temporal scope')
        v=sum(abs(int(r['delta_error'])) for r in q)/12
        require(math.isclose(v,float(s[0]['delta_mae']),rel_tol=0,abs_tol=1e-11),'Temporal MAE differs')
        tv[m]=v
    improvements=[]
    def add(metric,x,y,unit,kind):
        if kind=='reduction_pct': require(x>0,'Invalid reduction denominator'); change=100*(x-y)/x
        elif kind=='increase_factor': require(x>0,'Invalid factor denominator'); change=y/x
        else: change=y-x
        improvements.append(dict(metric=metric,baseline=x,final=y,unit=unit,comparison_type=kind,comparison_value=change,provenance_sha256=PROVENANCE))
    for k,unit in [('mae','cells/frame'),('rmse','cells/frame'),('fp','observations'),('fn','observations')]:add(k,b[k],p[k],unit,'reduction_pct')
    add('absolute_bias',abs(b['bias']),abs(p['bias']),'cells/frame','reduction_pct')
    for k in ('marker_precision_micro','marker_recall_micro','marker_f1_micro','marker_f1_macro'):
        add(k,100*b[k],100*p[k],'percent','percentage_point_gain')
    add('exact_count_accuracy_pct',b['exact_count_accuracy_pct'],p['exact_count_accuracy_pct'],'percent','percentage_point_gain')
    add('delta_mae',tv[BASELINE],tv[FINAL],'cells/transition','reduction_pct')
    add('mean_processing_ms',b['mean_processing_ms'],p['mean_processing_ms'],'ms','increase_factor')
    return groups,improvements,paired


def csv_bytes(rows):
    buf=io.StringIO(newline=''); writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n'); writer.writeheader()
    for row in rows: writer.writerow({k:f'{v:.12f}' if isinstance(v,float) else v for k,v in row.items()})
    return buf.getvalue().encode('utf-8')


def figures(directory,groups,paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory.mkdir(parents=True,exist_ok=True)
    final=[r for r in groups if r['method_id']==FINAL]; labels=[r['data_group'].title() for r in final]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,key,scale,title in [(axes[0],'mae',1,'Count MAE (cells/frame)'),(axes[1],'marker_f1_micro',100,'Marker micro F1 (%)')]:
        vals=[r[key]*scale for r in final]; bars=ax.bar(labels,vals); ax.bar_label(bars,fmt='%.3f'); ax.set_title(title); ax.set_ylim(0, max(vals)*1.15 if scale==1 else 110); ax.grid(axis='y',alpha=.2)
    fig.suptitle('CP-004 — development, validation and independent test'); fig.savefig(directory/'group_comparison.png',dpi=150); plt.close(fig)
    b,p=groups[-2:]; fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,key,scale,title,log in [(axes[0],'mae',1,'MAE (log scale)',True),(axes[1],'marker_f1_micro',100,'Marker micro F1 (%)',False),(axes[2],'mean_processing_ms',1,'Processing time (ms, log scale)',True)]:
        vals=[r[key]*scale for r in (b,p)]; bars=ax.bar(['Otsu','CP-004'],vals); ax.bar_label(bars,fmt='%.3f',padding=3); ax.set_title(title)
        if log: ax.set_yscale('log'); ax.set_ylim(min(vals)/2,max(vals)*2.5)
        else: ax.set_ylim(0,110)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Independent test — accuracy and computational cost'); fig.savefig(directory/'baseline_comparison.png',dpi=150); plt.close(fig)


def persist(root, groups, improvements, paired, check_only=False):
    out=root/'outputs'; outputs={n:csv_bytes(r) for n,r in [(GROUPS,groups),(IMPROVEMENTS,improvements),(PAIRED,paired)]}
    for name,data in outputs.items():
        path=out/name; require(not path.exists() or path.read_bytes()==data,f'Existing comparison differs: {name}')
    if check_only:return
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp=Path(temp); figures(tmp,groups,paired)
        for name,data in outputs.items():
            if not (out/name).exists():
                with (out/name).open('xb') as f:f.write(data)
        dest=out/'figures'/FIGURES; dest.mkdir(parents=True,exist_ok=True)
        for path in tmp.glob('*.png'):path.replace(dest/path.name)


def main(check_only=False):
    root=Path(__file__).resolve().parents[1]
    from .independent_test_temporal_analysis import verified_inputs
    verified_inputs(root)
    groups,improvements,paired=analyze(checked_tables(root/'outputs'))
    persist(root,groups,improvements,paired,check_only)
    print('Committed gate / frozen experiment CSVs / cross-checks: PASS')
    if check_only:
        print('Check-only: PASS | Raw/reference images read: 0 | Writes: 0'); return
    for r in groups:print(f"{r['data_group']} {r['method_id']}: MAE={r['mae']:.6f} | RMSE={r['rmse']:.6f} | F1={r['marker_f1_micro']:.6f}")
    for r in improvements:print(f"{r['metric']}: {r['comparison_type']}={r['comparison_value']:.6f}")
    print(f"Paired frames: improved={sum(r['outcome']=='improved' for r in paired)}/15")
    print('Final performance comparison: PASS | Groups: 4 | Improvements: 12 | Paired frames: 15 | Figures: 2')
    print('Raw/reference images read: 0 | New predictions: 0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--check-only',action='store_true'); main(parser.parse_args().check_only)

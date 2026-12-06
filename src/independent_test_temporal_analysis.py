"""Commit 13: post-lock temporal count analysis, with no new image processing.

Only consecutive frames inside each of the three selected five-frame blocks
are compared. All metrics are descriptive, not cell tracking or inference.
"""
from __future__ import annotations
import argparse
import math
import tempfile
from pathlib import Path
from .candidate_registry import TEST, SEED, integer, require, read_rows
from .candidate_development_replay import write_csv
from .candidate_validation_predictions import sha
from .independent_test_evaluation import (verify_access_gate, METHODS, BASELINE,
    FINAL, PROVENANCE_SHA256)
from .independent_test_error_analysis import check_evaluation

BLOCKS = (('B01', (8,9,10,11,12)), ('B02', (59,60,61,62,63)),
          ('B03', (71,72,73,74,75)))
TRANSITIONS = 'independent_test_temporal_transitions.csv'
SUMMARY = 'independent_test_temporal_summary.csv'
FIGURES = 'independent_test_temporal'
OBJECT_HASHES = {
    'independent_test_final_objects.csv': '7d36307c52ae7dbe9cb17e6506261c9ad06c4bd8535d142d6276a15c952b6de5',
    'independent_test_final_errors.csv': '2da9fff3e909417c8e46fd477ff548cf19d2b60a9f1ab3ad32f3669a855b8f39',
}


def sign(v):
    return (v>0)-(v<0)


def analyze(wide, details):
    """Return 24 transition records and eight descriptive summary records."""
    frames=tuple(f for _,fs in BLOCKS for f in fs)
    require(frames==TEST and all(len(fs)==5 and all(b-a==1 for a,b in zip(fs,fs[1:])) for _,fs in BLOCKS), 'Invalid block definition')
    by={integer(r['frame']):r for r in wide}
    require(len(wide)==15 and set(by)==set(TEST),'Invalid wide frame coverage')
    require(set(details)=={(f,m) for f in TEST for m in METHODS},'Invalid detail coverage')
    counts={}
    for f in TEST:
        w=by[f]
        require(w['sequence']=='02' and w['data_group']=='test' and integer(w['seed'])==SEED and w['filename']==f't{f:03d}.tif' and w['provenance_sha256']==PROVENANCE_SHA256,'Invalid frame metadata')
        for method in METHODS:
            d=details[f,method]; prefix='baseline' if method==BASELINE else 'final'
            require(d['sequence']=='02' and d['data_group']=='test' and integer(d['seed'])==SEED and integer(d['frame'])==f and d['method_id']==method and d['provenance_sha256']==PROVENANCE_SHA256,'Invalid detail metadata')
            gt,p,tp,fp,fn=(integer(d[k]) for k in ('reference_count','predicted_count','marker_tp','marker_fp','marker_fn'))
            require(min(gt,p,tp,fp,fn)>=0 and tp+fn==gt and tp+fp==p,'Invalid count identities')
            require(gt==integer(w['reference_count']) and p==integer(w[prefix+'_predicted_count']) and p-gt==integer(w[prefix+'_error'])==integer(d['error']) and abs(p-gt)==integer(w[prefix+'_absolute_error'])==integer(d['absolute_error']) and (p-gt)**2==integer(d['squared_error']) and w['reference_label_sha256']==d['reference_label_sha256'],'Wide/detail discrepancy')
            counts[f,method]=(gt,p,fp,fn)
    transitions=[]
    for block,fs in BLOCKS:
        for prev,cur in zip(fs,fs[1:]):
            for m in METHODS:
                g0,p0,fp0,fn0=counts[prev,m]; g1,p1,fp1,fn1=counts[cur,m]
                dg,dp=g1-g0,p1-p0; e=dp-dg
                require(e==(fp1-fp0)-(fn1-fn0),'Transition accounting mismatch')
                transitions.append(dict(sequence='02',data_group='test',seed=SEED,block_id=block,method_id=m,
                    previous_frame=prev,current_frame=cur,reference_previous=g0,reference_current=g1,
                    predicted_previous=p0,predicted_current=p1,reference_delta=dg,predicted_delta=dp,
                    delta_error=e,absolute_delta_error=abs(e),squared_delta_error=e*e,
                    exact_delta=dg==dp,direction_match=sign(dg)==sign(dp),
                    reference_unchanged=dg==0,spurious_count_change=dg==0 and dp!=0,
                    missed_count_change=dg!=0 and dp==0,opposite_direction=dg*dp<0,
                    fp_previous=fp0,fp_current=fp1,fn_previous=fn0,fn_current=fn1,
                    delta_fp=fp1-fp0,delta_fn=fn1-fn0,provenance_sha256=PROVENANCE_SHA256))
    summary=[]
    for block,fs in (*BLOCKS,('ALL',frames)):
        for m in METHODS:
            g=[r for r in transitions if r['method_id']==m and (block=='ALL' or r['block_id']==block)]
            n=len(g); require(n==(12 if block=='ALL' else 4),'Incorrect transition coverage')
            v=[counts[f,m] for f in fs]; errors=[p-gt for gt,p,_,_ in v]
            stable=sum(r['reference_unchanged'] for r in g); changed=n-stable
            summary.append(dict(sequence='02',data_group='test',seed=SEED,block_id=block,method_id=m,
                images=len(fs),transitions=n,reference_total=sum(x[0] for x in v),predicted_total=sum(x[1] for x in v),
                tp=sum(x[0]-x[3] for x in v),fp=sum(x[2] for x in v),fn=sum(x[3] for x in v),
                count_mae=sum(map(abs,errors))/len(v),count_rmse=math.sqrt(sum(e*e for e in errors)/len(v)),
                count_bias=sum(errors)/len(v),exact_count_pct=100*sum(e==0 for e in errors)/len(v),
                delta_mae=sum(r['absolute_delta_error'] for r in g)/n,
                delta_rmse=math.sqrt(sum(r['squared_delta_error'] for r in g)/n),
                delta_bias=sum(r['delta_error'] for r in g)/n,
                exact_delta_count=sum(r['exact_delta'] for r in g),exact_delta_pct=100*sum(r['exact_delta'] for r in g)/n,
                direction_match_count=sum(r['direction_match'] for r in g),direction_match_pct=100*sum(r['direction_match'] for r in g)/n,
                reference_unchanged_transitions=stable,reference_changed_transitions=changed,
                spurious_change_count=sum(r['spurious_count_change'] for r in g),missed_change_count=sum(r['missed_count_change'] for r in g),
                opposite_direction_count=sum(r['opposite_direction'] for r in g),
                reference_total_variation=sum(abs(r['reference_delta']) for r in g),
                predicted_total_variation=sum(abs(r['predicted_delta']) for r in g),
                reference_net_change=sum(r['reference_delta'] for r in g),predicted_net_change=sum(r['predicted_delta'] for r in g),
                max_absolute_delta_error=max(r['absolute_delta_error'] for r in g),provenance_sha256=PROVENANCE_SHA256))
    return transitions,summary


def verified_inputs(root):
    verify_access_gate(root)
    details=check_evaluation(root)
    for name,digest in OBJECT_HASHES.items():
        require(sha(root/'outputs'/name)==digest,f'Object audit changed: {name}')
    return read_rows(root/'test_results.csv'),details


def figures(directory, wide):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    by={integer(r['frame']):r for r in wide}
    directory.mkdir(parents=True,exist_ok=True)
    for block,fs in BLOCKS:
        gt=[integer(by[f]['reference_count']) for f in fs]
        b=[integer(by[f]['baseline_predicted_count']) for f in fs]
        p=[integer(by[f]['final_predicted_count']) for f in fs]
        fig,ax=plt.subplots(2,1,figsize=(9,7),sharex=True,layout='constrained')
        fig.suptitle(f'Sequence 02 | {block} | t{fs[0]:03d}–t{fs[-1]:03d}')
        for a in ax:
            a.plot(fs,gt,'o-',label='TRA reference',color='#202020',linewidth=2)
            a.plot(fs,p,'s--',label='CP-004',color='#0072B2',linewidth=2)
            a.grid(alpha=.2); a.set_ylabel('Cell / instance count')
            a.set_xticks(fs,[f't{f:03d}' for f in fs]); a.set_xlabel('Frame number')
        ax[0].plot(fs,b,'^:',label='Otsu baseline',color='#D55E00',linewidth=2)
        ax[0].set_title('All three series — common linear scale')
        ax[0].set_ylim(bottom=0); ax[0].legend(loc='best')
        ax[1].set_title('Detail — TRA reference and CP-004 (baseline omitted)')
        ax[1].set_ylim(min(gt+p)-1,max(gt+p)+1); ax[1].legend(loc='best')
        for f,g,q in zip(fs,gt,p):
            ax[1].annotate(f'{q-g:+d}',(f,q),xytext=(0,9),textcoords='offset points',ha='center',color='#0072B2')
        fig.savefig(directory/f'{block}_temporal_counts.png',dpi=150)
        plt.close(fig)


def persist(root,transitions,summary,wide):
    out=root/'outputs'; dest=out/'figures'/FIGURES
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp=Path(tmp)
        for name,rows in ((TRANSITIONS,transitions),(SUMMARY,summary)):
            write_csv(tmp/name,rows)
            require(not (out/name).exists() or (out/name).read_bytes()==(tmp/name).read_bytes(),f'Existing temporal result differs: {name}')
        figures(tmp/'figures',wide)
        for name in (TRANSITIONS,SUMMARY):
            if not (out/name).exists():
                with (out/name).open('xb') as stream: stream.write((tmp/name).read_bytes())
        dest.mkdir(parents=True,exist_ok=True)
        for path in (tmp/'figures').glob('*.png'):
            path.replace(dest/path.name)


def main(check_only=False):
    root=Path(__file__).resolve().parents[1]
    wide,details=verified_inputs(root)
    transitions,summary=analyze(wide,details)
    print('Committed gate / frozen test results / object audit: PASS')
    if check_only:
        # Existing outputs, when present, must reproduce exactly.
        import io,csv
        for name,rows in ((TRANSITIONS,transitions),(SUMMARY,summary)):
            path=root/'outputs'/name
            if path.exists():
                buf=io.StringIO(newline=''); w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader()
                for row in rows: w.writerow({k:f'{v:.12f}' if isinstance(v,float) else v for k,v in row.items()})
                require(path.read_bytes()==buf.getvalue().encode('utf-8'),f'Existing temporal result differs: {name}')
        print('Check-only: PASS | Raw/reference images read: 0 | Writes: 0'); return
    persist(root,transitions,summary,wide)
    for s in summary:
        print(f"{s['block_id']} {s['method_id']}: transitions={s['transitions']} | delta MAE={s['delta_mae']:.6f} | exact delta={s['exact_delta_count']}/{s['transitions']} | direction={s['direction_match_count']}/{s['transitions']} | spurious changes={s['spurious_change_count']}/{s['reference_unchanged_transitions']}")
    print('Temporal analysis: PASS | 24 transition records | 8 summary records | 3 figures')
    print('Raw/reference images read: 0 | New predictions: 0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    main(parser.parse_args().check_only)

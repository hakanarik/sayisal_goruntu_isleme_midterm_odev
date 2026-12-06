"""Commit 10 step 7: development-only Pareto and retrospective Oracle analysis.
No segmentation, reference-file access, fitting or new policy generation.
"""
from pathlib import Path
from fractions import Fraction
from io import StringIO
import argparse
import numpy as np
import pandas as pd
from .targeted_correction_comparison import load, ablation, FRAMES, require, read_csv

OBJECTIVES = ['mae', 'fp', 'fn']
SCOPES = ('research', 'all_including_sensitivity')


def verify_comparison(root):
    frames, summary, pairs, details = load(root)
    tables = {'results': frames, 'summary': summary, 'paired': pairs,
              'ablation': ablation(summary, pairs)}
    for name, expected in tables.items():
        actual = read_csv(root / f'targeted_correction_{name}.csv')
        # Reproduce the on-disk serialization before comparison, including ID strings.
        roundtrip = pd.read_csv(StringIO(expected.to_csv(index=False, float_format='%.6f')),
                                dtype={'sequence': str}, keep_default_na=False)
        pd.testing.assert_frame_equal(actual, roundtrip, check_dtype=False, check_exact=True)
    return frames, summary


def pareto_front(summary):
    """Minimize MAE, FP and FN. Equal objective vectors do not dominate each other."""
    a = summary[OBJECTIVES].to_numpy(float)
    require(np.isfinite(a).all() and (a >= 0).all(), 'Invalid Pareto objectives')
    keep = [not np.any(np.all(a <= x, axis=1) & np.any(a < x, axis=1)) for x in a]
    return summary.loc[keep].sort_values(['mae', 'fp', 'fn', 'policy_id']).reset_index(drop=True)


def exact_f1(row):
    tp, fp, fn = int(row.marker_tp), int(row.marker_fp), int(row.marker_fn)
    denom = 2 * tp + fp + fn
    return Fraction(2 * tp, denom) if denom else Fraction(0)


def oracle_rows(frames):
    """Use exact rational F1 and deterministic lexicographic policy-ID tie breaks."""
    records = []
    for frame, g in frames.groupby('frame', sort=True):
        rows = list(g.itertuples(index=False))
        count = min(rows, key=lambda x: (x.absolute_error, -exact_f1(x), x.policy_id))
        f1 = min(rows, key=lambda x: (-exact_f1(x), x.absolute_error, x.policy_id))
        row = {'frame': int(frame), 'reference_count': int(count.reference_count)}
        for prefix, x in [('count', count), ('f1', f1)]:
            row.update({f'{prefix}_policy_id': x.policy_id,
                        f'{prefix}_absolute_error': int(x.absolute_error),
                        f'{prefix}_marker_f1': float(exact_f1(x)),
                        f'{prefix}_tp': int(x.marker_tp), f'{prefix}_fp': int(x.marker_fp),
                        f'{prefix}_fn': int(x.marker_fn)})
        records.append(row)
    require(tuple(r['frame'] for r in records) == FRAMES, 'Oracle frame mismatch')
    return pd.DataFrame(records)


def oracle_stats(rows, prefix):
    tp, fp, fn = (int(rows[f'{prefix}_{k}'].sum()) for k in ('tp', 'fp', 'fn'))
    macro = sum((Fraction(2*int(t),2*int(t)+int(p)+int(n))
                 for t,p,n in zip(rows[f'{prefix}_tp'],rows[f'{prefix}_fp'],rows[f'{prefix}_fn'])), Fraction(0))/len(rows)
    return dict(tp=tp, fp=fp, fn=fn, mae=rows[f'{prefix}_absolute_error'].mean(),
                marker_f1_micro=2*tp/(2*tp+fp+fn), marker_f1_macro=float(macro))


def analyze(frames, summary):
    fronts=[]; oracles=[]; statistics=[]
    for scope in SCOPES:
        s = summary if scope == SCOPES[1] else summary[summary.role.ne('sensitivity_only')]
        f = frames[frames.policy_id.isin(s.policy_id)]
        p = pareto_front(s); p.insert(0,'scope',scope); fronts.append(p)
        o = oracle_rows(f); o.insert(0,'scope',scope); oracles.append(o)
        # Fixed winners use exact per-frame rational F1 rather than CSV precision.
        fixed = []
        for pid,g in f.groupby('policy_id'):
            tp,fp,fn=map(int,g[['marker_tp','marker_fp','marker_fn']].sum())
            fixed.append((pid, Fraction(2*tp,2*tp+fp+fn),
                          sum((exact_f1(x) for x in g.itertuples(index=False)),Fraction(0))/len(g),
                          Fraction(int(g.absolute_error.sum()),len(g))))
        macro = min(fixed,key=lambda x:(-x[2],x[3],x[0]))
        count = min(fixed,key=lambda x:(x[3],-x[1],x[0]))
        for objective in ('count','f1'):
            stats=oracle_stats(o,objective)
            best = count if objective=='count' else macro
            statistics.append(dict(scope=scope,objective=objective,configurations=len(s),pareto_records=len(p),
                                   distinct_objective_triples=len(p[OBJECTIVES].drop_duplicates()),
                                   best_fixed_policy_id=best[0],best_fixed_mae=float(best[3]),
                                   best_fixed_marker_f1_micro=float(best[1]),best_fixed_marker_f1_macro=float(best[2]),
                                   **stats,mae_gain=float(best[3])-stats['mae'],
                                   macro_f1_gain=stats['marker_f1_macro']-float(best[2])))
    return pd.concat(fronts,ignore_index=True),pd.concat(oracles,ignore_index=True),pd.DataFrame(statistics)


def plot_results(summary, fronts, oracles, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(9,6))
    for fam,g in summary.groupby('family',sort=False):
        ax.scatter(g.marker_precision_micro*100,g.marker_recall_micro*100,label=fam,alpha=.65)
    for pid in ('WS-007','AR-012','BO-002'):
        r=summary[summary.policy_id.eq(pid)].iloc[0]
        ax.annotate(pid,(100*r.marker_precision_micro,100*r.marker_recall_micro),xytext=(-8,-15 if pid=='AR-012' else 8),textcoords='offset points',ha='right')
    ax.set(xlabel='Marker micro precision (%)',ylabel='Marker micro recall (%)',title='Development — precision/recall trade-off (42 records)')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'targeted_analysis_pareto.png',dpi=160);plt.close(fig)
    o=oracles[oracles.scope.eq('research')]
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(len(o))
    ax.bar(x-.18,o.count_absolute_error,width=.36,label='Count oracle')
    ax.bar(x+.18,o.f1_absolute_error,width=.36,label='F1 oracle')
    ax.set(xticks=x,xticklabels=[f't{v:03d}' for v in o.frame],ylabel='Absolute count error',title='Development — retrospective oracle objectives');ax.legend();ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'targeted_analysis_oracle.png',dpi=160);plt.close(fig)


def main(input_dir, output_dir, check_only=False):
    frames,summary=verify_comparison(input_dir)
    fronts,oracles,stats=analyze(frames,summary)
    print('Four comparison CSVs and upstream controls: PASS')
    print(fronts[['scope','policy_id','mae','fp','fn','marker_f1_micro']].to_string(index=False))
    print(stats.to_string(index=False))
    if not check_only:
        output_dir.mkdir(parents=True,exist_ok=True)
        for name,t in [('pareto',fronts),('oracle',oracles),('oracle_summary',stats)]:
            t.to_csv(output_dir/f'targeted_analysis_{name}.csv',index=False,float_format='%.6f')
        plot_results(summary,fronts,oracles,output_dir/'figures'/'targeted_correction')
    print(f'Pareto rows: {len(fronts)} | Oracle rows: {len(oracles)} | Oracle summary rows: {len(stats)}')
    print(f'CSV outputs: {0 if check_only else 3} | Figures: {0 if check_only else 2} | New segmentations: 0 | Image/reference files read: 0')
    print('Targeted correction analysis: PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parents[1]/'outputs')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();main(args.input_dir,args.output_dir or args.input_dir,args.check_only)

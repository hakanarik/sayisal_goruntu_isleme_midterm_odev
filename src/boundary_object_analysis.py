"""Commit 10 step 5C: boundary ancestry and counterfactual sensitivity.
BO-000 is the official unchanged prediction. BO-001 and BO-002 are diagnostic
counterfactuals, not proposed final policies. All reference IDs remain in the
metric denominator. No reference information enters ancestry or masking.
"""
import argparse
import hashlib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from .adaptive_watershed import POLICIES as WS_POLICIES, STRUCT, split_instances, evaluate_instances

POLICIES = ('BO-000', 'BO-001', 'BO-002')
DESCRIPTIONS = dict(zip(POLICIES, ('keep_all', 'exclude_current_border', 'exclude_recovery_border_ancestry')))


def edge_ids(labels):
    return set(map(int, np.unique(np.concatenate((labels[0], labels[-1], labels[:,0], labels[:,-1]))))) - {0}


def classify_instances(labels, recovery):
    """Trace each instance to its unique recovery component; preserve IDs."""
    if (not isinstance(labels,np.ndarray) or labels.ndim!=2 or not labels.size
        or labels.dtype.kind not in 'iu' or np.any(labels<0)
        or not isinstance(recovery,np.ndarray) or recovery.dtype!=np.bool_
        or recovery.shape!=labels.shape or np.any((labels>0)&~recovery)):
        raise ValueError('Expected nonnegative instance labels within boolean recovery mask.')
    ancestors,_=ndi.label(recovery,structure=STRUCT)
    border_a=edge_ids(ancestors); border_l=edge_ids(labels)
    positive=labels>0
    pairs,counts=np.unique(np.column_stack((labels[positive],ancestors[positive])),axis=0,return_counts=True)
    if len(pairs)!=len(np.unique(pairs[:,0])):
        raise ValueError('Instance has multiple recovery ancestors.')
    rows=[]
    for (ident,ancestor),area in zip(pairs,counts):
        ident,ancestor=int(ident),int(ancestor)
        if ancestor<=0: raise AssertionError('Missing recovery ancestor.')
        rows.append(dict(instance_id=ident,recovery_ancestor_id=ancestor,area_px=int(area),
            current_border=ident in border_l,recovery_border=ancestor in border_a,
            border_contact_lost=ancestor in border_a and ident not in border_l))
    return rows


def counterfactuals(labels,recovery):
    rows=classify_instances(labels,recovery)
    result={}
    for policy in POLICIES:
        key={'BO-001':'current_border','BO-002':'recovery_border'}.get(policy)
        removed=tuple(r['instance_id'] for r in rows if key is not None and r[key])
        out=labels.copy();out[np.isin(labels,removed)]=0
        assert np.array_equal(out[out>0],labels[out>0])
        result[policy]=(out,removed)
    return result,rows


def smoke():
    rec=np.zeros((40,50),bool);rec[3:14,:10]=True;rec[20:30,20:35]=True;rec[32:40,40:48]=True
    labels=np.zeros(rec.shape,np.int32); labels[5:12,2:8]=7;labels[20:30,20:27]=42;labels[20:30,27:35]=99;labels[34:40,41:47]=120
    original=labels.copy(); saved=rec.copy(); result,rows=counterfactuals(labels,rec)
    assert result['BO-000'][1]==() and np.array_equal(result['BO-000'][0],labels)
    assert result['BO-001'][1]==(120,) and result['BO-002'][1]==(7,120)
    assert {r['instance_id'] for r in rows if r['border_contact_lost']}=={7}
    assert np.array_equal(labels,original) and np.array_equal(rec,saved)
    assert np.array_equal(result['BO-002'][0][labels==42],labels[labels==42])
    assert np.array_equal(result['BO-002'][0][labels==99],labels[labels==99])
    reference=labels.astype(np.uint16)
    a,_=evaluate_instances(result['BO-000'][0],reference); b,_=evaluate_instances(result['BO-002'][0],reference)
    assert (a['marker_tp'],a['marker_fn'],b['marker_tp'],b['marker_fn'])==(4,0,2,2)
    assert b['reference_count']==a['reference_count']
    empty=np.zeros_like(labels); assert counterfactuals(empty,np.zeros_like(rec))[1]==[]
    bad=labels.copy();bad[0,0]=200
    try: classify_instances(bad,rec)
    except ValueError: pass
    else: raise AssertionError('Outside recovery not rejected.')
    print('Border ancestry / lost contact / touching instances / identity / denominator / input integrity: PASS')
    print('Policy registry: 3 | Dataset access: None | Boundary smoke: PASS')


def main(preflight=False):
    from .dataset import DATASET_PATH,PROJECT_ROOT,load_image
    from .selection import INVENTORY_PATH,OUTPUT_PATH as SELECTION_PATH,validate_selection
    from .ground_truth import get_reference_path
    from .morphology_visualization import validate_registry,SELECTION_SHA256
    from .pipeline_error_trace import FRAMES,PP,predict_stages,history_for,trace_objects,check_stages
    import tifffile
    if hashlib.sha256(SELECTION_PATH.read_bytes()).hexdigest()!=SELECTION_SHA256: raise RuntimeError('Selection hash mismatch.')
    selection=pd.read_csv(SELECTION_PATH,dtype={'sequence':str,'block_id':str},keep_default_na=False)
    validate_selection(selection,pd.read_csv(INVENTORY_PATH,dtype={'sequence':str}))
    dev=selection.loc[selection.data_group.eq('development')].sort_values('frame')
    if tuple(dev.frame)!=FRAMES or not dev.sequence.eq('01').all() or not dev.seed.eq(31426).all() or not all(r.filename==f't{r.frame:03d}.tif' for r in dev.itertuples()): raise PermissionError('Development selection mismatch.')
    output=PROJECT_ROOT/'outputs'; registry=validate_registry(pd.read_csv(output/'filter_order_registry.csv'))
    chain=next(r for r in registry.itertuples(index=False) if r.experiment_id==PP);history=history_for(output)
    def previous(name,id_col,id_value):
        t=pd.read_csv(output/name,dtype={'sequence':str},keep_default_na=False); t=t[t[id_col].eq(id_value)]
        if len(t)!=10 or tuple(sorted(t.frame))!=FRAMES or not t.sequence.eq('01').all() or not t.data_group.eq('development').all() or not t.seed.eq(31426).all(): raise ValueError('Control history mismatch.')
        return t.set_index('frame')
    prev=previous('adaptive_watershed_results.csv','watershed_id','WS-007')
    lc=previous('low_contrast_results.csv','low_contrast_id','LC-000')
    ws=next(q for q in WS_POLICIES if q.experiment_id=='WS-007')
    if preflight: dev=dev.iloc[:1]
    records=[]; objects=[]
    for item in dev.itertuples(index=False):
        frame=int(item.frame);raw=load_image(DATASET_PATH/'01'/item.filename);pair,masks=predict_stages(raw,chain)
        baseline,_,wsmeta=split_instances(masks['GEOMETRY'],masks['RECOVERY'],ws)
        candidates,rows=counterfactuals(baseline,masks['RECOVERY'])
        # All predictions are fixed before opening the evaluation reference.
        ref=tifffile.imread(get_reference_path('01',frame,'development')); audits,_=trace_objects(masks,ref)
        check_stages(audits,masks,ref,{k:v.loc[frame] for k,v in history.items()},pair)
        base,base_ids=evaluate_instances(baseline,ref)
        for key,val in base.items():
            if not all(np.isclose(float(t.loc[frame,key]),float(val),atol=5.1e-7,rtol=0) for t in (prev,lc)): raise AssertionError(f'Control mismatch {frame} {key}')
        for key in ('accepted_splits','added_pixels'):
            if int(prev.loc[frame,key])!=int(wsmeta[key]): raise AssertionError('WS metadata mismatch.')
        ctx=dict(sequence='01',data_group='development',seed=31426,frame=frame)
        # Raw spatial evidence, not a biological truth classification.
        for row in rows:
            region=baseline==row['instance_id']; rid=np.unique(ref[region]);rid=rid[rid>0]
            objects.append(ctx|row|dict(reference_overlap_pixels=int(np.count_nonzero(region & (ref>0))),reference_overlap_ids='|'.join(map(str,rid))))
        for policy,(labels,removed) in candidates.items():
            m,matched=evaluate_instances(labels,ref);error=m['predicted_count']-m['reference_count']
            assert m['reference_count']==base['reference_count'] and m['predicted_count']==base['predicted_count']-len(removed)
            records.append(ctx|dict(boundary_id=policy,policy=DESCRIPTIONS[policy],official=policy=='BO-000',removed_objects=len(removed),removed_pixels=int(np.count_nonzero(baseline)-np.count_nonzero(labels)),removed_instance_ids='|'.join(map(str,removed)))|m|dict(error=error,absolute_error=abs(error),gained_tp=len(matched-base_ids),lost_tp=len(base_ids-matched),gained_reference_ids='|'.join(map(str,sorted(matched-base_ids))),lost_reference_ids='|'.join(map(str,sorted(base_ids-matched)))))
        print(f'{item.filename}: 3 policies | historical + evaluator + WS-007 + LC-000 controls PASS',flush=True)
    table=pd.DataFrame(records); detail=pd.DataFrame(objects)
    assert len(table)==len(dev)*3 and not table.duplicated(['frame','boundary_id']).any() and not detail.duplicated(['frame','instance_id']).any()
    summary=[]
    for k,g in table.groupby('boundary_id',sort=True):
        tp,fp,fn=map(int,g[['marker_tp','marker_fp','marker_fn']].sum())
        summary.append(dict(boundary_id=k,policy=DESCRIPTIONS[k],official=k=='BO-000',images=len(g),removed_objects=int(g.removed_objects.sum()),removed_pixels=int(g.removed_pixels.sum()),tp=tp,fp=fp,fn=fn,marker_f1_micro=2*tp/(2*tp+fp+fn) if tp+fp+fn else 0.,mae=g.absolute_error.mean(),gained_tp=int(g.gained_tp.sum()),lost_tp=int(g.lost_tp.sum())))
    summary=pd.DataFrame(summary)
    if not preflight:
        assert len(detail)==224 and tuple(summary.loc[summary.boundary_id.eq('BO-000'),['tp','fp','fn']].iloc[0])==(217,7,5)
        for name,t in [('results',table),('summary',summary),('instances',detail)]: t.to_csv(output/f'boundary_object_{name}.csv',index=False,float_format='%.6f')
    print(summary.to_string(index=False))
    print(detail[['current_border','recovery_border','border_contact_lost']].sum().to_string())
    print(f'Development frames: {len(dev)} | Evaluations: {len(table)} | Summary: {len(summary)} | Instance rows: {len(detail)}')
    print('Official predictions: unchanged | Reference denominator: unchanged | Validation/test images processed: 0 | Test references read: 0')
    print('Preflight: PASS (no CSV written)' if preflight else 'Boundary object analysis: PASS')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); group=parser.add_mutually_exclusive_group();group.add_argument('--smoke',action='store_true');group.add_argument('--preflight',action='store_true');args=parser.parse_args()
    smoke() if args.smoke else main(args.preflight)

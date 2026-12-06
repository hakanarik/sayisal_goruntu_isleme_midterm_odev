"""Commit 10 regression tests. Synthetic arrays and committed development CSVs only.
No dataset, validation/test images, prediction fitting, or persistent writes.
"""
from pathlib import Path
from types import SimpleNamespace
from io import StringIO, BytesIO
from fractions import Fraction
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi
from src import object_error_analysis as oa, pipeline_error_trace as pt
from src import object_error_visualization as vis, object_error_diagnostics as diag
from src import adaptive_watershed as ws, low_contrast_recovery as lc
from src import boundary_object_analysis as bo, annular_recovery as ar
from src import targeted_correction_comparison as cmp, targeted_correction_analysis as ana

OUTPUT = Path(__file__).resolve().parents[1] / 'outputs'

@pytest.fixture
def scene():
    ref=np.zeros((48,48),np.uint16); ref[5:13,5:13]=101; ref[20:28,20:28]=205
    mask=ref==101; mask[35:40,35:40]=True
    return mask,ref

@pytest.fixture
def trace(scene):
    mask,ref=scene
    masks={s:mask.copy() for s in pt.STAGES}
    masks['LOW']=ref>0; masks['HIGH']=ref==101; masks['HYSTERESIS']=ref==101
    masks['RECOVERY']=ref>0; masks['RECOVERY'][35:40,35:40]=True
    return masks,ref,*pt.trace_objects(masks,ref,{'frame':11})

# Object-level audit and historical metric contract.
def test_equal_count_not_equal_detection(scene):
    a=oa.audit_objects(*scene)
    assert (a.metrics['reference_count'],a.metrics['predicted_count'])==(2,2)
    assert (a.metrics['marker_tp'],a.metrics['marker_fp'],a.metrics['marker_fn'])==(1,1,1)
    assert a.metrics['marker_f1']==.5
    assert a.references.set_index('object_id').loc[205,'evidence']=='no_overlap'

@pytest.mark.parametrize('n,expected',[(0,0),(7,0),(8,0),(9,1),(16,1)])
def test_strict_majority(n,expected):
    r=np.ones((4,4),np.uint16); m=np.arange(16).reshape(4,4)<n
    a=oa.audit_objects(m,r)
    assert a.metrics['marker_tp']==expected
    assert ws.evaluate_instances(m.astype(np.int32),r)[0]['marker_tp']==expected

@pytest.mark.parametrize('pred,ref',[(False,False),(True,False),(False,True),(True,True)])
def test_empty_and_full(pred,ref):
    m=np.full((6,6),pred,bool); r=np.full((6,6),int(ref),np.uint16)
    a=oa.audit_objects(m,r)
    assert a.metrics['marker_tp']==int(pred and ref)
    assert a.metrics['marker_fp']==int(pred and not ref)
    assert a.metrics['marker_fn']==int(ref and not pred)
    assert ws.evaluate_instances(m.astype(np.int32),r)[0]==a.metrics

@pytest.mark.parametrize('kind',['dtype','shape','negative','empty'])
def test_invalid_audit(kind):
    m=np.zeros((5,5),bool); r=np.zeros((5,5),np.int32)
    if kind=='dtype': m=m.astype(np.uint8)
    elif kind=='shape': r=r[:4]
    elif kind=='negative': r[0,0]=-1
    else: m=m[:0];r=r[:0]
    with pytest.raises(ValueError): oa.audit_objects(m,r)


def test_assignment_conflict():
    r=np.zeros((10,10),np.uint16);r[2:5,1:4]=7;r[2:5,4:7]=99
    a=oa.audit_objects(r>0,r)
    assert a.metrics['marker_tp']==1 and a.metrics['marker_fn']==1
    assert a.references.loc[a.references.status.eq('FN'),'evidence'].item()=='eligible_but_unmatched'
    assert a.overlaps.matched.sum()==1 and a.overlaps.eligible.sum()==2


def test_sparse_reference_ids():
    r=np.zeros((6,6),np.uint32);r[0:2,0:2]=2**31+17
    a=oa.audit_objects(r>0,r)
    assert a.predictions.matched_id.item()==2**31+17
    assert a.references.border_touching.item()


def test_historical_metric_guard(scene):
    a=oa.audit_objects(*scene); oa.check_historical_metrics(a,a.metrics)
    with pytest.raises(AssertionError): oa.check_historical_metrics(a,a.metrics|{'marker_tp':99})

# Trace and atlas: identity by overlap, not component label equality.
def test_trace_counts(trace):
    masks,ref,audits,(stages,refs,preds,edges,lineage)=trace
    assert len(stages)==6 and len(refs)==12
    assert tuple(stages.stage)==pt.STAGES
    assert set(lineage.stage)==set(pt.STAGES)
    assert lineage.loc[lineage.stage.eq('LOW'),'intersection_px'].item()==0
    assert lineage.loc[lineage.stage.eq('GEOMETRY'),'final_fraction'].item()==1


def test_low_not_linear_predecessor(trace):
    _,_,_,records=trace; r=records[1]
    assert r[r.stage.isin(['LOW','HIGH'])].previous_status.isna().all()
    row=r[(r.stage=='MORPHOLOGY')&(r.object_id==205)].iloc[0]
    assert row.status_transition=='TP->FN'


def test_trace_rejects_stage_order(scene):
    m,r=scene
    with pytest.raises(ValueError): pt.trace_objects(dict.fromkeys(reversed(pt.STAGES),m),r)


def test_trace_roundtrip_and_tamper(trace):
    _,_,_,records=trace
    tables=[pd.read_csv(StringIO(t.to_csv(index=False,float_format='%.6f'))) for t in records]
    vis.verify_frame(records,tables,11)
    tables[0].loc[0,'marker_tp']+=1
    with pytest.raises(AssertionError): vis.verify_frame(records,tables,11)


def test_crop_and_gamma():
    obj=SimpleNamespace(y_min=2,x_min=0,y_max_exclusive=8,x_max_exclusive=7)
    assert vis.crop_box(obj,(20,20),padding=5)==(0,0,13,12)
    assert np.allclose(vis.display_image(np.array([[0,64,255]],np.uint8)),[[0,np.sqrt(64/255),1]])

@pytest.mark.parametrize('kind',['FP','FN'])
def test_error_atlas(trace,kind):
    masks,ref,audits,_=trace
    obj=next(o for k,o in vis.errors_for(audits['GEOMETRY']) if k==kind)
    fig,box=vis.error_figure(np.where(ref>0,40,2).astype(np.uint8),ref,masks,audits,11,kind,obj)
    try:
        assert len(fig.axes)==8 and box[0]>=0 and box[1]>=0
        data=BytesIO();fig.savefig(data,format='png',dpi=35);assert data.getvalue().startswith(b'\x89PNG')
    finally: vis.plt.close(fig)

# Intensity and boundary diagnostics.
def test_intensity_smoke(): diag.smoke()

@pytest.mark.parametrize('gap,outer',[(5,5),(-1,20),(20,5)])
def test_bad_annulus(scene,gap,outer):
    _,r=scene
    with pytest.raises(ValueError): diag.local_intensity(r.astype(np.uint8),r,101,gap,outer)


def test_missing_marker(scene):
    _,r=scene
    with pytest.raises(ValueError): diag.local_intensity(np.zeros(r.shape,np.uint8),r,999)


def test_diagnostic_classification(trace):
    _,_,_,records=trace
    cases=diag.classify(records[1]);assert len(cases)==1
    # The synthetic final FN has zero overlap but LOW was TP, so the
    # RECOVERY -> MORPHOLOGY match-loss classification takes precedence.
    assert cases.iloc[0].category=='morphology_match_loss'


def test_boundary_lineage(trace):
    _,_,_,records=trace
    b=diag.boundary_evidence(records[2],records[4])
    assert len(b)==6 and b.loc[b.stage.eq('GEOMETRY'),'covered_fraction'].item()==1

# Watershed / instance evaluation.
def test_watershed_smoke(): ws.smoke()

@pytest.mark.parametrize('seed',range(8))
def test_binary_instance_compatibility(seed):
    rng=np.random.default_rng(seed);m=rng.random((24,25))>.72
    r=rng.integers(0,5,m.shape,dtype=np.uint16)
    labels,_=ndi.label(m,structure=ws.STRUCT)
    assert ws.evaluate_instances(labels,r)[0]==oa.audit_objects(m,r).metrics


def test_adjacent_instances():
    labels=np.zeros((10,10),np.int32);labels[2:8,1:5]=7;labels[2:8,5:9]=99
    assert ws.evaluate_instances(labels,labels)[0]['marker_tp']==2
    assert oa.audit_objects(labels>0,labels).metrics['marker_tp']==1


def test_split_subset_guard(scene):
    m,_=scene
    with pytest.raises(ValueError): ws.split_instances(m,np.zeros_like(m),ws.POLICIES[7])


def test_watershed_control(scene):
    m,_=scene; labels,rows,meta=ws.split_instances(m,m,ws.POLICIES[0])
    assert np.array_equal(labels>0,m) and rows==[] and meta['accepted_splits']==0

# Recovery methods: synthetic positive controls, explicit fallback, registry.
@pytest.mark.parametrize('module,count',[(ws,13),(lc,13),(ar,13),(bo,3)])
def test_registry(module,count):
    assert len(module.POLICIES)==count and len(set(module.POLICIES))==count


def test_low_contrast_smoke(): lc.smoke()

def test_annular_smoke(): ar.smoke()

def test_boundary_smoke(): bo.smoke()

@pytest.mark.parametrize('module',[lc,ar])
def test_recovery_fallback(module):
    raw=np.zeros((30,30),np.uint8);labels=np.zeros(raw.shape,np.int32)
    out,_,meta=module.recover(module.prepare(raw,labels),module.POLICIES[1])
    assert np.array_equal(out,labels) and meta['response_status']=='scale_unavailable'

@pytest.mark.parametrize('module',[lc,ar])
def test_recovery_invalid_image(module):
    with pytest.raises(ValueError): module.prepare(np.ones((5,5),float),np.zeros((5,5),np.int32))

@pytest.mark.parametrize('method',['ANNULAR_BG','ANNULAR_CENTER_BG'])
@pytest.mark.parametrize('radius',[8.,15.,25.])
def test_annular_zero_sum(method,radius):
    k=ar.annular_kernel(radius,method)
    assert abs(float(k.sum()))<1e-6 and np.allclose(k,k[::-1,::-1])


def test_boundary_ambiguous_ancestor():
    r=np.zeros((10,10),bool);r[1:3,1:3]=True;r[7:9,7:9]=True
    with pytest.raises(ValueError): bo.classify_instances(r.astype(np.int32),r)

# CSV-only integration and negative controls. No image reads.
@pytest.fixture(scope='module')
def comparison(): return cmp.load(OUTPUT)


def test_comparison_registry(comparison):
    f,s,p,d=comparison
    assert (len(f),len(s),len(p))==(420,42,380)
    assert sum(d.values())==10982
    assert not f.duplicated(['policy_id','frame']).any()
    assert f.data_group.eq('development').all() and f.sequence.eq('01').all()

@pytest.mark.parametrize('pid,expected', [('WS-007',(217,7,5)),('LC-005',(217,8,5)),('BO-002',(210,0,12)),('AR-012',(222,15,0))])
def test_candidate_metrics(comparison,pid,expected):
    s=comparison[1].set_index('policy_id').loc[pid]
    assert (s.tp,s.fp,s.fn)==expected
    assert s.marker_f1_micro==pytest.approx(2*s.tp/(2*s.tp+s.fp+s.fn))

@pytest.mark.parametrize('fault',['duplicate','test_scope','f1','denominator','transition'])
def test_bad_experiment_csv(fault):
    t=cmp.read_csv(OUTPUT/'adaptive_watershed_results.csv')
    if fault=='duplicate': t.iloc[-1]=t.iloc[0]
    elif fault=='test_scope': t.loc[0,'data_group']='test'
    elif fault=='f1': t.loc[0,'marker_f1']=.123
    elif fault=='denominator': t.loc[0,'reference_count']+=1
    else: t.loc[0,'gained_reference_ids']='123'
    with pytest.raises(ValueError): cmp.validate_results(t,'watershed_id','WS',13)


def test_ablation(comparison):
    _,s,p,_=comparison; a=cmp.ablation(s,p); assert len(a)==8
    w=a[(a.family=='watershed')&(a.comparison_role=='best_active')].iloc[0]
    assert w.policy_id=='WS-007' and (w.f1_wins,w.f1_losses,w.f1_ties)==(4,0,6)


def test_pareto_equal_vectors():
    s=pd.DataFrame({'policy_id':['A','B','C','D'],'mae':[1,1,2,2],'fp':[2,2,3,0],'fn':[1,1,2,4]})
    assert set(ana.pareto_front(s).policy_id)=={'A','B','D'}


def test_pareto_invalid():
    with pytest.raises(ValueError): ana.pareto_front(pd.DataFrame({'mae':[np.nan],'fp':[0],'fn':[1]}))


def test_exact_rational_f1():
    assert ana.exact_f1(SimpleNamespace(marker_tp=2,marker_fp=1,marker_fn=0))==Fraction(4,5)


def test_oracle_and_scope(comparison):
    f,s,_,_=comparison; fronts,oracles,stats=ana.analyze(f,s)
    assert (len(fronts),len(oracles),len(stats))==(12,20,4)
    assert set(fronts[fronts.scope.eq('research')].policy_id)=={'WS-007','LC-000','BO-000','AR-000','AR-012'}
    assert 'BO-002' in set(fronts[fronts.scope.eq('all_including_sensitivity')].policy_id)
    a=stats[stats.scope.eq('research')].set_index('objective')
    assert a.loc['count','mae']==.5 and a.loc['f1','fn']==0
    assert a.loc['f1','marker_f1_micro']==pytest.approx(444/453)


def test_oracle_tie_determinism(comparison):
    f=comparison[0];a=ana.oracle_rows(f);b=ana.oracle_rows(f.sample(frac=1,random_state=31426))
    pd.testing.assert_frame_equal(a,b)


def test_persisted_analysis_regression(comparison):
    f,s=ana.verify_comparison(OUTPUT)
    for name,t in zip(('pareto','oracle','oracle_summary'),ana.analyze(f,s)):
        actual=cmp.read_csv(OUTPUT/f'targeted_analysis_{name}.csv')
        expected=pd.read_csv(StringIO(t.to_csv(index=False,float_format='%.6f')),keep_default_na=False)
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_exact=True)

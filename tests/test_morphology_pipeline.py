"""Commit 09: synthetic masks and frozen development CSV regression tests."""
from pathlib import Path
from collections import Counter
import math
import numpy as np
import pandas as pd
import pytest
from src import morphology as m, object_geometry as o, geometry_filtering as g
from src import morphology_geometry_experiment as e, morphology_geometry_analysis as a

@pytest.mark.parametrize('spec',m.MORPHOLOGIES,ids=lambda s:s.experiment_id)
def test_morphology(spec):
    b=m.synthetic_mask(); original=b.copy(); out=m.apply_morphology(b,spec)
    assert out.shape==b.shape and out.dtype==bool and not np.shares_memory(b,out)
    np.testing.assert_array_equal(b,original)
    assert not m.apply_morphology(np.zeros((16,16),bool),spec).any()
    if spec.method in ('erosion','opening'): assert np.all(out<=b)
    if spec.method in ('dilation','closing','hole_filling'): assert np.all(out>=b)
    if spec.method=='identity': np.testing.assert_array_equal(out,b)

@pytest.mark.parametrize('r',[1,2,4])
def test_disk_and_idempotence(r):
    y,x=np.ogrid[-r:r+1,-r:r+1]
    np.testing.assert_array_equal(m.disk_kernel(r),x*x+y*y<=r*r)
    b=np.pad(m.synthetic_mask(),16)
    for op in (m.opening,m.closing):
        out=op(b,r); np.testing.assert_array_equal(op(out,r),out)

@pytest.mark.parametrize('r',[0,-1,1.5,True])
def test_invalid_radius(r):
    with pytest.raises(ValueError): m.disk_kernel(r)

@pytest.mark.parametrize('b',[np.zeros((2,2),np.uint8),np.zeros((0,2),bool),np.zeros(2,bool)])
def test_invalid_mask(b):
    with pytest.raises(ValueError): m.opening(b,1)
    with pytest.raises(ValueError): o.measure_components(b)

def test_connectivity_holes_and_border():
    b=np.ones((5,5),bool); b[0,0]=b[1,1]=b[2,2]=False
    assert m.fill_holes(b,8)[2,2] and not m.fill_holes(b,4)[2,2]
    b=np.zeros((32,32),bool); b[:10,5:20]=True
    assert np.all(b<=m.closing(b,4))
    assert m.component_count(np.eye(2,dtype=bool),4)==2
    assert m.component_count(np.eye(2,dtype=bool),8)==1
    with pytest.raises(ValueError): m.fill_holes(b,6)

def test_known_geometry():
    b=np.zeros((20,20),bool); b[2:6,3:8]=True
    labels,t=o.measure_components(b); p=t.iloc[0]
    assert tuple(t.columns)==o.GEOMETRY_COLUMNS
    assert p.area_px==20 and p.centroid_y==3.5 and p.centroid_x==5
    assert p.equivalent_radius_px==pytest.approx(math.sqrt(20/math.pi))
    assert p.solidity==pytest.approx(1) and p.extent==pytest.approx(1)
    np.testing.assert_array_equal(labels>0,b)

def test_robust_scale():
    b=o.synthetic_scale_mask(); original=b.copy(); _,t=o.measure_components(b)
    s=o.estimate_object_scale(b); assert s.status=='ok' and s.support_count==6
    assert s.area_px==pytest.approx(709)
    assert not t.loc[t.label.isin(s.anchor_labels),'border_touching'].any()
    s2=o.estimate_object_scale(np.repeat(np.repeat(b,2,0),2,1))
    assert s2.radius_px==pytest.approx(2*s.radius_px)
    p=o.propose_parameters(s)
    assert p.radii_px==(1,2,3) and p.minimum_area_px==107 and p.large_object_review_area_px==2127
    np.testing.assert_array_equal(b,original)

@pytest.mark.parametrize('kind',['empty','single','ambiguous'])
def test_scale_abstention(kind):
    b=np.zeros((256,256),bool)
    if kind=='single': b[5:15,5:15]=True
    elif kind=='ambiguous':
        y,x=np.ogrid[:256,:256]
        for cy,cx in [(25,25),(25,65),(25,105),(65,25),(65,65),(65,105)]: b|=(y-cy)**2+(x-cx)**2<=8**2
        for cy,cx in [(160,40),(160,105),(160,170)]: b|=(y-cy)**2+(x-cx)**2<=16**2
    s=o.estimate_object_scale(b)
    assert s.status==('ambiguous' if kind=='ambiguous' else 'unavailable')
    assert o.propose_parameters(s) is None

@pytest.mark.parametrize('policy',g.POLICIES,ids=lambda p:p.experiment_id)
def test_geometry_filter(policy):
    b=o.synthetic_scale_mask(); b[0,0]=True; original=b.copy()
    labels,t=o.measure_components(b); out,audit,meta=g.filter_components(b,policy)
    assert out is not None and meta['geometry_status']=='applied' and out[0,0]
    assert not np.any(out & ~b)
    assert not audit.loc[audit.removed,['border_touching','scale_anchor','large_review']].any().any()
    for label in t.label:
        pixels=out[labels==label]; assert pixels.all() or not pixels.any()
    assert meta['removed_pixels']==int((b & ~out).sum())
    assert m.component_count(out)==len(t)-meta['removed_components']
    if policy.experiment_id in ('GF-001','GF-002','GF-003','GF-004','GF-005'): assert meta['removed_components']==6
    if policy.experiment_id=='GF-000': np.testing.assert_array_equal(out,b)
    np.testing.assert_array_equal(b,original)

@pytest.mark.parametrize('policy',g.POLICIES,ids=lambda p:p.experiment_id)
def test_empty_geometry(policy):
    b=np.zeros((20,20),bool); out,_,meta=g.filter_components(b,policy)
    if policy.area_fraction is not None: assert out is None and meta['geometry_status']=='abstained'
    else: np.testing.assert_array_equal(out,b)

def unpack(bits,shape):
    return np.unpackbits(np.frombuffer(bits,dtype=np.uint8),count=math.prod(shape)).reshape(shape).astype(bool)

def test_registry():
    assert len(e.CONFIGS)==len(set(e.CONFIGS))==366
    assert set(e.CONFIGS)==set(a.CONFIGS)
    assert Counter(x[0] for x in e.CONFIGS)=={'NONE':1,'M_ONLY':21,'G_ONLY':8,'MG':168,'GM':168}

@pytest.mark.parametrize('order',['MG','GM'])
def test_stage_local_scale(order):
    b=o.synthetic_scale_mask(); original=b.copy(); mid,gid='MO-003','GF-005'
    info,key=e.predict(b,[(order,mid,gid)])[0]; s=o.estimate_object_scale(b)
    if order=='MG':
        first=e.morph(b,mid,s); new=o.estimate_object_scale(first.mask)
        final=e.geom(first.mask,gid,o.measure_components(first.mask),new); prefix='geometry'
    else:
        first=e.geom(b,gid,o.measure_components(b),s); new=o.estimate_object_scale(first.mask)
        final=e.morph(first.mask,mid,new); prefix='morphology'
    assert info[prefix+'_scale_area_px']==pytest.approx(new.area_px)
    assert info[prefix+'_input_components']==new.component_count
    assert info['pipeline_status']=='applied'
    np.testing.assert_array_equal(unpack(key,b.shape),final.mask)
    np.testing.assert_array_equal(b,original)

@pytest.mark.parametrize('config,stage',[(('MG','MA-001','GF-001'),'geometry_status'),(('GM','MO-001','GF-002'),'morphology_status')])
def test_abstention_no_fallback(config,stage):
    info,key=e.predict(np.zeros((32,32),bool),[config])[0]
    assert key is None and info['pipeline_status']=='abstained' and info[stage]=='not_run'
    assert 'added_pixels' not in info

def test_identity_deduplication():
    b=np.zeros((17,19),bool)
    r=e.predict(b,[('NONE','MO-000','GF-000'),('M_ONLY','MO-001','GF-000'),('G_ONLY','MO-000','GF-001')])
    assert all(i['pipeline_status']=='applied' for i,k in r)
    assert r[0][1] is r[1][1] is r[2][1]
    np.testing.assert_array_equal(unpack(r[0][1],b.shape),b)

@pytest.fixture(scope='module')
def csv_input():
    root=Path(__file__).resolve().parents[1]/'outputs'
    return pd.read_csv(root/'morphology_geometry_results.csv',dtype={'sequence':str}),pd.read_csv(root/'morphology_geometry_summary.csv')

@pytest.fixture(scope='module')
def analysis(csv_input): return a.analyze(*csv_input)

def test_analysis_regression(analysis):
    tables,full=analysis
    assert len(full)==1436 and len(tables['pareto'])==55
    assert len(tables['paired'])==6636 and len(tables['ablation'])==20
    assert len(tables['order_wins'])==20 and tables['abstentions'].records.sum()==84
    p=tables['pareto'].iloc[0]
    assert p.marker_f1_micro==pytest.approx(426/442)
    assert (p.total_marker_tp,p.total_marker_fp,p.total_marker_fn)==(213,7,9)
    assert tables['oracle'].count_oracle_mae.mean()==0
    assert tables['oracle'].f1_oracle.mean()==pytest.approx(.964186,abs=1e-6)
    assert tables['oracle'].f1_oracle.mean()==pytest.approx(full.marker_f1_macro.max(),abs=1e-6)
    w=tables['order_wins'].query("scope=='jointly_applied' and pilot_id=='ALL' and metric=='exact_f1'").iloc[0]
    assert (w.MG,w.GM,w.TIE)==(1709,248,4679)

@pytest.mark.parametrize('mutation,message',[('duplicate','Duplicate keys'),('validation','Non-development'),('bad_tp',r'TP\+FP mismatch'),('abstention','Abstained rows contain scores'),('summary','Summary mismatch')])
def test_analysis_rejects_corruption(csv_input,mutation,message):
    r,s=(x.copy(deep=True) for x in csv_input)
    if mutation=='duplicate': r.iloc[1]=r.iloc[0]
    elif mutation=='validation': r.loc[0,'data_group']='validation'
    elif mutation=='bad_tp': r.loc[r.pipeline_status.eq('applied').idxmax(),'marker_tp']+=1
    elif mutation=='abstention': r.loc[r.pipeline_status.eq('abstained').idxmax(),'marker_tp']=0
    elif mutation=='summary': s.loc[s.mae.notna().idxmax(),'mae']+=1
    with pytest.raises(ValueError,match=message): a.validate(r,s)

def test_pareto_ties():
    t=pd.DataFrame([('a',1,2,3,.9),('b',1,2,3,.9),('c',2,3,4,.8),('d',.5,4,2,.88)],columns=['pilot_id','mae','total_marker_fp','total_marker_fn','marker_f1_micro'])
    for c in a.KEY[1:]: t[c]='x'
    assert set(a.pareto(t).pilot_id)=={'a','b','d'}

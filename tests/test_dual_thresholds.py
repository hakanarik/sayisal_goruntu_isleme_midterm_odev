"""Commit 08: unit and CSV regression tests; never opens image or GT files."""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from src import thresholds as th
from src import threshold_visualization as vis
from src import threshold_mask_experiment as exp
from src import weak_cell_recovery as wr
from src import dual_threshold_grid as grid
from src import dual_threshold_recovery_grid as rg
from src import dual_threshold_analysis as ana

OUTPUTS = Path(__file__).resolve().parents[1] / 'outputs'


@pytest.fixture(scope='module')
def tables():
    names = ('dual_threshold_grid_results', 'dual_threshold_grid_summary',
             'dual_recovery_grid_results', 'dual_recovery_grid_summary',
             'dual_recovery_grid_registry', 'dual_recovery_grid_candidates',
             'dual_analysis_summary', 'dual_analysis_pareto', 'dual_analysis_oracle',
             'dual_analysis_oracle_summary', 'dual_analysis_recovery_policies',
             'filter_order_registry', 'threshold_diagnostics', 'threshold_mask_results',
             'threshold_mask_summary', 'weak_recovery_results', 'weak_recovery_summary')
    # Missing committed experiment artifacts are failures, not skipped tests.
    return {n: pd.read_csv(OUTPUTS / f'{n}.csv', dtype={'sequence': str}) for n in names}


@pytest.mark.parametrize('spec', th.THRESHOLDS, ids=lambda s:s.experiment_id)
def test_threshold_pair_and_partition(spec):
    image = th.synthetic_image()
    original = image.copy()
    pair = th.estimate_thresholds(image, spec)
    m = th.build_masks(image, pair)
    assert 0 <= pair.low <= pair.high <= 255
    assert pair.status == 'ok'
    assert (pair.low == pair.high) == (spec.experiment_id == 'TH-000')
    assert np.all(m.background.astype(int) + m.weak + m.strong == 1)
    assert np.all(m.high_mask <= m.hysteresis)
    assert np.all(m.hysteresis <= m.low_mask)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize('value', [0, 50, 255])
def test_constant_image(value):
    image = np.full((12, 12), value, np.uint8)
    for spec in th.THRESHOLDS:
        pair = th.estimate_thresholds(image, spec)
        assert pair.status == 'constant'
        assert pair.low == pair.high == value
        assert not th.build_masks(image, pair).hysteresis.any()


@pytest.mark.parametrize('bad', [np.zeros((0, 2), np.uint8), np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), float)])
def test_invalid_image(bad):
    with pytest.raises(ValueError):
        th.estimate_thresholds(bad, th.THRESHOLDS[0])


@pytest.mark.parametrize('pair', [th.ThresholdPair(-1, 10), th.ThresholdPair(20, 10), th.ThresholdPair(10, 256), th.ThresholdPair(float('nan'), 10)])
def test_invalid_threshold_bounds(pair):
    with pytest.raises(ValueError):
        th.build_masks(th.synthetic_image(), pair)


def test_strict_threshold_boundaries():
    im = np.array([[9, 10, 11, 79, 80, 81]], np.uint8)
    m = th.build_masks(im, th.ThresholdPair(10, 80))
    assert m.background.tolist() == [[True, True, False, False, False, False]]
    assert m.weak.tolist() == [[False, False, True, True, True, False]]
    assert m.strong.tolist() == [[False, False, False, False, False, True]]


def test_hysteresis_weak_halo_and_isolated_object():
    m = th.build_masks(th.synthetic_image(), th.ThresholdPair(10, 80))
    assert m.hysteresis[18,18] and m.hysteresis[30,30]
    assert m.low_mask[80,80] and not m.hysteresis[80,80]


def test_connectivity():
    im = np.array([[100,0],[0,30]], np.uint8)
    pair = th.ThresholdPair(10,50)
    assert th.build_masks(im,pair,8).hysteresis[1,1]
    assert not th.build_masks(im,pair,4).hysteresis[1,1]
    with pytest.raises(ValueError): th.build_masks(im,pair,6)


def test_two_level_fallback():
    im = np.zeros((16,16),np.uint8); im[4:8,4:8] = 100
    for spec in th.THRESHOLDS:
        pair = th.estimate_thresholds(im,spec)
        m = th.build_masks(im,pair)
        assert m.high_mask[5,5] and not m.low_mask[0,0]
        if spec.experiment_id == 'TH-001': assert pair.status == 'fallback'


def test_unknown_threshold_spec():
    with pytest.raises(ValueError): th.estimate_thresholds(th.synthetic_image(),th.ThresholdSpec('UNKNOWN','unknown'))


def test_histogram_partition_matches_mask():
    im = th.synthetic_image(); p = th.ThresholdPair(10,80)
    d = vis.describe_thresholds(im,p); m = th.build_masks(im,p)
    for label in ('background','weak','strong'):
        assert d[label+'_pixels'] == getattr(m,label).sum()
    assert d['background_pct'] + d['weak_pct'] + d['strong_pct'] == pytest.approx(100)


def test_diagnostic_registry_and_data_guard(tables):
    saved = tables['threshold_diagnostics']; frames=sorted(ana.FRAMES)
    # The validator receives unrounded in-memory diagnostics in production.
    # Reconstruct those percentages from exact counts and independently check
    # the six-decimal CSV serialization before passing them to the validator.
    d = saved.copy()
    for label in ('background', 'weak', 'strong'):
        col = label + '_pct'
        d[col] = 100 * d[label + '_pixels'] / (1024 * 1024)
        np.testing.assert_allclose(saved[col], d[col], rtol=0, atol=5.1e-7)
    d['low_mask_pct'] = d.weak_pct + d.strong_pct
    np.testing.assert_allclose(saved.low_mask_pct, d.low_mask_pct, rtol=0, atol=5.1e-7)
    vis.validate_results(d,frames)
    with pytest.raises(ValueError): vis.validate_results(pd.concat([d,d.iloc[:1]]),frames)
    bad=d.copy(); bad.loc[0,'data_group']='test'
    with pytest.raises(PermissionError): vis.validate_results(bad,frames)


def test_marker_matching_perfect():
    ref=np.zeros((12,12),np.uint16); ref[1:4,1:4]=7; ref[7:10,7:10]=31
    m=exp.evaluate_mask(ref>0,ref)
    assert (m['marker_tp'],m['marker_fp'],m['marker_fn'])==(2,0,0)
    assert m['marker_f1']==1


def test_marker_matching_merge():
    ref=np.zeros((12,12),np.uint16); ref[1:4,1:4]=7; ref[7:10,7:10]=31
    m=exp.evaluate_mask(np.ones(ref.shape,bool),ref)
    assert (m['marker_tp'],m['marker_fp'],m['marker_fn'])==(1,0,1)
    assert m['components_overlapping_multiple_refs']==1


def test_marker_matching_exact_half_is_not_match():
    ref=np.zeros((6,6),np.uint16); ref[1:3,1:3]=4
    mask=np.zeros_like(ref,bool); mask[1,1:3]=True
    m=exp.evaluate_mask(mask,ref)
    assert (m['marker_tp'],m['marker_fp'],m['marker_fn'])==(0,1,1)
    mask[2,1]=True
    assert exp.evaluate_mask(mask,ref)['marker_tp']==1


def test_marker_matching_fragmentation():
    ref=np.zeros((7,7),np.uint16); ref[1:6,1:6]=9
    mask=np.zeros_like(ref,bool); mask[1:3,1:6]=True; mask[4:6,1:6]=True
    m=exp.evaluate_mask(mask,ref)
    assert m['multiple_overlap_references']==1 and m['marker_tp']==0
    assert m['mean_reference_coverage_pct']==pytest.approx(80)


def test_marker_matching_empty():
    ref=np.zeros((8,8),np.uint16); m=exp.evaluate_mask(ref>0,ref)
    assert m['marker_tp']==m['marker_fp']==m['marker_fn']==m['marker_f1']==0


@pytest.mark.parametrize('case',['shape','mask_dtype','ref_dtype','negative'])
def test_marker_invalid_input(case):
    mask=np.zeros((8,8),bool); ref=np.zeros((8,8),np.int16)
    if case=='shape': ref=ref[:4]
    if case=='mask_dtype': mask=mask.astype(np.uint8)
    if case=='ref_dtype': ref=ref.astype(float)
    if case=='negative': ref[0,0]=-1
    with pytest.raises(ValueError): exp.evaluate_mask(mask,ref)


@pytest.fixture
def recovery_image():
    im=np.zeros((128,128),np.uint8)
    for y,x in [(10,10),(10,50),(50,10)]: im[y:y+12,x:x+12]=150
    im[70:82,70:82]=35; im[100,100]=35
    return im


def test_recovery_adds_weak_object_not_noise(recovery_image):
    im=recovery_image; before=im.copy(); masks=th.build_masks(im,th.ThresholdPair(10,80))
    out,audit,meta=wr.recover(im,masks)
    assert meta['scale_status']=='ok' and meta['area_scale_px']==144
    assert len(audit)==1
    for policy in wr.POLICIES[1:]:
        assert out[policy][75,75] and not out[policy][100,100]
        assert np.all(out[policy] <= masks.low_mask)
        assert np.all(masks.hysteresis <= out[policy])
    np.testing.assert_array_equal(out['WR-000'],masks.hysteresis)
    np.testing.assert_array_equal(im,before)


def test_recovery_no_scale_no_addition():
    im=th.synthetic_image(); m=th.build_masks(im,th.ThresholdPair(10,80))
    out,audit,meta=wr.recover(im,m)
    assert meta['scale_status']=='insufficient_components' and not audit
    for mask in out.values(): np.testing.assert_array_equal(mask,m.hysteresis)


def test_recovery_shape_and_contrast_policies(recovery_image):
    im=recovery_image.copy()
    # Create an area-eligible sparse diagonal structure, and a weak object
    # in a region with no raw contrast (mask obtained from a different image).
    processed=im.copy(); idx=np.arange(24); processed[90+idx,40+idx]=35
    processed[90:102,90:102]=35
    masks=th.build_masks(processed,th.ThresholdPair(10,80))
    out,audit,_=wr.recover(im,masks)
    assert np.all(out['WR-003'] <= out['WR-002']) and np.all(out['WR-002'] <= out['WR-001'])
    assert out['WR-001'][95,95] and not out['WR-003'][95,95]
    assert out['WR-001'][95,45] and not out['WR-002'][95,45]


def test_recovery_invalid_mask(recovery_image):
    m=th.build_masks(recovery_image,th.ThresholdPair(10,80))
    broken=SimpleNamespace(low_mask=m.low_mask,high_mask=m.high_mask,hysteresis=np.zeros_like(m.hysteresis))
    with pytest.raises(ValueError): wr.recover(recovery_image,broken)


def test_grid_registry(tables):
    reg=tables['filter_order_registry']; result=grid.validate_registry(reg)
    assert len(result)==388
    assert result.experiment_id.is_monotonic_increasing
    with pytest.raises(ValueError): grid.validate_registry(reg.iloc[:-1])
    with pytest.raises(ValueError): grid.validate_registry(pd.concat([reg.iloc[:-1],reg.iloc[:1]]))


@pytest.mark.parametrize('order,tid,fid,expected',[('FT','TR-007','FL-003',('FL-003','TR-007')),('TF','TR-007','FL-003',('TR-007','FL-003')),('CONTROL','TR-007','FL-000',('TR-007',))])
def test_operation_order(order,tid,fid,expected):
    row=SimpleNamespace(transformation_id=tid,filter_id=fid,order=order)
    assert grid.operations(row)==expected


def test_prepare_identity_polarity_and_cache(monkeypatch):
    calls=[]
    def fake(image,spec):
        calls.append(spec.operations)
        return 255-image if spec.operations==('TR-001',) else image.copy()
    monkeypatch.setattr(grid,'preprocess',fake)
    im=th.synthetic_image(); cache={}
    row=SimpleNamespace(transformation_id='TR-001',filter_id='FL-003',order='TF')
    np.testing.assert_array_equal(grid.prepare(im,row,cache),im)
    np.testing.assert_array_equal(grid.prepare(im,row,cache),im)
    assert calls.count(('TR-001',))==1 and calls.count(('FL-003',))==2
    identity=SimpleNamespace(transformation_id='TR-000',filter_id='FL-000',order='CONTROL')
    np.testing.assert_array_equal(grid.prepare(im,identity,cache),im)


def test_grid_opencv_control_and_packed_masks():
    im=th.synthetic_image(); records=grid.predict_pipeline(im)
    assert len(records)==9
    t,mask=cv2.threshold(im,0,255,cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    meta,bits=records[0]
    assert meta['threshold_id']=='TH-000' and meta['low']==meta['high']==t
    np.testing.assert_array_equal(np.unpackbits(bits,count=im.size).reshape(im.shape)>0,mask>0)
    for spec,(meta,bits) in zip(th.THRESHOLDS[1:],records[1:]):
        pair=th.estimate_thresholds(im,spec)
        expected=th.build_masks(im,pair).hysteresis
        np.testing.assert_array_equal(np.unpackbits(bits,count=im.size).reshape(im.shape)>0,expected)


def test_grid_rejects_control_mismatch():
    old={f:1 for f in grid.CONTROL_FIELDS}; old['mean_reference_coverage_pct']=50.
    row=old | dict(frame=11,preprocessing_id='P',threshold_id='TH-000')
    grid.compare_control(row,old)
    with pytest.raises(ValueError): grid.compare_control(row | {'predicted_count':2},old)
    with pytest.raises(ValueError): grid.compare_control(row | {'mean_reference_coverage_pct':51.},old)


def test_grid_csv_validation(tables):
    r=tables['dual_threshold_grid_results']; s=tables['dual_threshold_grid_summary']; reg=tables['filter_order_registry']
    rg.validate_grid(r,s,reg)
    bad=r.copy(); bad.loc[0,'data_group']='test'
    with pytest.raises(ValueError): rg.validate_grid(bad,s,reg)


def test_recovery_candidate_selection_reproducible(tables):
    s=tables['dual_threshold_grid_summary']; selected=rg.select_candidates(s)
    again=rg.select_candidates(s.sample(frac=1,random_state=42))
    assert len(selected)==34
    pd.testing.assert_frame_equal(selected,again)
    keys=['preprocessing_id','threshold_id']
    assert set(selected[keys].itertuples(index=False,name=None))==set(tables['dual_recovery_grid_registry'][keys].itertuples(index=False,name=None))
    with pytest.raises(ValueError): rg.select_candidates(s.iloc[:-1])


def test_recovery_csv_cross_validation(tables):
    g=tables['dual_threshold_grid_results']; r=tables['dual_recovery_grid_results']; reg=tables['dual_recovery_grid_registry']; c=tables['dual_recovery_grid_candidates']
    ana.validate_recovery(g,r,reg,c)
    bad=c.copy(); bad.loc[0,'sequence']='02'
    with pytest.raises(ValueError): ana.validate_recovery(g,r,reg,bad)


@pytest.mark.parametrize('name,n',[('dual_threshold_grid_results',34920),('dual_recovery_grid_results',1360)])
def test_analysis_rows(tables,name,n):
    r=tables[name]; ana.validate_rows(r,n)
    bad=r.copy(); bad.loc[0,'marker_tp']+=1
    with pytest.raises(ValueError): ana.validate_rows(bad,n)


def test_analysis_summary_regression(tables):
    for prefix in ('dual_threshold_grid','dual_recovery_grid'):
        ana.validate_summary(tables[prefix+'_results'],tables[prefix+'_summary'])
    s=tables['dual_recovery_grid_summary'].copy(); s.loc[0,'mae']+=1
    with pytest.raises(AssertionError): ana.validate_summary(tables['dual_recovery_grid_results'],s)


def test_pareto_dominance_and_ties():
    s=pd.DataFrame({'preprocessing_id':['A','B','C','D'],'threshold_id':['T']*4,'mask_policy':['W']*4,'mae':[1,2,1,3], 'total_marker_fp':[2,3,2,0], 'total_marker_fn':[2,3,2,5], 'marker_f1_micro':[.9,.8,.9,.5]})
    assert set(ana.pareto(s).preprocessing_id)=={'A','C','D'}


@pytest.fixture(scope='module')
def union(tables):
    r=tables['dual_recovery_grid_results']; return pd.concat([tables['dual_threshold_grid_results'],r[r.mask_policy.ne('WR-000')]],ignore_index=True)


def test_combined_summary_and_pareto(tables,union):
    ana.validate_rows(union,35940)
    s=ana.summarize(union); p=ana.pareto(s)
    assert len(s)==3594 and len(p)==44
    for actual,expected in [(s,tables['dual_analysis_summary']),(p,tables['dual_analysis_pareto'])]:
        pd.testing.assert_frame_equal(actual.reset_index(drop=True),expected.reset_index(drop=True),check_dtype=False,rtol=0,atol=1.1e-6)


def test_combined_oracle_and_tie_break(tables,union):
    o=ana.oracle(union); again=ana.oracle(union.sample(frac=1,random_state=123))
    pd.testing.assert_frame_equal(o,again)
    pd.testing.assert_frame_equal(o,tables['dual_analysis_oracle'],check_dtype=False,rtol=0,atol=1.1e-6)
    assert o.count_oracle_error.mean()==0
    assert o.f1_oracle_value.mean()==pytest.approx(.950597,abs=1.1e-6)


def test_policy_analysis(tables):
    p=ana.policy_comparison(tables['dual_recovery_grid_summary'])
    pd.testing.assert_frame_equal(p,tables['dual_analysis_recovery_policies'],check_dtype=False,rtol=0,atol=1.1e-6)
    assert (p[['improved','unchanged','worsened']].sum(axis=1)==34).all()


def test_oracle_summary(tables,union):
    expected=tables['dual_analysis_oracle_summary'].set_index('scope')
    for scope,r in [('hysteresis_grid',tables['dual_threshold_grid_results']),('recovery_grid',tables['dual_recovery_grid_results']),('combined_unique',union)]:
        s=ana.summarize(r); o=ana.oracle(r); row=expected.loc[scope]
        assert row.configurations==len(s) and row.evaluations==len(r)
        for name,value in [('best_fixed_mae',s.mae.min()),('best_fixed_f1_micro',s.marker_f1_micro.max()),('best_fixed_f1_macro',s.marker_f1_macro.max()),('count_oracle_mae',o.count_oracle_error.mean()),('f1_oracle_macro',o.f1_oracle_value.mean())]:
            assert row[name]==pytest.approx(value,abs=1.1e-6)


def test_original_threshold_mask_summary(tables):
    r=tables['threshold_mask_results']; s=tables['threshold_mask_summary']
    ana.validate_rows(r,1350); ana.validate_summary(r,s)
    keys=['frame','preprocessing_id','threshold_id']
    control=r[r.threshold_id.eq('TH-000')]
    for _,g in control.groupby(keys):
        assert len(g)==3
        assert g[['low','high','predicted_count','foreground_pixels','marker_tp','marker_fp','marker_fn']].nunique().eq(1).all()


def test_prior_recovery_controls(tables):
    old=tables['weak_recovery_results'].copy()
    ana.validate_rows(old,240)
    ana.validate_summary(old,tables['weak_recovery_summary'])
    old.preprocessing_id=old.preprocessing_id.map(exp.CONTROL_IDS)
    keys=['frame','preprocessing_id','threshold_id','mask_policy']
    current=tables['dual_recovery_grid_results'].set_index(keys)
    old=old.set_index(keys)
    cols=['predicted_count','foreground_pixels','marker_tp','marker_fp','marker_fn','added_components','delta_tp','delta_fp','low','high','mean_reference_coverage_pct']
    np.testing.assert_allclose(current.loc[old.index,cols],old[cols],rtol=0,atol=1.1e-6)


def test_analysis_blocks_validation_data(tables):
    r=tables['dual_recovery_grid_results'].copy(); r.loc[0,'data_group']='validation'
    with pytest.raises(ValueError,match='Non-development'): ana.validate_rows(r,1360)

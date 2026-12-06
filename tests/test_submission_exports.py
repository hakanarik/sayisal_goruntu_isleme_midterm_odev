"""Commit 15 regression checks: synthetic images and existing CSV evidence only.

No original dataset or reference image reads; no new validation/test predictions.
Local integration tests require the full Git repository and the exported files.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src import supplementary_method_experiments as sup
from src import export_experiments as exp
from src import export_validation_results as val

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
EXP_HASH = '071be864b8ee3dc428ed52ece89027feb2746754b74603eccb97b09d404db446'
VAL_HASH = '05a08c95f4693d1842bdc299690bb07cf82fa98f461b6728035d104e530df452'
SUP_HASHES = {sup.RESULTS: '661127aa8693db47c8e0d53bf056e59d4fce5584a701514c183f28c51872c40d',
              sup.SUMMARY: '2af534c3a428447034617e959e1ae6959f1ff4ecf55be1d145e993dad3d0f7b7'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize('value', [0, 1, 42, 128, 255])
def test_sharpen_constant(value):
    raw = np.full((5, 5), value, np.uint8)
    assert np.array_equal(sup.sharpen(raw), raw)


def test_sharpen_signed_clipping_and_input_unchanged():
    raw = np.zeros((5, 5), np.uint8)
    raw[2, 2] = 100
    before = raw.copy()
    result = sup.sharpen(raw)
    assert result.dtype == np.uint8 and result[2, 2] == 255
    assert np.count_nonzero(result) == 1
    assert np.array_equal(raw, before)


@pytest.mark.parametrize('threshold', [16, 32, 64, 128])
def test_fixed_strict_threshold_and_diagonal_connectivity(threshold):
    raw = np.array([[threshold+1, threshold], [threshold-1, threshold+1]], np.uint8)
    labels = sup.fixed_labels(raw, threshold)
    assert labels.dtype == np.int32 and labels.max() == 1
    assert np.array_equal(labels > 0, raw > threshold)


@pytest.mark.parametrize('threshold', [-1, 256, 32.0, True, '32'])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        sup.fixed_labels(np.ones((2, 2), np.uint8), threshold)


@pytest.mark.parametrize('raw', [np.zeros((2,2),np.float32), np.zeros((2,2,3),np.uint8), np.zeros((0,2),np.uint8)])
def test_invalid_image(raw):
    with pytest.raises(ValueError):
        sup.sharpen(raw)


def test_fixed_extreme_thresholds():
    raw = np.array([[0, 1, 255]], np.uint8)
    assert np.array_equal(sup.fixed_labels(raw,0)>0, raw>0)
    assert not sup.fixed_labels(raw,255).any()


def fake_otsu(raw):
    labels = sup.fixed_labels(raw, 32)
    return labels, int(labels.max()), 32


@pytest.mark.parametrize('method', sup.METHODS)
def test_synthetic_timed_method(method):
    raw = np.array([[0,32,255],[32,0,64],[16,255,0]], np.uint8)
    before = raw.copy()
    processed, labels, count, threshold, elapsed = sup.timed_prediction(raw, method, fake_otsu)
    assert np.array_equal(raw, before)
    assert np.array_equal(labels>0, processed>threshold)
    assert count == len(np.unique(labels[labels>0])) and elapsed>0
    assert threshold == sup.FIXED.get(method,32)


def test_non_development_scope_rejected_before_reader():
    def forbidden(*args):
        pytest.fail('Unexpected dataset access')
    with pytest.raises(ValueError):
        sup.run_frames(ROOT, (21,), {}, {}, forbidden, forbidden)
    with pytest.raises(ValueError):
        sup.read_reference(21)
    with pytest.raises(ValueError):
        sup.read_development(ROOT,21,{})


@pytest.fixture(scope='module')
def supplementary_rows():
    return exp.read(OUT/sup.RESULTS)


def test_real_supplementary_evidence(supplementary_rows):
    for name, expected in SUP_HASHES.items():
        assert sha((OUT/name).read_bytes()) == expected
    assert len(supplementary_rows)==60
    assert {(int(r['frame']),r['experiment_id']) for r in supplementary_rows} == {(f,m) for f in sup.DEV for m in sup.METHODS}
    assert all(r['experiment_phase']==sup.PHASE and r['eligible_for_final_selection']=='False' for r in supplementary_rows)
    summary = {r['experiment_id']:r for r in exp.read(OUT/sup.SUMMARY)}
    for method in sup.METHODS:
        rows = [r for r in supplementary_rows if r['experiment_id']==method]
        computed = exp.aggregate(sup.RESULTS,rows,exp.DEV,'processing_time_ms')
        for k in ('reference_total','predicted_total','tp','fp','fn','mae','rmse','bias','marker_f1_micro','marker_f1_macro','mean_processing_ms'):
            assert float(computed[k]) == pytest.approx(float(summary[method][k]), abs=1e-9)
        assert computed['frames_scored']==10
    assert float(summary['BASELINE']['mae']) == 807.2
    assert float(summary['FT-004']['marker_f1_micro']) == 0


@pytest.mark.parametrize('case', ['missing','duplicate','scope','count','reference','timing'])
def test_aggregate_rejects_bad_records(supplementary_rows,case):
    rows=[dict(r) for r in supplementary_rows if r['experiment_id']=='FT-002']
    if case=='missing': rows.pop()
    elif case=='duplicate': rows.append(dict(rows[0]))
    elif case=='scope': rows[0]['data_group']='test'
    elif case=='count': rows[0]['predicted_count']='-1'
    elif case=='reference': rows[0]['reference_count']='999'
    elif case=='timing': rows[0]['processing_time_ms']='nan'
    with pytest.raises(ValueError):
        exp.aggregate('supplementary_method_results',rows,exp.DEV,'processing_time_ms')


def test_partial_abstention_excluded(supplementary_rows):
    rows=[dict(r) for r in supplementary_rows if r['experiment_id']=='FT-002']
    rows[0].update(pipeline_status='abstained',predicted_count='',reference_count='')
    out=exp.aggregate('synthetic_abstention',rows,exp.DEV,'processing_time_ms')
    assert out['frames_expected']==10 and out['frames_scored']==9
    assert out['frames_abstained']==1 and out['status']=='partial_abstention'


@pytest.mark.parametrize('value', ['nan','inf','-inf','1.5'])
def test_invalid_integer(value):
    with pytest.raises(ValueError): exp.integer(value)


def test_export_schema_missing_values_are_blank():
    rows=list(csv.DictReader(io.StringIO(exp.serialize([{'experiment_id':'synthetic'}]).decode())))
    assert len(rows)==1 and len(rows[0])==40
    assert rows[0]['mae']==rows[0]['mean_processing_ms']==''


@pytest.fixture(scope='module')
def validation_rows():
    return val.build(ROOT,verify_git=False)


def test_real_validation_export(validation_rows):
    assert [r['candidate_id'] for r in validation_rows]==['CP-004','CP-001','CP-003','CP-002']
    assert [r['selected'] for r in validation_rows]==[True,False,False,False]
    assert [float(r['mae']) for r in validation_rows]==[1,1.2,1.4,1.8]
    assert all(len(r)==44 and len(json.loads(r['frame_results_json']))==5 for r in validation_rows)
    assert sha(val.serialize(validation_rows))==VAL_HASH


def test_validation_export_invalid_rank(validation_rows):
    with pytest.raises(ValueError): val.serialize(list(reversed(validation_rows)))


def test_validation_persist(tmp_path,validation_rows):
    p=tmp_path/'validation_results.csv'; payload=val.serialize(validation_rows)
    assert val.persist(p,payload,True)=='not created (check-only)' and not p.exists()
    assert val.persist(p,payload)=='created'
    assert val.persist(p,payload)=='existing verified'
    p.write_bytes(b'conflict')
    with pytest.raises(ValueError): val.persist(p,payload)
    assert p.read_bytes()==b'conflict'


def test_validation_rejects_changed_final(tmp_path):
    (tmp_path/'candidate_registry.json').write_bytes((ROOT/'candidate_registry.json').read_bytes())
    (tmp_path/'final_pipeline.json').write_bytes(b'{}')
    with pytest.raises(ValueError,match='Frozen final pipeline changed'):
        val.build(tmp_path,verify_git=False)


def test_local_full_experiment_export():
    rows=exp.build(ROOT)
    assert len(rows)==5861 and sum(r['source_rows'] for r in rows)==57618
    assert Counter(r['status'] for r in rows)=={'complete':5823,'partial_abstention':28,'retrospective_only':10}
    assert sum(r['frames_abstained'] for r in rows)==84
    assert sum(r['eligible_for_final_selection'] for r in rows)==4
    assert all(not r['eligible_for_final_selection'] for r in rows if r['experiment_phase']==sup.PHASE or r['record_role']=='oracle_non_deployable')
    assert sha(exp.serialize(rows))==EXP_HASH
    assert (ROOT/'experiments.csv').read_bytes()==exp.serialize(rows)


def test_local_supplementary_gate():
    historical,inventory=sup.verify_inputs(ROOT)
    assert set(historical)==set(inventory)==set(sup.DEV)


def test_local_validation_gate():
    assert val.serialize(val.build(ROOT))==(ROOT/'validation_results.csv').read_bytes()


@pytest.mark.parametrize('module', [sup,exp,val])
def test_local_check_only_no_writes_or_dataset_access(module,monkeypatch):
    import sys
    def forbidden(*args,**kwargs): pytest.fail('Unexpected image or prediction access')
    monkeypatch.setattr(sup,'read_development',forbidden)
    monkeypatch.setattr(sup,'read_reference',forbidden)
    monkeypatch.setattr(sup,'run_frames',forbidden)
    from src import test_prediction_generation as gen
    monkeypatch.setattr(gen,'predict_method',forbidden)
    paths=[ROOT/'experiments.csv',ROOT/'validation_results.csv',OUT/sup.RESULTS,OUT/sup.SUMMARY]
    before=[(p.stat().st_mtime_ns,sha(p.read_bytes())) for p in paths]
    monkeypatch.setattr(sys,'argv',[module.__name__,'--check-only'])
    module.main()
    assert before==[(p.stat().st_mtime_ns,sha(p.read_bytes())) for p in paths]

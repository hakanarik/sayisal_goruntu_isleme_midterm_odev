"""Commit 13 regression tests. No prediction generation or dataset image reads.

Real committed artifacts and evaluation CSVs are read-only. Mutations target
copies or temporary directories; the Git integration tests require the repo.
"""
from __future__ import annotations

import copy
import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import independent_test_evaluation as ev
from src import independent_test_error_analysis as audit
from src import independent_test_temporal_analysis as temporal
from src import final_performance_comparison as comparison
from src.candidate_registry import read_rows
from src.candidate_development_replay import label_digest
from src.candidate_validation_predictions import raw_digest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
BUNDLE = OUT / ev.BUNDLE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def actual_details():
    return audit.check_evaluation(ROOT)


@pytest.fixture
def actual_wide():
    return read_rows(ROOT / ev.RESULTS)


@pytest.fixture
def tables():
    return comparison.checked_tables(OUT)


@pytest.fixture
def typed_details(actual_details):
    ints = {'frame', 'reference_count', 'predicted_count', 'marker_tp', 'marker_fp',
            'marker_fn', 'error', 'absolute_error', 'squared_error', 'elapsed_ns_total',
            'timing_runs', 'no_overlap_references'}
    floats = {'marker_f1', 'mean_reference_coverage_pct', 'mean_processing_ms'}
    return [{k: int(v) if k in ints else float(v) if k in floats else v
             for k, v in row.items()} for row in actual_details.values()]


def test_real_locked_bundle():
    rows, timings, _ = ev.checked_bundle(BUNDLE)
    assert len(rows) == 30 and len(timings) == 90
    assert digest(ROOT / ev.LOCKED) == ev.MANIFEST_SHA256
    assert (ROOT / ev.LOCKED).read_bytes() == (BUNDLE / 'manifest.csv').read_bytes()


@pytest.mark.parametrize('name', ['manifest.csv', ev.PROVENANCE])
def test_frozen_bundle_rejects_changed_bytes(tmp_path, name):
    shutil.copytree(BUNDLE, tmp_path / 'bundle')
    path = tmp_path / 'bundle' / name
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='Frozen test'):
        ev.checked_bundle(tmp_path / 'bundle')


def test_alias_creation_and_conflict(tmp_path):
    target = tmp_path / 'outputs' / ev.BUNDLE
    target.mkdir(parents=True)
    shutil.copyfile(BUNDLE / 'manifest.csv', target / 'manifest.csv')
    ev.create_locked_alias(tmp_path)
    alias = tmp_path / ev.LOCKED
    assert alias.read_bytes() == (target / 'manifest.csv').read_bytes()
    ev.create_locked_alias(tmp_path)
    alias.write_bytes(b'conflict')
    with pytest.raises(ValueError):
        ev.create_locked_alias(tmp_path)
    assert alias.read_bytes() == b'conflict'


@pytest.mark.parametrize('ref', ['HEAD', 'refs/remotes/origin/main'])
def test_access_gate_rejects_missing_ancestry(monkeypatch, tmp_path, ref):
    monkeypatch.setattr(ev, 'git', lambda *a: b'1d7f881\n')
    monkeypatch.setattr(ev.subprocess, 'run', lambda args, **kw: SimpleNamespace(returncode=int(args[-1] == ref)))
    monkeypatch.setattr(ev, 'checked_bundle', lambda *a: pytest.fail('bundle checked before ancestry gate'))
    with pytest.raises(ValueError, match='absent from'):
        ev.verify_access_gate(tmp_path)


def test_load_real_map():
    rows, _, _ = ev.checked_bundle(BUNDLE)
    row = next(r for r in rows if r['frame'] == '8' and r['method_id'] == ev.FINAL)
    labels = ev.load_labels(BUNDLE, row)
    assert labels.shape == ev.SHAPE and labels.dtype == np.int32
    assert label_digest(labels) == row['label_sha256']
    assert len(np.unique(labels[labels > 0])) == 23


@pytest.mark.parametrize('field,value', [('artifact','../bad.npz'), ('artifact_sha256','0'*64), ('label_sha256','0'*64)])
def test_load_map_rejects_tampering(field, value):
    row = read_rows(BUNDLE / 'manifest.csv')[0]
    row[field] = value
    with pytest.raises(ValueError):
        ev.load_labels(BUNDLE, row)


def synthetic_score():
    ref = np.zeros((8,8), np.int32); ref[1:3,1:3] = 7; ref[5:7,5:7] = 19
    labels = np.zeros_like(ref); labels[1:3,1:3] = 42; labels[0,7] = 81
    row = dict(frame='8', filename='t008.tif', method_id=ev.FINAL, predicted_count='2',
               foreground_pixels='5', fallbacks='', baseline_threshold='', raw_sha256='a'*64,
               label_sha256=label_digest(labels), artifact_sha256='b'*64)
    return row, labels, ref


def test_score_counts_and_timing():
    row, labels, ref = synthetic_score()
    s = ev.score(row, labels, ref, [1000000,2000000,3000000])
    assert (s['marker_tp'],s['marker_fp'],s['marker_fn']) == (1,1,1)
    assert s['error'] == 0 and s['marker_f1'] == .5
    assert s['matched_reference_ids'] == '7' and s['mean_processing_ms'] == 2


@pytest.mark.parametrize('elapsed', [[], [1,2], [1,2,0], [1,2,-1]])
def test_score_rejects_invalid_timings(elapsed):
    with pytest.raises(ValueError, match='timing'):
        ev.score(*synthetic_score(), elapsed)


@pytest.mark.parametrize('field,value', [('predicted_count','3'), ('foreground_pixels','6')])
def test_score_rejects_manifest_mismatch(field,value):
    row, labels, ref = synthetic_score(); row[field] = value
    with pytest.raises(ValueError, match='count/area'):
        ev.score(row,labels,ref,[1,2,3])


@pytest.mark.parametrize('bad', ['raw','map'])
def test_all_inputs_checked_before_reference(monkeypatch, bad):
    raw = np.zeros((4,4), np.uint8)
    rows = [dict(frame=str(f), method_id=m, raw_sha256=raw_digest(raw)) for f in ev.TEST for m in ev.METHODS]
    monkeypatch.setattr(ev,'SHAPE',raw.shape)
    def loader(f):
        return np.ones_like(raw) if bad=='raw' and f==ev.TEST[-1] else raw.copy()
    def labels(directory,row):
        if bad=='map' and int(row['frame'])==ev.TEST[-1]: raise ValueError('bad map')
        return np.zeros(raw.shape,np.int32)
    monkeypatch.setattr(ev,'load_labels',labels)
    with pytest.raises(ValueError):
        ev.evaluate_bundle(Path('.'),rows,[],loader,lambda f: pytest.fail('reference read before verification'))


def test_real_summary_and_wide(typed_details, actual_wide):
    b,p = ev.summarize(typed_details)
    assert (b['tp'],b['fp'],b['fn']) == (143,29089,278)
    assert (p['tp'],p['fp'],p['fn']) == (418,13,3)
    assert p['mae'] == pytest.approx(14/15) and p['rmse'] == pytest.approx((20/15)**.5)
    assert p['marker_f1_micro'] == pytest.approx(836/852)
    wide = ev.wide_results(typed_details)
    assert [r['frame'] for r in wide] == list(ev.TEST)
    assert [r['final_error'] for r in wide] == [int(r['final_error']) for r in actual_wide]


@pytest.mark.parametrize('bad', ['duplicate','missing','reference','count','timing'])
def test_summary_rejects_bad_records(typed_details,bad):
    rows=typed_details
    if bad=='duplicate': rows[-1]=copy.deepcopy(rows[0])
    elif bad=='missing': rows.pop()
    elif bad=='reference': rows[-1]['reference_label_sha256']='bad'
    elif bad=='count': rows[-1]['marker_tp']+=1
    else: rows[-1]['timing_runs']=2
    with pytest.raises(ValueError): ev.summarize(rows)


def test_evaluation_persist_conflict(tmp_path):
    (tmp_path/'outputs').mkdir()
    rows=[{'key':1}]
    ev.persist(tmp_path,rows,rows,rows)
    ev.persist(tmp_path,rows,rows,rows)
    path=tmp_path/'outputs'/ev.SUMMARY; path.write_bytes(b'bad')
    with pytest.raises(ValueError): ev.persist(tmp_path,rows,rows,rows)
    assert path.read_bytes()==b'bad'


def test_audit_no_overlap_and_noncontiguous_ids():
    _, labels, ref=synthetic_score()
    rows=audit.audit_instances(labels,ref,8)
    assert len(rows)==4
    assert {(r['side'],r['object_id'],r['status'],r['evidence']) for r in rows}=={
        ('reference',7,'TP','matched'),('prediction',42,'TP','matched'),
        ('reference',19,'FN','no_overlap'),('prediction',81,'FP','no_overlap')}
    fp=next(r for r in rows if r['status']=='FP')
    assert fp['border_touching'] and fp['area_px']==1


@pytest.mark.parametrize('covered,expected', [(0,'no_overlap'),(1,'insufficient_reference_overlap'),(2,'insufficient_reference_overlap'),(3,'matched'),(4,'matched')])
def test_strict_marker_threshold(covered,expected):
    ref=np.zeros((6,6),np.int32); ref[2,1:5]=17
    labels=np.zeros_like(ref); labels[2,1:1+covered]=3
    rows=audit.audit_instances(labels,ref,8)
    r=next(r for r in rows if r['side']=='reference')
    assert r['evidence']==expected and r['coverage_fraction']==covered/4
    assert r['status']==('TP' if covered>2 else 'FN')


def test_touching_instances_remain_separate():
    ref=np.zeros((8,8),np.int32); ref[2:4,2:4]=7; ref[2:4,4:6]=13
    labels=np.zeros_like(ref); labels[ref==7]=101; labels[ref==13]=205
    rows=audit.audit_instances(labels,ref,8)
    assert len(rows)==4 and all(r['status']=='TP' for r in rows)


def test_one_to_one_matching_conflict():
    ref=np.zeros((8,8),np.int32); ref[2:4,2:4]=7; ref[2:4,4:6]=13
    labels=np.where(ref>0,99,0).astype(np.int32)
    rows=audit.audit_instances(labels,ref,8)
    assert sum(r['status']=='FN' for r in rows)==1
    assert next(r for r in rows if r['status']=='FN')['evidence']=='eligible_but_unmatched'


def test_real_object_audit():
    objects=read_rows(OUT/audit.OBJECTS); errors=read_rows(OUT/audit.ERRORS)
    assert len(objects)==852 and len(errors)==16
    assert [r for r in objects if r['status']!='TP']==errors
    assert sum(r['status']=='FN' for r in errors)==3
    assert sum(r['status']=='FP' for r in errors)==13
    assert all(r['evidence']=='no_overlap' and r['overlap_pixels']=='0' for r in errors)
    assert len({(r['frame'],r['side'],r['object_id']) for r in objects})==852


def test_audit_persist_conflict(tmp_path):
    rows=[{'key':1}]; audit.persist(tmp_path,rows,rows); audit.persist(tmp_path,rows,rows)
    path=tmp_path/audit.ERRORS; path.write_bytes(b'bad')
    with pytest.raises(ValueError): audit.persist(tmp_path,rows,rows)
    assert path.read_bytes()==b'bad'


def test_temporal_actual_metrics(actual_wide,actual_details):
    tr,s=temporal.analyze(actual_wide,actual_details)
    assert len(tr)==24 and len(s)==8
    assert all(r['current_frame']-r['previous_frame']==1 for r in tr)
    assert all(r['delta_error']==r['delta_fp']-r['delta_fn'] for r in tr)
    b,p=s[-2:]; assert b['delta_mae']==53 and p['delta_mae']==pytest.approx(13/12)
    assert (p['exact_delta_count'],p['direction_match_count'],p['spurious_change_count'])==(4,8,4)
    worst=next(r for r in tr if r['method_id']==ev.FINAL and r['previous_frame']==72)
    assert (worst['reference_delta'],worst['predicted_delta'],worst['delta_error'])==(0,-3,-3)
    assert comparison.csv_bytes(tr)==(OUT/temporal.TRANSITIONS).read_bytes()
    assert comparison.csv_bytes(s)==(OUT/temporal.SUMMARY).read_bytes()


@pytest.mark.parametrize('bad',['missing','duplicate','scope','count','reference','detail_scope','detail_count','detail_missing'])
def test_temporal_rejects_bad_inputs(actual_wide,actual_details,bad):
    w,d=actual_wide,actual_details
    if bad=='missing': w.pop()
    elif bad=='duplicate': w[-1]=copy.deepcopy(w[0])
    elif bad=='scope': w[0]['sequence']='01'
    elif bad=='count': w[0]['final_predicted_count']='999'
    elif bad=='reference': w[0]['reference_label_sha256']='bad'
    elif bad=='detail_scope': d[8,ev.FINAL]['data_group']='validation'
    elif bad=='detail_count': d[8,ev.FINAL]['marker_fp']='999'
    else: d.pop((8,ev.FINAL))
    with pytest.raises(ValueError): temporal.analyze(w,d)


def test_temporal_persist_conflict(tmp_path, actual_wide, actual_details):
    tr,s=temporal.analyze(actual_wide,actual_details)
    (tmp_path/'outputs').mkdir(); path=tmp_path/'outputs'/temporal.SUMMARY; path.write_bytes(b'bad')
    with pytest.raises(ValueError): temporal.persist(tmp_path,tr,s,actual_wide)
    assert path.read_bytes()==b'bad'
    assert not (tmp_path/'outputs'/temporal.TRANSITIONS).exists()


def test_real_comparison_exact_csvs(tables):
    g,i,p=comparison.analyze(tables)
    assert (len(g),len(i),len(p))==(4,12,15)
    assert all(r['outcome']=='improved' for r in p)
    assert g[0]['mean_processing_ms']=='' and g[0]['timing_runs']==0
    assert g[-1]['mae']==pytest.approx(14/15)
    for name,rows in [(comparison.GROUPS,g),(comparison.IMPROVEMENTS,i),(comparison.PAIRED,p)]:
        assert comparison.csv_bytes(rows)==(OUT/name).read_bytes()


@pytest.mark.parametrize('name',list(comparison.HASHES))
def test_comparison_rejects_changed_source(tmp_path,name):
    for source in comparison.HASHES: shutil.copyfile(OUT/source,tmp_path/source)
    path=tmp_path/name; path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='Frozen input changed'): comparison.checked_tables(tmp_path)


@pytest.mark.parametrize('bad',['duplicate','counts','summary','temporal_gap','temporal_mae','timing'])
def test_comparison_rejects_inconsistent_records(tables,bad):
    rows=tables['independent_test_results.csv']
    if bad=='duplicate': rows[-1]=copy.deepcopy(rows[1])
    elif bad=='counts': rows[0]['marker_tp']='999'
    elif bad=='summary': tables['independent_test_summary.csv'][0]['mae']='0'
    elif bad=='temporal_gap': tables['independent_test_temporal_transitions.csv'][0]['current_frame']='59'
    elif bad=='temporal_mae': next(r for r in tables['independent_test_temporal_summary.csv'] if r['block_id']=='ALL')['delta_mae']='0'
    else: rows[0]['timing_runs']='2'
    with pytest.raises(ValueError): comparison.analyze(tables)


def test_comparison_check_only_no_writes(tmp_path,tables):
    (tmp_path/'outputs').mkdir(); g,i,p=comparison.analyze(tables)
    comparison.persist(tmp_path,g,i,p,check_only=True)
    assert not list((tmp_path/'outputs').iterdir())
    path=tmp_path/'outputs'/comparison.PAIRED; path.write_bytes(b'bad')
    with pytest.raises(ValueError): comparison.persist(tmp_path,g,i,p,check_only=True)
    assert path.read_bytes()==b'bad'


def test_local_committed_access_gate():
    rows,timings,_,commit=ev.verify_access_gate(ROOT)
    assert commit.startswith(ev.LOCK_COMMIT) and (len(rows),len(timings))==(30,90)


@pytest.mark.parametrize('module',[ev,audit,temporal,comparison],ids=['evaluation','audit','temporal','comparison'])
def test_local_check_only_no_image_reads(module,monkeypatch,capsys):
    import tifffile
    from src import dataset
    def deny(*args,**kwargs): pytest.fail('Unexpected dataset or reference image access')
    monkeypatch.setattr(tifffile,'imread',deny)
    monkeypatch.setattr(dataset,'load_image',deny)
    paths=[ROOT/ev.LOCKED,ROOT/ev.RESULTS,*[OUT/n for n in (ev.DETAIL,ev.SUMMARY,audit.OBJECTS,audit.ERRORS,temporal.TRANSITIONS,temporal.SUMMARY,comparison.GROUPS,comparison.IMPROVEMENTS,comparison.PAIRED)]]
    before={p:(digest(p),p.stat().st_mtime_ns) for p in paths}
    module.main(check_only=True)
    assert 'Check-only: PASS' in capsys.readouterr().out
    assert before=={p:(digest(p),p.stat().st_mtime_ns) for p in paths}

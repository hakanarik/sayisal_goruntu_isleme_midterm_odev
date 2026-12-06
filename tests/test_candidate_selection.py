"""Commit 11: regression, protocol and artifact integrity tests.

No real TIFF or TRA file is opened. All mutations are confined to tmp_path.
The local-only integration tests require the project's existing source tree
and selected_frames.csv; the remaining tests use stored CSV/NPZ evidence
or synthetic arrays.
"""
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import candidate_registry as reg
from src import candidate_pipeline as pipe
from src import candidate_development_replay as replay
from src import candidate_validation_predictions as pred
from src import candidate_validation_evaluation as ev
from src import final_pipeline_selection as final

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs'
BUNDLE = OUTPUT / pred.BUNDLE
FINAL_HASH = '9c7fac8ec618294bd342360672de05108dd6569d9c391a37fd9233fa2f9528b9'


@pytest.fixture(scope='module')
def registry():
    return pipe.verify_registry(ROOT / 'candidate_registry.json')


@pytest.fixture(scope='module')
def history():
    return replay.historical_records(OUTPUT)


@pytest.fixture(scope='module')
def actual_bundle():
    return pred.verify_bundle(BUNDLE)


@pytest.fixture(scope='module')
def ranked(actual_bundle):
    rows, timings, _ = actual_bundle
    return final.validate_tables(OUTPUT, rows, timings)


@pytest.mark.parametrize('value,expected', [('1', 1), ('0.0', 0), (-3, -3)])
def test_integer(value, expected):
    assert reg.integer(value) == expected


@pytest.mark.parametrize('value', ['1.5', 'nan', 'inf', '-inf'])
def test_integer_rejects(value):
    with pytest.raises(ValueError):
        reg.integer(value)


@pytest.mark.parametrize('cid', replay.IDS)
def test_frozen_configuration(registry, cid):
    row = next(c for c in registry['candidates'] if c['candidate_id'] == cid)
    assert pipe.configuration(cid) == {k: v for k, v in row.items() if k != 'development_metrics'}


def test_registry_reconstruction(registry):
    assert reg.build_registry(OUTPUT) == registry
    assert registry['selection_protocol']['primary'] == 'MAE'
    assert not registry['selection_protocol']['new_parameter_search']
    assert not registry['selection_protocol']['test_access_allowed']
    assert registry['selection_protocol']['validation_predictions_before_references']


def test_local_selection_integrity():
    assert reg.verify_selection(ROOT / 'selected_frames.csv')


@pytest.mark.parametrize('name,verifier', [('candidate_registry.json', pipe.verify_registry),
                                          ('selected_frames.csv', reg.verify_selection)])
def test_bad_frozen_file(tmp_path, name, verifier):
    path = tmp_path / name
    path.write_bytes(b'{}\n')
    with pytest.raises(ValueError, match='SHA-256'):
        verifier(path)


@pytest.mark.parametrize('kind', ['duplicate', 'scope', 'tp', 'f1', 'error'])
def test_bad_historical_metrics(history, kind):
    rows = [dict(history['CP-001', f]) for f in reg.DEV]
    if kind == 'duplicate': rows[-1] = rows[0].copy()
    elif kind == 'scope': rows[0]['data_group'] = 'test'
    elif kind == 'tp': rows[0]['marker_tp'] = reg.integer(rows[0]['marker_tp']) - 1
    elif kind == 'f1': rows[0]['marker_f1'] = 0.123
    elif kind == 'error': rows[0]['absolute_error'] = 999
    with pytest.raises(ValueError):
        reg.metrics(rows)


def test_unknown_candidate():
    with pytest.raises(ValueError, match='Unknown frozen candidate'):
        pipe.configuration('CP-999')


@pytest.mark.parametrize('raw', [np.zeros((4,4),np.float32), np.zeros((4,4,1),np.uint8),
                                np.zeros((0,4),np.uint8), [[1]]])
def test_invalid_raw(raw):
    with pytest.raises(ValueError):
        pipe.validate_raw(raw)


@pytest.mark.parametrize('mask', [np.zeros((4,4),np.uint8), np.zeros((3,4),bool)])
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        pipe._check_mask(mask, (4,4))


def test_explicit_abstention():
    mask = np.eye(4,dtype=bool)
    stage = SimpleNamespace(mask=None, info={'geometry_status':'abstained'})
    fallbacks = []
    result = pipe._stage_result(stage, mask, 'geometry', True, fallbacks)
    np.testing.assert_array_equal(result, mask)
    assert not np.shares_memory(result, mask)
    assert fallbacks == ['geometry:scale_abstention']


@pytest.mark.parametrize('status,allowed', [('abstained',False), ('failed',True), ('unknown',True)])
def test_unexpected_abstention(status, allowed):
    stage = SimpleNamespace(mask=None,info={'geometry_status':status})
    with pytest.raises(RuntimeError):
        pipe._stage_result(stage,np.zeros((4,4),bool),'geometry',allowed,[])


def test_postprocess_no_unexpected_foreground():
    stage = SimpleNamespace(mask=np.ones((4,4),bool),info={'geometry_status':'applied'})
    with pytest.raises(AssertionError,match='added foreground'):
        pipe._stage_result(stage,np.zeros((4,4),bool),'geometry',True,[])


def test_postprocess_smoke():
    pipe.smoke(full=False)


def test_local_full_pipeline_smoke():
    pipe.smoke(full=True)


def test_label_digest_canonical():
    labels = np.arange(12,dtype=np.int32).reshape(3,4)
    assert replay.label_digest(labels) == replay.label_digest(labels.astype('>i4'))
    assert replay.label_digest(labels) == replay.label_digest(np.asfortranarray(labels))
    assert replay.label_digest(labels) != replay.label_digest(labels.reshape(4,3))
    altered = labels.copy(); altered[0,0] = 100
    assert replay.label_digest(labels) != replay.label_digest(altered)


@pytest.mark.parametrize('cid', replay.IDS)
def test_replay_per_frame(history,cid):
    rows = [r for r in reg.read_rows(OUTPUT/'candidate_development_replay_results.csv') if r['candidate_id']==cid]
    assert len(rows)==10
    assert {reg.integer(r['frame']) for r in rows}==set(reg.DEV)
    for row in rows:
        replay.compare_row(row,history[cid,reg.integer(row['frame'])])
        assert row['historical_match']=='True'
        assert pred.HEX.fullmatch(row['label_sha256'])


@pytest.mark.parametrize('field,value', [('marker_tp',0), ('marker_f1',0.0),
    ('mean_reference_coverage_pct',0.0), ('foreground_pixels',0), ('fallbacks','unexpected')])
def test_replay_tamper(history,field,value):
    row=next(r for r in reg.read_rows(OUTPUT/'candidate_development_replay_results.csv') if r['candidate_id']=='CP-001')
    row[field]=value
    with pytest.raises(ValueError):
        replay.compare_row(row,history['CP-001',reg.integer(row['frame'])])


def test_local_development_verification():
    registry, rows = pred.verify_development(ROOT)
    assert registry['seed']==reg.SEED and len(rows)==40


def test_raw_digest():
    a=np.arange(12,dtype=np.uint8).reshape(3,4)
    assert pred.raw_digest(a)==pred.raw_digest(np.asfortranarray(a))
    assert pred.raw_digest(a)!=pred.raw_digest(a.reshape(4,3))
    with pytest.raises(ValueError): pred.raw_digest(a.astype(np.int32))


def synthetic_prediction(raw,cid):
    labels=np.zeros(raw.shape,np.int32)
    labels[1:3,1:3]=3
    labels[1:3,3:5]=8
    return pipe.Prediction(cid,labels,2,{},())


@pytest.mark.parametrize('kind', ['negative','wrong_count','wrong_dtype','wrong_candidate','wrong_shape'])
def test_invalid_prediction(kind):
    raw=np.zeros((8,8),np.uint8)
    p=synthetic_prediction(raw,'CP-001')
    args=dict(candidate_id=p.candidate_id,labels=p.labels.copy(),cell_count=p.cell_count,diagnostics={},fallbacks=())
    if kind=='negative': args['labels'][0,0]=-1
    elif kind=='wrong_count': args['cell_count']=3
    elif kind=='wrong_dtype': args['labels']=args['labels'].astype(np.int64)
    elif kind=='wrong_candidate': args['candidate_id']='CP-002'
    elif kind=='wrong_shape': args['labels']=args['labels'][:4]
    with pytest.raises(ValueError): pred.validate_prediction(pipe.Prediction(**args),raw,'CP-001')


def test_repeat_prediction(monkeypatch):
    monkeypatch.setattr(pred,'predict_candidate',synthetic_prediction)
    raw=np.zeros((8,8),np.uint8)
    p,times=pred.repeat_prediction(raw,'CP-001')
    assert p.cell_count==2 and len(times)==3 and min(times)>0
    assert not raw.any()


@pytest.mark.parametrize('kind',['nondeterminism','mutation','fallback'])
def test_repeat_rejects(monkeypatch,kind):
    calls=0
    def bad(raw,cid):
        nonlocal calls
        calls+=1
        p=synthetic_prediction(raw,cid)
        if kind=='mutation': raw[0,0]=1
        if kind=='nondeterminism' and calls>1: p.labels[1,1]=8
        if kind=='fallback' and calls>1: p=pipe.Prediction(cid,p.labels,2,{},('changed',))
        return p
    monkeypatch.setattr(pred,'predict_candidate',bad)
    with pytest.raises(ValueError): pred.repeat_prediction(np.zeros((8,8),np.uint8),'CP-001')


@pytest.fixture
def synthetic_bundle(tmp_path):
    directory=tmp_path/'bundle'; directory.mkdir()
    predictions=[]; times=[]; raws={}
    for f in reg.VAL:
        raw=np.full((8,8),f,np.uint8); raws[f]=raw
        for cid in replay.IDS:
            p=synthetic_prediction(raw,cid)
            predictions.append((f,cid,pred.raw_digest(raw),p))
            times.extend(dict(frame=f,candidate_id=cid,repeat=i,elapsed_ns=1000*i,
                              label_sha256=replay.label_digest(p.labels),fallbacks='') for i in (1,2,3))
    provenance=dict(schema_version=1,registry_sha256=pipe.REGISTRY_SHA256,frames=list(reg.VAL),
                    sequence='01',repeats=3,data_group='validation',reference_files_read=0,test_images_processed=0)
    pred.save_bundle(directory,predictions,times,provenance)
    rows,timings,_=pred.verify_bundle(directory)
    return directory,rows,timings,raws


def test_bundle_roundtrip(synthetic_bundle):
    directory,rows,timings,_=synthetic_bundle
    assert len(rows)==20 and len(timings)==60 and len(list(directory.iterdir()))==23


@pytest.mark.parametrize('kind',['npz','manifest','timings','extra_file','missing_artifact','provenance_scope'])
def test_bundle_tamper(synthetic_bundle,kind):
    d,rows,_,_=synthetic_bundle
    if kind=='extra_file': (d/'extra.txt').write_text('unexpected')
    elif kind=='missing_artifact': (d/rows[0]['artifact']).unlink()
    elif kind=='provenance_scope':
        p=d/pred.PROVENANCE; info=json.loads(p.read_text()); info['sequence']='02'; p.write_text(json.dumps(info))
    else:
        name={'npz':rows[0]['artifact'],'manifest':pred.MANIFEST,'timings':pred.TIMINGS}[kind]
        with (d/name).open('ab') as f: f.write(b'changed')
    with pytest.raises((ValueError,FileNotFoundError)): pred.verify_bundle(d)


@pytest.mark.parametrize('kind',['count','repeat','label_hash','path'])
def test_bundle_rehashed_table_rejected(synthetic_bundle,kind):
    d,rows,times,_=synthetic_bundle
    if kind=='count': rows[0]['predicted_count']='999'
    elif kind=='repeat': times[0]['repeat']='2'
    elif kind=='label_hash': times[0]['label_sha256']='0'*64
    elif kind=='path': rows[0]['artifact']='../outside.npz'
    replay.write_csv(d/pred.MANIFEST,rows); replay.write_csv(d/pred.TIMINGS,times)
    p=d/pred.PROVENANCE; info=json.loads(p.read_text())
    info['table_sha256']={n:pred.sha(d/n) for n in (pred.MANIFEST,pred.TIMINGS)}
    p.write_text(json.dumps(info))
    with pytest.raises(ValueError): pred.verify_bundle(d)


def test_real_bundle(actual_bundle):
    rows,timings,provenance=actual_bundle
    assert len(rows)==20 and len(timings)==60
    assert pred.sha(BUNDLE/pred.PROVENANCE)==ev.PROVENANCE_SHA256
    assert provenance['reference_files_read']==0 and provenance['test_images_processed']==0
    assert len(ev.checked_bundle(BUNDLE)[0])==20


def test_evaluation_order(synthetic_bundle):
    d,rows,times,raws=synthetic_bundle
    calls=[]
    def raw(f): calls.append(('raw',f)); return raws[f]
    def reference(f):
        calls.append(('ref',f))
        return synthetic_prediction(raws[f],'CP-001').labels.astype(np.uint16)
    results,summaries,panels=ev.evaluate_bundle(d,rows,times,raw,reference)
    assert calls==[('raw',f) for f in reg.VAL]+[('ref',f) for f in reg.VAL]
    assert len(results)==20 and len(summaries)==4 and len(panels)==5
    assert all(r['marker_tp']==2 and r['marker_fp']==r['marker_fn']==0 for r in results)
    assert all(s['mae']==0 and s['marker_f1_micro']==1 for s in summaries)


def test_changed_raw_blocks_reference(synthetic_bundle):
    d,rows,times,raws=synthetic_bundle
    raws[reg.VAL[-1]][0,0]=0
    def forbidden(f): pytest.fail('Reference accessed before raw verification')
    with pytest.raises(ValueError,match='raw image changed'):
        ev.evaluate_bundle(d,rows,times,raws.__getitem__,forbidden)


def test_invalid_timing_score(synthetic_bundle):
    d,rows,_,_=synthetic_bundle
    labels=ev.load_labels(d,rows[0])
    with pytest.raises(ValueError,match='Invalid timing'):
        ev.score(rows[0],labels,labels,[1,2,0])


def test_equal_count_is_not_perfect_detection(synthetic_bundle):
    d,rows,_,_=synthetic_bundle
    labels=ev.load_labels(d,rows[0]); ref=np.zeros_like(labels)
    ref[1:3,1:3]=1; ref[5:7,5:7]=2
    result=ev.score(rows[0],labels,ref,[100,200,300])
    assert result['absolute_error']==0
    assert (result['marker_tp'],result['marker_fp'],result['marker_fn'])==(1,1,1)


def test_real_validation_ranking(ranked):
    assert [r['candidate_id'] for r in ranked]==['CP-004','CP-001','CP-003','CP-002']
    assert [r['sum_absolute_errors'] for r in ranked]==[5,6,7,9]
    assert [r['sum_squared_errors'] for r in ranked]==[13,12,11,19]
    assert ranked[0]['marker_f1_micro']==pytest.approx(222/233)
    assert max(ranked,key=lambda r:r['marker_f1_micro'])['candidate_id']=='CP-003'


@pytest.mark.parametrize('field,better', [('sum_absolute_errors',1),('sum_squared_errors',1),
    ('mean_processing_ms_rounded_1_decimal',1.0),('complexity_rank',1),('candidate_id','CP-001')])
def test_lexicographic_ties(field,better):
    base=dict(sum_absolute_errors=2,sum_squared_errors=2,mean_processing_ms_rounded_1_decimal=2.0,
              complexity_rank=2,candidate_id='CP-002')
    fields=list(base); index=fields.index(field)
    candidate={**base,field:better}
    for later in fields[index+1:]: candidate[later]='CP-999' if later=='candidate_id' else 999
    assert final.rank_key(candidate)<final.rank_key(base)


@pytest.mark.parametrize('name',[ev.RESULTS,ev.SUMMARY])
def test_evaluation_tampering(tmp_path,actual_bundle,name):
    for n in (ev.RESULTS,ev.SUMMARY): shutil.copyfile(OUTPUT/n,tmp_path/n)
    with (tmp_path/name).open('ab') as f: f.write(b'changed')
    rows,timings,_=actual_bundle
    with pytest.raises(ValueError,match='digest mismatch'): final.validate_tables(tmp_path,rows,timings)


def test_frozen_record(registry,ranked,actual_bundle):
    _,_,provenance=actual_bundle
    paths=('src/candidate_validation_evaluation.py','src/final_pipeline_selection.py')
    extra={p:pred.sha(ROOT/p) for p in paths}
    record=final.make_record(registry,ranked,provenance,extra)
    payload=final.encode(record)
    assert payload==(ROOT/final.FINAL).read_bytes()
    assert hashlib.sha256(payload).hexdigest()==FINAL_HASH
    assert record['selected_candidate_id']=='CP-004'
    assert not record['test_predictions_generated'] and not record['test_references_read']
    assert record['test_sequence']=='02' and record['test_frames']==list(reg.TEST)


def test_local_frozen_source_integrity():
    record=json.loads((ROOT/final.FINAL).read_text())
    for path,digest in record['frozen_source_sha256'].items():
        assert pred.sha(ROOT/path)==digest, path
    # Later additive modules do not invalidate the frozen source subset.
    for path,digest in record['prediction_input_sha256'].items():
        assert pred.sha(ROOT/path)==digest, path


def test_final_persist(tmp_path):
    path=tmp_path/final.FINAL; payload=b'{"example":true}\n'
    assert final.persist(path,payload,True)=='check-only (no writes)'
    assert not path.exists()
    assert final.persist(path,payload)=='created'
    assert final.persist(path,payload)=='existing verified'
    with pytest.raises(ValueError,match='refusing overwrite'): final.persist(path,b'{}\n')
    assert path.read_bytes()==payload

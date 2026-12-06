"""Commit 12 regression tests: frozen, reference-free test predictions.

Tests use synthetic arrays and the already saved test prediction bundle only.
No raw test image or TRA reference is loaded; no committed file is modified.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src import test_prediction_generation as g

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / 'outputs' / g.BUNDLE
PROVENANCE_SHA = 'c4ef2273712d8b1cfda709e02f06b4d5f58962c8c4f8de0f0e3c9e7de98119d3'
SHAPE = (16, 16)


@pytest.fixture
def raw():
    a = np.zeros(SHAPE, np.uint8)
    a[2:6, 2:6] = 80
    a[10:13, 10:13] = 120
    return a


def fake(raw, method):
    a = np.zeros(raw.shape, np.int32)
    a[raw == 80] = 1
    a[raw == 120] = 2
    return g.Prediction(method, a, int(np.unique(a[a > 0]).size), {'threshold': 25.}, ())


@pytest.fixture
def bundle(tmp_path, raw):
    rows, timings = [], []
    for f in g.TEST:
        for method in g.METHODS:
            p, ns = g.repeat_method(raw, method, predictor=fake)
            r = g.manifest_row(tmp_path, f, method, g.raw_digest(raw), p)
            rows.append(r)
            timings.extend(dict(frame=f, method_id=method, repeat=i, elapsed_ns=t,
                                label_sha256=r['label_sha256'], fallbacks=r['fallbacks'])
                           for i, t in enumerate(ns, 1))
    g.save_tables(tmp_path, rows, timings, g.scope_provenance())
    return tmp_path


def rewrite_provenance(d, change):
    path = d / g.PROVENANCE
    p = json.loads(path.read_text())
    change(p)
    path.write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')


def rewrite_table(d, name, change):
    rows = g.read_rows(d / name)
    change(rows)
    g.write_csv(d / name, rows)
    rewrite_provenance(d, lambda p: p['table_sha256'].__setitem__(name, g.sha(d / name)))


def verify(d):
    return g.verify_test_bundle(d, shape=SHAPE)


def test_fixed_scope():
    assert g.TEST == (8, 9, 10, 11, 12, 59, 60, 61, 62, 63, 71, 72, 73, 74, 75)
    assert g.METHODS == ('BASELINE', 'CP-004')
    assert g.REPEATS == 3 and g.SEED == 31426
    assert g.FREEZE_COMMIT == 'a516c43'
    assert g.scope_provenance()['reference_files_read'] == 0


@pytest.mark.parametrize('method', g.METHODS)
def test_repeat_valid(raw, method):
    before = raw.copy()
    p, ns = g.repeat_method(raw, method, predictor=fake)
    assert len(ns) == 3 and all(n > 0 for n in ns)
    assert p.cell_count == 2 and p.labels.dtype == np.int32
    assert np.array_equal(raw, before)


def test_unknown_method(raw):
    with pytest.raises(ValueError, match='Unknown test method'):
        g.predict_method(raw, 'CP-003')


@pytest.mark.parametrize('raw_bad', [np.zeros((2,2), np.float32), np.zeros((2,2,2), np.uint8), np.zeros((0,2), np.uint8)])
def test_invalid_raw(raw_bad):
    with pytest.raises(ValueError):
        g.predict_method(raw_bad, g.FINAL)


@pytest.mark.parametrize('kind', ['negative', 'dtype', 'shape', 'count', 'method', 'fallback_list', 'fallback_separator', 'baseline_fallback', 'baseline_threshold'])
def test_invalid_prediction(raw, kind):
    method = g.BASELINE if kind.startswith('baseline') else g.FINAL
    p = fake(raw, method)
    if kind == 'negative':
        p.labels[0, 0] = -1
    elif kind == 'dtype':
        p = replace(p, labels=p.labels.astype(np.int64))
    elif kind == 'shape':
        p = replace(p, labels=p.labels[:-1])
    elif kind == 'count':
        p = replace(p, cell_count=3)
    elif kind == 'method':
        p = replace(p, candidate_id='CP-003')
    elif kind == 'fallback_list':
        p = replace(p, fallbacks=['x'])
    elif kind == 'fallback_separator':
        p = replace(p, fallbacks=('x;y',))
    elif kind == 'baseline_fallback':
        p = replace(p, fallbacks=('x',))
    elif kind == 'baseline_threshold':
        p = replace(p, diagnostics={'threshold': float('nan')})
    with pytest.raises(ValueError):
        g.validate_result(p, raw, method)


@pytest.mark.parametrize('kind', ['labels', 'fallback', 'threshold', 'raw_mutation', 'aliased_labels'])
def test_repeat_rejects(raw, kind):
    calls = 0
    shared = fake(raw, g.FINAL).labels.copy()
    method = g.BASELINE if kind == 'threshold' else g.FINAL
    def unstable(image, method):
        nonlocal calls
        calls += 1
        p = fake(image, method)
        if kind == 'raw_mutation':
            image[0,0] = 1
        elif kind == 'aliased_labels':
            shared[2,2] = calls + 2
            p = replace(p, labels=shared, cell_count=int(np.unique(shared[shared > 0]).size))
        elif calls > 1:
            if kind == 'labels':
                p.labels[p.labels == 1] = 3
            elif kind == 'fallback':
                p = replace(p, fallbacks=('adaptive',))
            elif kind == 'threshold':
                p = replace(p, diagnostics={'threshold': 26.})
        return p
    with pytest.raises(ValueError):
        g.repeat_method(raw, method, predictor=unstable)


def test_explicit_final_fallback_preserved(raw):
    def predictor(image, method):
        return replace(fake(image, method), fallbacks=('geometry:unavailable',))
    p, _ = g.repeat_method(raw, g.FINAL, predictor=predictor)
    assert p.fallbacks == ('geometry:unavailable',)


def test_bundle_roundtrip(bundle):
    rows, times, p = verify(bundle)
    assert len(rows) == 30 and len(times) == 90
    assert len(list(bundle.iterdir())) == 33
    assert p['reference_files_read'] == 0
    assert all(int(r['predicted_count']) == 2 for r in rows)


@pytest.mark.parametrize('kind', ['npz', 'manifest', 'timings', 'missing_npz', 'extra_file'])
def test_bundle_byte_tamper(bundle, kind):
    path = bundle / 't008_BASELINE.npz'
    if kind == 'missing_npz':
        path.unlink()
    elif kind == 'extra_file':
        (bundle / 'extra.txt').write_text('unexpected')
    else:
        if kind == 'manifest':
            path = bundle / 'manifest.csv'
        elif kind == 'timings':
            path = bundle / 'timings.csv'
        with path.open('ab') as f:
            f.write(b'tamper')
    with pytest.raises((ValueError, FileNotFoundError)):
        verify(bundle)


@pytest.mark.parametrize('key,value', [
    ('sequence', '01'), ('data_group', 'validation'), ('seed', 0),
    ('frames', [8]), ('methods', ['CP-003']), ('repeats', 2),
    ('reference_files_read', 1), ('test_images_processed', 14),
    ('development_warmups', 0), ('final_pipeline_sha256', '0' * 64),
])
def test_provenance_scope(bundle, key, value):
    rewrite_provenance(bundle, lambda p: p.__setitem__(key, value))
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize('key,value', [
    ('predicted_count', '3'), ('foreground_pixels', '1'), ('label_sha256', '0'*64),
    ('artifact', '../escape.npz'), ('height', '17'), ('data_group', 'validation'),
    ('raw_sha256', '0'*64), ('baseline_threshold', 'nan'),
])
def test_rehashed_manifest(bundle, key, value):
    rewrite_table(bundle, 'manifest.csv', lambda rows: rows[0].__setitem__(key, value))
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize('key,value', [('repeat', '2'), ('elapsed_ns', '0'), ('label_sha256', '0'*64), ('fallbacks', 'x')])
def test_rehashed_timing(bundle, key, value):
    rewrite_table(bundle, 'timings.csv', lambda rows: rows[0].__setitem__(key, value))
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize('name', g.TABLES)
def test_rehashed_duplicate(bundle, name):
    rewrite_table(bundle, name, lambda rows: rows.__setitem__(-1, rows[0].copy()))
    with pytest.raises(ValueError):
        verify(bundle)


@pytest.mark.parametrize('kind', ['wrong_dtype', 'negative', 'extra_member'])
def test_rehashed_npz(bundle, kind):
    path = bundle / 't008_BASELINE.npz'
    with np.load(path, allow_pickle=False) as z:
        a = z['labels']
    if kind == 'wrong_dtype':
        np.savez_compressed(path, labels=a.astype(np.int64))
    elif kind == 'negative':
        a[0,0] = -1
        np.savez_compressed(path, labels=a)
    else:
        np.savez_compressed(path, labels=a, extra=np.zeros(1))
    def change(rows):
        rows[0]['artifact_sha256'] = g.sha(path)
        rows[0]['label_sha256'] = g.label_digest(a)
    rewrite_table(bundle, 'manifest.csv', change)
    with pytest.raises(ValueError):
        verify(bundle)


def test_real_bundle():
    assert g.sha(REAL / g.PROVENANCE) == PROVENANCE_SHA
    rows, timings, prov = g.verify_test_bundle(REAL)
    assert len(rows) == 30 and len(timings) == 90
    assert len(prov['source_sha256']) == 54
    assert prov['source_sha256'][g.MODULE] == g.sha(ROOT / g.MODULE)
    assert all(not r['fallbacks'] for r in rows)
    assert {m: sum(int(r['predicted_count']) for r in rows if r['method_id'] == m)
            for m in g.METHODS} == {'BASELINE': 29232, 'CP-004': 431}


def test_local_committed_freeze_and_bundle():
    record, commit = g.verify_frozen(ROOT)
    assert record['selected_candidate_id'] == g.FINAL and commit.startswith(g.FREEZE_COMMIT)
    rows, times, _ = g.verify_test_bundle(REAL, ROOT)
    assert len(rows) == 30 and len(times) == 90


def test_local_check_only_no_prediction_or_image_access(monkeypatch, capsys):
    from src import dataset
    def forbidden(*args, **kwargs):
        raise AssertionError('Check-only must not load images or predict')
    monkeypatch.setattr(dataset, 'load_image', forbidden)
    monkeypatch.setattr(g, 'predict_method', forbidden)
    monkeypatch.setattr(g, 'repeat_method', forbidden)
    g.main(check_only=True)
    assert 'Existing test bundle: PASS (30 maps / 90 timings)' in capsys.readouterr().out
    assert g.sha(REAL / g.PROVENANCE) == PROVENANCE_SHA

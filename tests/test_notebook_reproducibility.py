"""Notebook, development-only stage observer and reproducibility acceptance tests."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib
import subprocess

import nbformat
import numpy as np
import pytest
from packaging.requirements import Requirement

from src import final_pipeline_visualization as viz

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def example(monkeypatch):
    raw = np.zeros((5, 5), np.uint8)
    mask = np.zeros_like(raw, dtype=bool)
    mask[1, 1] = mask[2, 2] = True
    ws = mask.astype(np.int32)
    ws[2, 2] = 2  # touching instances, not a second binary component
    ar = ws.copy()
    ar[4, 4] = 3
    snapshots = {k: raw.copy() for k in viz.STAGES[:3]}
    snapshots.update({k: mask.copy() for k in viz.BINARY})
    snapshots.update(WATERSHED=ws, ANNULAR=ar)
    digest = viz.label_digest(ar)
    monkeypatch.setattr(viz, 'EXPECTED_LABEL', digest)
    pred = SimpleNamespace(labels=ar.copy(), cell_count=3, fallbacks=(), diagnostics={
        'watershed': {'added_pixels': 0, 'accepted_splits': 1},
        'annular': {'added_pixels': 1, 'accepted_objects': 1},
        'threshold': {'low': 20, 'high': 30},
    })
    history = {'replay': {'label_sha256': digest, 'predicted_count': '3', 'foreground_pixels': '3'},
               'masks': {k: {'foreground_pixels': '2', 'predicted_count': '1'} for k in viz.BINARY},
               'watershed': {'predicted_count': '2', 'added_pixels': '0', 'accepted_splits': '1'},
               'annular': {'predicted_count': '3', 'added_pixels': '1', 'accepted_objects': '1'}}
    return snapshots, pred, history


def test_one_exact_row():
    rows = [{'frame': '11', 'sequence': '01'}, {'frame': '11', 'sequence': '02'}]
    assert viz.one(rows, frame=11, sequence='01') is rows[0]


@pytest.mark.parametrize('rows', [[], [{'frame': '11'}, {'frame': '11'}]])
def test_one_rejects_missing_or_duplicate(rows):
    with pytest.raises(ValueError, match='Missing/duplicate'):
        viz.one(rows, frame=11)


def test_stage_rows_order_and_representation(example):
    rows = viz.stage_rows(example[0])
    assert tuple(r['stage'] for r in rows) == viz.STAGES
    assert all(r['objects'] is None and r['foreground_pixels'] is None for r in rows[:3])
    assert all(r['representation'] == '8-connected components' for r in rows[3:9])
    assert all(r['representation'] == 'instance IDs' for r in rows[9:])


def test_binary_diagonal_connectivity_and_distinct_instance_ids(example):
    rows = viz.stage_rows(example[0])
    assert [r['objects'] for r in rows[3:]] == [1]*6 + [2, 3]
    assert [r['foreground_pixels'] for r in rows[3:]] == [2]*7 + [3]


def test_trace_historical_metrics(example):
    assert viz.verify_trace(*example) == viz.stage_rows(example[0])


@pytest.mark.parametrize('stage', viz.BINARY)
def test_reject_changed_binary_history(example, stage):
    snapshots, prediction, history = example
    history['masks'][stage]['foreground_pixels'] = '4'
    with pytest.raises(ValueError, match='Historical mask mismatch: '+stage):
        viz.verify_trace(snapshots, prediction, history)


@pytest.mark.parametrize('stage, key', [('watershed', 'accepted_splits'), ('annular', 'accepted_objects'),
                                        ('watershed', 'added_pixels'), ('annular', 'added_pixels')])
def test_reject_changed_instance_history(example, stage, key):
    snapshots, prediction, history = example
    history[stage][key] = '99'
    with pytest.raises(ValueError, match='Historical instance stage mismatch'):
        viz.verify_trace(snapshots, prediction, history)


def test_reject_changed_label_digest(example):
    snapshots, prediction, history = example
    prediction.labels[0, 0] = 7
    with pytest.raises(ValueError, match='Historical final label digest mismatch'):
        viz.verify_trace(snapshots, prediction, history)


def test_reject_changed_final_count(example):
    snapshots, prediction, history = example
    prediction.cell_count = 4
    with pytest.raises(ValueError, match='Historical final count mismatch'):
        viz.verify_trace(snapshots, prediction, history)


def test_gate_failure_precedes_raw_access(monkeypatch, tmp_path):
    def deny(root):
        raise ValueError('gate closed')
    monkeypatch.setattr(viz, 'verified_history', deny)
    with pytest.raises(ValueError, match='gate closed'):
        viz.run(tmp_path)


def test_private_figure_has_twelve_panels(example):
    snapshots, prediction, _ = example
    fig = viz.figure(snapshots, prediction, viz.stage_rows(snapshots))
    assert len(fig.axes) == 12
    assert all(len(ax.images) == 1 for ax in fig.axes)
    fig.clear()


def test_notebook_schema_and_syntax():
    n = nbformat.read(ROOT/'main.ipynb', as_version=4)
    nbformat.validate(n)
    code = [c for c in n.cells if c.cell_type == 'code']
    assert len(n.cells) == 39 and len(code) == 19
    for i, cell in enumerate(code):
        compile(cell.source, f'notebook-cell-{i}', 'exec')


def test_notebook_no_embedded_outputs_or_attachments():
    n = nbformat.read(ROOT/'main.ipynb', as_version=4)
    for cell in n.cells:
        assert not cell.get('attachments')
        if cell.cell_type == 'code':
            assert cell.execution_count is None and not cell.outputs


def test_notebook_development_opt_in():
    n = nbformat.read(ROOT/'main.ipynb', as_version=4)
    cells = [c.source for c in n.cells if c.cell_type == 'code' and 'RUN_DEVELOPMENT_EXAMPLE' in c.source]
    assert len(cells) == 1
    assert "os.environ.get('RUN_DEVELOPMENT_EXAMPLE', '0') == '1'" in cells[0]
    assert 'if RUN_DEVELOPMENT_EXAMPLE:' in cells[0]
    assert 'from src.final_pipeline_visualization import run, figure' in cells[0]


def test_portable_requirements_schema():
    lines = (ROOT/'requirements-portable.txt').read_text().splitlines()
    reqs = [Requirement(s) for s in lines if s.strip() and not s.startswith('#')]
    assert len(reqs) == 17
    assert len({r.name.lower() for r in reqs}) == 17
    assert all(len(list(r.specifier)) == 1 and next(iter(r.specifier)).operator == '==' for r in reqs)
    assert {'numpy', 'scipy', 'imagecodecs', 'tifffile', 'nbconvert', 'pytest'} <= {r.name.lower() for r in reqs}


def test_local_portable_versions_match_original_lock():
    def reqs(name):
        return {r.name.lower(): str(r.specifier) for line in (ROOT/name).read_text().splitlines()
                if line.strip() and not line.startswith('#') for r in [Requirement(line)]}
    original, portable = reqs('requirements.txt'), reqs('requirements-portable.txt')
    assert all(original.get(k) == v for k, v in portable.items())


def test_local_real_development_trace_and_frozen_inputs():
    files = ['selected_frames.csv', 'candidate_registry.json', 'final_pipeline.json',
             'experiments.csv', 'validation_results.csv', 'test_predictions_locked.csv', 'test_results.csv']
    def hashes():
        return {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}
    before = hashes()
    snapshots, prediction, rows = viz.run(ROOT)
    assert prediction.cell_count == 23 and prediction.fallbacks == ()
    assert viz.label_digest(prediction.labels) == viz.EXPECTED_LABEL
    assert tuple(snapshots) == viz.STAGES
    assert [r['objects'] for r in rows[3:]] == [30,25,22,23,23,21,22,23]
    assert [r['foreground_pixels'] for r in rows[3:]] == [69503,53714,65941,69476,53075,52785,54082,57787]
    assert hashes() == before


def test_local_private_figure_is_ignored():
    assert subprocess.run(['git','-C',str(ROOT),'check-ignore','-q',viz.FIGURE]).returncode == 0

"""Commit 07: offline order-analysis regression and mathematical tests."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import filter_order_analysis as analysis


@pytest.fixture(scope="module")
def inputs():
    return analysis.read_inputs(analysis.ROOT / "outputs")


def test_cross_validation(inputs):
    analysis.validate_inputs(*inputs)


@pytest.mark.parametrize("column,value", [
    ("sequence", "02"), ("data_group", "test"), ("seed", 0),
    ("frame", 99), ("reference_count", -1), ("absolute_error", -1),
    ("processing_time_ms", -100),
])
def test_corrupted_results_rejected(inputs, column, value):
    registry, results, summary, paired = inputs
    bad = results.copy()
    bad.loc[bad.index[0], column] = value
    with pytest.raises((ValueError, AssertionError)):
        analysis.validate_inputs(registry, bad, summary, paired)


def test_missing_record_rejected(inputs):
    registry, results, summary, paired = inputs
    with pytest.raises(ValueError):
        analysis.validate_inputs(registry, results.iloc[:-1], summary, paired)


def test_duplicate_record_rejected(inputs):
    registry, results, summary, paired = inputs
    bad = pd.concat([results.iloc[:-1], results.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        analysis.validate_inputs(registry, bad, summary, paired)


def test_corrupted_summary_rejected(inputs):
    registry, results, summary, paired = inputs
    bad = summary.copy()
    bad.loc[bad.index[0], "mae"] += 1
    with pytest.raises((ValueError, AssertionError)):
        analysis.validate_inputs(registry, results, bad, paired)


def test_corrupted_pair_rejected(inputs):
    registry, results, summary, paired = inputs
    bad = paired.copy()
    bad.loc[bad.index[0], "count_error_winner"] = "INVALID"
    with pytest.raises((ValueError, AssertionError)):
        analysis.validate_inputs(registry, results, summary, bad)


@pytest.mark.parametrize("column,groups,per_group", [
    ("frame", 10, 180), ("transformation_id", 12, 150),
    ("filter_id", 15, 120),
])
def test_order_counts(inputs, column, groups, per_group):
    table = analysis.order_counts(inputs[3], column)
    assert len(table) == groups
    assert table["total"].eq(per_group).all()
    assert table[["FT", "TF", "TIE"]].sum().tolist() == [900, 435, 465]
    np.testing.assert_allclose(table[["ft_pct", "tf_pct", "tie_pct"]].sum(axis=1), 100)


def test_order_counts_missing_category():
    data = pd.DataFrame({"frame": [1, 1], "count_error_winner": ["FT", "FT"]})
    row = analysis.order_counts(data, "frame").iloc[0]
    assert (row.FT, row.TF, row.TIE, row.ft_pct) == (2, 0, 0, 100)


def test_count_oracle_real_results(inputs):
    oracle = analysis.count_oracle(inputs[1])
    assert len(oracle) == 10
    assert oracle.absolute_error.eq(0).all()
    assert oracle.minimum_error_tie_count.sum() == 39
    assert oracle.no_overlap_references.sum() == 43
    assert oracle.mean_reference_coverage_pct.mean() == pytest.approx(73.693026, abs=1e-6)


def test_oracle_lexicographic_tie_break():
    # Prefer error, then no-overlap count, then coverage, then stable ID.
    rows = []
    for id_, error, missing, coverage in [
        ("A", 1, 0, 100), ("B", 0, 2, 100), ("C", 0, 1, 60),
        ("E", 0, 1, 80), ("D", 0, 1, 80),
    ]:
        rows.append(dict(sequence="01", frame=1, filename="t001.tif",
                         experiment_id=id_, reference_count=10,
                         predicted_count=10+error, absolute_error=error,
                         no_overlap_references=missing,
                         mean_reference_coverage_pct=coverage))
    result = analysis.count_oracle(pd.DataFrame(rows)).iloc[0]
    assert result.experiment_id == "D"
    assert result.minimum_error_tie_count == 4


def test_pareto_dominance_and_equal_points():
    table = pd.DataFrame({"experiment_id": ["A", "B", "C", "D", "E"],
        "mae": [1, 2, 1, 1, 3], "rmse": [1, 2, 1, 1, 3],
        "total_no_overlap_references": [1, 2, 1, 1, 1],
        "mean_reference_coverage_pct": [90, 80, 90, 95, 99],
        "mean_processing_time_ms": [2, 1, 2, 4, 5]})
    assert set(analysis.pareto_front(table).experiment_id) == {"D", "E"}
    assert set(analysis.pareto_front(table, include_time=True).experiment_id) == set("ABCDE")


@pytest.mark.parametrize("include_time,expected", [(False, 13), (True, 59)])
def test_real_pareto(inputs, include_time, expected):
    summary = inputs[2]
    front = analysis.pareto_front(summary, include_time=include_time)
    assert len(front) == expected
    columns = ["mae", "total_no_overlap_references", "mean_reference_coverage_pct"]
    if include_time:
        columns.append("mean_processing_time_ms")
    all_values = summary[columns].to_numpy(float, copy=True)
    all_values[:, 2] *= -1
    # Independently check that no reported candidate is dominated.
    for candidate in front[columns].to_numpy(float, copy=True):
        candidate[2] *= -1
        assert not np.any(np.all(all_values <= candidate, axis=1) &
                          np.any(all_values < candidate, axis=1))


def test_analysis_figures(inputs, tmp_path):
    _, results, summary, paired = inputs
    analysis.make_figures(summary, paired, analysis.order_counts(paired, "transformation_id"),
                          analysis.pareto_front(summary), analysis.count_oracle(results), tmp_path)
    import matplotlib.image as mpimg
    names = {"filter_order_comparison.png", "filter_order_quality_tradeoff.png", "filter_order_oracle.png"}
    assert {p.name for p in tmp_path.iterdir()} == names
    for name in names:
        assert min(mpimg.imread(tmp_path / name).shape[:2]) > 100

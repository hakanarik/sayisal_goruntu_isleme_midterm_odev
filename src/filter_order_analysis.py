"""Commit 07 / Step 6: offline analysis of the development-only order experiment."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["sequence", "frame", "transformation_id", "filter_id"]
METRICS = ["absolute_error", "no_overlap_references",
           "mean_reference_coverage_pct", "processing_time_ms"]
ORDERS = ["FT", "TF", "TIE"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_inputs(directory):
    return (
        pd.read_csv(directory / "filter_order_registry.csv"),
        pd.read_csv(directory / "filter_order_results.csv",
                    dtype={"sequence": str}),
        pd.read_csv(directory / "filter_order_summary.csv"),
        pd.read_csv(directory / "filter_order_paired_results.csv",
                    dtype={"sequence": str}),
    )


def validate_inputs(registry, results, summary, paired):
    for table, count in zip((registry, results, summary, paired),
                            (388, 3880, 388, 1800)):
        require(len(table) == count, "Unexpected row count.")
        require(not table.isna().any().any(), "Missing values.")
        require(not table.duplicated().any(), "Duplicate rows.")
        require(np.isfinite(table.select_dtypes(include="number")
                            .to_numpy()).all(), "Non-finite values.")

    require(registry.experiment_id.is_unique, "Duplicate registry ID.")
    require(summary.experiment_id.is_unique, "Duplicate summary ID.")
    require(registry.order.value_counts().to_dict() ==
            {"CONTROL": 28, "FT": 180, "TF": 180}, "Invalid registry.")
    require(results.sequence.eq("01").all() and
            results.data_group.eq("development").all(),
            "Only development records are permitted.")
    require(results.seed.eq(31426).all(), "Unexpected seed.")
    require(set(results.frame) == {11,12,15,43,46,53,54,55,59,61},
            "Development frames changed.")
    require(not results.duplicated(["sequence","frame","experiment_id"]).any(),
            "Duplicate experiment key.")
    require(results.groupby("experiment_id").size().eq(10).all(),
            "Incomplete pipeline.")
    require(results.groupby("frame").size().eq(388).all(),
            "Incomplete frame.")
    require(results.groupby("frame").reference_count.nunique().eq(1).all(),
            "Inconsistent reference count.")
    require(results.groupby("frame").reference_count.first().sum() == 222,
            "Unexpected reference observations.")

    metadata = ["experiment_id", "transformation_id", "filter_id", "order"]
    expected = registry[metadata].sort_values("experiment_id").reset_index(drop=True)
    for table in (results, summary):
        actual = table[metadata].drop_duplicates().sort_values(
            "experiment_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)

    np.testing.assert_array_equal(results.error,
                                  results.predicted_count - results.reference_count)
    np.testing.assert_array_equal(results.absolute_error, results.error.abs())
    np.testing.assert_array_equal(results.squared_error, results.error ** 2)
    np.testing.assert_array_equal(results.reference_count,
        results.no_overlap_references + results.single_overlap_references +
        results.multiple_overlap_references)
    np.testing.assert_allclose(results.processing_time_ms,
        results.preprocessing_time_ms + results.segmentation_time_ms,
        atol=2e-6, rtol=0)

    calculated = results.groupby("experiment_id").agg(
        mae=("absolute_error","mean"),
        rmse=("squared_error",lambda x: np.sqrt(x.mean())),
        bias=("error","mean"),
        exact_matches=("error",lambda x: (x == 0).sum()),
        total_reference_count=("reference_count","sum"),
        total_predicted_count=("predicted_count","sum"),
        total_no_overlap_references=("no_overlap_references","sum"),
        total_single_overlap_references=("single_overlap_references","sum"),
        total_multiple_overlap_references=("multiple_overlap_references","sum"),
        mean_reference_coverage_pct=("mean_reference_coverage_pct","mean"),
        mean_processing_time_ms=("processing_time_ms","mean"),
    )
    stored = summary.set_index("experiment_id").loc[calculated.index, calculated.columns]
    np.testing.assert_allclose(calculated, stored, atol=2e-6, rtol=0)

    tf = results.loc[results.order.eq("TF"), KEYS + METRICS]
    ft = results.loc[results.order.eq("FT"), KEYS + METRICS]
    rebuilt = tf.merge(ft, on=KEYS, suffixes=("_tf","_ft"),
                       validate="one_to_one")
    require(len(rebuilt) == 1800, "Incomplete pairs.")
    rebuilt["error_difference_tf_minus_ft"] = (
        rebuilt.absolute_error_tf - rebuilt.absolute_error_ft)
    rebuilt["coverage_difference_tf_minus_ft"] = (
        rebuilt.mean_reference_coverage_pct_tf -
        rebuilt.mean_reference_coverage_pct_ft)
    rebuilt["count_error_winner"] = np.select(
        [rebuilt.error_difference_tf_minus_ft < 0,
         rebuilt.error_difference_tf_minus_ft > 0], ["TF","FT"], default="TIE")
    pd.testing.assert_frame_equal(
        rebuilt.sort_values(KEYS).reset_index(drop=True),
        paired[rebuilt.columns].sort_values(KEYS).reset_index(drop=True),
        check_exact=False, atol=2e-6, rtol=0)
    print("Input cross-validation: PASS")


def order_counts(paired, group):
    table = pd.crosstab(paired[group], paired.count_error_winner)
    table = table.reindex(columns=ORDERS, fill_value=0)
    table["total"] = table[ORDERS].sum(axis=1)
    for order in ORDERS:
        table[order.lower() + "_pct"] = 100 * table[order] / table.total
    return table.reset_index()


def count_oracle(results):
    # Ground-truth-dependent diagnostic, not a deployable selector.
    sorted_results = results.sort_values(
        ["sequence", "frame", "absolute_error", "no_overlap_references",
         "mean_reference_coverage_pct", "experiment_id"],
        ascending=[True, True, True, True, False, True])
    winners = sorted_results.drop_duplicates(["sequence","frame"]).copy()
    minima = results.groupby(["sequence","frame"]).absolute_error.transform("min")
    ties = (results.loc[results.absolute_error.eq(minima)]
            .groupby(["sequence","frame"]).size().rename("minimum_error_tie_count"))
    columns = ["sequence","frame","filename","experiment_id","reference_count",
               "predicted_count","absolute_error","no_overlap_references",
               "mean_reference_coverage_pct"]
    return winners[columns].merge(ties.reset_index(), on=["sequence","frame"],
                                  validate="one_to_one")


def pareto_front(summary, include_time=False):
    columns = ["mae","total_no_overlap_references","mean_reference_coverage_pct"]
    if include_time:
        columns.append("mean_processing_time_ms")
    values = summary[columns].to_numpy(dtype=float, copy=True)
    values[:,2] *= -1  # Maximize coverage; minimize all other objectives.
    dominates = ((values[:,None,:] <= values[None,:,:]).all(axis=2) &
                 (values[:,None,:] < values[None,:,:]).any(axis=2))
    return summary.loc[~dominates.any(axis=0)].sort_values(
        ["mae","rmse","experiment_id"]).reset_index(drop=True)


def make_figures(summary, paired, by_transform, quality_front, oracle, path):
    path.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    totals = paired.count_error_winner.value_counts().reindex(ORDERS)
    axes[0].bar(totals.index, totals.values)
    axes[0].set_title("Paired count-error wins (1,800 comparisons)")
    axes[0].set_ylabel("Comparisons")
    for i, n in enumerate(totals):
        axes[0].text(i, n, str(n), ha="center", va="bottom")
    by_transform.set_index("transformation_id")[ORDERS].plot.bar(
        stacked=True, ax=axes[1])
    axes[1].set_title("Order comparison by transformation")
    axes[1].set_ylabel("Comparisons")
    fig.savefig(path / "filter_order_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    scatter = ax.scatter(summary.mae, summary.mean_reference_coverage_pct,
                         c=summary.total_no_overlap_references, s=24, alpha=.6)
    ax.scatter(quality_front.mae, quality_front.mean_reference_coverage_pct,
               facecolors="none", edgecolors="black", s=90, label="Quality Pareto front")
    ax.set_xscale("log")
    ax.set_xlabel("MAE (log scale)")
    ax.set_ylabel("Mean reference-region coverage (%)")
    ax.set_title("Counting error vs coverage — 388 development pipelines")
    fig.colorbar(scatter, ax=ax, label="Reference observations with no overlap")
    ax.legend()
    fig.savefig(path / "filter_order_quality_tradeoff.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    labels = oracle.frame.map(lambda x: f"{x:03d}")
    axes[0].bar(labels, oracle.minimum_error_tie_count)
    axes[0].set_title("Candidates attaining minimum count error")
    axes[0].set_ylabel("Candidates")
    axes[1].bar(labels, oracle.no_overlap_references)
    axes[1].set_title("No-overlap references even for count oracle")
    axes[1].set_ylabel("Reference observations")
    for ax in axes:
        ax.set_xlabel("Development frame")
    fig.savefig(path / "filter_order_oracle.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    registry, results, summary, paired = read_inputs(args.input_dir)
    validate_inputs(registry, results, summary, paired)

    by_frame = order_counts(paired, "frame")
    by_transform = order_counts(paired, "transformation_id")
    by_filter = order_counts(paired, "filter_id")
    oracle = count_oracle(results)
    quality_front = pareto_front(summary)
    runtime_front = pareto_front(summary, include_time=True)

    oracle_summary = pd.DataFrame([{
        "image_count": len(oracle),
        "best_fixed_mae": summary.mae.min(),
        "count_oracle_mae": oracle.absolute_error.mean(),
        "minimum_error_candidate_records": oracle.minimum_error_tie_count.sum(),
        "total_no_overlap_references": oracle.no_overlap_references.sum(),
        "mean_reference_coverage_pct": oracle.mean_reference_coverage_pct.mean(),
    }])
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "filter_order_wins_by_frame.csv": by_frame,
        "filter_order_wins_by_transformation.csv": by_transform,
        "filter_order_wins_by_filter.csv": by_filter,
        "filter_order_oracle_results.csv": oracle,
        "filter_order_oracle_summary.csv": oracle_summary,
        "filter_order_quality_pareto.csv": quality_front,
        "filter_order_runtime_pareto.csv": runtime_front,
    }
    for name, table in tables.items():
        table.to_csv(output / name, index=False, float_format="%.6f")
    make_figures(summary, paired, by_transform, quality_front, oracle,
                 output / "figures" / "filters")
    print("\n=== ORDER COMPARISON ===")
    print(paired.count_error_winner.value_counts().to_string())
    print("\n=== COUNT ORACLE ===")
    print(oracle_summary.to_string(index=False))
    print("\n=== SUMMARY ===")
    print("Quality Pareto candidates:", len(quality_front))
    print("Runtime Pareto candidates:", len(runtime_front))
    print("CSV outputs:", len(tables))
    print("Figures: 3")
    print("New segmentations: 0")
    print("Reference masks read: 0")
    print("Validation/test images processed: 0")
    print("Filter order analysis: PASS")


if __name__ == "__main__":
    main()

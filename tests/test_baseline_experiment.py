
from pathlib import Path

import pandas as pd
import pytest

import src.baseline_experiment as experiment

from src.ground_truth import (
    REFERENCE_OUTPUT_PATH,
)

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
)


def test_development_experiment_reproducibility(
    monkeypatch,
):
    inventory = pd.read_csv(
        INVENTORY_PATH,
        dtype={"sequence": str},
    )

    selection = pd.read_csv(
        SELECTION_PATH,
        dtype={
            "sequence": str,
            "block_id": str,
        },
        keep_default_na=False,
    )

    references = pd.read_csv(
        REFERENCE_OUTPUT_PATH,
        dtype={"sequence": str},
    )

    development = selection[
        selection["data_group"] == "development"
    ]

    expected_images = set(
        development["filename"]
    )

    expected_references = set(
        development["frame"]
    )

    accessed_images = []
    accessed_references = []

    original_load = experiment.load_image
    original_read = experiment.read_reference_mask

    def monitored_load(path):
        path = Path(path)

        assert path.parent.name == "01"
        assert path.name in expected_images

        accessed_images.append(path.name)

        return original_load(path)

    def monitored_reference_read(
        sequence,
        frame,
        data_group,
        expected_shape,
    ):
        assert sequence == "01"
        assert data_group == "development"
        assert frame in expected_references

        accessed_references.append(frame)

        return original_read(
            sequence,
            frame,
            data_group,
            expected_shape,
        )

    monkeypatch.setattr(
        experiment,
        "load_image",
        monitored_load,
    )

    monkeypatch.setattr(
        experiment,
        "read_reference_mask",
        monitored_reference_read,
    )

    generated = experiment.run_development_experiment(
        selection,
        inventory,
        references,
    )

    assert len(generated) == 10

    assert len(accessed_images) == 10
    assert set(accessed_images) == expected_images

    assert len(accessed_references) == 10

    assert set(
        accessed_references
    ) == expected_references

    saved = pd.read_csv(
        experiment.RESULTS_PATH,
        dtype={"sequence": str},
    )

    generated = generated.drop(
        columns=["processing_time_ms"]
    )

    saved = saved.drop(
        columns=["processing_time_ms"]
    )

    pd.testing.assert_frame_equal(
        generated,
        saved,
        check_dtype=False,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )


def test_baseline_summary():
    results = pd.read_csv(
        experiment.RESULTS_PATH,
        dtype={"sequence": str},
    )

    summary = experiment.summarize_experiment(
        results
    ).iloc[0]

    expected = {
        "image_count": 10,
        "mae": 807.2,
        "rmse": 821.241864,
        "bias": 807.2,
        "exact_count_accuracy_pct": 0,
        "exact_matches": 0,
        "overcounted_images": 10,
        "undercounted_images": 0,
        "total_reference_count": 222,
        "total_predicted_count": 8294,
        "mean_threshold": 31.6,
        "total_single_pixel_components": 4690,
        "total_components_below_10px": 7595,
        "total_no_overlap_references": 29,
        "total_single_overlap_references": 4,
        "total_multiple_overlap_references": 189,
        "mean_reference_coverage_pct": 42.320974,
    }

    for metric, value in expected.items():
        assert summary[metric] == pytest.approx(
            value,
            abs=1e-6,
        )

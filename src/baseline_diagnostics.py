
import numpy as np
import pandas as pd

from src.baseline import run_baseline
from src.dataset import DATASET_PATH, load_image
from src.ground_truth import read_reference_mask
from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
    validate_selection,
)


def analyze_component_areas(
    labels: np.ndarray,
) -> pd.DataFrame:
    """Analyze connected component area distribution."""

    areas = np.bincount(
        labels.ravel()
    )[1:]

    ranges = [
        (1, 1, "1"),
        (2, 9, "2-9"),
        (10, 49, "10-49"),
        (50, 99, "50-99"),
        (100, 499, "100-499"),
        (500, np.inf, "500+"),
    ]

    records = []

    for lower, upper, name in ranges:

        count = int(
            np.sum(
                (areas >= lower)
                & (areas <= upper)
            )
        )

        percentage = (
            100 * count / len(areas)
            if len(areas) else 0.0
        )

        records.append(
            {
                "area_range_px": name,
                "component_count": count,
                "percentage": percentage,
            }
        )

    return pd.DataFrame(records)


def analyze_reference_overlap(
    labels: np.ndarray,
    reference_mask: np.ndarray,
) -> pd.DataFrame:
    """Analyze overlap with reference tracking regions."""

    if labels.shape != reference_mask.shape:
        raise ValueError(
            "Prediction and reference shapes differ."
        )

    cell_ids = np.unique(reference_mask)
    cell_ids = cell_ids[cell_ids > 0]

    records = []

    for cell_id in cell_ids:

        region = reference_mask == cell_id

        reference_area = int(
            np.count_nonzero(region)
        )

        overlapping_labels = labels[region]

        foreground_pixels = int(
            np.count_nonzero(
                overlapping_labels
            )
        )

        component_ids = np.unique(
            overlapping_labels
        )

        component_ids = component_ids[
            component_ids > 0
        ]

        coverage = (
            100.0
            * foreground_pixels
            / reference_area
        )

        records.append(
            {
                "reference_id": int(cell_id),
                "reference_area_px": reference_area,
                "overlapping_components": len(
                    component_ids
                ),
                "reference_coverage_pct": coverage,
            }
        )

    return pd.DataFrame(
        records,
        columns=[
            "reference_id",
            "reference_area_px",
            "overlapping_components",
            "reference_coverage_pct",
        ],
    )


def main():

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

    validate_selection(
        selection,
        inventory,
    )

    row = (
        selection[
            selection["data_group"]
            == "development"
        ]
        .sort_values("frame")
        .iloc[0]
    )

    image = load_image(
        DATASET_PATH
        / row["sequence"]
        / row["filename"]
    )

    result = run_baseline(image)

    reference_mask = read_reference_mask(
        sequence=row["sequence"],
        frame=int(row["frame"]),
        data_group=row["data_group"],
        expected_shape=image.shape,
    )

    area_distribution = (
        analyze_component_areas(
            result.labels
        )
    )

    reference_overlap = (
        analyze_reference_overlap(
            result.labels,
            reference_mask,
        )
    )

    print("\n=== BASELINE DIAGNOSTICS ===")
    print(f"Image: {row['filename']}")
    print(f"Threshold: {result.threshold}")
    print(f"Components: {result.cell_count}")
    print(
        f"Reference cells: "
        f"{len(reference_overlap)}"
    )

    print("\n=== COMPONENT AREA DISTRIBUTION ===")

    print(
        area_distribution.round(4).to_string(
            index=False
        )
    )

    print("\n=== REFERENCE OVERLAP ===")

    print(
        reference_overlap.round(4).to_string(
            index=False
        )
    )

    missed = reference_overlap[
        reference_overlap[
            "overlapping_components"
        ] == 0
    ]

    single = reference_overlap[
        reference_overlap[
            "overlapping_components"
        ] == 1
    ]

    fragmented = reference_overlap[
        reference_overlap[
            "overlapping_components"
        ] > 1
    ]

    print("\n=== OVERLAP SUMMARY ===")
    print(f"No component overlap: {len(missed)}")
    print(f"Single component overlap: {len(single)}")
    print(f"Multiple component overlap: {len(fragmented)}")

    print(
        "Mean reference-region coverage: "
        f"{reference_overlap['reference_coverage_pct'].mean():.4f}%"
    )

    print(
        "Reference IDs without overlap:",
        missed["reference_id"].tolist(),
    )

    assert (
        area_distribution["component_count"].sum()
        == result.cell_count
    )

    assert (
        len(missed)
        + len(single)
        + len(fragmented)
        == len(reference_overlap)
    )

    print("\nDiagnostic consistency: PASS")


if __name__ == "__main__":
    main()

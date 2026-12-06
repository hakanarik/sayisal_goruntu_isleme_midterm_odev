
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from src.dataset import (
    DATASET_PATH,
    PROJECT_ROOT,
)

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
    validate_selection,
)


REFERENCE_OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "development_validation_references.csv"
)

ALLOWED_GROUPS = {
    "development",
    "validation",
}


def count_reference_cells(
    mask: np.ndarray,
) -> int:
    """Count unique positive cell identifiers."""

    if mask.ndim != 2:
        raise ValueError(
            "Reference mask must be two-dimensional."
        )

    if mask.size == 0:
        raise ValueError(
            "Reference mask must not be empty."
        )

    if not np.issubdtype(
        mask.dtype,
        np.integer,
    ):
        raise ValueError(
            "Reference mask must contain integer labels."
        )

    if np.any(mask < 0):
        raise ValueError(
            "Negative reference labels are not permitted."
        )

    unique_labels = np.unique(mask)

    cell_ids = unique_labels[
        unique_labels > 0
    ]

    return int(len(cell_ids))


def get_reference_path(
    sequence: str,
    frame: int,
    data_group: str,
) -> Path:
    """Resolve an allowed reference annotation path."""

    if data_group not in ALLOWED_GROUPS:
        raise PermissionError(
            "Test reference access is prohibited "
            "during development and validation."
        )

    if sequence != "01":
        raise PermissionError(
            "Only Sequence 01 references are permitted."
        )

    if not 0 <= frame <= 91:
        raise ValueError(
            f"Invalid frame number: {frame}"
        )

    return (
        DATASET_PATH
        / "01_GT"
        / "TRA"
        / f"man_track{frame:03d}.tif"
    )


def read_reference_mask(
    sequence: str,
    frame: int,
    data_group: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    """Read an allowed tracking annotation."""

    reference_path = get_reference_path(
        sequence,
        frame,
        data_group,
    )

    if not reference_path.is_file():
        raise FileNotFoundError(
            f"Missing reference: {reference_path}"
        )

    mask = tifffile.imread(reference_path)

    if mask.shape != expected_shape:
        raise ValueError(
            f"Reference shape mismatch: {reference_path}"
        )

    return mask


def build_reference_counts(
    selection: pd.DataFrame,
    inventory: pd.DataFrame,
) -> pd.DataFrame:
    """Build development and validation reference counts."""

    validate_selection(
        selection,
        inventory,
    )

    allowed_selection = selection[
        selection["data_group"].isin(
            ALLOWED_GROUPS
        )
    ].copy()

    if len(allowed_selection) != 15:
        raise ValueError(
            "Expected exactly 15 development "
            "and validation frames."
        )

    image_shapes = {
        (row.sequence, row.frame): (
            row.height,
            row.width,
        )
        for row in inventory.itertuples()
    }

    records = []

    for row in allowed_selection.itertuples():

        expected_shape = image_shapes[
            (row.sequence, row.frame)
        ]

        reference_path = get_reference_path(
            row.sequence,
            row.frame,
            row.data_group,
        )

        mask = read_reference_mask(
            sequence=row.sequence,
            frame=row.frame,
            data_group=row.data_group,
            expected_shape=expected_shape,
        )

        reference_count = count_reference_cells(
            mask
        )

        records.append(
            {
                "sequence": row.sequence,
                "frame": row.frame,
                "filename": row.filename,
                "data_group": row.data_group,
                "reference_filename": (
                    reference_path.name
                ),
                "reference_count": reference_count,
                "mask_dtype": str(mask.dtype),
                "reference_source": "GT/TRA",
                "seed": row.seed,
            }
        )

    return pd.DataFrame(records)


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

    references = build_reference_counts(
        selection,
        inventory,
    )

    REFERENCE_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_content = references.to_csv(
        index=False,
        lineterminator="\n",
    )

    if REFERENCE_OUTPUT_PATH.exists():

        existing = (
            REFERENCE_OUTPUT_PATH.read_text(
                encoding="utf-8"
            )
        )

        if existing != csv_content:
            raise RuntimeError(
                "Existing reference counts differ. "
                "Manual investigation required."
            )

        print("Existing reference counts verified.")

    else:
        REFERENCE_OUTPUT_PATH.write_text(
            csv_content,
            encoding="utf-8",
        )

    print("\n=== GROUND TRUTH COUNTS ===")

    for group in (
        "development",
        "validation",
    ):

        subset = references[
            references["data_group"] == group
        ]

        print(f"\n=== {group.upper()} ===")
        print(
            subset[
                [
                    "filename",
                    "reference_filename",
                    "reference_count",
                    "mask_dtype",
                ]
            ].to_string(index=False)
        )

    print("\n=== REFERENCE STATISTICS ===")

    summary = references.groupby(
        "data_group"
    )["reference_count"].agg(
        [
            "count",
            "min",
            "max",
            "mean",
            "median",
            "std",
        ]
    )

    print(summary.round(4))

    print("\n=== SAFETY ===")
    print("Test reference access: BLOCKED")
    print("Reference records:", len(references))

    print("\n=== OUTPUT ===")
    print(REFERENCE_OUTPUT_PATH)


if __name__ == "__main__":
    main()

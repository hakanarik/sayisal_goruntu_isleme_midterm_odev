
import random

import pandas as pd

from src.dataset import PROJECT_ROOT
from src.inventory import validate_inventory


SEED = 31426

DEVELOPMENT_COUNT = 10
VALIDATION_COUNT = 5

TEST_BLOCK_COUNT = 3
TEST_BLOCK_LENGTH = 5

MIN_TEMPORAL_GAP = 5
MAX_ATTEMPTS = 10000

INVENTORY_PATH = (
    PROJECT_ROOT / "outputs" / "dataset_inventory.csv"
)

OUTPUT_PATH = PROJECT_ROOT / "selected_frames.csv"


def select_development_validation(
    frames: list[int],
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Select development and validation frames."""

    frames = sorted(frames)

    for _ in range(MAX_ATTEMPTS):

        validation = sorted(
            rng.sample(frames, VALIDATION_COUNT)
        )

        eligible_frames = [
            frame
            for frame in frames
            if all(
                abs(frame - val) > MIN_TEMPORAL_GAP
                for val in validation
            )
        ]

        if len(eligible_frames) < DEVELOPMENT_COUNT:
            continue

        development = sorted(
            rng.sample(
                eligible_frames,
                DEVELOPMENT_COUNT,
            )
        )

        return development, validation

    raise RuntimeError(
        "Unable to select valid development "
        "and validation frames."
    )


def select_test_blocks(
    frames: list[int],
    rng: random.Random,
) -> list[list[int]]:
    """Select three non-overlapping test blocks."""

    frame_set = set(frames)

    eligible_starts = [
        start
        for start in sorted(frames)
        if all(
            start + offset in frame_set
            for offset in range(TEST_BLOCK_LENGTH)
        )
    ]

    for _ in range(MAX_ATTEMPTS):

        starts = sorted(
            rng.sample(
                eligible_starts,
                TEST_BLOCK_COUNT,
            )
        )

        valid = all(
            current - previous
            >= TEST_BLOCK_LENGTH + MIN_TEMPORAL_GAP
            for previous, current in zip(
                starts,
                starts[1:],
            )
        )

        if valid:
            return [
                list(
                    range(
                        start,
                        start + TEST_BLOCK_LENGTH,
                    )
                )
                for start in starts
            ]

    raise RuntimeError(
        "Unable to select valid test blocks."
    )


def build_selection(
    inventory: pd.DataFrame,
    seed: int = SEED,
) -> pd.DataFrame:
    """Build a deterministic frame selection."""

    validate_inventory(inventory)

    rng = random.Random(seed)

    sequence_01 = inventory.loc[
        inventory["sequence"] == "01",
        "frame",
    ].tolist()

    sequence_02 = inventory.loc[
        inventory["sequence"] == "02",
        "frame",
    ].tolist()

    development, validation = (
        select_development_validation(
            sequence_01,
            rng,
        )
    )

    test_blocks = select_test_blocks(
        sequence_02,
        rng,
    )

    filenames = {
        (row.sequence, row.frame): row.filename
        for row in inventory.itertuples()
    }

    records = []

    def add_record(
        sequence,
        frame,
        data_group,
        block_id="",
    ):
        records.append(
            {
                "sequence": sequence,
                "frame": frame,
                "filename": filenames[
                    (sequence, frame)
                ],
                "data_group": data_group,
                "block_id": block_id,
                "seed": seed,
            }
        )

    for frame in development:
        add_record(
            "01", frame, "development"
        )

    for frame in validation:
        add_record(
            "01", frame, "validation"
        )

    for block_id, block in enumerate(
        test_blocks,
        start=1,
    ):
        for frame in block:
            add_record(
                "02", frame, "test", block_id
            )

    return pd.DataFrame(records)



def validate_selection(
    selection: pd.DataFrame,
    inventory: pd.DataFrame,
    seed: int = SEED,
) -> None:
    """Validate all experimental frame selection rules."""

    # SEL-001: Required columns
    required_columns = {
        "sequence",
        "frame",
        "filename",
        "data_group",
        "block_id",
        "seed",
    }

    if not required_columns.issubset(
        selection.columns
    ):
        raise ValueError(
            "SEL-001: Missing required columns."
        )

    # SEL-002: Total frame count
    expected_total = (
        DEVELOPMENT_COUNT
        + VALIDATION_COUNT
        + TEST_BLOCK_COUNT * TEST_BLOCK_LENGTH
    )

    if len(selection) != expected_total:
        raise ValueError(
            "SEL-002: Invalid total frame count."
        )

    # SEL-003: Duplicate frames
    if selection.duplicated(
        ["sequence", "frame"]
    ).any():
        raise ValueError(
            "SEL-003: Duplicate frames detected."
        )

    # SEL-004: Seed
    if not (
        selection["seed"] == seed
    ).all():
        raise ValueError(
            "SEL-004: Invalid seed."
        )

    # SEL-005: Group counts
    expected_counts = {
        "development": DEVELOPMENT_COUNT,
        "validation": VALIDATION_COUNT,
        "test": (
            TEST_BLOCK_COUNT * TEST_BLOCK_LENGTH
        ),
    }

    actual_counts = (
        selection["data_group"]
        .value_counts()
        .to_dict()
    )

    if actual_counts != expected_counts:
        raise ValueError(
            "SEL-005: Invalid data group counts."
        )

    development = selection[
        selection["data_group"] == "development"
    ]

    validation = selection[
        selection["data_group"] == "validation"
    ]

    test = selection[
        selection["data_group"] == "test"
    ]

    # SEL-006: Development and validation source
    if not (
        (development["sequence"] == "01").all()
        and (validation["sequence"] == "01").all()
    ):
        raise ValueError(
            "SEL-006: Invalid development or "
            "validation sequence."
        )

    # SEL-007: Test source
    if not (test["sequence"] == "02").all():
        raise ValueError(
            "SEL-007: Invalid test sequence."
        )

    # SEL-008: Development-validation gap
    minimum_dev_val_gap = min(
        abs(dev - val) - 1
        for dev in development["frame"]
        for val in validation["frame"]
    )

    if minimum_dev_val_gap < MIN_TEMPORAL_GAP:
        raise ValueError(
            "SEL-008: Insufficient development-"
            "validation temporal gap."
        )

    # Normalize block identifiers
    test = test.copy()
    test["block_id"] = (
        test["block_id"].astype(str)
    )

    # SEL-009: Test block identifiers
    expected_block_ids = {
        str(block_id)
        for block_id in range(
            1, TEST_BLOCK_COUNT + 1
        )
    }

    actual_block_ids = set(test["block_id"])

    if actual_block_ids != expected_block_ids:
        raise ValueError(
            "SEL-009: Invalid test block IDs."
        )

    blocks = []

    # SEL-010: Consecutive test frames
    for block_id, group in test.groupby(
        "block_id"
    ):
        frames = sorted(group["frame"].tolist())

        if len(frames) != TEST_BLOCK_LENGTH:
            raise ValueError(
                f"SEL-010: Invalid block length "
                f"in block {block_id}."
            )

        expected_frames = list(
            range(
                frames[0],
                frames[0] + TEST_BLOCK_LENGTH,
            )
        )

        if frames != expected_frames:
            raise ValueError(
                f"SEL-010: Non-consecutive frames "
                f"in block {block_id}."
            )

        blocks.append(frames)

    blocks.sort(key=lambda block: block[0])

    # SEL-011: Test block temporal gaps
    test_gaps = []

    for previous, current in zip(
        blocks, blocks[1:]
    ):
        gap = current[0] - previous[-1] - 1

        if gap < MIN_TEMPORAL_GAP:
            raise ValueError(
                "SEL-011: Insufficient test "
                "block temporal gap."
            )

        test_gaps.append(gap)

    # SEL-012: Inventory membership
    valid_images = {
        (
            row.sequence,
            row.frame,
            row.filename,
        )
        for row in inventory.itertuples()
    }

    for row in selection.itertuples():
        key = (
            row.sequence,
            row.frame,
            row.filename,
        )

        if key not in valid_images:
            raise ValueError(
                f"SEL-012: Unknown image: {key}"
            )

    # SEL-013: Non-test block IDs
    non_test = selection[
        selection["data_group"] != "test"
    ]

    block_ids = (
        non_test["block_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if not (block_ids == "").all():
        raise ValueError(
            "SEL-013: Non-test frames must "
            "not have block IDs."
        )

    print("\n=== SELECTION VALIDATION ===")
    print("Selection validation: PASS")
    print(f"Validation rules passed: 13/13")
    print(
        "Minimum development-validation gap:",
        minimum_dev_val_gap,
    )
    print("Test block gaps:", test_gaps)
    print("Total valid frames:", len(selection))


def main():
    inventory = pd.read_csv(
        INVENTORY_PATH,
        dtype={"sequence": str},
    )

    selection = build_selection(inventory)

    validate_selection(selection, inventory)

    csv_content = selection.to_csv(
        index=False,
        lineterminator="\n",
    )

    if OUTPUT_PATH.exists():

        existing = OUTPUT_PATH.read_text(
            encoding="utf-8"
        )

        if existing != csv_content:
            raise RuntimeError(
                "Existing selection differs. "
                "Overwriting is not permitted."
            )

        print("Existing selection verified.")

    else:
        OUTPUT_PATH.write_text(
            csv_content,
            encoding="utf-8",
        )

    print("=== FRAME SELECTION ===")
    print(f"Random seed: {SEED}")

    for group in (
        "development",
        "validation",
        "test",
    ):
        subset = selection[
            selection["data_group"] == group
        ]

        print(f"\n=== {group.upper()} ===")
        print(f"Frame count: {len(subset)}")
        print(subset.to_string(index=False))

    print("\n=== OUTPUT ===")
    print(OUTPUT_PATH)

    print(f"Total selected: {len(selection)}")


if __name__ == "__main__":
    main()

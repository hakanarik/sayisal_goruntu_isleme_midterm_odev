
import hashlib

import pandas as pd
import pytest

import src.selection as selection_module

from src.selection import (
    SEED,
    INVENTORY_PATH,
    OUTPUT_PATH,
    build_selection,
    validate_selection,
)


EXPECTED_SHA256 = (
    "8a19b7dbbf5fe25bf"
    "bc88440e9f7cabcb"
    "42fcf99760ab853d"
    "47d8b9aef8d3c7a"
)


@pytest.fixture(scope="module")
def inventory():
    return pd.read_csv(
        INVENTORY_PATH,
        dtype={"sequence": str},
    )


@pytest.fixture
def selection():
    return pd.read_csv(
        OUTPUT_PATH,
        dtype={
            "sequence": str,
            "block_id": str,
        },
        keep_default_na=False,
    )


# ==========================================
# POSITIVE AND DETERMINISM TESTS
# ==========================================


def test_generated_selection_valid(inventory):
    generated = build_selection(
        inventory,
        seed=SEED,
    )

    validate_selection(
        generated,
        inventory,
    )

    assert len(generated) == 30


def test_saved_selection_valid(
    selection,
    inventory,
):
    validate_selection(
        selection,
        inventory,
    )


def test_same_seed_is_deterministic(inventory):
    first = build_selection(
        inventory,
        seed=SEED,
    )

    second = build_selection(
        inventory,
        seed=SEED,
    )

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_generated_selection_matches_csv(
    inventory,
):
    generated = build_selection(
        inventory,
        seed=SEED,
    )

    generated_csv = generated.to_csv(
        index=False,
        lineterminator="\n",
    )

    saved_csv = OUTPUT_PATH.read_text(
        encoding="utf-8",
    )

    assert generated_csv == saved_csv


def test_selection_sha256():
    digest = hashlib.sha256(
        OUTPUT_PATH.read_bytes()
    ).hexdigest()

    assert digest == EXPECTED_SHA256


def test_main_preserves_existing_selection(
    tmp_path,
    monkeypatch,
):
    temporary_csv = (
        tmp_path / "selected_frames.csv"
    )

    monkeypatch.setattr(
        selection_module,
        "OUTPUT_PATH",
        temporary_csv,
    )

    selection_module.main()

    assert temporary_csv.exists()

    original = temporary_csv.read_bytes()

    selection_module.main()

    assert temporary_csv.read_bytes() == original


def test_main_rejects_changed_selection(
    tmp_path,
    monkeypatch,
):
    temporary_csv = (
        tmp_path / "selected_frames.csv"
    )

    temporary_csv.write_text(
        "invalid selection\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        selection_module,
        "OUTPUT_PATH",
        temporary_csv,
    )

    with pytest.raises(
        RuntimeError,
        match="Overwriting is not permitted",
    ):
        selection_module.main()

    assert temporary_csv.read_text(
        encoding="utf-8"
    ) == "invalid selection\n"


# ==========================================
# NEGATIVE TESTS
# ==========================================


def test_sel001_missing_column(
    selection,
    inventory,
):
    invalid = selection.drop(
        columns=["filename"]
    )

    with pytest.raises(
        ValueError,
        match="SEL-001",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel002_invalid_total_count(
    selection,
    inventory,
):
    invalid = selection.iloc[:-1].copy()

    with pytest.raises(
        ValueError,
        match="SEL-002",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel003_duplicate_frame(
    selection,
    inventory,
):
    invalid = selection.copy()

    invalid.iloc[1] = invalid.iloc[0]

    with pytest.raises(
        ValueError,
        match="SEL-003",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel004_invalid_seed(
    selection,
    inventory,
):
    invalid = selection.copy()

    invalid.loc[0, "seed"] = SEED + 1

    with pytest.raises(
        ValueError,
        match="SEL-004",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel005_invalid_group_count(
    selection,
    inventory,
):
    invalid = selection.copy()

    invalid.loc[0, "data_group"] = (
        "validation"
    )

    with pytest.raises(
        ValueError,
        match="SEL-005",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel006_wrong_development_sequence(
    selection,
    inventory,
):
    invalid = selection.copy()

    mask = (
        (invalid["data_group"] == "development")
        & (invalid["frame"] == 15)
    )

    invalid.loc[mask, "sequence"] = "02"

    with pytest.raises(
        ValueError,
        match="SEL-006",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel007_wrong_test_sequence(
    selection,
    inventory,
):
    invalid = selection.copy()

    mask = (
        (invalid["data_group"] == "test")
        & (invalid["frame"] == 8)
    )

    invalid.loc[mask, "sequence"] = "01"

    with pytest.raises(
        ValueError,
        match="SEL-007",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel008_insufficient_dev_val_gap(
    selection,
    inventory,
):
    invalid = selection.copy()

    mask = (
        (invalid["data_group"] == "development")
        & (invalid["frame"] == 15)
    )

    invalid.loc[mask, "frame"] = 16
    invalid.loc[mask, "filename"] = "t016.tif"

    with pytest.raises(
        ValueError,
        match="SEL-008",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel009_invalid_block_id(
    selection,
    inventory,
):
    invalid = selection.copy()

    mask = invalid["block_id"] == "1"

    invalid.loc[mask, "block_id"] = "4"

    with pytest.raises(
        ValueError,
        match="SEL-009",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel010_non_consecutive_test_frames(
    selection,
    inventory,
):
    invalid = selection.copy()

    mask = (
        (invalid["data_group"] == "test")
        & (invalid["frame"] == 12)
    )

    invalid.loc[mask, "frame"] = 13
    invalid.loc[mask, "filename"] = "t013.tif"

    with pytest.raises(
        ValueError,
        match="SEL-010",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel011_insufficient_test_block_gap(
    selection,
    inventory,
):
    invalid = selection.copy()

    mask = invalid["block_id"] == "3"

    invalid.loc[mask, "frame"] = (
        invalid.loc[mask, "frame"] - 3
    )

    invalid.loc[mask, "filename"] = (
        invalid.loc[mask, "frame"]
        .map(lambda frame: f"t{frame:03d}.tif")
    )

    with pytest.raises(
        ValueError,
        match="SEL-011",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel012_unknown_image(
    selection,
    inventory,
):
    invalid = selection.copy()

    invalid.loc[0, "filename"] = "unknown.tif"

    with pytest.raises(
        ValueError,
        match="SEL-012",
    ):
        validate_selection(
            invalid,
            inventory,
        )


def test_sel013_invalid_non_test_block_id(
    selection,
    inventory,
):
    invalid = selection.copy()

    invalid.loc[0, "block_id"] = "1"

    with pytest.raises(
        ValueError,
        match="SEL-013",
    ):
        validate_selection(
            invalid,
            inventory,
        )

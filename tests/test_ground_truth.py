
import numpy as np
import pandas as pd
import pytest
import tifffile

import src.ground_truth as gt

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
)


@pytest.mark.parametrize(
    "values, expected",
    [
        (
            [[0, 3, 3], [0, 7, 7], [12, 12, 0]],
            3,
        ),
        (
            [[0, 1, 2], [0, 1, 2]],
            2,
        ),
        (
            [[7, 0, 7], [0, 0, 0], [7, 0, 7]],
            1,
        ),
        (
            [[0, 0], [0, 0]],
            0,
        ),
    ],
)
def test_count_reference_cells(values, expected):
    mask = np.array(
        values,
        dtype=np.uint16,
    )

    assert gt.count_reference_cells(mask) == expected


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((2, 2, 3), dtype=np.uint16),
        np.empty((0, 0), dtype=np.uint16),
        np.array([[0.0, 1.5]], dtype=np.float64),
        np.array([[0, -1]], dtype=np.int16),
    ],
)
def test_reject_invalid_mask(mask):
    with pytest.raises(ValueError):
        gt.count_reference_cells(mask)


@pytest.mark.parametrize(
    "sequence, frame, group",
    [
        ("02", 8, "test"),
        ("02", 8, "development"),
        ("01", 11, "test"),
    ],
)
def test_block_unauthorized_reference_access(
    sequence,
    frame,
    group,
    monkeypatch,
):
    def forbidden_read(*args, **kwargs):
        pytest.fail(
            "Unauthorized TIFF read attempted."
        )

    monkeypatch.setattr(
        gt.tifffile,
        "imread",
        forbidden_read,
    )

    with pytest.raises(PermissionError):
        gt.read_reference_mask(
            sequence,
            frame,
            group,
            expected_shape=(1024, 1024),
        )


def test_allowed_reference_path():
    path = gt.get_reference_path(
        "01",
        11,
        "development",
    )

    assert path.name == "man_track011.tif"
    assert path.parent.name == "TRA"
    assert path.parent.parent.name == "01_GT"


def test_read_reference_mask(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        gt,
        "DATASET_PATH",
        tmp_path,
    )

    reference_dir = (
        tmp_path / "01_GT" / "TRA"
    )

    reference_dir.mkdir(parents=True)

    original = np.array(
        [
            [0, 300],
            [512, 1024],
        ],
        dtype=np.uint16,
    )

    tifffile.imwrite(
        reference_dir / "man_track011.tif",
        original,
    )

    loaded = gt.read_reference_mask(
        "01",
        11,
        "development",
        expected_shape=(2, 2),
    )

    assert loaded.dtype == np.uint16

    np.testing.assert_array_equal(
        original,
        loaded,
    )

    assert gt.count_reference_cells(loaded) == 3


def test_reject_reference_shape_mismatch(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        gt,
        "DATASET_PATH",
        tmp_path,
    )

    reference_dir = (
        tmp_path / "01_GT" / "TRA"
    )

    reference_dir.mkdir(parents=True)

    tifffile.imwrite(
        reference_dir / "man_track011.tif",
        np.zeros(
            (5, 5),
            dtype=np.uint16,
        ),
    )

    with pytest.raises(
        ValueError,
        match="Reference shape mismatch",
    ):
        gt.read_reference_mask(
            "01",
            11,
            "development",
            expected_shape=(10, 10),
        )


def test_reject_missing_reference(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        gt,
        "DATASET_PATH",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError):
        gt.read_reference_mask(
            "01",
            11,
            "development",
            expected_shape=(1024, 1024),
        )


def test_build_references_without_test_access(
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

    original_read = gt.tifffile.imread
    accessed_paths = []

    def monitored_read(path, *args, **kwargs):
        assert path.parent.name == "TRA"
        assert path.parent.parent.name == "01_GT"

        accessed_paths.append(path.name)

        return original_read(
            path,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        gt.tifffile,
        "imread",
        monitored_read,
    )

    references = gt.build_reference_counts(
        selection,
        inventory,
    )

    assert len(references) == 15
    assert len(accessed_paths) == 15

    expected_paths = {
        f"man_track{frame:03d}.tif"
        for frame in selection.loc[
            selection["sequence"] == "01",
            "frame",
        ]
    }

    assert set(accessed_paths) == expected_paths

    assert set(references["sequence"]) == {"01"}

    assert references["reference_count"].sum() == 336

    assert references["data_group"].value_counts().to_dict() == {
        "development": 10,
        "validation": 5,
    }

    generated_csv = references.to_csv(
        index=False,
        lineterminator="\n",
    )

    saved_csv = gt.REFERENCE_OUTPUT_PATH.read_text(
        encoding="utf-8"
    )

    assert generated_csv == saved_csv

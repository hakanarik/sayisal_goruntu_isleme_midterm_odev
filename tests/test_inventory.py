
import hashlib

import pandas as pd
import pytest

from src.inventory import (
    build_inventory,
    calculate_sha256,
    validate_inventory,
)


@pytest.fixture(scope="module")
def inventory():
    return build_inventory()


def test_sha256(tmp_path):
    file_path = tmp_path / "example.txt"

    content = b"image-processing-test"

    file_path.write_bytes(content)

    expected = hashlib.sha256(
        content
    ).hexdigest()

    assert calculate_sha256(
        file_path
    ) == expected


def test_total_image_count(inventory):
    assert len(inventory) == 184


def test_sequence_counts(inventory):
    counts = (
        inventory.groupby("sequence")
        .size()
        .to_dict()
    )

    assert counts == {
        "01": 92,
        "02": 92,
    }


def test_image_dimensions(inventory):
    assert (inventory["width"] == 1024).all()
    assert (inventory["height"] == 1024).all()


def test_image_data_types(inventory):
    assert (inventory["dtype"] == "uint8").all()
    assert (inventory["bit_depth"] == 8).all()


def test_compression(inventory):
    assert (inventory["compression"] == "LZW").all()


def test_unique_sha256(inventory):
    assert inventory["sha256"].is_unique

    assert inventory["sha256"].str.fullmatch(
        r"[0-9a-f]{64}"
    ).all()


def test_valid_inventory(inventory):
    validate_inventory(inventory)


def test_reject_duplicate_frame(inventory):
    invalid = pd.concat(
        [
            inventory,
            inventory.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        validate_inventory(invalid)


def test_reject_missing_frame(inventory):
    invalid = inventory.iloc[1:].copy()

    with pytest.raises(ValueError):
        validate_inventory(invalid)


def test_reject_empty_file(inventory):
    invalid = inventory.copy()

    invalid.loc[
        invalid.index[0],
        "file_size_bytes",
    ] = 0

    with pytest.raises(ValueError):
        validate_inventory(invalid)

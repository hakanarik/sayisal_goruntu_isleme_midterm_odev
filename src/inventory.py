
import hashlib
from pathlib import Path

import pandas as pd
import tifffile

from src.dataset import DATASET_PATH, PROJECT_ROOT


OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "dataset_inventory.csv"
)


def calculate_sha256(file_path: Path) -> str:
    """Calculate a SHA-256 file fingerprint."""

    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_tiff(
    image_path: Path,
    sequence: str,
) -> dict:
    """Inspect TIFF metadata without decoding pixels."""

    with tifffile.TiffFile(image_path) as tiff:
        page = tiff.pages[0]

        if len(page.shape) != 2:
            raise ValueError(
                f"Expected grayscale image: {image_path}"
            )

        height, width = page.shape

        return {
            "sequence": sequence,
            "frame": int(image_path.stem[1:]),
            "filename": image_path.name,
            "width": width,
            "height": height,
            "dtype": str(page.dtype),
            "bit_depth": page.bitspersample,
            "compression": page.compression.name,
            "file_size_bytes": image_path.stat().st_size,
            "sha256": calculate_sha256(image_path),
        }


def build_inventory() -> pd.DataFrame:
    """Build a metadata inventory of both sequences."""

    records = []

    for sequence in ("01", "02"):
        sequence_path = DATASET_PATH / sequence

        image_paths = sorted(
            sequence_path.glob("t*.tif")
        )

        if not image_paths:
            raise FileNotFoundError(
                f"No TIFF images: {sequence_path}"
            )

        print(
            f"Inspecting sequence {sequence}: "
            f"{len(image_paths)} images"
        )

        for image_path in image_paths:
            records.append(
                inspect_tiff(
                    image_path,
                    sequence,
                )
            )

    inventory = pd.DataFrame(records)

    return inventory.sort_values(
        ["sequence", "frame"]
    ).reset_index(drop=True)


def validate_inventory(
    inventory: pd.DataFrame,
) -> None:
    """Validate dataset completeness and consistency."""

    if inventory.duplicated(
        ["sequence", "frame"]
    ).any():
        raise ValueError("Duplicate frame identifiers.")

    if (inventory["file_size_bytes"] <= 0).any():
        raise ValueError("Empty image file detected.")

    for sequence, group in inventory.groupby(
        "sequence"
    ):
        frames = group["frame"].tolist()

        expected_frames = list(range(92))

        if frames != expected_frames:
            raise ValueError(
                f"Missing or unexpected frames "
                f"in sequence {sequence}"
            )

    print("Inventory validation: PASS")


def main():
    print("=== DATASET INVENTORY ===")

    inventory = build_inventory()

    validate_inventory(inventory)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    inventory.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n=== SEQUENCE COUNTS ===")
    print(
        inventory.groupby("sequence").size()
    )

    print("\n=== IMAGE DIMENSIONS ===")
    print(
        inventory.groupby(
            ["width", "height"]
        ).size()
    )

    print("\n=== DATA TYPES ===")
    print(inventory["dtype"].value_counts())

    print("\n=== BIT DEPTH ===")
    print(inventory["bit_depth"].value_counts())

    print("\n=== COMPRESSION ===")
    print(inventory["compression"].value_counts())

    print("\n=== TOTAL IMAGES ===")
    print(len(inventory))

    print("\n=== OUTPUT ===")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()

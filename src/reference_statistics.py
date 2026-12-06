
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset import (
    PROJECT_ROOT,
    FIGURES_PATH,
)

from src.ground_truth import (
    REFERENCE_OUTPUT_PATH,
    ALLOWED_GROUPS,
)

from src.selection import (
    OUTPUT_PATH as SELECTION_PATH,
    SEED,
)


STATISTICS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "reference_statistics.csv"
)

DISTRIBUTION_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "reference_distribution.csv"
)

FIGURE_OUTPUT = (
    FIGURES_PATH
    / "ground_truth"
    / "reference_statistics.png"
)

COLORS = {
    "development": "#3979C5",
    "validation": "#D69A35",
}


def validate_references(
    references: pd.DataFrame,
    selection: pd.DataFrame,
) -> None:
    """Validate reference records against frame selection."""

    required_columns = {
        "sequence",
        "frame",
        "filename",
        "data_group",
        "reference_count",
        "seed",
    }

    if not required_columns.issubset(
        references.columns
    ):
        raise ValueError(
            "Missing reference columns."
        )

    if len(references) != 15:
        raise ValueError(
            "Expected exactly 15 reference records."
        )

    if not references["data_group"].isin(
        ALLOWED_GROUPS
    ).all():
        raise PermissionError(
            "Test reference records are prohibited."
        )

    if not (
        references["sequence"] == "01"
    ).all():
        raise PermissionError(
            "Only Sequence 01 is permitted."
        )

    keys = [
        "sequence",
        "frame",
        "filename",
        "data_group",
    ]

    if references.duplicated(keys).any():
        raise ValueError(
            "Duplicate reference records."
        )

    expected = selection[
        selection["data_group"].isin(
            ALLOWED_GROUPS
        )
    ]

    expected_keys = set(
        expected[keys].itertuples(
            index=False,
            name=None,
        )
    )

    actual_keys = set(
        references[keys].itertuples(
            index=False,
            name=None,
        )
    )

    if expected_keys != actual_keys:
        raise ValueError(
            "Reference records do not match "
            "selected frames."
        )

    counts = references[
        "reference_count"
    ]

    if not pd.api.types.is_integer_dtype(
        counts
    ):
        raise ValueError(
            "Reference counts must be integers."
        )

    if counts.isna().any():
        raise ValueError(
            "Missing reference counts."
        )

    if (counts < 0).any():
        raise ValueError(
            "Negative reference counts."
        )

    if not (
        references["seed"] == SEED
    ).all():
        raise ValueError(
            "Invalid reference seed."
        )

    print("Reference validation: PASS")


def calculate_statistics(
    references: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate descriptive reference statistics."""

    statistics = (
        references
        .groupby("data_group")["reference_count"]
        .agg(
            image_count="count",
            total_cell_observations="sum",
            minimum="min",
            maximum="max",
            mean="mean",
            median="median",
            std="std",
        )
        .reset_index()
    )

    statistics["range"] = (
        statistics["maximum"]
        - statistics["minimum"]
    )

    return statistics


def calculate_distribution(
    references: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate cell count frequency distribution."""

    minimum = int(
        references["reference_count"].min()
    )

    maximum = int(
        references["reference_count"].max()
    )

    distribution = pd.crosstab(
        references["reference_count"],
        references["data_group"],
    )

    distribution = distribution.reindex(
        index=range(minimum, maximum + 1),
        columns=["development", "validation"],
        fill_value=0,
    )

    return distribution.reset_index().rename_axis(columns=None)


def plot_reference_statistics(
    references: pd.DataFrame,
    distribution: pd.DataFrame,
):
    """Visualize reference counts and distributions."""

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
    )

    for ax, group in zip(
        axes[:2],
        ("development", "validation"),
    ):

        subset = references[
            references["data_group"] == group
        ].sort_values("frame")

        labels = [
            f"{frame:03d}"
            for frame in subset["frame"]
        ]

        bars = ax.bar(
            labels,
            subset["reference_count"],
            color=COLORS[group],
        )

        ax.bar_label(
            bars,
            fontsize=9,
        )

        ax.set_title(group.capitalize())
        ax.set_xlabel("Frame")
        ax.set_ylabel("Reference Cell Count")

        ax.set_ylim(
            0,
            references["reference_count"].max() + 4,
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        ax.set_axisbelow(True)

    x = np.arange(len(distribution))
    width = 0.35

    axes[2].bar(
        x - width / 2,
        distribution["development"],
        width,
        label="Development",
        color=COLORS["development"],
    )

    axes[2].bar(
        x + width / 2,
        distribution["validation"],
        width,
        label="Validation",
        color=COLORS["validation"],
    )

    axes[2].set_xticks(
        x,
        distribution["reference_count"],
    )

    axes[2].set_title(
        "Reference Count Distribution"
    )

    axes[2].set_xlabel("Cell Count")
    axes[2].set_ylabel("Number of Images")
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", alpha=0.2)
    axes[2].set_axisbelow(True)

    fig.suptitle(
        "Ground Truth Reference Statistics",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout()

    FIGURE_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        FIGURE_OUTPUT,
        dpi=300,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return FIGURE_OUTPUT


def main():

    references = pd.read_csv(
        REFERENCE_OUTPUT_PATH,
        dtype={"sequence": str},
    )

    selection = pd.read_csv(
        SELECTION_PATH,
        dtype={"sequence": str},
    )

    validate_references(
        references,
        selection,
    )

    statistics = calculate_statistics(
        references
    )

    distribution = calculate_distribution(
        references
    )

    STATISTICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    statistics.to_csv(
        STATISTICS_PATH,
        index=False,
        float_format="%.6f",
    )

    distribution.to_csv(
        DISTRIBUTION_PATH,
        index=False,
    )

    figure_path = plot_reference_statistics(
        references,
        distribution,
    )

    print("\n=== REFERENCE STATISTICS ===")
    print(
        statistics.round(4).to_string(
            index=False
        )
    )

    print("\n=== REFERENCE DISTRIBUTION ===")
    print(
        distribution.to_string(index=False)
    )

    print("\n=== TOTAL OBSERVATIONS ===")
    print(
        references["reference_count"].sum()
    )

    print("\n=== OUTPUTS ===")
    print(STATISTICS_PATH)
    print(DISTRIBUTION_PATH)
    print(figure_path)

    print("\nReference statistics: PASS")


if __name__ == "__main__":
    main()

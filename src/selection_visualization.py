
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.patches import Patch

from src.dataset import FIGURES_PATH
from src.selection import (
    SEED,
    INVENTORY_PATH,
    OUTPUT_PATH,
    validate_selection,
)


COLORS = {
    "development": "#3979C5",
    "validation": "#D69A35",
    "test": "#8162BB",
    "unused": "#D1D5DB",
}

FIGURE_OUTPUT = (
    FIGURES_PATH / "frame_selection.png"
)


def plot_frame_selection(
    selection: pd.DataFrame,
    inventory: pd.DataFrame,
):
    """Visualize temporal distribution of selected frames."""

    validate_selection(selection, inventory)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(16, 6),
        sharex=True,
    )

    for ax, sequence in zip(
        axes, ("01", "02")
    ):
        sequence_inventory = inventory[
            inventory["sequence"] == sequence
        ]

        sequence_selection = selection[
            selection["sequence"] == sequence
        ]

        selected_groups = dict(
            zip(
                sequence_selection["frame"],
                sequence_selection["data_group"],
            )
        )

        frames = (
            sequence_inventory["frame"]
            .sort_values()
            .tolist()
        )

        colors = [
            COLORS[
                selected_groups.get(
                    frame, "unused"
                )
            ]
            for frame in frames
        ]

        ax.bar(
            frames,
            [1] * len(frames),
            width=0.85,
            color=colors,
            edgecolor="none",
        )

        ax.set_ylim(0, 1.65)
        ax.set_yticks([])
        ax.set_xlim(-1, 92)

        ax.set_title(
            f"Sequence {sequence}",
            loc="left",
            fontweight="bold",
        )

        ax.set_axisbelow(True)
        ax.grid(
            axis="x",
            alpha=0.15,
        )

        for spine in (
            "top", "right", "left"
        ):
            ax.spines[spine].set_visible(False)

        if sequence == "02":
            for block_id, block in (
                sequence_selection.groupby(
                    "block_id"
                )
            ):
                start = int(
                    block["frame"].min()
                )

                end = int(
                    block["frame"].max()
                )

                center = (start + end) / 2

                ax.text(
                    center,
                    1.12,
                    f"Block {block_id}\n"
                    f"{start:03d}-{end:03d}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=COLORS["test"],
                )

    axes[-1].set_xlabel("Frame index")

    axes[-1].set_xticks(
        range(0, 92, 5)
    )

    legend = [
        Patch(
            color=COLORS["development"],
            label="Development (10)",
        ),
        Patch(
            color=COLORS["validation"],
            label="Validation (5)",
        ),
        Patch(
            color=COLORS["test"],
            label="Test (15)",
        ),
        Patch(
            color=COLORS["unused"],
            label="Unused (154)",
        ),
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4,
        frameon=False,
    )

    fig.suptitle(
        "Deterministic Experimental Frame Selection",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    fig.text(
        0.5,
        0.91,
        f"Random seed: {SEED} | "
        f"Available frames: {len(inventory)} | "
        f"Selected frames: {len(selection)}",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(
        rect=(0, 0.09, 1, 0.88)
    )

    FIGURES_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        FIGURE_OUTPUT,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    return FIGURE_OUTPUT


def main():
    inventory = pd.read_csv(
        INVENTORY_PATH,
        dtype={"sequence": str},
    )

    selection = pd.read_csv(
        OUTPUT_PATH,
        dtype={
            "sequence": str,
            "block_id": str,
        },
        keep_default_na=False,
    )

    output = plot_frame_selection(
        selection,
        inventory,
    )

    print("\n=== VISUALIZATION OUTPUT ===")
    print(output)
    print("Frame selection visualization: PASS")


if __name__ == "__main__":
    main()

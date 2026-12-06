
import numpy as np


def validate_count_inputs(
    reference_counts,
    predicted_counts,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate reference and predicted cell counts."""

    reference = np.asarray(reference_counts)
    predicted = np.asarray(predicted_counts)

    if reference.ndim != 1 or predicted.ndim != 1:
        raise ValueError(
            "Cell counts must be one-dimensional."
        )

    if reference.size == 0 or predicted.size == 0:
        raise ValueError(
            "Cell count arrays must not be empty."
        )

    if reference.shape != predicted.shape:
        raise ValueError(
            "Reference and predicted counts "
            "must have equal lengths."
        )

    for name, values in (
        ("Reference", reference),
        ("Predicted", predicted),
    ):
        if not np.issubdtype(
            values.dtype,
            np.integer,
        ):
            raise ValueError(
                f"{name} counts must be integers."
            )

        if np.any(values < 0):
            raise ValueError(
                f"{name} counts must not be negative."
            )

    return (
        reference.astype(np.float64),
        predicted.astype(np.float64),
    )


def calculate_count_metrics(
    reference_counts,
    predicted_counts,
) -> dict:
    """Calculate cell counting performance metrics."""

    reference, predicted = validate_count_inputs(
        reference_counts,
        predicted_counts,
    )

    errors = predicted - reference

    absolute_errors = np.abs(errors)

    squared_errors = np.square(errors)

    exact_matches = int(
        np.count_nonzero(errors == 0)
    )

    image_count = reference.size

    return {
        "image_count": int(image_count),

        "mae": float(
            np.mean(absolute_errors)
        ),

        "rmse": float(
            np.sqrt(
                np.mean(squared_errors)
            )
        ),

        "bias": float(
            np.mean(errors)
        ),

        "exact_count_accuracy_pct": float(
            100.0 * exact_matches / image_count
        ),

        "exact_matches": exact_matches,

        "overcounted_images": int(
            np.count_nonzero(errors > 0)
        ),

        "undercounted_images": int(
            np.count_nonzero(errors < 0)
        ),

        "total_reference_count": int(
            reference.sum()
        ),

        "total_predicted_count": int(
            predicted.sum()
        ),
    }


def main():
    examples = [
        (
            "Perfect prediction",
            [23, 21, 24],
            [23, 21, 24],
        ),
        (
            "Mixed counting errors",
            [23, 21, 24],
            [25, 20, 24],
        ),
        (
            "Balanced counting errors",
            [20, 20],
            [30, 10],
        ),
        (
            "Baseline t011",
            [23],
            [1033],
        ),
    ]

    for name, reference, predicted in examples:

        metrics = calculate_count_metrics(
            reference,
            predicted,
        )

        print(f"\n=== {name.upper()} ===")

        print("Reference:", reference)
        print("Predicted:", predicted)

        for metric, value in metrics.items():

            if isinstance(value, float):
                print(f"{metric}: {value:.6f}")
            else:
                print(f"{metric}: {value}")


if __name__ == "__main__":
    main()

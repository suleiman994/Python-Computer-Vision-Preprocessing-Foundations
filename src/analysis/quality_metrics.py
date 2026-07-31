"""Quality metrics for preprocessing and segmentation outputs."""

from __future__ import annotations

import numpy as np


def mean_squared_error(
    reference: np.ndarray,
    estimate: np.ndarray,
) -> float:
    reference = np.asarray(
        reference,
        dtype=np.float64,
    )
    estimate = np.asarray(
        estimate,
        dtype=np.float64,
    )
    if reference.shape != estimate.shape:
        raise ValueError(
            "Inputs must have equal shapes"
        )
    return float(
        np.mean(
            (
                reference
                - estimate
            ) ** 2
        )
    )


def peak_signal_to_noise_ratio(
    reference: np.ndarray,
    estimate: np.ndarray,
    data_range: float = 1.0,
) -> float:
    mse = mean_squared_error(
        reference,
        estimate,
    )
    if mse <= 1e-15:
        return float("inf")
    return float(
        10.0
        * np.log10(
            (
                data_range ** 2
            )
            / mse
        )
    )


def structural_similarity_global(
    reference: np.ndarray,
    estimate: np.ndarray,
    data_range: float = 1.0,
) -> float:
    reference = np.asarray(
        reference,
        dtype=np.float64,
    )
    estimate = np.asarray(
        estimate,
        dtype=np.float64,
    )
    if reference.shape != estimate.shape:
        raise ValueError(
            "Inputs must have equal shapes"
        )

    c1 = (
        0.01
        * data_range
    ) ** 2
    c2 = (
        0.03
        * data_range
    ) ** 2

    mean_x = float(
        np.mean(
            reference
        )
    )
    mean_y = float(
        np.mean(
            estimate
        )
    )
    variance_x = float(
        np.var(
            reference
        )
    )
    variance_y = float(
        np.var(
            estimate
        )
    )
    covariance = float(
        np.mean(
            (
                reference
                - mean_x
            )
            * (
                estimate
                - mean_y
            )
        )
    )

    numerator = (
        (
            2.0
            * mean_x
            * mean_y
            + c1
        )
        * (
            2.0
            * covariance
            + c2
        )
    )
    denominator = (
        (
            mean_x ** 2
            + mean_y ** 2
            + c1
        )
        * (
            variance_x
            + variance_y
            + c2
        )
    )
    return float(
        numerator
        / max(
            denominator,
            1e-15,
        )
    )


def segmentation_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict:
    prediction = np.asarray(
        prediction
    ).astype(bool)
    target = np.asarray(
        target
    ).astype(bool)

    true_positive = int(
        np.sum(
            prediction
            & target
        )
    )
    true_negative = int(
        np.sum(
            ~prediction
            & ~target
        )
    )
    false_positive = int(
        np.sum(
            prediction
            & ~target
        )
    )
    false_negative = int(
        np.sum(
            ~prediction
            & target
        )
    )

    precision = (
        true_positive
        / max(
            true_positive
            + false_positive,
            1,
        )
    )
    recall = (
        true_positive
        / max(
            true_positive
            + false_negative,
            1,
        )
    )
    intersection_over_union = (
        true_positive
        / max(
            true_positive
            + false_positive
            + false_negative,
            1,
        )
    )
    dice = (
        2.0
        * true_positive
        / max(
            2.0
            * true_positive
            + false_positive
            + false_negative,
            1,
        )
    )

    return {
        "accuracy": float(
            (
                true_positive
                + true_negative
            )
            / max(
                prediction.size,
                1,
            )
        ),
        "precision": float(
            precision
        ),
        "recall": float(
            recall
        ),
        "iou": float(
            intersection_over_union
        ),
        "dice": float(
            dice
        ),
        "false_positive_rate": float(
            false_positive
            / max(
                false_positive
                + true_negative,
                1,
            )
        ),
    }


def contrast_measure(
    grayscale: np.ndarray,
) -> float:
    grayscale = np.asarray(
        grayscale,
        dtype=np.float64,
    )
    return float(
        np.std(
            grayscale
        )
    )


def edge_density(
    edges: np.ndarray,
) -> float:
    return float(
        np.mean(
            np.asarray(
                edges
            )
            > 0
        )
    )

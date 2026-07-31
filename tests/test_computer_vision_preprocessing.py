"""Tests for computer-vision preprocessing foundations."""

import numpy as np

from src.algorithms.preprocessing import (
    adaptive_mean_threshold,
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_opening,
    box_filter,
    canny_like_edges,
    connected_components,
    gaussian_filter,
    histogram_equalization,
    median_filter,
    min_max_normalize,
    otsu_threshold,
    rgb_to_grayscale,
    rgb_to_hsv,
    sobel_gradients,
)
from src.analysis.quality_metrics import (
    peak_signal_to_noise_ratio,
    segmentation_metrics,
    structural_similarity_global,
)
from src.data.synthetic_scene import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    create_synthetic_scene,
)


def test_scene_shape_and_range() -> None:
    image, mask = create_synthetic_scene(
        height=80,
        width=110,
        random_state=1,
    )

    assert image.shape == (
        80,
        110,
        3,
    )
    assert mask.shape == (
        80,
        110,
    )
    assert np.all(
        (image >= 0.0)
        & (image <= 1.0)
    )
    assert set(
        np.unique(mask)
    ).issubset({
        0,
        1,
    })


def test_color_conversion_shapes() -> None:
    image, _ = create_synthetic_scene(
        random_state=2,
    )
    grayscale = rgb_to_grayscale(
        image
    )
    hsv = rgb_to_hsv(
        image
    )

    assert grayscale.shape == image.shape[:2]
    assert hsv.shape == image.shape
    assert np.all(
        (hsv >= 0.0)
        & (hsv <= 1.0)
    )


def test_normalization_and_histogram_equalization() -> None:
    image = np.linspace(
        0.3,
        0.6,
        100,
        dtype=np.float32,
    ).reshape(
        10,
        10,
    )
    normalized = min_max_normalize(
        image
    )
    equalized = histogram_equalization(
        image
    )

    assert np.isclose(
        normalized.min(),
        0.0,
    )
    assert np.isclose(
        normalized.max(),
        1.0,
    )
    assert equalized.shape == image.shape
    assert np.all(
        (equalized >= 0.0)
        & (equalized <= 1.0)
    )


def test_filters_preserve_shape() -> None:
    image, _ = create_synthetic_scene(
        random_state=3,
    )
    grayscale = rgb_to_grayscale(
        image
    )

    for output in [
        box_filter(
            grayscale,
            kernel_size=5,
        ),
        gaussian_filter(
            grayscale,
            sigma=1.2,
        ),
        median_filter(
            grayscale,
            kernel_size=5,
        ),
    ]:
        assert output.shape == grayscale.shape
        assert np.all(
            np.isfinite(output)
        )


def test_median_improves_impulse_noise() -> None:
    image, _ = create_synthetic_scene(
        random_state=4,
    )
    grayscale = rgb_to_grayscale(
        image
    )
    noisy = add_salt_pepper_noise(
        grayscale,
        probability=0.08,
        random_state=4,
    )
    filtered = median_filter(
        noisy,
        kernel_size=5,
    )

    assert peak_signal_to_noise_ratio(
        grayscale,
        filtered,
    ) > peak_signal_to_noise_ratio(
        grayscale,
        noisy,
    )


def test_gaussian_filter_improves_gaussian_noise() -> None:
    image, _ = create_synthetic_scene(
        random_state=5,
    )
    grayscale = rgb_to_grayscale(
        image
    )
    noisy = add_gaussian_noise(
        grayscale,
        standard_deviation=0.09,
        random_state=5,
    )
    filtered = gaussian_filter(
        noisy,
        sigma=1.1,
    )

    assert structural_similarity_global(
        grayscale,
        filtered,
    ) > structural_similarity_global(
        grayscale,
        noisy,
    )


def test_edges_and_threshold_shapes() -> None:
    image, _ = create_synthetic_scene(
        random_state=6,
    )
    grayscale = rgb_to_grayscale(
        image
    )
    horizontal, vertical, magnitude, orientation = sobel_gradients(
        grayscale
    )
    edges = canny_like_edges(
        grayscale
    )
    threshold, otsu = otsu_threshold(
        grayscale
    )
    adaptive = adaptive_mean_threshold(
        grayscale,
        window_size=15,
    )

    assert horizontal.shape == grayscale.shape
    assert vertical.shape == grayscale.shape
    assert magnitude.shape == grayscale.shape
    assert orientation.shape == grayscale.shape
    assert edges.shape == grayscale.shape
    assert otsu.shape == grayscale.shape
    assert adaptive.shape == grayscale.shape
    assert 0.0 <= threshold <= 1.0


def test_morphology_and_components() -> None:
    mask = np.zeros(
        (40, 50),
        dtype=np.uint8,
    )
    mask[5:15, 5:15] = 1
    mask[22:34, 28:42] = 1
    mask[8, 30] = 1

    opened = binary_opening(
        mask,
        iterations=1,
    )
    closed = binary_closing(
        opened,
        iterations=1,
    )
    eroded = binary_erosion(
        closed,
        iterations=1,
    )
    dilated = binary_dilation(
        eroded,
        iterations=1,
    )
    labels, count, areas = connected_components(
        dilated
    )

    assert labels.shape == mask.shape
    assert count == 2
    assert len(areas) == 2


def test_segmentation_metrics_are_correct() -> None:
    target = np.array([
        [1, 1],
        [0, 0],
    ])
    prediction = np.array([
        [1, 0],
        [1, 0],
    ])
    metrics = segmentation_metrics(
        prediction,
        target,
    )

    assert np.isclose(
        metrics["precision"],
        0.5,
    )
    assert np.isclose(
        metrics["recall"],
        0.5,
    )
    assert np.isclose(
        metrics["iou"],
        1.0 / 3.0,
    )

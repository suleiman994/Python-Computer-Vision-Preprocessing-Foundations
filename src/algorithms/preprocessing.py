"""Foundational computer-vision preprocessing algorithms."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def clip01(
    image: np.ndarray,
) -> np.ndarray:
    return np.clip(
        np.asarray(
            image,
            dtype=np.float32,
        ),
        0.0,
        1.0,
    )


def rgb_to_grayscale(
    image: np.ndarray,
) -> np.ndarray:
    image = clip01(
        image
    )
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Expected RGB image with shape HxWx3"
        )
    return (
        0.299 * image[..., 0]
        + 0.587 * image[..., 1]
        + 0.114 * image[..., 2]
    ).astype(np.float32)


def rgb_to_hsv(
    image: np.ndarray,
) -> np.ndarray:
    image = clip01(
        image
    )
    red = image[..., 0]
    green = image[..., 1]
    blue = image[..., 2]

    maximum = np.max(
        image,
        axis=2,
    )
    minimum = np.min(
        image,
        axis=2,
    )
    delta = maximum - minimum

    hue = np.zeros_like(
        maximum
    )
    nonzero = delta > 1e-12

    red_max = (
        nonzero
        & (maximum == red)
    )
    green_max = (
        nonzero
        & (maximum == green)
    )
    blue_max = (
        nonzero
        & (maximum == blue)
    )

    hue[red_max] = (
        (
            green[red_max]
            - blue[red_max]
        )
        / delta[red_max]
    ) % 6.0
    hue[green_max] = (
        (
            blue[green_max]
            - red[green_max]
        )
        / delta[green_max]
        + 2.0
    )
    hue[blue_max] = (
        (
            red[blue_max]
            - green[blue_max]
        )
        / delta[blue_max]
        + 4.0
    )
    hue /= 6.0

    saturation = np.zeros_like(
        maximum
    )
    positive = maximum > 1e-12
    saturation[positive] = (
        delta[positive]
        / maximum[positive]
    )

    return np.stack(
        [
            hue,
            saturation,
            maximum,
        ],
        axis=2,
    ).astype(np.float32)


def min_max_normalize(
    image: np.ndarray,
) -> np.ndarray:
    image = np.asarray(
        image,
        dtype=np.float32,
    )
    minimum = float(
        np.min(image)
    )
    maximum = float(
        np.max(image)
    )
    if maximum - minimum < 1e-12:
        return np.zeros_like(
            image
        )
    return (
        (
            image - minimum
        )
        / (
            maximum - minimum
        )
    ).astype(np.float32)


def gamma_correction(
    image: np.ndarray,
    gamma: float,
) -> np.ndarray:
    if gamma <= 0.0:
        raise ValueError(
            "Gamma must be positive"
        )
    return np.power(
        clip01(image),
        float(gamma),
        dtype=np.float32,
    )


def contrast_stretch(
    image: np.ndarray,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> np.ndarray:
    image = np.asarray(
        image,
        dtype=np.float32,
    )
    lower = float(
        np.percentile(
            image,
            lower_percentile,
        )
    )
    upper = float(
        np.percentile(
            image,
            upper_percentile,
        )
    )
    if upper - lower < 1e-12:
        return min_max_normalize(
            image
        )
    stretched = (
        image - lower
    ) / (
        upper - lower
    )
    return np.clip(
        stretched,
        0.0,
        1.0,
    ).astype(np.float32)


def histogram_equalization(
    grayscale: np.ndarray,
    bins: int = 256,
) -> np.ndarray:
    grayscale = clip01(
        grayscale
    )
    if grayscale.ndim != 2:
        raise ValueError(
            "Histogram equalization expects grayscale image"
        )

    hist, edges = np.histogram(
        grayscale.ravel(),
        bins=bins,
        range=(0.0, 1.0),
    )
    cumulative = np.cumsum(
        hist
    ).astype(np.float64)
    nonzero = cumulative[
        cumulative > 0
    ]
    if len(nonzero) == 0:
        return grayscale.copy()

    cumulative = (
        cumulative
        - nonzero[0]
    )
    denominator = float(
        cumulative[-1]
    )
    if denominator <= 0.0:
        return grayscale.copy()

    cumulative /= denominator
    bin_index = np.clip(
        np.searchsorted(
            edges[1:],
            grayscale,
            side="right",
        ),
        0,
        bins - 1,
    )
    return cumulative[
        bin_index
    ].astype(np.float32)


def box_filter(
    image: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    if kernel_size <= 0:
        raise ValueError(
            "Kernel size must be positive"
        )
    size = (
        (kernel_size, kernel_size, 1)
        if image.ndim == 3
        else kernel_size
    )
    return ndimage.uniform_filter(
        image,
        size=size,
        mode="reflect",
    ).astype(np.float32)


def gaussian_filter(
    image: np.ndarray,
    sigma: float = 1.4,
) -> np.ndarray:
    if sigma <= 0.0:
        raise ValueError(
            "Sigma must be positive"
        )
    sigma_value = (
        (sigma, sigma, 0.0)
        if image.ndim == 3
        else sigma
    )
    return ndimage.gaussian_filter(
        image,
        sigma=sigma_value,
        mode="reflect",
    ).astype(np.float32)


def median_filter(
    image: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    if kernel_size <= 0:
        raise ValueError(
            "Kernel size must be positive"
        )
    size = (
        (kernel_size, kernel_size, 1)
        if image.ndim == 3
        else kernel_size
    )
    return ndimage.median_filter(
        image,
        size=size,
        mode="reflect",
    ).astype(np.float32)


def unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.2,
    amount: float = 1.2,
) -> np.ndarray:
    blurred = gaussian_filter(
        image,
        sigma=sigma,
    )
    sharpened = (
        image
        + amount
        * (
            image
            - blurred
        )
    )
    return clip01(
        sharpened
    )


def sobel_gradients(
    grayscale: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    grayscale = np.asarray(
        grayscale,
        dtype=np.float32,
    )
    horizontal = ndimage.sobel(
        grayscale,
        axis=1,
        mode="reflect",
    ) / 8.0
    vertical = ndimage.sobel(
        grayscale,
        axis=0,
        mode="reflect",
    ) / 8.0
    magnitude = np.hypot(
        horizontal,
        vertical,
    )
    orientation = np.arctan2(
        vertical,
        horizontal,
    )
    return (
        horizontal.astype(np.float32),
        vertical.astype(np.float32),
        magnitude.astype(np.float32),
        orientation.astype(np.float32),
    )


def laplacian_edges(
    grayscale: np.ndarray,
) -> np.ndarray:
    response = ndimage.laplace(
        np.asarray(
            grayscale,
            dtype=np.float32,
        ),
        mode="reflect",
    )
    return np.abs(
        response
    ).astype(np.float32)


def canny_like_edges(
    grayscale: np.ndarray,
    sigma: float = 1.2,
    low_threshold: float = 0.08,
    high_threshold: float = 0.18,
) -> np.ndarray:
    """Simplified Canny-style edge map with smoothing and hysteresis."""
    smoothed = gaussian_filter(
        grayscale,
        sigma=sigma,
    )
    _, _, magnitude, _ = sobel_gradients(
        smoothed
    )
    normalized = min_max_normalize(
        magnitude
    )
    strong = normalized >= high_threshold
    weak = (
        normalized >= low_threshold
    ) & ~strong

    connected = ndimage.binary_dilation(
        strong,
        structure=np.ones(
            (3, 3),
            dtype=bool,
        ),
        iterations=1,
    )
    edges = strong | (
        weak & connected
    )
    return edges.astype(
        np.uint8
    )


def global_threshold(
    grayscale: np.ndarray,
    threshold: float,
) -> np.ndarray:
    return (
        np.asarray(
            grayscale,
            dtype=np.float32,
        )
        >= float(
            threshold
        )
    ).astype(np.uint8)


def otsu_threshold(
    grayscale: np.ndarray,
    bins: int = 256,
) -> tuple[float, np.ndarray]:
    grayscale = clip01(
        grayscale
    )
    hist, edges = np.histogram(
        grayscale.ravel(),
        bins=bins,
        range=(0.0, 1.0),
    )
    probability = hist.astype(
        np.float64
    )
    probability /= max(
        probability.sum(),
        1.0,
    )

    centers = (
        edges[:-1]
        + edges[1:]
    ) / 2.0
    omega = np.cumsum(
        probability
    )
    mean = np.cumsum(
        probability
        * centers
    )
    total_mean = mean[-1]

    denominator = (
        omega
        * (
            1.0 - omega
        )
    )
    between = np.zeros_like(
        denominator
    )
    valid = denominator > 1e-12
    between[valid] = (
        (
            total_mean
            * omega[valid]
            - mean[valid]
        ) ** 2
        / denominator[valid]
    )
    index = int(
        np.argmax(
            between
        )
    )
    threshold = float(
        centers[index]
    )
    return (
        threshold,
        global_threshold(
            grayscale,
            threshold,
        ),
    )


def adaptive_mean_threshold(
    grayscale: np.ndarray,
    window_size: int = 21,
    offset: float = 0.03,
) -> np.ndarray:
    local_mean = ndimage.uniform_filter(
        grayscale,
        size=window_size,
        mode="reflect",
    )
    return (
        grayscale
        >= (
            local_mean
            - offset
        )
    ).astype(np.uint8)


def binary_erosion(
    mask: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    return ndimage.binary_erosion(
        mask.astype(bool),
        structure=np.ones(
            (3, 3),
            dtype=bool,
        ),
        iterations=iterations,
    ).astype(np.uint8)


def binary_dilation(
    mask: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    return ndimage.binary_dilation(
        mask.astype(bool),
        structure=np.ones(
            (3, 3),
            dtype=bool,
        ),
        iterations=iterations,
    ).astype(np.uint8)


def binary_opening(
    mask: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    return ndimage.binary_opening(
        mask.astype(bool),
        structure=np.ones(
            (3, 3),
            dtype=bool,
        ),
        iterations=iterations,
    ).astype(np.uint8)


def binary_closing(
    mask: np.ndarray,
    iterations: int = 1,
) -> np.ndarray:
    return ndimage.binary_closing(
        mask.astype(bool),
        structure=np.ones(
            (3, 3),
            dtype=bool,
        ),
        iterations=iterations,
    ).astype(np.uint8)


def morphological_gradient(
    mask: np.ndarray,
) -> np.ndarray:
    dilated = binary_dilation(
        mask,
        iterations=1,
    )
    eroded = binary_erosion(
        mask,
        iterations=1,
    )
    return (
        dilated
        - eroded
    ).astype(np.uint8)


def connected_components(
    mask: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray]:
    labels, count = ndimage.label(
        mask.astype(bool),
        structure=np.ones(
            (3, 3),
            dtype=np.uint8,
        ),
    )
    areas = np.bincount(
        labels.ravel()
    )[1:]
    return (
        labels.astype(np.int32),
        int(count),
        areas.astype(np.int64),
    )

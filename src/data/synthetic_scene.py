"""Synthetic computer-vision scenes for preprocessing experiments."""

from __future__ import annotations

import numpy as np


def _draw_rectangle(
    image: np.ndarray,
    top: int,
    left: int,
    height: int,
    width: int,
    value: tuple[float, float, float],
) -> None:
    image[
        top:top + height,
        left:left + width,
        :
    ] = np.asarray(
        value,
        dtype=np.float32,
    )


def _draw_circle(
    image: np.ndarray,
    center_row: int,
    center_col: int,
    radius: int,
    value: tuple[float, float, float],
) -> None:
    rows, cols = np.ogrid[
        :image.shape[0],
        :image.shape[1],
    ]
    mask = (
        (rows - center_row) ** 2
        + (cols - center_col) ** 2
        <= radius ** 2
    )
    image[mask] = np.asarray(
        value,
        dtype=np.float32,
    )


def create_synthetic_scene(
    height: int = 160,
    width: int = 220,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return clean RGB scene and ideal foreground mask."""
    rng = np.random.default_rng(
        random_state
    )

    row_gradient = np.linspace(
        0.10,
        0.40,
        height,
        dtype=np.float32,
    )[:, None]
    col_gradient = np.linspace(
        0.00,
        0.18,
        width,
        dtype=np.float32,
    )[None, :]

    image = np.zeros(
        (height, width, 3),
        dtype=np.float32,
    )
    image[..., 0] = (
        row_gradient
        + 0.35 * col_gradient
    )
    image[..., 1] = (
        0.85 * row_gradient
        + 0.70 * col_gradient
    )
    image[..., 2] = (
        0.65 * row_gradient
        + col_gradient
    )

    mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    _draw_rectangle(
        image,
        34,
        26,
        50,
        68,
        (0.92, 0.22, 0.16),
    )
    mask[34:84, 26:94] = 1

    _draw_rectangle(
        image,
        96,
        130,
        34,
        58,
        (0.12, 0.78, 0.28),
    )
    mask[96:130, 130:188] = 1

    _draw_circle(
        image,
        66,
        157,
        25,
        (0.14, 0.34, 0.96),
    )
    rows, cols = np.ogrid[
        :height,
        :width,
    ]
    circle_mask = (
        (rows - 66) ** 2
        + (cols - 157) ** 2
        <= 25 ** 2
    )
    mask[circle_mask] = 1

    # Thin bright lines provide edge and morphology tests.
    image[18:21, 118:204, :] = 0.90
    image[132:136, 18:102, :] = 0.75

    image += rng.normal(
        0.0,
        0.006,
        image.shape,
    ).astype(np.float32)

    return (
        np.clip(
            image,
            0.0,
            1.0,
        ),
        mask,
    )


def add_gaussian_noise(
    image: np.ndarray,
    standard_deviation: float = 0.08,
    random_state: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(
        random_state
    )
    noisy = (
        np.asarray(
            image,
            dtype=np.float32,
        )
        + rng.normal(
            0.0,
            standard_deviation,
            image.shape,
        ).astype(np.float32)
    )
    return np.clip(
        noisy,
        0.0,
        1.0,
    )


def add_salt_pepper_noise(
    image: np.ndarray,
    probability: float = 0.04,
    random_state: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(
        random_state
    )
    noisy = np.asarray(
        image,
        dtype=np.float32,
    ).copy()

    selector = rng.random(
        image.shape[:2]
    )
    salt = selector < (
        probability / 2.0
    )
    pepper = selector > (
        1.0
        - probability / 2.0
    )

    if image.ndim == 3:
        noisy[salt, :] = 1.0
        noisy[pepper, :] = 0.0
    else:
        noisy[salt] = 1.0
        noisy[pepper] = 0.0

    return noisy


def create_low_contrast_scene(
    image: np.ndarray,
) -> np.ndarray:
    image = np.asarray(
        image,
        dtype=np.float32,
    )
    return np.clip(
        0.34
        + 0.30 * image,
        0.0,
        1.0,
    )


def create_illumination_variant(
    image: np.ndarray,
) -> np.ndarray:
    height, width = image.shape[:2]
    illumination = np.linspace(
        0.45,
        1.15,
        width,
        dtype=np.float32,
    )[None, :, None]
    vignette_row = np.linspace(
        0.85,
        1.0,
        height,
        dtype=np.float32,
    )[:, None, None]
    return np.clip(
        image
        * illumination
        * vignette_row,
        0.0,
        1.0,
    )

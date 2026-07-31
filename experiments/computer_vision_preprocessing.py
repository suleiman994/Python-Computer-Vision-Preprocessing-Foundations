"""Computer Vision Series Phase 1: preprocessing foundations."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algorithms.preprocessing import (
    adaptive_mean_threshold,
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_opening,
    box_filter,
    canny_like_edges,
    connected_components,
    contrast_stretch,
    gamma_correction,
    gaussian_filter,
    histogram_equalization,
    laplacian_edges,
    median_filter,
    min_max_normalize,
    morphological_gradient,
    otsu_threshold,
    rgb_to_grayscale,
    rgb_to_hsv,
    sobel_gradients,
    unsharp_mask,
)
from src.analysis.quality_metrics import (
    contrast_measure,
    edge_density,
    mean_squared_error,
    peak_signal_to_noise_ratio,
    segmentation_metrics,
    structural_similarity_global,
)
from src.data.synthetic_scene import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    create_illumination_variant,
    create_low_contrast_scene,
    create_synthetic_scene,
)

FIG = ROOT / "results" / "figures"
ANI = ROOT / "results" / "animations"
MET = ROOT / "results" / "metrics"


def save_color_space_figure(
    clean_rgb: np.ndarray,
) -> None:
    grayscale = rgb_to_grayscale(
        clean_rgb
    )
    hsv = rgb_to_hsv(
        clean_rgb
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.0, 8.0),
    )
    axes[0, 0].imshow(
        clean_rgb
    )
    axes[0, 0].set_title(
        "RGB image"
    )
    axes[0, 1].imshow(
        grayscale,
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axes[0, 1].set_title(
        "Grayscale luminance"
    )
    axes[0, 2].imshow(
        hsv[..., 0],
        cmap="hsv",
        vmin=0.0,
        vmax=1.0,
    )
    axes[0, 2].set_title(
        "Hue"
    )
    axes[1, 0].imshow(
        hsv[..., 1],
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axes[1, 0].set_title(
        "Saturation"
    )
    axes[1, 1].imshow(
        hsv[..., 2],
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axes[1, 1].set_title(
        "Value"
    )
    axes[1, 2].hist(
        grayscale.ravel(),
        bins=50,
    )
    axes[1, 2].set_title(
        "Grayscale histogram"
    )
    axes[1, 2].set_xlabel(
        "Intensity"
    )
    axes[1, 2].set_ylabel(
        "Pixel count"
    )

    for ax in axes.flat[:5]:
        ax.axis("off")

    fig.suptitle(
        "Image Representation and Color Spaces"
    )
    fig.tight_layout()
    fig.savefig(
        FIG / "01_color_spaces.png",
        dpi=190,
    )
    plt.close(fig)


def save_noise_filter_figure(
    clean_gray: np.ndarray,
) -> pd.DataFrame:
    gaussian_noisy = add_gaussian_noise(
        clean_gray,
        standard_deviation=0.10,
        random_state=12,
    )
    impulse_noisy = add_salt_pepper_noise(
        clean_gray,
        probability=0.07,
        random_state=13,
    )

    outputs = {
        "Gaussian noisy": gaussian_noisy,
        "Gaussian filter": gaussian_filter(
            gaussian_noisy,
            sigma=1.25,
        ),
        "Box filter": box_filter(
            gaussian_noisy,
            kernel_size=5,
        ),
        "Impulse noisy": impulse_noisy,
        "Median filter": median_filter(
            impulse_noisy,
            kernel_size=5,
        ),
        "Gaussian on impulse": gaussian_filter(
            impulse_noisy,
            sigma=1.25,
        ),
    }

    rows = []
    for name, output in outputs.items():
        rows.append({
            "method": name,
            "mse": mean_squared_error(
                clean_gray,
                output,
            ),
            "psnr_db": peak_signal_to_noise_ratio(
                clean_gray,
                output,
            ),
            "global_ssim": structural_similarity_global(
                clean_gray,
                output,
            ),
        })

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.0, 8.0),
    )
    for ax, (
        name,
        output,
    ) in zip(
        axes.flat,
        outputs.items(),
    ):
        ax.imshow(
            output,
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(
        "Noise Models and Spatial Filtering"
    )
    fig.tight_layout()
    fig.savefig(
        FIG / "02_noise_and_filtering.png",
        dpi=190,
    )
    plt.close(fig)

    return pd.DataFrame(
        rows
    )


def save_contrast_figure(
    clean_rgb: np.ndarray,
) -> pd.DataFrame:
    low_contrast_rgb = create_low_contrast_scene(
        clean_rgb
    )
    low_gray = rgb_to_grayscale(
        low_contrast_rgb
    )

    outputs = {
        "Low contrast": low_gray,
        "Min-max normalized": min_max_normalize(
            low_gray
        ),
        "Contrast stretch": contrast_stretch(
            low_gray,
            2.0,
            98.0,
        ),
        "Histogram equalized": histogram_equalization(
            low_gray
        ),
        "Gamma 0.6": gamma_correction(
            low_gray,
            gamma=0.6,
        ),
        "Unsharp mask": unsharp_mask(
            contrast_stretch(
                low_gray
            ),
            sigma=1.2,
            amount=1.25,
        ),
    }

    rows = []
    for name, output in outputs.items():
        rows.append({
            "method": name,
            "mean_intensity": float(
                np.mean(
                    output
                )
            ),
            "standard_deviation_contrast": contrast_measure(
                output
            ),
            "minimum": float(
                np.min(
                    output
                )
            ),
            "maximum": float(
                np.max(
                    output
                )
            ),
        })

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.0, 8.0),
    )
    for ax, (
        name,
        output,
    ) in zip(
        axes.flat,
        outputs.items(),
    ):
        ax.imshow(
            output,
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(
        "Intensity Normalization and Contrast Enhancement"
    )
    fig.tight_layout()
    fig.savefig(
        FIG / "03_contrast_enhancement.png",
        dpi=190,
    )
    plt.close(fig)

    return pd.DataFrame(
        rows
    )


def save_edge_figure(
    clean_gray: np.ndarray,
) -> pd.DataFrame:
    horizontal, vertical, magnitude, orientation = sobel_gradients(
        clean_gray
    )
    laplacian = laplacian_edges(
        clean_gray
    )
    canny = canny_like_edges(
        clean_gray,
        sigma=1.15,
        low_threshold=0.12,
        high_threshold=0.26,
    )

    outputs = {
        "Sobel horizontal": np.abs(
            horizontal
        ),
        "Sobel vertical": np.abs(
            vertical
        ),
        "Sobel magnitude": min_max_normalize(
            magnitude
        ),
        "Gradient orientation": (
            orientation + np.pi
        ) / (
            2.0 * np.pi
        ),
        "Laplacian response": min_max_normalize(
            laplacian
        ),
        "Canny-like edges": canny,
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.0, 8.0),
    )
    for ax, (
        name,
        output,
    ) in zip(
        axes.flat,
        outputs.items(),
    ):
        ax.imshow(
            output,
            cmap="gray",
        )
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(
        "Gradient and Edge Detection"
    )
    fig.tight_layout()
    fig.savefig(
        FIG / "04_edge_detection.png",
        dpi=190,
    )
    plt.close(fig)

    rows = [
        {
            "edge_method": name,
            "edge_density": edge_density(
                output > 0.18
                if output.dtype != np.uint8
                else output
            ),
            "mean_response": float(
                np.mean(
                    output
                )
            ),
        }
        for name, output in outputs.items()
    ]
    return pd.DataFrame(
        rows
    )


def save_threshold_morphology_figure(
    illumination_rgb: np.ndarray,
    ideal_mask: np.ndarray,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
]:
    hsv = rgb_to_hsv(
        illumination_rgb
    )
    saturation = hsv[..., 1]

    otsu_value, otsu_mask = otsu_threshold(
        saturation
    )
    adaptive = adaptive_mean_threshold(
        saturation,
        window_size=25,
        offset=0.08,
    )
    opened = binary_opening(
        otsu_mask,
        iterations=1,
    )
    closed = binary_closing(
        opened,
        iterations=2,
    )
    eroded = binary_erosion(
        closed,
        iterations=1,
    )
    dilated = binary_dilation(
        eroded,
        iterations=1,
    )
    boundary = morphological_gradient(
        dilated
    )

    masks = {
        "Otsu saturation": otsu_mask,
        "Adaptive saturation": adaptive,
        "Opening": opened,
        "Closing": closed,
        "Erosion + dilation": dilated,
        "Morphological gradient": boundary,
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.0, 8.0),
    )
    for ax, (
        name,
        output,
    ) in zip(
        axes.flat,
        masks.items(),
    ):
        ax.imshow(
            output,
            cmap="gray",
            vmin=0,
            vmax=1,
        )
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(
        f"Thresholding and Binary Morphology | Otsu threshold={otsu_value:.3f}"
    )
    fig.tight_layout()
    fig.savefig(
        FIG / "05_thresholding_and_morphology.png",
        dpi=190,
    )
    plt.close(fig)

    rows = []
    for name, output in masks.items():
        if name == "Morphological gradient":
            continue
        rows.append({
            "method": name,
            **segmentation_metrics(
                output,
                ideal_mask,
            ),
        })

    return (
        pd.DataFrame(
            rows
        ),
        dilated,
    )


def save_components_figure(
    clean_rgb: np.ndarray,
    mask: np.ndarray,
) -> pd.DataFrame:
    labels, count, areas = connected_components(
        mask
    )

    overlay = clean_rgb.copy()
    component_rows = []

    for label in range(
        1,
        count + 1,
    ):
        rows, cols = np.nonzero(
            labels == label
        )
        if len(rows) == 0:
            continue

        top = int(
            rows.min()
        )
        bottom = int(
            rows.max()
        )
        left = int(
            cols.min()
        )
        right = int(
            cols.max()
        )
        area = int(
            len(rows)
        )

        component_rows.append({
            "component": label,
            "area_pixels": area,
            "top": top,
            "left": left,
            "bottom": bottom,
            "right": right,
            "height": bottom - top + 1,
            "width": right - left + 1,
        })

        overlay[
            top:bottom + 1,
            [left, right],
            :
        ] = 1.0
        overlay[
            [top, bottom],
            left:right + 1,
            :
        ] = 1.0

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14.0, 4.8),
    )
    axes[0].imshow(
        mask,
        cmap="gray",
    )
    axes[0].set_title(
        "Cleaned binary mask"
    )
    axes[1].imshow(
        labels,
        cmap="tab20",
    )
    axes[1].set_title(
        f"Connected components: {count}"
    )
    axes[2].imshow(
        overlay
    )
    axes[2].set_title(
        "Bounding boxes"
    )

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(
        FIG / "06_connected_components.png",
        dpi=190,
    )
    plt.close(fig)

    return pd.DataFrame(
        component_rows
    )


def kernel_benchmark(
    noisy_gray: np.ndarray,
    clean_gray: np.ndarray,
) -> pd.DataFrame:
    rows = []

    for kernel_size in [
        3,
        5,
        7,
        9,
    ]:
        for name, function in [
            (
                "Box",
                lambda image, size: box_filter(
                    image,
                    kernel_size=size,
                ),
            ),
            (
                "Median",
                lambda image, size: median_filter(
                    image,
                    kernel_size=size,
                ),
            ),
        ]:
            start = time.perf_counter()
            output = function(
                noisy_gray,
                kernel_size,
            )
            elapsed = (
                time.perf_counter()
                - start
            ) * 1000.0
            rows.append({
                "filter": name,
                "kernel_size": kernel_size,
                "latency_ms": elapsed,
                "psnr_db": peak_signal_to_noise_ratio(
                    clean_gray,
                    output,
                ),
                "global_ssim": structural_similarity_global(
                    clean_gray,
                    output,
                ),
            })

    for sigma in [
        0.7,
        1.0,
        1.4,
        2.0,
    ]:
        start = time.perf_counter()
        output = gaussian_filter(
            noisy_gray,
            sigma=sigma,
        )
        elapsed = (
            time.perf_counter()
            - start
        ) * 1000.0
        rows.append({
            "filter": "Gaussian",
            "kernel_size": sigma,
            "latency_ms": elapsed,
            "psnr_db": peak_signal_to_noise_ratio(
                clean_gray,
                output,
            ),
            "global_ssim": structural_similarity_global(
                clean_gray,
                output,
            ),
        })

    table = pd.DataFrame(
        rows
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.5, 5.2),
    )
    for name, group in table.groupby(
        "filter"
    ):
        axes[0].plot(
            group[
                "kernel_size"
            ],
            group[
                "psnr_db"
            ],
            marker="o",
            label=name,
        )
        axes[1].plot(
            group[
                "kernel_size"
            ],
            group[
                "latency_ms"
            ],
            marker="o",
            label=name,
        )

    axes[0].set_xlabel(
        "Kernel size or Gaussian sigma"
    )
    axes[0].set_ylabel(
        "PSNR [dB]"
    )
    axes[0].set_title(
        "Denoising Quality"
    )
    axes[0].grid(
        True,
        alpha=0.3,
    )
    axes[0].legend()

    axes[1].set_xlabel(
        "Kernel size or Gaussian sigma"
    )
    axes[1].set_ylabel(
        "Measured latency [ms]"
    )
    axes[1].set_title(
        "Quality–Latency Tradeoff"
    )
    axes[1].grid(
        True,
        alpha=0.3,
    )
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        FIG / "07_filter_quality_latency.png",
        dpi=190,
    )
    plt.close(fig)

    return table


def save_pipeline_figure(
    clean_rgb: np.ndarray,
    final_mask: np.ndarray,
) -> None:
    noisy = add_gaussian_noise(
        clean_rgb,
        standard_deviation=0.06,
        random_state=41,
    )
    denoised = gaussian_filter(
        noisy,
        sigma=1.0,
    )
    enhanced = contrast_stretch(
        denoised
    )
    gray = rgb_to_grayscale(
        enhanced
    )
    edges = canny_like_edges(
        gray,
        sigma=1.0,
        low_threshold=0.12,
        high_threshold=0.24,
    )

    stages = {
        "Input": clean_rgb,
        "Noisy sensor image": noisy,
        "Denoised": denoised,
        "Contrast enhanced": enhanced,
        "Edges": edges,
        "Foreground mask": final_mask,
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.5, 8.0),
    )
    for ax, (
        name,
        output,
    ) in zip(
        axes.flat,
        stages.items(),
    ):
        if output.ndim == 2:
            ax.imshow(
                output,
                cmap="gray",
            )
        else:
            ax.imshow(
                output
            )
        ax.set_title(name)
        ax.axis("off")

    fig.suptitle(
        "Complete Computer-Vision Preprocessing Pipeline"
    )
    fig.tight_layout()
    fig.savefig(
        FIG / "08_complete_preprocessing_pipeline.png",
        dpi=190,
    )
    plt.close(fig)


def save_denoising_animation(
    noisy_gray: np.ndarray,
) -> None:
    sigma_values = np.linspace(
        0.15,
        2.60,
        18,
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.6, 4.5),
    )

    def update(
        frame_index: int,
    ):
        sigma = float(
            sigma_values[
                frame_index
            ]
        )
        output = gaussian_filter(
            noisy_gray,
            sigma=sigma,
        )

        axes[0].clear()
        axes[1].clear()

        axes[0].imshow(
            noisy_gray,
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
        axes[0].set_title(
            "Noisy input"
        )
        axes[0].axis("off")

        axes[1].imshow(
            output,
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
        axes[1].set_title(
            f"Gaussian smoothing σ={sigma:.2f}"
        )
        axes[1].axis("off")

        fig.tight_layout()
        return []

    animation = FuncAnimation(
        fig,
        update,
        frames=len(
            sigma_values
        ),
        interval=260,
        blit=False,
    )
    animation.save(
        ANI / "gaussian_smoothing_progression.gif",
        writer=PillowWriter(
            fps=4
        ),
        dpi=84,
    )
    plt.close(fig)


def main() -> None:
    FIG.mkdir(
        parents=True,
        exist_ok=True,
    )
    ANI.mkdir(
        parents=True,
        exist_ok=True,
    )
    MET.mkdir(
        parents=True,
        exist_ok=True,
    )

    clean_rgb, ideal_mask = create_synthetic_scene(
        height=160,
        width=220,
        random_state=42,
    )
    clean_gray = rgb_to_grayscale(
        clean_rgb
    )
    illumination_rgb = create_illumination_variant(
        clean_rgb
    )

    save_color_space_figure(
        clean_rgb
    )
    filter_table = save_noise_filter_figure(
        clean_gray
    )
    contrast_table = save_contrast_figure(
        clean_rgb
    )
    edge_table = save_edge_figure(
        clean_gray
    )
    (
        segmentation_table,
        final_mask,
    ) = save_threshold_morphology_figure(
        illumination_rgb,
        ideal_mask,
    )
    component_table = save_components_figure(
        clean_rgb,
        final_mask,
    )

    noisy_gray = add_gaussian_noise(
        clean_gray,
        standard_deviation=0.10,
        random_state=12,
    )
    benchmark_table = kernel_benchmark(
        noisy_gray,
        clean_gray,
    )
    save_pipeline_figure(
        clean_rgb,
        final_mask,
    )
    save_denoising_animation(
        noisy_gray
    )

    filter_table.to_csv(
        MET / "denoising_quality.csv",
        index=False,
    )
    contrast_table.to_csv(
        MET / "contrast_metrics.csv",
        index=False,
    )
    edge_table.to_csv(
        MET / "edge_metrics.csv",
        index=False,
    )
    segmentation_table.to_csv(
        MET / "segmentation_metrics.csv",
        index=False,
    )
    component_table.to_csv(
        MET / "connected_components.csv",
        index=False,
    )
    benchmark_table.to_csv(
        MET / "filter_quality_latency.csv",
        index=False,
    )

    best_filter = filter_table.sort_values(
        "psnr_db",
        ascending=False,
    ).iloc[0]
    best_segmentation = segmentation_table.sort_values(
        "iou",
        ascending=False,
    ).iloc[0]

    summary = {
        "series": (
            "Computer Vision, Hardware "
            "and Sensor Fusion"
        ),
        "phase": 1,
        "topic": (
            "Computer vision "
            "preprocessing foundations"
        ),
        "image_shape": list(
            clean_rgb.shape
        ),
        "best_denoising_method": (
            best_filter.to_dict()
        ),
        "best_segmentation_preprocessing": (
            best_segmentation.to_dict()
        ),
        "connected_component_count": int(
            len(
                component_table
            )
        ),
        "important_notes": [
            "Preprocessing changes the signal presented to every downstream perception algorithm.",
            "RGB, grayscale, and HSV separate different forms of appearance information.",
            "Gaussian and box filters are effective for distributed noise, while median filtering is strong for impulse noise.",
            "Contrast enhancement improves visibility but can amplify noise and alter downstream thresholds.",
            "Sobel and Laplacian operators estimate intensity discontinuities using different derivative models.",
            "Canny-style processing combines smoothing, gradients, thresholding, and edge connectivity.",
            "Global thresholds assume reasonably uniform illumination; adaptive thresholds use local statistics.",
            "Morphological opening removes small foreground artifacts, while closing fills small holes and gaps.",
            "PSNR and SSIM evaluate image similarity, while IoU and Dice evaluate segmentation masks.",
            "Quality, latency, memory, numerical precision, and hardware implementation must be assessed together.",
        ],
    }
    (
        MET
        / "experiment_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    if float(
        best_filter[
            "psnr_db"
        ]
    ) < 22.0:
        raise RuntimeError(
            "Denoising experiment quality is too low"
        )
    if float(
        best_segmentation[
            "iou"
        ]
    ) < 0.70:
        raise RuntimeError(
            "Foreground preprocessing quality is too low"
        )

    print(
        "Computer-vision preprocessing project completed successfully."
    )


if __name__ == "__main__":
    main()

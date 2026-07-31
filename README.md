<div align="center">

# Computer Vision Preprocessing Foundations

### Image Formation · RGB · Grayscale · HSV · Normalization · Contrast · Denoising · Edge Detection · Thresholding · Morphology · Quality Metrics

**Computer Vision, Hardware and Sensor Fusion — Phase 1**

</div>

---

## Project Objective

This repository builds the preprocessing layer used before segmentation, optical flow, stereovision, detection, tracking, and sensor fusion.

```text
raw image
→
color conversion
→
normalization
→
denoising
→
contrast enhancement
→
edge or region extraction
→
morphology
→
quality assessment
```

The project includes:

- Synthetic RGB scene and ideal foreground mask.
- RGB-to-grayscale conversion.
- RGB-to-HSV conversion.
- Min-max normalization.
- Gamma correction.
- Contrast stretching.
- Histogram equalization.
- Gaussian noise.
- Salt-and-pepper noise.
- Box, Gaussian, and median filtering.
- Unsharp masking.
- Sobel gradients.
- Laplacian edges.
- Simplified Canny-style edges.
- Global, Otsu, and adaptive thresholding.
- Erosion, dilation, opening, closing, and morphological gradient.
- Connected components and bounding boxes.
- MSE, PSNR, global SSIM, IoU, Dice, Precision, Recall, and latency.
- Quality–latency benchmark.
- Generated figures and GIF.
- CSV metrics and JSON summary.
- Tests.
- Arabic exam notes.
- Exactly 60 questions with answers.

---

# 1. Digital Image

A digital image is a two-dimensional sampled signal whose pixels store intensity or color values.

# 2. Pixel

A pixel is the smallest addressable image sample.

# 3. Spatial Resolution

Spatial resolution is the number of image samples across width and height.

# 4. Bit Depth

Bit depth determines how many intensity levels can be represented.

# 5. Dynamic Range

Dynamic range describes the span between the darkest and brightest measurable values.

# 6. Image Formation

Image formation maps scene radiance through optics and a sensor into digital pixel values.

# 7. RGB

RGB represents color using red, green, and blue channels.

# 8. Grayscale

Grayscale represents luminance using one intensity channel.

# 9. HSV

HSV separates hue, saturation, and brightness-like value information.

# 10. Color Conversion

Color conversion changes representation while preserving as much relevant information as possible.

# 11. Normalization

Normalization maps values to a controlled numerical range.

# 12. Standardization

Standardization subtracts a mean and divides by a standard deviation.

# 13. Min-Max Scaling

Min-max scaling maps the minimum and maximum to selected bounds.

# 14. Gamma Correction

Gamma correction applies a nonlinear power transformation to intensity.

# 15. Contrast

Contrast measures intensity variation between image regions.

# 16. Contrast Stretching

Contrast stretching expands a limited intensity range.

# 17. Histogram

An image histogram counts pixels at each intensity level.

# 18. Histogram Equalization

Histogram equalization redistributes intensities using the cumulative histogram.

# 19. Local Contrast Enhancement

Local enhancement adapts contrast using neighborhoods or tiles.

# 20. Noise

Noise is unwanted random variation introduced by sensing, transmission, or processing.

# 21. Gaussian Noise

Gaussian noise has approximately normally distributed amplitude.

# 22. Salt-and-Pepper Noise

Salt-and-pepper noise creates isolated minimum and maximum values.

# 23. Linear Filtering

Linear filtering computes weighted neighborhood sums.

# 24. Convolution

Convolution slides a kernel across an image and computes local responses.

# 25. Kernel

A kernel is a small matrix defining a spatial operation.

# 26. Box Filter

A box filter replaces each pixel with the mean of a neighborhood.

# 27. Gaussian Filter

A Gaussian filter smooths using distance-dependent weights.

# 28. Median Filter

A median filter replaces a pixel with the neighborhood median.

# 29. Denoising Tradeoff

Stronger smoothing reduces noise but also removes detail.

# 30. Sharpening

Sharpening increases local high-frequency contrast.

# 31. Unsharp Mask

Unsharp masking adds a scaled high-frequency residual to the image.

# 32. First Derivative

First spatial derivatives respond strongly to intensity transitions.

# 33. Sobel Operator

Sobel filters estimate horizontal and vertical gradients.

# 34. Gradient Magnitude

Gradient magnitude measures edge strength.

# 35. Gradient Orientation

Gradient orientation describes the direction of strongest intensity change.

# 36. Second Derivative

Second derivatives respond to rapid gradient changes.

# 37. Laplacian Operator

The Laplacian sums second derivatives across spatial axes.

# 38. Canny Edge Detection

Canny combines smoothing, gradients, nonmaximum suppression, and hysteresis thresholding.

# 39. Thresholding

Thresholding converts a continuous intensity image into discrete regions.

# 40. Global Threshold

A global threshold uses one value for the complete image.

# 41. Otsu Method

Otsu chooses a threshold that maximizes between-class variance.

# 42. Adaptive Threshold

Adaptive thresholding computes local thresholds from neighborhood statistics.

# 43. Binary Image

A binary image stores foreground and background labels.

# 44. Structuring Element

A structuring element defines the neighborhood used by morphology.

# 45. Erosion

Erosion shrinks foreground regions.

# 46. Dilation

Dilation expands foreground regions.

# 47. Opening

Opening performs erosion followed by dilation to remove small foreground artifacts.

# 48. Closing

Closing performs dilation followed by erosion to fill small gaps and holes.

# 49. Morphological Gradient

The morphological gradient extracts object boundaries from dilation and erosion.

# 50. Connected Components

Connected-component labeling assigns one label to each connected foreground region.

# 51. Bounding Box

A bounding box is the smallest axis-aligned rectangle enclosing an object.

# 52. Foreground Mask

A foreground mask marks pixels belonging to objects of interest.

# 53. MSE

Mean Squared Error measures average squared pixel difference.

# 54. PSNR

Peak Signal-to-Noise Ratio expresses reconstruction error on a logarithmic scale.

# 55. SSIM

Structural Similarity evaluates luminance, contrast, and structural agreement.

# 56. IoU

Intersection over Union measures overlap between predicted and reference regions.

# 57. Dice Score

Dice measures twice the overlap divided by the total predicted and reference area.

# 58. Latency

Latency is the time required to process one image.

# 59. Quality-Latency Tradeoff

A preprocessing method must balance visual quality with computational cost.

# 60. Main Lesson

Computer-vision preprocessing prepares raw images for reliable segmentation, detection, tracking, depth, and sensor-fusion algorithms.

---

# Generated Results

## Color Spaces

<p align="center">
<img src="./results/figures/01_color_spaces.png" width="950">
</p>

## Noise and Filtering

<p align="center">
<img src="./results/figures/02_noise_and_filtering.png" width="950">
</p>

## Contrast Enhancement

<p align="center">
<img src="./results/figures/03_contrast_enhancement.png" width="950">
</p>

## Edge Detection

<p align="center">
<img src="./results/figures/04_edge_detection.png" width="950">
</p>

## Thresholding and Morphology

<p align="center">
<img src="./results/figures/05_thresholding_and_morphology.png" width="950">
</p>

## Connected Components

<p align="center">
<img src="./results/figures/06_connected_components.png" width="950">
</p>

## Quality–Latency Tradeoff

<p align="center">
<img src="./results/figures/07_filter_quality_latency.png" width="950">
</p>

## Complete Pipeline

<p align="center">
<img src="./results/figures/08_complete_preprocessing_pipeline.png" width="950">
</p>

## Gaussian Smoothing Animation

<p align="center">
<img src="./results/animations/gaussian_smoothing_progression.gif" width="900">
</p>

---

# Result Files

```text
results/figures/01_color_spaces.png
results/figures/02_noise_and_filtering.png
results/figures/03_contrast_enhancement.png
results/figures/04_edge_detection.png
results/figures/05_thresholding_and_morphology.png
results/figures/06_connected_components.png
results/figures/07_filter_quality_latency.png
results/figures/08_complete_preprocessing_pipeline.png
results/animations/gaussian_smoothing_progression.gif
results/metrics/denoising_quality.csv
results/metrics/contrast_metrics.csv
results/metrics/edge_metrics.csv
results/metrics/segmentation_metrics.csv
results/metrics/connected_components.csv
results/metrics/filter_quality_latency.csv
results/metrics/experiment_summary.json
```

---

# Project Structure

```text
python-computer-vision-preprocessing-foundations/
├── README.md
├── requirements.txt
├── run.py
├── src/
│   ├── data/
│   │   └── synthetic_scene.py
│   ├── algorithms/
│   │   └── preprocessing.py
│   └── analysis/
│       └── quality_metrics.py
├── experiments/
│   └── computer_vision_preprocessing.py
├── tests/
│   └── test_computer_vision_preprocessing.py
├── results/
│   ├── figures/
│   ├── animations/
│   └── metrics/
└── docs/
    └── exam_notes_ar.md
```

---

# Installation and Run

```bash
git clone https://github.com/suleiman994/Python-Computer-Vision-Preprocessing-Foundations.git
cd Python-Computer-Vision-Preprocessing-Foundations
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run.py
pytest -q
```

---

# Questions and Answers

## 1. What is a digital image?

**Answer:** A sampled two-dimensional signal made of pixels.

## 2. What is a pixel?

**Answer:** The smallest addressable image sample.

## 3. What is spatial resolution?

**Answer:** The number of pixels across image width and height.

## 4. What does bit depth control?

**Answer:** The number of representable intensity levels.

## 5. What is dynamic range?

**Answer:** The span between the darkest and brightest measurable values.

## 6. What does image formation describe?

**Answer:** How a scene becomes sensor measurements and digital pixels.

## 7. What are RGB channels?

**Answer:** Red, green, and blue.

## 8. Why convert RGB to grayscale?

**Answer:** To reduce dimensionality when color is unnecessary.

## 9. What does HSV separate?

**Answer:** Hue, saturation, and value.

## 10. Why use HSV?

**Answer:** It can separate color identity from brightness.

## 11. What is normalization?

**Answer:** Mapping values into a controlled range.

## 12. What is standardization?

**Answer:** Subtracting a mean and dividing by standard deviation.

## 13. What is min-max scaling?

**Answer:** Mapping minimum and maximum values to chosen limits.

## 14. What is gamma correction?

**Answer:** A nonlinear intensity power transformation.

## 15. What does gamma below one usually do?

**Answer:** Brightens dark regions.

## 16. What is contrast stretching?

**Answer:** Expanding a limited intensity range.

## 17. What is a histogram?

**Answer:** A count of pixels at each intensity.

## 18. What does histogram equalization use?

**Answer:** The cumulative intensity distribution.

## 19. Can contrast enhancement amplify noise?

**Answer:** Yes.

## 20. What is image noise?

**Answer:** Unwanted random intensity variation.

## 21. What is Gaussian noise?

**Answer:** Noise with approximately normal amplitude distribution.

## 22. What is salt-and-pepper noise?

**Answer:** Sparse minimum and maximum intensity corruption.

## 23. What is linear filtering?

**Answer:** Weighted summation over neighborhoods.

## 24. What is convolution?

**Answer:** Sliding a kernel and computing local responses.

## 25. What is a kernel?

**Answer:** A small matrix defining a spatial operator.

## 26. What does a box filter compute?

**Answer:** A local mean.

## 27. What does a Gaussian filter do?

**Answer:** Smooths with distance-weighted averaging.

## 28. Which filter is effective for impulse noise?

**Answer:** Median filtering.

## 29. What is the denoising tradeoff?

**Answer:** Noise reduction versus detail loss.

## 30. What is sharpening?

**Answer:** Increasing high-frequency local contrast.

## 31. What is an unsharp mask?

**Answer:** Original image plus a scaled high-frequency residual.

## 32. What do first derivatives detect?

**Answer:** Intensity transitions.

## 33. What does the Sobel operator estimate?

**Answer:** Horizontal and vertical gradients.

## 34. What is gradient magnitude?

**Answer:** Edge strength.

## 35. What is gradient orientation?

**Answer:** Direction of intensity change.

## 36. What do second derivatives detect?

**Answer:** Rapid changes in the first derivative.

## 37. What is the Laplacian?

**Answer:** The sum of second spatial derivatives.

## 38. What stages are associated with Canny?

**Answer:** Smoothing, gradients, thinning, and hysteresis.

## 39. What is thresholding?

**Answer:** Converting continuous values into discrete regions.

## 40. What is a global threshold?

**Answer:** One threshold for the whole image.

## 41. What does Otsu optimize?

**Answer:** Between-class variance.

## 42. When is adaptive thresholding useful?

**Answer:** When illumination varies spatially.

## 43. What is a binary image?

**Answer:** An image with foreground and background values.

## 44. What is a structuring element?

**Answer:** The neighborhood shape used by morphology.

## 45. What does erosion do?

**Answer:** Shrinks foreground.

## 46. What does dilation do?

**Answer:** Expands foreground.

## 47. What does opening do?

**Answer:** Removes small foreground artifacts.

## 48. What does closing do?

**Answer:** Fills small gaps and holes.

## 49. What is a morphological gradient?

**Answer:** A boundary obtained from dilation minus erosion.

## 50. What is connected-component labeling?

**Answer:** Assigning labels to connected foreground regions.

## 51. What is a bounding box?

**Answer:** The smallest axis-aligned rectangle around an object.

## 52. What is a foreground mask?

**Answer:** A binary map of object pixels.

## 53. What is MSE?

**Answer:** Average squared difference between images.

## 54. What is PSNR?

**Answer:** A logarithmic image-error metric in decibels.

## 55. What is SSIM?

**Answer:** A structural similarity metric.

## 56. What is IoU?

**Answer:** Intersection area divided by union area.

## 57. What is Dice score?

**Answer:** Twice overlap divided by total predicted and reference area.

## 58. What is latency?

**Answer:** Processing time for one image.

## 59. Why evaluate quality and latency together?

**Answer:** The best visual result may be too slow for real time.

## 60. What is the next topic?

**Answer:** Foreground object segmentation.

---

# Series Roadmap

- [x] Phase 1: Computer-vision preprocessing foundations
- [ ] Phase 2: Foreground object segmentation
- [ ] Phase 3: Optical flow and motion estimation
- [ ] Phase 4: Stereo vision and depth estimation
- [ ] Phase 5: Object detection
- [ ] Phase 6: Multi-object detection and tracking
- [ ] Phase 7: Hardware-aware real-time computer vision
- [ ] Phase 8: Perception-algorithm quality assessment
- [ ] Phase 9: Radar and LiDAR perception systems
- [ ] Phase 10: Integrated camera–radar–LiDAR sensor fusion

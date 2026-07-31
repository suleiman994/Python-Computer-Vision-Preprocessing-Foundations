# ملخص عربي — Computer Vision Preprocessing

## Pipeline

```text
Raw image
→
Color conversion
→
Normalization
→
Denoising
→
Contrast enhancement
→
Edges or threshold
→
Morphology
```

## Filters

```text
Gaussian noise
→
Gaussian filter
```

```text
Salt-and-pepper noise
→
Median filter
```

## Edge Detection

```text
Sobel
→
first derivative
```

```text
Laplacian
→
second derivative
```

## Morphology

```text
Erosion:
shrinks foreground
```

```text
Dilation:
expands foreground
```

```text
Opening:
removes small foreground noise
```

```text
Closing:
fills small gaps and holes
```

## Quality Metrics

```text
Image restoration:
MSE, PSNR, SSIM
```

```text
Segmentation:
IoU, Dice, Precision, Recall
```

## أهم نقطة

```text
Preprocessing is not decoration.
It changes the input to every later perception algorithm.
```

الشرح الكامل و60 سؤال مع الإجابات موجودة داخل README.

---
title: "Convolutional Neural Network Explained Visually: Kernels to Classes"
date: 2026-12-15
updated: 2026-12-15
author: "Abid Hasan"
badge: "Computer Vision"
category: "Computer Vision"
series: "Computer Vision"
excerpt: "How a CNN reads an image: small kernels slide over pixels to build feature maps, pooling shrinks them, and a final classifier turns the result into class probabilities."
seo_title: "Convolutional Neural Network Explained — LearnWithAbid"
seo_description: "Convolutional neural network explained visually: kernels, feature maps, stride, padding, pooling and softmax, with a worked numeric example and NumPy code."
tags: "Convolutional Neural Network, CNN, Computer Vision, Deep Learning, Image Classification, NumPy"
cover: "/assets/images/convolutional-neural-network-cover.svg"
cover_credit: "Original diagram for LearnWithAbid."
cover_source_url: ""
cover_license: "Original"
cover_alt: "Convolutional neural network diagram showing an image, sliding kernels, feature maps, pooling and class probabilities"
cover_alt_bn: "কনভোলিউশনাল নিউরাল নেটওয়ার্কের ছবি: ইনপুট ছবি, স্লাইডিং কার্নেল, ফিচার ম্যাপ, পুলিং ও ক্লাসের সম্ভাবনা"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "কনভোলিউশনাল নিউরাল নেটওয়ার্ক: কার্নেল থেকে ক্লাস পর্যন্ত"
excerpt_bn: "CNN কীভাবে ছবি পড়ে: ছোট কার্নেল পিক্সেলের ওপর স্লাইড করে ফিচার ম্যাপ বানায়, পুলিং তা ছোট করে, আর শেষে ক্লাসিফায়ার ক্লাসের সম্ভাবনা দেয়।"
---
A **convolutional neural network (CNN)** is built around one observation about images: nearby pixels belong together. An edge is a sudden change between neighbours, an eye is a local pattern, and a cat is still a cat in any corner of the photo. So a CNN slides many small pattern detectors across the picture, records where each pattern appears, and combines those local clues into a decision. This post follows that journey from one kernel to the final class probabilities.

## Why a plain MLP struggles with images

A multilayer perceptron (MLP) expects a flat list of numbers, so the image must be flattened first. That destroys the two-dimensional structure: neighbouring pixels become distant entries. The cost is also severe. A `224 × 224 × 3` colour image has 150,528 values; connecting them to 1,000 hidden neurons needs about 150.5 million weights in the first layer alone. Each weight is also tied to one position, so an edge learned top-left teaches nothing about the same edge bottom-right. A CNN fixes both problems with **locality** — each detector sees only a small patch — and **weight sharing** — the same detector is reused everywhere.

## Convolution: a small kernel slides over the image

The detector is a **kernel** (or filter): a small grid of learnable weights, commonly `3 × 3`. Convolution places it over one patch, multiplies each weight by the pixel beneath it, adds the products and a bias, writes the result into an output grid, then slides and repeats. (Frameworks technically compute cross-correlation, without flipping the kernel, but everyone calls it convolution.)

### Worked example: detecting a vertical edge

Take a tiny greyscale image, bright (`10`) on the left and dark (`0`) on the right, every row identical:

```text
10 10 0 0 0
10 10 0 0 0
10 10 0 0 0
10 10 0 0 0
10 10 0 0 0
```

Use a vertical-edge kernel that rewards bright pixels on its left and dark pixels on its right:

```text
 1 0 -1
 1 0 -1
 1 0 -1
```

Over the top-left patch, the multiply-and-add calculation is:

```text
Each row: 10×1 + 10×0 + 0×(-1) = 10
Total (bias = 0): 10 + 10 + 10 = 30
```

The large positive response, `30`, says a bright-to-dark vertical edge is here. Slide one step right, over columns `10, 0, 0`, and the total is again `30`. Slide once more into the all-dark region and the response is `0`. A uniform bright patch also gives `0`, since each row computes `10 - 10`. Exactly right: an edge detector should stay silent in flat regions and fire where brightness changes.

![Diagram of a convolutional neural network: an input image, a sliding 3x3 kernel producing feature maps, ReLU and pooling, stacked layers, then flattening into a classifier with softmax probabilities](/assets/images/convolutional-neural-network-diagram.svg)

*Source: Original diagram for LearnWithAbid.*

{{sim:cnn}}

## Feature maps: one map per pattern

One kernel's output grid is a **feature map**: where its pattern occurs and how strongly. A layer runs many kernels in parallel — say 64 — producing 64 stacked maps, called **channels**: edges, corners, textures, whatever training finds useful. For colour input each kernel extends through all channels, so a `3 × 3` kernel over RGB has `3 × 3 × 3 = 27` weights plus a bias. Sixty-four such kernels need only 1,792 parameters, shared across the whole image. Compare that with the MLP's 150 million.

## Stride and padding control the output size

**Stride** is the step size: stride 1 visits every position; stride 2 skips every other one and roughly halves the output. **Padding** adds a border of zeros so the kernel can centre on edge pixels and the output need not shrink. For input size `W`, kernel `K`, padding `P`, and stride `S`:

```text
W_out = floor((W + 2P - K) / S) + 1
```

Check the worked example: `W = 5`, `K = 3`, `P = 0`, `S = 1` gives `(5 - 3) + 1 = 3`, the three positions we computed. For a real image, `W = 224`, `K = 3`, `P = 1`, `S = 1` gives `224` — padding of one preserves size, which is why "same" padding is so common. This formula prevents the most frequent beginner bug: shapes that surprise the next layer.

## ReLU: keeping the useful signal

Each convolution output passes through an activation, usually **ReLU**: `max(0, x)`. Positive responses pass unchanged; negative ones become `0`. Our `30` stays `30`, while an opposite-direction edge scoring `-12` becomes `0` for this kernel, leaving another kernel to report it. Without this nonlinearity, stacked layers would collapse into one linear operation however deep the network became. ReLU is also cheap, and its gradient is `1` for positive inputs, helping training signals survive through many layers.

## Pooling: shrinking while keeping the strongest clue

**Pooling** downsamples each feature map, most often with `2 × 2` max pooling: split the map into blocks of four and keep only the largest value, so a block of `30, 12, 4, 28` becomes `30`. The map halves in each dimension — `112 × 112 × 64` becomes `56 × 56 × 64` — while channels stay untouched. This tolerates small shifts — a strong response matters more than its exact position — and cuts later computation. Some modern architectures use strided convolutions instead, learning how to downsample.

## Stacking layers: edges, parts, objects

Stacked blocks build a hierarchy. The first layer sees tiny patches, so it learns edges, colour contrasts, and simple textures. The next combines those into corners, curves, and repeated patterns. Deeper layers assemble parts — an eye, a wheel, a window — and the deepest respond to whole objects. Each layer's **receptive field** — the region influencing one value — grows with depth. Nobody programmes this hierarchy; it emerges because reusing simple features economically explains many images.

## Flatten, fully connected layers, and softmax

After the last block, the feature maps are **flattened** into a vector and passed through fully connected layers that weigh evidence from every remaining feature. The final layer outputs one raw score, or **logit**, per class, and **softmax** converts logits into probabilities summing to one: logits `[2, 1, 0]` become roughly `[0.67, 0.24, 0.09]`. That step is essentially [logistic regression](/posts/logistic-regression.html) generalised to many classes, on learned features. Some architectures use global average pooling instead of flattening to reduce overfitting.

## How the kernels learn

Kernel values are not hand-chosen. Training starts from small random kernels, shows labelled images, measures error with a loss such as cross-entropy, and adjusts every weight to reduce it. Gradients come from [backpropagation](/posts/backpropagation.html); because a kernel is shared across positions, its gradient sums contributions from everywhere it was used, so a detector that helped anywhere is reinforced everywhere. Random noise gradually sharpens into edge, texture, and part detectors.

## A tiny convolution in NumPy

This reproduces the worked example, giving feature-map rows of `[30, 30, 0]`:

```python
import numpy as np

image = np.tile([10, 10, 0, 0, 0], (5, 1)).astype(float)
kernel = np.array([[1, 0, -1],
                   [1, 0, -1],
                   [1, 0, -1]], dtype=float)

def conv2d(x, k):
    kh, kw = k.shape
    out = np.zeros((x.shape[0] - kh + 1, x.shape[1] - kw + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(x[i:i+kh, j:j+kw] * k)
    return out

print(np.maximum(0, conv2d(image, kernel)))  # ReLU
# [[30. 30.  0.] [30. 30.  0.] [30. 30.  0.]]
```

Frameworks vectorise this, but the arithmetic is identical: multiply, sum, slide, repeat.

## CNN or Vision Transformer?

CNNs bake in locality and translation equivariance, so they learn well from modest datasets. A [Vision Transformer](/posts/vision-transformer-explained.html) cuts the image into patches and lets self-attention relate every patch to every other from layer one; with very large pre-training it can match or beat CNNs, but it must learn spatial structure a CNN gets for free. Convolution also powers generative models: the denoising network in [latent diffusion](/posts/latent-diffusion-explained.html) is built largely from convolutional blocks.

## Common mistakes

- **Forgetting channel depth**: a kernel over RGB input has depth 3; each output channel needs its own full kernel.
- **Guessing output shapes** instead of applying the stride and padding formula first.
- **Pooling too aggressively** early, deleting small but decisive details.
- **Skipping pixel normalisation**, causing huge activations and unstable training.
- **Treating softmax as guaranteed truth**: `0.67` is relative confidence, not a promise.
- **Training from scratch** when fine-tuning pre-trained weights would usually win.

## Summary

A CNN reads an image locally and hierarchically. Shared kernels slide over pixels, each producing a feature map. ReLU keeps positive evidence, pooling shrinks maps while preserving strong signals, and stacked layers build edges into parts and parts into objects. Flattening, fully connected layers, and softmax give class probabilities; backpropagation tunes every kernel from examples.

## FAQ

### Why are kernels usually 3 × 3?

Two stacked `3 × 3` layers see the same area as one `5 × 5` layer with fewer parameters and an extra ReLU between them, so small kernels are cheaper and more expressive.

### Does pooling lose information?

Yes, deliberately: exact positions and weaker responses are traded for smaller maps, shift tolerance, and less computation.

### Can a CNN work on non-image data?

Yes. One-dimensional convolutions suit audio and time series; three-dimensional ones suit video and medical scans — anywhere neighbours are related and patterns can appear in different places.

## References

- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-Based Learning Applied to Document Recognition.* Proceedings of the IEEE, 86(11), 2278–2324. https://doi.org/10.1109/5.726791
- Karpathy, A., Johnson, J., & Yeung, S. *CS231n: Convolutional Neural Networks for Visual Recognition* (Stanford course notes). http://cs231n.github.io/convolutional-networks/
- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). *ImageNet Classification with Deep Convolutional Neural Networks.* Advances in Neural Information Processing Systems 25. https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf

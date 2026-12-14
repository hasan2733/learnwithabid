---
title: "U-Net Architecture Explained: Skip Connections for Precise Segmentation"
date: 2026-12-15
updated: 2026-12-15
author: "Abid Hasan"
category: "Computer Vision"
series: "Computer Vision"
badge: "Computer Vision"
excerpt: "U-Net architecture explained from first principles: how the contracting and expansive paths, skip connections, and concatenation produce pixel-accurate segmentation maps, with tensor shapes and PyTorch code."
seo_title: "U-Net Architecture Explained — LearnWithAbid"
seo_description: "Learn U-Net architecture explained with encoder-decoder paths, skip connections, tensor shapes, PyTorch code, Dice loss, and medical image segmentation tips."
tags: "U-Net, semantic segmentation, medical imaging, encoder-decoder, skip connections, PyTorch, computer vision, deep learning"
cover: "/assets/images/u-net-cover.webp"
cover_credit: "Image: Mehrdad Yazdani, CC BY-SA 4.0, via Wikimedia Commons (resized on a white background)."
cover_source_url: "https://commons.wikimedia.org/wiki/File:Example_architecture_of_U-Net_for_producing_k_256-by-256_image_masks_for_a_256-by-256_RGB_image.png"
cover_license: "CC BY-SA 4.0"
cover_alt: "Diagram of the U-Net architecture showing a contracting encoder path, a bottleneck, an expansive decoder path, and horizontal skip connections"
cover_alt_bn: "U-Net আর্কিটেকচারের ডায়াগ্রাম: সংকোচনশীল এনকোডার পথ, বটলনেক, সম্প্রসারণশীল ডিকোডার পথ এবং অনুভূমিক স্কিপ কানেকশন"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "U-Net আর্কিটেকচার ব্যাখ্যা: নির্ভুল সেগমেন্টেশনের জন্য স্কিপ কানেকশন"
excerpt_bn: "প্রথম নীতি থেকে U-Net আর্কিটেকচার ব্যাখ্যা: সংকোচন ও সম্প্রসারণ পথ, স্কিপ কানেকশন এবং কনক্যাটেনেশন কীভাবে পিক্সেল-নির্ভুল সেগমেন্টেশন ম্যাপ তৈরি করে — টেনসর শেপ ও PyTorch কোডসহ।"
---

## Introduction: why segmentation needs a different shape

Image classification asks *what is in this image?* Semantic segmentation asks a harder question: *what is at every pixel?* The output is a map, the same height and width as the input, where each pixel gets its own class — background, cell, tumour, road, and so on.

That creates a tension. Deciding what a pixel belongs to needs context: a dark blob could be a cell nucleus or a shadow, and only the surrounding tissue tells you which. Context comes from downsampling, which shrinks the feature map so each unit sees more of the image. But downsampling throws away exactly what segmentation needs most: precise location. At 1/16 resolution you know *roughly* where a boundary is, not *exactly* where it is.

U-Net, introduced by Ronneberger, Fischer, and Brox in 2015 for biomedical segmentation, resolves this with an elegant shape. A **contracting path** (encoder) compresses the image to capture context, an **expansive path** (decoder) expands it back to recover resolution, and **skip connections** copy fine detail across from encoder to decoder at every level. Drawn out, it forms a letter U — and it works so well that U-Net is still a default for medical segmentation, and a core component inside modern diffusion models.

{{sim:u-net}}

## The architecture, piece by piece

### Contracting path (encoder)

The encoder resembles a classification network. Each level applies two 3×3 convolutions with ReLU, then 2×2 max-pooling that halves height and width, while the channel count doubles. Resolution falls as feature richness rises: early layers encode edges and textures, deeper layers encode shapes and meaning. For the training mechanics behind this, see our explainer on [backpropagation](/posts/backpropagation.html).

### Bottleneck

At the bottom of the U is the smallest, deepest feature map. Each unit there sees a large patch of the input, so it carries the most global context and the least spatial detail. Everything about *what* is in the image flows through here; everything about *where exactly* boundaries lie must come from the skip connections.

### Expansive path (decoder) and skip connections

The decoder mirrors the encoder. Each level upsamples with a 2×2 transposed convolution (doubling height and width, halving channels), then **concatenates** the result with the encoder feature map from the matching level, delivered by a skip connection. Two 3×3 convolutions with ReLU blend the coarse semantics coming up from below with the fine detail coming across. A final 1×1 convolution maps features to one score channel per class.

![U-Net architecture diagram with contracting path on the left, expansive path on the right, and skip connections copying feature maps across](/assets/images/u-net-diagram.webp)

*Figure: The U-Net architecture — contracting path (left), expansive path (right), and skip connections carrying high-resolution detail across. Source: Image: Mehrdad Yazdani, CC BY-SA 4.0, via Wikimedia Commons (resized on a white background).*

### Concatenation versus addition

This is where U-Net differs from residual networks. A ResNet skip *adds* its input to its output, forcing equal channels and blending both signals into one. U-Net *stacks* encoder features alongside decoder features on the channel axis, so the following convolutions learn how to combine "what" (decoder) with "where" (encoder). Concatenation preserves both signals intact; the cost is more channels, hence more parameters, in the decoder. For dense prediction, that trade is usually worth it.

## Worked example: tensor shapes

Let us trace a modern padded U-Net (padding keeps sizes tidy), base width 64, four levels, grayscale 256×256 input. Shapes are channels × height × width, ignoring batch.

| Stage | Output shape |
|---|---|
| Input | 1 × 256 × 256 |
| Encoder 1: 2× conv 3×3 | 64 × 256 × 256 |
| Pool, Encoder 2 | 128 × 128 × 128 |
| Pool, Encoder 3 | 256 × 64 × 64 |
| Pool, Bottleneck | 512 × 32 × 32 |
| Upsample + concat skip 3 | 512 × 64 × 64 |
| Decoder 3 | 256 × 64 × 64 |
| Upsample + concat skip 2 | 256 × 128 × 128 |
| Decoder 2 | 128 × 128 × 128 |
| Upsample + concat skip 1 | 128 × 256 × 256 |
| Decoder 1 | 64 × 256 × 256 |
| Output: conv 1×1 | num_classes × 256 × 256 |

The pattern at each decoder level: upsampling halves channels, concatenation doubles them back, convolutions reduce them again. Channel-mismatch crashes almost always happen at a concatenation — check that upsampled channels plus skip channels equal the next convolution's input channels.

## The original paper: valid convolutions and overlap-tile

The 2015 paper used **valid (unpadded) convolutions**, so every 3×3 convolution shrank the map. A 572×572 input produced a 388×388 output, and skip connections were centre-cropped to match. The missing border was the price of never padding with invented values.

For images larger than one tile, the authors used the **overlap-tile strategy**: cut the image into overlapping tiles, predict each with extra context around its edges, and keep only the central region of each prediction, so every kept pixel was predicted with full surrounding context. Mirroring filled in context at the image borders.

Two more ideas matter in practice. Medical datasets are small — sometimes dozens of annotated images — so the authors relied on elastic deformation augmentation, warping image and mask together. And they used **weighted cross-entropy**, giving pixels near borders between touching cells higher weight so the network learns thin separation lines:

$$L = -\sum_{x} w(x) \log p_{\ell(x)}(x)$$

Here $p_{\ell(x)}(x)$ is the predicted probability of the true class at pixel $x$, and $w(x)$ is a precomputed weight map, larger near boundaries and for rare classes.

## Dice and IoU: losses and metrics that fit segmentation

Plain cross-entropy fails quietly under class imbalance: if 99% of pixels are background, predicting all background scores 99% accuracy and learns nothing. Segmentation therefore uses overlap measures. For predicted set $P$ and ground truth $G$, the **Dice coefficient** is

$$\text{Dice} = \frac{2\,|P \cap G|}{|P| + |G|}$$

and **Intersection over Union (IoU)** is

$$\text{IoU} = \frac{|P \cap G|}{|P \cup G|}$$

Both run from 0 to 1, related by $\text{Dice} = 2\,\text{IoU}/(1+\text{IoU})$, so Dice always reads higher for the same prediction — never compare one paper's Dice with another's IoU. A soft Dice loss, often combined with cross-entropy, handles imbalance far better than cross-entropy alone.

## A compact PyTorch implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=2, base=64):
        super().__init__()
        widths = [base, base*2, base*4, base*8]
        self.enc, ch = nn.ModuleList(), in_ch
        for w in widths:
            self.enc.append(DoubleConv(ch, w)); ch = w
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(widths[-1], widths[-1]*2)
        self.up, self.dec, ch = nn.ModuleList(), nn.ModuleList(), widths[-1]*2
        for w in reversed(widths):
            self.up.append(nn.ConvTranspose2d(ch, w, 2, stride=2))
            self.dec.append(DoubleConv(w*2, w))  # w upsampled + w skip
            ch = w
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        skips = []
        for block in self.enc:
            x = block(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        for up, block, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:],
                                  mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))  # concat, not add
        return self.head(x)

print(UNet()(torch.randn(1, 1, 256, 256)).shape)  # [1, 2, 256, 256]
```

Modern versions add normalisation (the original had none) and sometimes replace transposed convolutions with bilinear upsampling plus convolution to avoid checkerboard artefacts.

## Where U-Net is used — and where it lives now

U-Net still dominates **medical image segmentation**: cells and nuclei in microscopy, organs and tumours in CT and MRI, retinal vessels — anywhere data is limited but boundaries must be exact. The same properties suit satellite imagery and industrial inspection.

Its second life is arguably bigger. The denoising network inside most **diffusion models** is a U-Net: it receives a noisy image plus a timestep embedding and predicts the noise at the same resolution — exactly the dense, resolution-preserving prediction U-Net is built for, with attention added at low resolutions. In our guide to [latent diffusion models](/posts/latent-diffusion-explained.html), the U-Net does that iterative denoising. Contrast the [Vision Transformer](/posts/vision-transformer-explained.html), which replaces convolutions with self-attention over patches; hybrids mix both, but the encoder–decoder-with-skips skeleton survives in nearly all of them.

Variants worth knowing: **UNet++** nests dense skip pathways to narrow the semantic gap between encoder and decoder features; **nnU-Net** self-configures preprocessing, architecture, and training for a dataset and remains a formidable medical baseline; **ResUNet** adds residual connections inside blocks to ease training deeper networks.

## Common mistakes

- **Channel arithmetic at concatenation.** Decoder input channels must equal upsampled plus skip channels — the most common U-Net bug.
- **Spatial size mismatch.** If input dimensions are not divisible by $2^{\text{depth}}$, pooling and upsampling misalign. Pad, resize, or interpolate before concatenating.
- **Plain cross-entropy on imbalanced masks.** The model collapses to background. Use Dice or Dice + cross-entropy, and judge by Dice/IoU, not accuracy.
- **Augmenting image and mask differently.** Geometric transforms must match exactly; intensity transforms apply only to the image.
- **Leaking slices across splits.** Slices from one patient are highly correlated — split by patient, not by slice, or validation scores will flatter you.
- **Expecting same-size output from valid convolutions.** The original design shrinks 572×572 to 388×388; most modern code pads instead. Know which you are running.

## Summary

U-Net architecture explained in one sentence: compress to understand, expand to locate, and copy detail across at every level so nothing precise is lost on the way down. Add overlap-tile inference, weighted or Dice-based losses, and strong augmentation, and you have a design that conquered medical segmentation and became the backbone of diffusion models. When you need pixel-accurate output, start with U-Net — then justify anything more complicated against it.

## FAQ

### Why concatenation instead of addition in skip connections?

Encoder features carry fine spatial detail, decoder features carry coarse semantics. Addition would blend them irreversibly into the same channels; concatenation keeps both intact and lets later convolutions learn the combination, at the cost of more parameters.

### How much training data does U-Net need?

Less than most segmentation architectures — the original paper won challenges with a few dozen annotated images, thanks to heavy augmentation, especially elastic deformations. More data helps, but augmentation and a Dice-based loss matter as much.

### Is U-Net still relevant now that transformers exist?

Yes. Transformer segmenters need large datasets to shine, while U-Net's convolutional biases work well with limited data. nnU-Net remains a top medical baseline, and diffusion models use U-Net variants as their denoising backbone.

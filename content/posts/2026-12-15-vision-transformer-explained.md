---
title: "Vision Transformer Explained: An Image as a Sequence of Patches"
date: 2026-12-15
updated: 2026-12-15
author: "Abid Hasan"
category: "Computer Vision"
series: "Computer Vision"
badge: "Computer Vision"
excerpt: "A Vision Transformer cuts an image into patches, turns each patch into a token, and lets self-attention decide how every part of the picture relates to every other part."
seo_title: "Vision Transformer (ViT) Explained — LearnWithAbid"
seo_description: "Vision Transformers explained: patch embeddings, class token, positional embeddings and multi-head self-attention, with a worked example and PyTorch code."
tags: "Vision Transformer, ViT, Computer Vision, Self-Attention, Deep Learning, PyTorch"
cover: "/assets/images/vision-transformer-explained-cover.webp"
cover_credit: "Image: Daniel Voigt Godoy, CC BY 4.0, via Wikimedia Commons (resized, placed on a dark background)."
cover_source_url: "https://commons.wikimedia.org/wiki/File:Vision_Transformer.png"
cover_license: "CC BY 4.0"
cover_alt: "Vision Transformer cover illustration showing an image divided into patches connected by attention lines"
cover_alt_bn: "Vision Transformer-এর কভার ছবি: একটি ছবিকে প্যাচে ভাগ করে অ্যাটেনশন লাইন দিয়ে যুক্ত করা হয়েছে"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "Vision Transformer ব্যাখ্যা: ছবি যখন patch-এর sequence"
excerpt_bn: "Vision Transformer ছবিকে patch-এ কেটে প্রতিটিকে token বানায়, তারপর self-attention দিয়ে ছবির প্রতিটি অংশের সঙ্গে বাকি অংশের সম্পর্ক শেখে।"
---
A convolutional neural network (CNN) reads an image the way a fingertip scans a page: small filters slide over neighbouring pixels, early layers find edges and textures, and only deeper layers assemble those local clues into objects. A **Vision Transformer (ViT)** takes almost the opposite route. It cuts the image into a grid of patches, treats each patch as a token — much like a word in a sentence — and lets a Transformer encoder compare every patch with every other patch from the very first layer. 
## Why move a language model idea into vision?

Transformers were introduced for sequence modelling, where self-attention lets each token gather information from the whole sequence instead of only from its neighbours. Images are not naturally sequences, but they can be made into one. If a photograph is divided into fixed-size squares, the squares can be ordered left to right and top to bottom, embedded as vectors, and processed by the same encoder machinery that works so well on text.
The missing structure is the key trade-off. A CNN begins with useful assumptions, called **inductive biases**: nearby pixels are related (locality), the same pattern can appear anywhere (translation equivariance), and features should be built hierarchically from edges to objects. Those assumptions make CNNs data-efficient. A ViT assumes little more than that the image can be cut into a two-dimensional grid of patches. It must *learn* that neighbouring patches matter, that an eye belongs above a nose, and that repeated textures are meaningful. With a small dataset, that freedom is a burden. With a very large one, it becomes flexibility: the model is not forced into a human-designed notion of how vision should work.

## Step 1: cut the image into patches

Suppose an image has height `H`, width `W`, three colour channels, and square patches of side `P`. The number of patches is:

```text
N = (H × W) / P²
```

Each patch contains `P × P × 3` numbers. It is flattened into a vector and passed through one shared linear projection — the **patch embedding** — which maps it to the Transformer's working width, `D`. In practice this projection is often implemented as a convolution whose kernel size and stride both equal `P`, which extracts non-overlapping patches and projects them in one operation.

### Worked example: ViT-B/16 shapes

Take a `224 × 224 × 3` image and `16 × 16` patches. Each side gives `224 / 16 = 14` patches, so `N = 14 × 14 = 196` patches. One flattened patch has `16 × 16 × 3 = 768` values. In the base configuration, the embedding width is also `D = 768`, so the patch embeddings form a `196 × 768` matrix: 196 tokens, each described by 768 learned features. Change the patch size to 32 and the sequence shrinks to 49 tokens — cheaper to process, but each token now summarises a larger region, so fine detail can be lost before attention even starts. Patch size is therefore a resolution-versus-cost dial, not an arbitrary setting.

{{sim:vit}}

## Step 2: add a class token and position information

Attention by itself does not know where a patch came from. Shuffling the patch order would give the same set of comparisons, which is wrong for images: a wheel at the bottom of a car means something different from a wheel in the sky. ViT therefore adds a learned **positional embedding** to every token, one vector per grid position.
One extra learned vector, the **class token** or `[CLS]` token, is placed at the front of the sequence. It does not correspond to any pixels. During the encoder layers it attends to all patch tokens and gradually collects a summary of the whole image. At the end, only this token is passed to a small classification head — typically layer normalisation, a linear layer, and softmax — to produce class probabilities. Our worked example now has `196 + 1 = 197` tokens, so the encoder input shape is `197 × 768`, and the positional embedding table must also have 197 rows. Forgetting the `+1` is a classic shape bug.

![Vision Transformer architecture with patch embedding, positional embedding, multi-head attention, norm and MLP blocks in the Transformer encoder](/assets/images/vision-transformer-explained-diagram.webp)

*Figure: Inside the encoder: multi-head attention lets every patch look at every other patch. Source: Image: Aston Zhang, Zachary C. Lipton, Mu Li and Alexander J. Smola (Dive into Deep Learning), CC BY-SA 4.0, via Wikimedia Commons (resized).*

## Step 3: self-attention lets patches talk to each other

Inside each encoder block, every token produces three vectors through learned projections: a **query** `Q` (what am I looking for?), a **key** `K` (what do I contain?), and a **value** `V` (what information do I pass on if selected?). Attention compares queries with keys, converts the scores to weights with softmax, and returns a weighted mixture of values:

```text
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V
```

The division by `√dₖ`, the square root of the key dimension, keeps dot products from growing so large that softmax saturates into an almost one-hot distribution with tiny gradients. A tiny numerical example makes the idea concrete. Suppose one patch produces attention scores `[2, 0]` for two other patches. Softmax turns them into weights of about `[0.88, 0.12]`, because `e² / (e² + e⁰) ≈ 0.88`. If those patches carry values `10` and `0`, the attending patch receives `0.88 × 10 + 0.12 × 0 = 8.8`. In a real model the values are vectors, not single numbers, but the logic is identical: relevant patches contribute strongly, irrelevant ones fade.

**Multi-head attention** runs several of these comparisons in parallel, each with its own projections. One head may track long-range shape, another colour similarity, another repeated texture. Their outputs are concatenated and projected back to width `D`. Each encoder block then applies a per-token feed-forward network (an MLP with a GELU activation), with residual connections around both sub-layers and layer normalisation for stable training. Stacking, say, twelve such blocks lets patch representations be refined repeatedly: early layers can group local texture, later layers can reason about whole objects and scene layout. Because every token can attend to every other token immediately, global context is available from layer one — unlike a CNN, where the receptive field grows gradually.

That global reach has a price: attention compares all token pairs, so cost grows roughly with `N²`. Halving patch size quadruples tokens and multiplies attention pairs by about sixteen, so smaller patches are not automatically better.

## A minimal patch embedding in PyTorch

```python
import torch
from torch import nn

class PatchEmbed(nn.Module):
    def __init__(self, patch=16, dim=768):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x):                 # x: (B, 3, 224, 224)
        x = self.proj(x)                  # (B, 768, 14, 14)
        return x.flatten(2).transpose(1, 2)  # (B, 196, 768)

tokens = PatchEmbed()(torch.randn(2, 3, 224, 224))
assert tokens.shape == (2, 196, 768)
```

The assertion is not decoration. Most beginner ViT bugs are shape bugs, and checking the token count and width immediately after embedding catches them before they become confusing errors deep inside the encoder. A full model would next prepend a learnable class token, add positional embeddings, run a `nn.TransformerEncoder`, and classify from token zero.

## Training, fine-tuning, and resolution changes

ViT is usually pre-trained on a large image collection and then fine-tuned on the target task with a new classification head. Fine-tuning often uses a higher input resolution than pre-training, which produces more patches — for example, moving from `224 × 224` to `384 × 384` with patch size 16 grows the grid from `14 × 14` to `24 × 24`. The learned positional embeddings no longer match the new grid, so they are reshaped back into two dimensions and resized with bilinear interpolation, while the class-token position is kept separate. Skipping this step either crashes the model or silently scrambles spatial information.

Data scale decides whether ViT or a CNN is the sensible first choice. On roughly a million training images, a well-tuned CNN commonly wins because its built-in assumptions substitute for data. As pre-training grows to tens or hundreds of millions of images, ViT catches up and can move ahead, because attention can learn richer relationships than fixed local filters.
## Common mistakes

- **Training from scratch on a small dataset** and concluding that Transformers "do not work" for vision. Pre-train, use a distilled or hybrid model, or pick a CNN.
- **Forgetting the class token** when sizing positional embeddings, producing an off-by-one shape error.
- **Choosing tiny patches for detail** without budgeting for quadratic attention cost and memory.
- **Changing input resolution** without interpolating positional embeddings, or interpolating the class-token row together with the patch grid.
- **Reading attention maps as proof** of reasoning. They show where information was routed, not a guaranteed explanation of the decision; a patch can receive attention for many reasons.
- **Mismatching preprocessing** between pre-training and fine-tuning — different normalisation or channel order quietly degrades accuracy.

## Summary

A Vision Transformer turns an image into a sequence: cut it into patches, embed each patch, add position information and a class token, let stacked self-attention blocks exchange information globally, and classify from the class token. Its weakness and strength are the same property — very little image structure is hard-coded. Given little data, a CNN's assumptions help; given abundant data and compute, ViT learns its own visual grammar and scales beautifully.
![Annotated pre-training diagram of a Vision Transformer, from image patches to cross-entropy loss](/assets/images/vision-transformer-pipeline.svg)

*Figure: Pre-training a ViT end to end, with annotations. Source: Original diagram for LearnWithAbid.*

## Further reading

- [An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — the original ViT paper.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — the Transformer architecture ViT borrows.
- [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877) — how distillation helps ViT on smaller datasets.
- Related on this blog: [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html) for how these weights are optimised, and [cross-validation](/posts/cross-validation-and-gridsearch.html) for evaluating a fine-tuned model honestly.
For the generative side of modern vision, continue with [Latent Diffusion Explained](/posts/latent-diffusion-explained.html).

## Frequently asked questions

### How does a Vision Transformer see an image without convolutions?
It cuts the image into fixed-size patches (commonly 16×16 pixels), flattens each patch into a vector, adds a position embedding, and lets self-attention compare every patch with every other patch. Global context comes from attention, not from stacked local filters.

### Why do ViTs need so much training data?
Convolutions have locality built in; a ViT must learn from data that nearby patches matter. With small datasets it underperforms CNNs, but with large-scale pretraining it matches or beats them.

### What is the class token for?
It is a learnable extra token prepended to the patch sequence. After the transformer layers, its final vector summarises the whole image and feeds the classification head.

### ViT or CNN — which should I choose?
CNNs are safer for small datasets and edge devices. ViTs shine with large pretraining, when global context matters, and when you want one architecture across image and text.

## Keep exploring

This article is part of the [Computer Vision and Generative AI hub](/computer-vision.html) — the full learning path from CNNs to diffusion models. Next, see how generation works in [Latent Diffusion Explained](/posts/latent-diffusion-explained.html).

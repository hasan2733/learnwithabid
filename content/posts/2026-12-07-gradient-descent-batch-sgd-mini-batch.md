---
title: "Gradient Descent Explained: Batch vs SGD vs Mini-Batch"
date: 2026-12-07
updated: 2026-12-11
author: "Abid Hasan"
badge: "Machine Learning"
excerpt: "How gradient descent actually updates weights, and how batch, stochastic and mini-batch variants differ in speed, stability and noise — with runnable NumPy code."
seo_title: "Gradient Descent: Batch vs SGD vs Mini-Batch — LearnWithAbid"
seo_description: "Batch, stochastic and mini-batch gradient descent explained with NumPy code: update rules, learning rate, scaling, and when to use each variant."
tags: "Gradient Descent, Machine Learning, NumPy, Optimization, SGD"
cover: "/assets/covers/gradient-descent-batch-sgd-mini-batch.svg"
cover_alt: "Gradient descent cover illustration showing a cost curve descending toward a minimum"
cover_alt_bn: "গ্র্যাডিয়েন্ট ডিসেন্টের কভার ছবি: খরচের বক্ররেখা সর্বনিম্নের দিকে নামছে"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "গ্র্যাডিয়েন্ট ডিসেন্ট: Batch vs SGD vs Mini-Batch"
excerpt_bn: "গ্র্যাডিয়েন্ট ডিসেন্ট কীভাবে ওজন আপডেট করে এবং batch, stochastic ও mini-batch ধরনের পার্থক্য — NumPy কোডসহ।"
---
Almost every machine-learning model you will ever train learns the same way: make a prediction, measure how wrong it is, then nudge the weights in the direction that reduces the error. That nudge is **gradient descent**. This post builds it from scratch in NumPy — the same experiment as the [gradient descent notebook](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Basic/gd_VS_sdg_VS_miniBatch%20.ipynb) in my Artificial Intelligence repo — and compares its three classic variants.

## The update rule

For linear regression with mean squared error, the gradient with respect to the weights is:

```python
# X: (n_samples, n_features), y: (n_samples,), w: (n_features,), b: scalar
y_pred = X @ w + b
error = y - y_pred
w_grad = (-2 / len(X)) * (X.T @ error)
b_grad = (-2 / len(X)) * error.sum()
w -= learning_rate * w_grad
b -= learning_rate * b_grad
```

Two things decide whether this converges: the **learning rate** (too large and the cost explodes, too small and training crawls) and **feature scaling**. In the notebook, area and bedrooms are scaled with `MinMaxScaler` before training, because a feature measured in thousands would otherwise dominate the gradient. Scaling is not optional decoration — it is what makes one learning rate work for every feature.

## Batch gradient descent

Batch GD computes the gradient over **all** training samples before every update. The cost curve is smooth and each step is guaranteed to head downhill (with a sane learning rate), but on a large dataset each step is expensive, and you may need many epochs.

## Stochastic gradient descent (SGD)

SGD updates after **one** sample at a time, shuffling the data each epoch:

```python
rng = np.random.default_rng(42)
for epoch in range(epochs):
    for i in rng.permutation(len(X)):
        error = y[i] - (X[i] @ w + b)
        w -= learning_rate * (-2 * X[i] * error)
        b -= learning_rate * (-2 * error)
```

Updates are cheap and frequent, so SGD often makes fast early progress. The price is noise: the cost jumps around, and it may never settle exactly at the minimum. That noise is sometimes useful — it can help escape shallow local minima in deep networks. One detail worth copying correctly: a true SGD epoch visits **every** sample once in random order. Picking one random sample per epoch, as quick demos sometimes do, trains far more slowly.

## Mini-batch gradient descent

Mini-batch GD is the compromise used by virtually all deep-learning frameworks: split the data into small batches (32, 64, 128…) and update once per batch.

```python
for epoch in range(epochs):
    idx = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        batch = idx[start:start + batch_size]
        error = y[batch] - (X[batch] @ w + b)
        w -= learning_rate * (-2 / len(batch)) * (X[batch].T @ error)
        b -= learning_rate * (-2 / len(batch)) * error.sum()
```

Batches are large enough to use vectorized math and GPUs efficiently, yet small enough to update often and keep some helpful noise.

## Which one should you use?

| Variant | Update per | Cost curve | Best for |
|---------|-----------|------------|----------|
| Batch | full dataset | smooth | small data, convex problems |
| SGD | 1 sample | noisy | online/streaming data |
| Mini-batch | 32–256 samples | mostly smooth | deep learning, large data |

In practice: use mini-batches, scale your features, and tune the learning rate first — it matters more than the variant. Next, see how [regularization keeps regression honest](/posts/ridge-vs-lasso-regularization.html), and how to [evaluate models without fooling yourself](/posts/cross-validation-and-gridsearch.html).

## Worked example: one update by hand

Suppose one scaled sample has `x = [0.5, 0.25]`, target `y = 0.8`, weights `w = [0.4, 0.2]`, bias `b = 0.1`, learning rate `0.1`. Prediction is `0.5*0.4 + 0.25*0.2 + 0.1 = 0.35`, error `0.45`. SGD gradients are `-2*x*error = [-0.45, -0.225]`, so weights become `[0.445, 0.2225]` and bias `0.19`. The next prediction moves toward the target — that small, repeated correction is all of training.
![Diagram of gradient descent steps moving down a loss curve toward the minimum, comparing batch, SGD and mini-batch](/assets/figures/gradient-descent.svg)

*Figure: Gradient descent repeatedly steps downhill on the loss curve. Batch steps are smooth, SGD steps are noisy, and mini-batch balances the two.*

## Frequently asked questions

### Batch, SGD, or mini-batch — which should I use?
Mini-batch (roughly 32–256 examples) is the practical default: stable enough gradients, fast enough updates, and it uses GPU parallelism well. Pure batch is slow per update; pure SGD is noisy.

### What happens if the learning rate is too large or too small?
Too large and the loss bounces or diverges; too small and training crawls or stalls in a flat region. If the loss explodes, cut the rate by 10×; if it barely moves, raise it gradually.

### Does gradient descent guarantee the best possible model?
For convex problems like linear and logistic regression, yes, it converges to the global optimum. For neural networks the loss surface is non-convex, so it finds a good local solution — usually good enough in practice.

### Why shuffle data before each epoch?
Shuffling stops the model from learning the order of examples (for example all of one class first), which would bias each mini-batch gradient and slow or destabilise training.

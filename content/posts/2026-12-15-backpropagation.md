---
title: "Backpropagation Explained: How Neural Networks Learn from Mistakes"
date: 2026-12-15
updated: 2026-12-15
author: "Abid Hasan"
badge: "Deep Learning"
category: "Neural Networks"
series: "Neural Networks"
excerpt: "Backpropagation step by step: the forward pass, the chain rule, a fully worked numeric example, and NumPy code for a tiny neural network."
seo_title: "Backpropagation Explained: Worked Example — LearnWithAbid"
seo_description: "Learn backpropagation from scratch: forward pass, chain rule, gradients, a hand-worked example and runnable NumPy code, plus common mistakes to avoid."
tags: "Backpropagation, Neural Networks, Deep Learning, Chain Rule, NumPy"
cover: "/assets/images/backpropagation-cover.webp"
cover_credit: "Image: mikemacmarketing, CC BY 2.0, via Wikimedia Commons (cropped and resized)."
cover_source_url: "https://commons.wikimedia.org/wiki/File:Artificial_Neural_Network_with_Chip.jpg"
cover_license: "CC BY 2.0"
cover_alt: "Illustration of a small neural network with arrows flowing forward for prediction and backward for learning"
cover_alt_bn: "ছোট নিউরাল নেটওয়ার্কের ছবি, যেখানে প্রেডিকশনের জন্য তীর সামনে ও শেখার জন্য পেছনে প্রবাহিত হচ্ছে"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "ব্যাকপ্রোপাগেশন: নিউরাল নেটওয়ার্ক কীভাবে ভুল থেকে শেখে"
excerpt_bn: "ফরোয়ার্ড পাস, চেইন রুল, হাতে-কলমে সংখ্যার উদাহরণ আর NumPy কোডসহ ব্যাকপ্রোপাগেশন ধাপে ধাপে।"
---
A neural network starts out knowing nothing. Its weights are small random numbers, so its first predictions are little better than guesses. Yet after seeing enough examples, the same network can recognise handwriting, translate sentences, or flag a suspicious transaction. The mechanism that turns "that prediction was wrong" into "change this weight by exactly this much" is **backpropagation**. It is not magic and it is not a separate learning rule bolted onto the network. It is simply the chain rule from calculus, applied carefully and efficiently, so that every weight in the network gets its fair share of the blame for the final error.

This post builds the idea slowly. We will run a forward pass, measure the loss, walk the error backwards through a tiny network with real numbers, and then write the same thing in NumPy. If you have read my post on [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html), you already know the second half of the story: once we have gradients, we step downhill. Backpropagation is how we *get* those gradients for a network with many layers. It also sits underneath [logistic regression](/posts/logistic-regression.html), which you can think of as a network with a single neuron.

## The two passes: forward, then backward

Training one example always has two passes. In the **forward pass**, data flows from input to output. Each neuron computes a weighted sum of its inputs, adds a bias, and passes the result through an activation function such as sigmoid, tanh, or ReLU. The final output is the prediction, and a loss function compares it with the true answer to produce a single number: how wrong we were.

In the **backward pass**, we ask a more useful question than "how wrong were we?" We ask, for every weight in the network: "if I increase this weight by a tiny amount, how much does the loss change?" That rate of change is the gradient of the loss with respect to that weight. Weights with a large positive gradient should decrease; weights with a large negative gradient should increase. Gradient descent then applies the update `w = w - learning_rate * gradient` to every weight at once.

The difficulty is that a weight deep inside the network does not touch the loss directly. It affects a hidden neuron, which affects the next layer, which eventually affects the output and only then the loss. The chain rule is exactly the tool that connects these indirect effects: multiply the local rates of change along the path from the weight to the loss.

![Diagram of backpropagation: forward pass through input, hidden and output layers to a loss, backward pass carrying gradients, and the weight update rule](/assets/images/backpropagation-diagram.webp)

*Figure: The forward pass produces a prediction and a loss. The backward pass carries gradient information from the loss back to every weight.*
*Source: Original diagram for LearnWithAbid.*

## The chain rule in one line

Suppose the loss `L` depends on the prediction `y_hat`, which depends on a hidden value `h`, which depends on a weight `w`. Then:

```text
dL/dw = (dL/dy_hat) * (dy_hat/dh) * (dh/dw)
```

Each factor is a *local* derivative that is easy to compute, because each step is a simple operation: a weighted sum, an activation function, or a loss. Backpropagation is the bookkeeping system that computes these local derivatives once, reuses them, and multiplies them along every path. That reuse is why it is fast: a naive approach that perturbed each weight separately and re-ran the network would need one forward pass per weight, which for a network with millions of weights would be hopeless. Backpropagation needs roughly one forward pass and one backward pass, no matter how many weights there are.

## Worked example: one hidden neuron, real numbers

Let us make this concrete with the smallest network that still shows everything: one input, one hidden neuron with a sigmoid activation, and one output neuron, also sigmoid, trained with binary cross-entropy loss.

- Input: `x = 2.0`, true label: `y = 1`
- Hidden weight and bias: `w1 = 0.5`, `b1 = 0.0`
- Output weight and bias: `w2 = 0.8`, `b2 = 0.0`
- Learning rate: `0.5`

**Forward pass.** The hidden neuron computes `z1 = w1 * x + b1 = 0.5 * 2.0 + 0.0 = 1.0`, then `h = sigmoid(1.0) = 0.7311`. The output neuron computes `z2 = w2 * h + b2 = 0.8 * 0.7311 = 0.5849`, then `y_hat = sigmoid(0.5849) = 0.6422`. The network predicts a 64% chance for class 1, and the true label is 1, so the loss is `-ln(0.6422) = 0.443`. Reasonable, but there is room to improve: ideally `y_hat` would be close to 1.

**Backward pass.** For sigmoid output with cross-entropy loss, the derivative of the loss with respect to `z2` simplifies beautifully to `y_hat - y`. So the output error signal is `delta2 = 0.6422 - 1 = -0.3578`. The negative sign says the prediction was too low, so weights feeding the output should increase.

Now the gradients for the output layer are immediate. The gradient for `w2` is `delta2 * h = -0.3578 * 0.7311 = -0.2616`, and the gradient for `b2` is just `delta2 = -0.3578`. Next, we pass blame back to the hidden neuron. The hidden error signal is `delta1 = delta2 * w2 * h * (1 - h)`. The term `h * (1 - h)` is the derivative of the sigmoid at the hidden neuron, here `0.7311 * 0.2689 = 0.1966`. So `delta1 = -0.3578 * 0.8 * 0.1966 = -0.0563`. Notice how much smaller this is: the sigmoid derivative shrank the signal, something we will return to when discussing vanishing gradients.

Finally, the gradient for `w1` is `delta1 * x = -0.0563 * 2.0 = -0.1126`, and the gradient for `b1` is `delta1 = -0.0563`.

**Update.** With learning rate `0.5`, each parameter moves opposite its gradient: `w2` becomes `0.8 - 0.5 * (-0.2616) = 0.9308`, `b2` becomes `0.1789`, `w1` becomes `0.5563`, and `b1` becomes `0.0281`. Run the forward pass again and the prediction rises above `0.6422`, closer to the target. One example taught the network a little; thousands of examples, each contributing a small correction like this, teach it a lot.

Try changing the input, the weights, and the learning rate yourself and watch the gradients respond:

{{sim:backprop}}

## The same thing in NumPy

Real networks have layers of neurons, so we use matrices instead of single numbers. The structure, however, is identical: store the intermediate values during the forward pass, then reuse them in reverse order during the backward pass.

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Tiny network: 2 inputs -> 3 hidden -> 1 output
rng = np.random.default_rng(42)
W1 = rng.normal(scale=0.5, size=(2, 3)); b1 = np.zeros(3)
W2 = rng.normal(scale=0.5, size=(3, 1)); b2 = np.zeros(1)

X = np.array([[0.2, 0.9], [0.8, 0.1], [0.6, 0.6], [0.1, 0.3]])
y = np.array([[1.0], [0.0], [1.0], [0.0]])
lr = 0.5

for epoch in range(2000):
    # Forward pass (keep h for the backward pass)
    h = sigmoid(X @ W1 + b1)
    y_hat = sigmoid(h @ W2 + b2)

    # Backward pass: error signals, output layer first
    delta2 = (y_hat - y) / len(X)              # dL/dz2
    grad_W2 = h.T @ delta2
    grad_b2 = delta2.sum(axis=0)

    delta1 = (delta2 @ W2.T) * h * (1 - h)     # blame passed back
    grad_W1 = X.T @ delta1
    grad_b1 = delta1.sum(axis=0)

    # Gradient descent update
    W2 -= lr * grad_W2; b2 -= lr * grad_b2
    W1 -= lr * grad_W1; b1 -= lr * grad_b1

print("predictions:", np.round(sigmoid(sigmoid(X @ W1 + b1) @ W2 + b2).ravel(), 3))
```

![Clean chain-rule diagram showing how the cost depends on a weight through the activation and weighted sum](/assets/images/backpropagation-chain-rule.svg)

*Figure: The sigmoid derivative never exceeds 0.25, so error signals shrink as they travel back through many sigmoid layers.*
*Source: Original diagram for LearnWithAbid.*

## Common mistakes

**Forgetting to store forward-pass values.** The backward pass needs the hidden activations and inputs from the forward pass. If you overwrite them or recompute them with updated weights, your gradients will be subtly wrong and training will misbehave in ways that are hard to debug.

**Updating weights before finishing the backward pass.** In the code above, all gradients are computed first, and only then are weights changed. If you update `W2` before computing `delta1`, the hidden layer receives blame through the *new* weights rather than the weights that actually produced the prediction. Compute every gradient, then update everything.

**Ignoring the activation derivative.** The factor `h * (1 - h)` for sigmoid, or the 0/1 mask for ReLU, is not optional. Dropping it means hidden neurons get blame even when they were saturated or switched off and could not have influenced the output.

**Expecting backpropagation to fix a bad learning rate.** Backpropagation only supplies gradients; the learning rate decides the step size. Too large and the loss explodes or oscillates, too small and training crawls. The same tuning advice from [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html) applies, and [regularization](/posts/ridge-vs-lasso-regularization.html) can keep the resulting weights from growing without bound.

**Vanishing or exploding gradients.** Each layer multiplies the error signal by weights and activation derivatives; consistently below 1 it shrinks toward zero in early layers, above 1 it blows up. ReLU activations, careful initialisation, normalisation and residual connections keep the signal healthy.

## Summary

Backpropagation is the chain rule organised as an efficient two-pass algorithm. The forward pass computes a prediction and a loss while remembering intermediate values. The backward pass turns the loss into an error signal, divides the blame among weights in proportion to their influence, and produces a gradient for every parameter in roughly the cost of one extra forward pass. Gradient descent then takes the step. Every deep network you will ever train, from a two-layer toy to a large language model, learns through this same loop repeated over many examples. Master the tiny example above — be able to reproduce its numbers on paper — and the larger machinery will feel like bookkeeping rather than magic. From here, a natural next step is [logistic regression](/posts/logistic-regression.html) for the single-neuron case, and [cross-validation](/posts/cross-validation-and-gridsearch.html) for checking honestly whether all this learning actually generalises.
Backpropagation also trains the neural network inside a DQN — see [Q-Learning to DQN](/posts/q-learning-to-dqn.html) for that next step.

## Frequently asked questions

### Is backpropagation the same as gradient descent?
No. Backpropagation computes the gradient of the loss for every weight; gradient descent is the rule that then updates each weight using that gradient. One measures blame, the other acts on it.

### Why do gradients vanish in deep networks?
Each layer multiplies the error signal by a derivative that is often smaller than 1 (for sigmoid, at most 0.25). Multiplied across many layers, the signal shrinks toward zero, so early layers learn very slowly. ReLU activations and residual connections largely fix this.

### Do I need calculus to understand backpropagation?
Only one idea: the chain rule — if A affects B and B affects the loss, then A's effect on the loss is the product of the two rates. Everything else is bookkeeping.

### Why are weights updated after the backward pass, not during it?
The backward pass must use the same weights that produced the prediction, otherwise the gradients would describe a network that never made that prediction. So all gradients are computed first, then applied together.

---
title: "Logistic Regression Explained: Probabilities, Sigmoid and Decision Boundaries"
date: 2026-12-15
updated: 2026-12-15
author: "Abid Hasan"
badge: "Machine Learning"
category: "Machine Learning"
series: "Machine Learning"
excerpt: "Logistic regression from scratch: the sigmoid function, log loss, a worked numeric example, and NumPy plus scikit-learn code for binary classification."
seo_title: "Logistic Regression Explained with Examples — LearnWithAbid"
seo_description: "Logistic regression explained simply: sigmoid, odds, log loss, threshold choice, decision boundaries, a hand-worked example and runnable Python code."
tags: "Logistic Regression, Classification, Machine Learning, Sigmoid, Python"
cover: "/assets/images/logistic-regression-cover.webp"
cover_credit: "Image: Shazam7734, CC0, via Wikimedia Commons (resized on a white background)."
cover_source_url: "https://commons.wikimedia.org/wiki/File:Logistic_Regression.png"
cover_license: "CC0"
cover_alt: "Illustration of an S-shaped sigmoid curve separating two classes of points"
cover_alt_bn: "S-আকৃতির সিগময়েড বক্ররেখার ছবি, যা দুই শ্রেণির পয়েন্টকে আলাদা করেছে"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "লজিস্টিক রিগ্রেশন: সম্ভাবনা, সিগময়েড আর সিদ্ধান্তের সীমানা"
excerpt_bn: "সিগময়েড ফাংশন, লগ লস, হাতে-কলমে উদাহরণ আর Python কোডসহ লজিস্টিক রিগ্রেশন শুরু থেকে।"
---
Despite its name, logistic regression is not mainly about predicting a number. It answers yes-or-no questions: will this customer churn, is this email spam, does this patient need a follow-up test? What makes it special is that it does not just answer yes or no. It answers with a **probability** — "there is a 78% chance this email is spam" — and leaves the final decision, and its threshold, to you. That combination of simplicity, speed, and interpretable probabilities is why logistic regression remains one of the most widely used models in machine learning, and why it is the right first classification model to understand deeply.

The idea is a small twist on linear regression. We still compute a weighted sum of the features, but instead of reporting that sum directly, we squash it through the sigmoid function so the result always lies between 0 and 1, where it can be read as a probability. Everything else — the loss function, the gradients, the decision boundary — follows from that one choice. If you have read about [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html) on this site, training logistic regression will feel familiar, and if you go on to [backpropagation](/posts/backpropagation.html), you will see that a logistic regression model is exactly a neural network with a single neuron.

## From a straight line to a probability

Suppose each example has features `x1, x2, ...` and a label `y` that is either 0 or 1. Logistic regression first computes a score:

```text
z = w1*x1 + w2*x2 + ... + b
```

This score can be any real number: very negative, very positive, or anything in between. A probability cannot. So we pass the score through the **sigmoid function**:

```text
p = sigmoid(z) = 1 / (1 + exp(-z))
```

When `z` is large and positive, `exp(-z)` is near zero and `p` is close to 1. When `z` is large and negative, `p` is close to 0. When `z = 0`, `p = 0.5` exactly — the model is perfectly undecided. The curve is smooth and S-shaped, rising most steeply around `z = 0` and flattening at both ends, which matches an intuitive picture: near the boundary, small changes in the features matter a lot; far from the boundary, the model is already confident and extra evidence changes little.

Through **odds**, `p/(1-p)`, the interpretation is neat: `log(p/(1-p)) = z`, so increasing a feature by one unit multiplies the odds by `exp(w)` for its weight `w`. A weight of `0.7` roughly doubles the odds.

![Logistic curve showing the probability of passing an exam rising with hours of studying, with pass and fail points at 1 and 0](/assets/images/logistic-regression-diagram.webp)

*Figure: The sigmoid function squashes any score into a probability. A score of zero means the model is undecided.*
*Source: Image: Canley, CC BY-SA 4.0, via Wikimedia Commons (resized).*

## The decision boundary and the threshold

A probability is not yet a decision. To predict a class we choose a **threshold**, most often 0.5: predict 1 when `p >= 0.5`, otherwise predict 0. Because `p = 0.5` exactly when `z = 0`, the default decision boundary is the set of points where `w1*x1 + w2*x2 + ... + b = 0` — a straight line in two dimensions, a flat plane in more. Logistic regression is therefore a *linear* classifier: it separates the two classes with a straight boundary, even though the probability curve itself is S-shaped.

The threshold deserves more respect than it usually gets. It is a policy choice, not a property of the model. If missing a positive case is expensive — a fraud that slips through, a disease caught late — you may lower the threshold to 0.3 so the model flags more cases for review, accepting more false alarms. If false alarms are the expensive part, raise it. The trained model and its probabilities stay the same; only your decision rule changes. Keeping those two things separate in your mind is one of the most useful habits in applied machine learning, and it is exactly what evaluation tools such as ROC curves help you explore. When you later compare thresholds or hyperparameters, do it honestly with [cross-validation](/posts/cross-validation-and-gridsearch.html) rather than peeking at the test set.

## Learning: log loss and its gradient

How do we choose good weights? We need a loss function that punishes confident wrong answers much more than hesitant ones. That is **binary cross-entropy**, also called log loss. For one example it is:

```text
loss = -( y * log(p) + (1 - y) * log(1 - p) )
```

If the true label is 1, only the first term survives and the loss is `-log(p)`: predicting `p = 0.9` costs about `0.105`, predicting `p = 0.5` costs `0.693`, and predicting `p = 0.01` costs a painful `4.6`. That steep punishment for confident mistakes is what pushes the model to be honest about its uncertainty instead of gambling.

The gradient of this loss turns out to be wonderfully simple. For a single example, the gradient with respect to each weight is `(p - y) * x`, and with respect to the bias it is `(p - y)`. The prediction error, times the input. This is the same elegant form that appears in the output layer of a neural network during [backpropagation](/posts/backpropagation.html), and it is not a coincidence: sigmoid plus cross-entropy is a matched pair designed so the messy derivatives cancel. Training then proceeds by [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html): average the gradient over a batch of examples, step the weights downhill, repeat.

## Worked example: one prediction, one update

Take a single scaled feature, say normalised study time, with weight `w = 1.2` and bias `b = -0.5`. A student with `x = 1.5` gets the score `z = 1.2 * 1.5 - 0.5 = 1.3`. The probability of passing is `p = sigmoid(1.3) = 0.786`, so with the usual threshold we predict "pass". Suppose the student did pass, so `y = 1`. The loss is `-log(0.786) = 0.241`: fairly small, because the model was right and reasonably confident.

Now the learning step. The error is `p - y = 0.786 - 1 = -0.214`. The gradient for the weight is `-0.214 * 1.5 = -0.321`, and for the bias it is `-0.214`. With a learning rate of `0.5`, the weight becomes `1.2 - 0.5 * (-0.321) = 1.361` and the bias becomes `-0.5 - 0.5 * (-0.214) = -0.393`. Recompute the score for the same student: `z = 1.361 * 1.5 - 0.393 = 1.648`, giving `p = 0.839`. The model is now a little more confident about this kind of student. One example nudged it slightly; a dataset of thousands of students, averaged into each update, shapes the final boundary.

Notice what would happen with a surprising example instead: a student with high study time who failed. Then `p` would be large, `y` would be 0, the error `p - y` would be large and positive, and the update would pull the weight down noticeably. Confident mistakes produce the biggest corrections, exactly as the log loss intended.

Move the weight, bias, and threshold yourself and watch the curve and the boundary shift:

{{sim:logistic-regression}}

## Code: from scratch, then the library version

Here is the whole training loop in NumPy, closely following the formulas above:

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Features: [study_time, attendance], both scaled to roughly 0..1
X = np.array([[0.9, 0.8], [0.2, 0.4], [0.7, 0.9],
              [0.1, 0.2], [0.8, 0.6], [0.3, 0.3]])
y = np.array([1, 0, 1, 0, 1, 0], dtype=float)

w = np.zeros(2); b = 0.0; lr = 0.5
for epoch in range(1000):
    p = sigmoid(X @ w + b)
    error = p - y
    grad_w = X.T @ error / len(X)
    grad_b = error.mean()
    w -= lr * grad_w
    b -= lr * grad_b

print("weights:", np.round(w, 3), "bias:", round(b, 3))
print("probabilities:", np.round(sigmoid(X @ w + b), 3))
```

In real projects you would normally use scikit-learn, which adds regularisation, solvers, and multi-class support:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

model = LogisticRegression(max_iter=1000)
scores = cross_val_score(model, X, y, cv=3)
model.fit(X, y)
print("class probabilities:", model.predict_proba([[0.85, 0.75]]))
```

![Logistic regression flow: weighted inputs plus bias are summed, passed through a sigmoid, and produce a prediction](/assets/images/logistic-regression-flow.svg)

*Figure: Logistic regression draws a straight decision boundary; distance from the boundary reflects confidence.*
*Source: Original diagram for LearnWithAbid.*

## Common mistakes

**Treating the output as a class instead of a probability.** The model's real output is `p`. Throwing it away and keeping only the 0/1 label loses the confidence information that makes threshold tuning and ranking possible.

**Using accuracy on imbalanced data.** If 95% of examples are negative, predicting "negative" always scores 95% accuracy while learning nothing. Look at precision, recall, and the ROC or precision-recall curve, and choose the threshold for the costs you actually face.

**Forgetting to scale features.** A feature measured in thousands will dominate the score and make gradient descent and regularisation behave badly. Scale features to comparable ranges first, just as in [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html).

**Skipping regularisation.** With many features or perfectly separable data, unregularised weights can grow without bound chasing ever-more-confident probabilities. An L2 penalty keeps them sane; my post on [ridge versus lasso](/posts/ridge-vs-lasso-regularization.html) explains the trade-off.

**Expecting a straight boundary to fit every problem.** If the classes form rings or spirals, a linear boundary cannot separate them no matter how long you train. That is when you add engineered features, use a kernel method, or move to a neural network trained with [backpropagation](/posts/backpropagation.html) — while keeping logistic regression as the honest baseline every fancier model must beat.

## Summary

Logistic regression computes a linear score, squashes it through the sigmoid into a probability, and is trained by minimising log loss, whose gradient is the beautifully simple error-times-input. Its coefficients speak the language of odds, its boundary is a straight line, and its threshold is yours to choose according to the cost of each kind of mistake. It is fast, interpretable, and often surprisingly hard to beat, which is why experienced practitioners reach for it first and treat it as the baseline. Understand this one model well — sigmoid, log loss, gradient, threshold — and you have also understood the output layer of almost every neural network classifier you will meet later.

## Frequently asked questions

### Why is it called regression if it does classification?
Because it regresses a continuous score (the log-odds) first, then squashes that score through the sigmoid into a probability. The classification comes from thresholding the probability, usually at 0.5.

### What does the sigmoid output actually mean?
It is the model's estimated probability that the example belongs to the positive class. An output of 0.8 means "about 80% likely", which is more useful than a bare yes/no when decisions have different costs.

### When should I use logistic regression instead of a neural network?
When the data is tabular and modest in size, when you need coefficients you can explain, or as a strong baseline before trying anything fancier. It trains fast and rarely overfits small datasets.

### Why not use plain linear regression for classification?
Linear regression can output values far outside 0–1 and its squared-error loss punishes confident correct answers. Logistic regression's log loss matches the probability interpretation and behaves better at the extremes.

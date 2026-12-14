---
title: "Ridge vs Lasso: Regularization That Stops Overfitting"
date: 2026-12-08
updated: 2026-12-15
author: "Abid Hasan"
badge: "Machine Learning"
category: "Machine Learning"
series: "Machine Learning"
excerpt: "Plain linear regression memorizes noise. Ridge (L2) and Lasso (L1) penalties shrink coefficients in different ways — here is how to choose, with scikit-learn code."
seo_title: "Ridge vs Lasso Regression Explained — LearnWithAbid"
seo_description: "Ridge (L2) vs Lasso (L1) regularization: how each penalty works, why scaling matters, how alpha controls strength, and runnable scikit-learn code."
tags: "Ridge, Lasso, Regularization, Regression, scikit-learn, Overfitting"
cover: "/assets/images/ridge-lasso-cover.webp"
cover_credit: "Image: Chamaemelum, CC BY-SA 3.0, via Wikimedia Commons (resized and padded)."
cover_source_url: "https://commons.wikimedia.org/wiki/File:2dlassoridge.png"
cover_license: "CC BY-SA 3.0"
cover_alt: "Lasso and Ridge coefficient paths for two features: Lasso reaches the axis and zeroes one coefficient, Ridge curves smoothly inside its circle"
cover_alt_bn: "Ridge বনাম Lasso-র কভার ছবি: কোএফিশিয়েন্ট সংকোচনের পথের তুলনা"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "Ridge বনাম Lasso: ওভারফিটিং থামানোর রেগুলারাইজেশন"
excerpt_bn: "Ridge (L2) ও Lasso (L1) পেনাল্টি কীভাবে কোএফিসিয়েন্ট ছোট করে এবং কোনটি কখন ব্যবহার করবেন — scikit-learn কোডসহ।"
---
Plain linear regression has a quiet failure mode: given enough features, it fits the training data beautifully — including its noise — and then disappoints on new data. That is **overfitting**. **Regularization** fights it by adding a penalty for large coefficients, trading a little training accuracy for a model that generalizes. This post follows the [Ridge and Lasso notebook](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/ML/Ridge_Lasso_Regression.ipynb) in my Artificial Intelligence repo, which predicts Bangalore home prices.

## Two penalties, two personalities

- **Ridge (L2)** penalizes the sum of *squared* coefficients. It shrinks every coefficient toward zero but almost never makes one exactly zero. All features stay in the model.
- **Lasso (L1)** penalizes the sum of *absolute* coefficients. Its geometry pushes some coefficients to **exactly zero**, effectively performing feature selection.

The strength of either penalty is controlled by `alpha`: `alpha=0` is plain regression, and as alpha grows the model becomes simpler and eventually underfits.

## Try it: drag alpha and watch the coefficients

The simulation below fits both models live on synthetic data — 8 features, but only 3 of them truly matter (true weights 3, 1.5 and 2; the rest are really zero). Drag **alpha** and compare the bars: Ridge (teal) shrinks everything smoothly, Lasso (gold) switches the useless features off exactly. The right panel is the validation error curve — the U-shape you will meet again when choosing alpha.

{{sim:ridge-lasso}}

## Code: compare all three fairly

Regularization only makes sense when features share a scale — otherwise the penalty punishes features measured in large units. So each model is wrapped in a pipeline with `StandardScaler`, and the scaler is fitted inside the pipeline to avoid leaking test data into training:

```python
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv('homeprices_banglore.csv')
numeric = df.select_dtypes(include='number').dropna()
X, y = numeric.iloc[:, :-1], numeric.iloc[:, -1]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

models = {
    'Linear': make_pipeline(StandardScaler(), LinearRegression()),
    'Ridge':  make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    'Lasso':  make_pipeline(StandardScaler(), Lasso(alpha=1.0, max_iter=10000)),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(name, 'R2 =', round(r2_score(y_test, pred), 4),
          'RMSE =', round(mean_squared_error(y_test, pred) ** 0.5, 2))
```

Then inspect the coefficients: Lasso's list will contain exact zeros where it decided a feature was not worth keeping, while Ridge's are merely small.

## Choosing alpha and choosing the penalty

Never pick alpha by looking at the test set — that leaks the answer. Use cross-validation (see [cross-validation and GridSearchCV](/posts/cross-validation-and-gridsearch.html)) over a log scale such as `0.01, 0.1, 1, 10, 100`. As a rule of thumb:

- Choose **Ridge** when many features each carry a little signal, or features are correlated.
- Choose **Lasso** when you suspect only a few features matter and you want an interpretable, sparse model.


![Lasso coefficient paths: as alpha grows on a log scale, each weight curve bends down and reaches exactly zero](/assets/images/ridge-lasso-paths.webp)

*Figure: Lasso coefficient paths. As alpha grows, weights do not just shrink — they arrive at exactly zero and stay there, which is feature selection happening in front of you. Image: Chamaemelum, CC BY-SA 4.0, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Lassoreg.png) (resized).*
- **ElasticNet** mixes both penalties when you want sparsity without Lasso's habit of arbitrarily dropping one of two correlated features.

Regularization is one half of honest modeling; the other half is honest evaluation. It also connects back to [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html): the penalty simply adds its own gradient term to every update.

## Worked example: reading alpha

Try `alpha` values `0.01, 0.1, 1, 10, 100` with cross-validation and plot validation RMSE. Typically the curve falls as mild regularization removes noise-fitting, reaches a minimum, then rises when the penalty is so strong the model underfits. Choose the alpha at the validation minimum — never the one with the best test score.

![Cross-validation MSE against alpha for Lasso, with a clear minimum at the best alpha](/assets/images/ridge-lasso-alpha.webp)

*Figure: 5-fold cross-validation MSE versus alpha. The minimum of this curve — not the test score — is how you choose alpha. Image: Chamaemelum, CC BY 4.0, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Optimalalpha.png) (resized).*

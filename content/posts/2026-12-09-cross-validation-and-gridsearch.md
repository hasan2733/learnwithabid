---
title: "Cross-Validation and GridSearchCV: Evaluate Without Fooling Yourself"
date: 2026-12-09
updated: 2026-12-11
author: "Abid Hasan"
badge: "Machine Learning"
excerpt: "One train/test split can lie. K-fold cross-validation gives a trustworthy score, and GridSearchCV uses it to tune hyperparameters without touching the test set."
seo_title: "K-Fold Cross-Validation and GridSearchCV — LearnWithAbid"
seo_description: "Why a single train/test split misleads, how K-fold cross-validation works, and how GridSearchCV tunes hyperparameters honestly with scikit-learn code."
tags: "Cross-Validation, GridSearchCV, Hyperparameter Tuning, scikit-learn, Model Evaluation"
cover: "/assets/covers/cross-validation-and-gridsearch.svg"
cover_alt: "Cross-validation cover illustration showing data folds and hyperparameter search"
cover_alt_bn: "Cross-validation-এর কভার ছবি: ডেটা ফোল্ড ও হাইপারপ্যারামিটার সার্চ"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "Cross-Validation ও GridSearchCV: নিজেকে না ঠকিয়ে মূল্যায়ন"
excerpt_bn: "একটি train/test split বিভ্রান্ত করতে পারে। K-fold cross-validation বিশ্বস্ত স্কোর দেয়, GridSearchCV তা দিয়ে হাইপারপ্যারামিটার টিউন করে।"
series: "Machine Learning Foundations"
series_order: 4
---
Train a model, split off 20% as a test set, get 94% accuracy, celebrate. Then a different random split gives 89%. Which number is true? Neither — a single split is a noisy estimate, and if you keep tweaking until that split looks good, you are quietly overfitting to it. Two tools fix this: **K-fold cross-validation** for honest scores, and **GridSearchCV** for honest tuning. Both appear in my Artificial Intelligence repo ([K-fold notebook](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/ML/K_Fold_Cross_validation.ipynb), [GridSearchCV notebook](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/ML/GridSearchCV.ipynb)).

## How K-fold works

Split the training data into K equal folds. Train on K−1 folds, validate on the remaining one, rotate until every fold has been the validation set, then average the K scores. Every sample is validated exactly once, and the spread of scores tells you how stable the model is.

```python
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

digits = load_digits()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(LogisticRegression(max_iter=1000),
                         digits.data, digits.target, cv=cv)
print(scores, scores.mean(), scores.std())
```

Use **StratifiedKFold** for classification so each fold keeps the class proportions. Report mean ± standard deviation, not just the mean — a model averaging 0.94 ± 0.01 is a different promise from 0.94 ± 0.08.

## GridSearchCV: tuning inside the folds

Hyperparameters — tree depth, learning rate, regularization strength — are chosen before training. GridSearchCV tries every combination in a grid, scores each with cross-validation on the training data only, and refits the winner:

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 3, 5],
    'min_samples_leaf': [1, 2],
}
grid = GridSearchCV(RandomForestClassifier(random_state=42),
                    param_grid, cv=5)
grid.fit(X_train, y_train)
print('Best parameters:', grid.best_params_)
print('Best CV score:', grid.best_score_)
print('Test accuracy:', accuracy_score(y_test, grid.predict(X_test)))
```

That grid is 3 × 3 × 2 = 18 combinations × 5 folds = **90 model fits**. Grids explode combinatorially, so keep them small and focused; for wide searches, `RandomizedSearchCV` samples combinations and usually finds near-best settings far faster.


![Diagram of five-fold cross-validation rotating which fold is used for validation while the others train](/assets/figures/cross-validation.svg)

*Figure: In 5-fold cross-validation each fold takes a turn as the validation set. Averaging the five scores gives a steadier estimate, and GridSearchCV uses that mean to choose hyperparameters.*

## The golden rules

- The **test set is touched once**, at the very end. Tuning decisions come from cross-validation on training data.
- Put preprocessing (scaling, imputation) **inside a Pipeline** so it is refit within each fold; otherwise information leaks across folds. This matters for [Ridge and Lasso](/posts/ridge-vs-lasso-regularization.html), where alpha should be chosen by cross-validation, not by test score.
- More folds means less bias but more compute and more correlated training sets; 5 or 10 is the usual sweet spot.

Honest evaluation is what separates a model that demos well from one that works. Next, see an algorithm that needs no labels at all: [DBSCAN clustering](/posts/dbscan-vs-kmeans-clustering.html).

## Worked example: counting the fits

A grid with 4 learning rates, 3 depths and 2 leaf sizes contains `4*3*2 = 24` combinations. With 5-fold cross-validation that is `120` fits before the final refit. If each fit takes 2 seconds, the search takes about 4 minutes — estimate this before launching a grid, and shrink the grid or switch to randomized search if the estimate is too large.

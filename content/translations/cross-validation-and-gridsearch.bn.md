---
title: "Cross-Validation ও GridSearchCV: নিজেকে না ঠকিয়ে মূল্যায়ন"
excerpt: "একটি train/test split বিভ্রান্ত করতে পারে। K-fold cross-validation বিশ্বস্ত স্কোর দেয়, GridSearchCV তা দিয়ে হাইপারপ্যারামিটার টিউন করে।"
badge: "মেশিন লার্নিং"
---
একটি split-এ ৯৪% accuracy, অন্য split-এ ৮৯% — কোনটি সত্য? কোনোটিই নয়; একটি split হলো noisy অনুমান, আর সেটি ভালো দেখাতে বারবার টিউন করলে আপনি চুপিচুপি ওই split-এই overfit করছেন। সমাধান দুটি: **K-fold cross-validation** ও **GridSearchCV**। দুটোই আমার রিপোতে আছে ([K-fold](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/ML/K_Fold_Cross_validation.ipynb), [GridSearchCV](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/ML/GridSearchCV.ipynb))।

## K-fold কীভাবে কাজ করে

Training data-কে K ভাগে ভাগ করুন। K−1 ভাগে train, বাকি এক ভাগে validate — ঘুরিয়ে ঘুরিয়ে সব ভাগ একবার করে validation হলে গড় স্কোর নিন।

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(LogisticRegression(max_iter=1000),
                         digits.data, digits.target, cv=cv)
print(scores.mean(), scores.std())
```

Classification-এ **StratifiedKFold** ব্যবহার করুন যাতে প্রতি fold-এ class-এর অনুপাত থাকে। শুধু গড় নয়, mean ± standard deviation রিপোর্ট করুন।

## GridSearchCV

```python
param_grid = {'n_estimators': [50, 100, 200],
              'max_depth': [None, 3, 5],
              'min_samples_leaf': [1, 2]}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5)
grid.fit(X_train, y_train)
print(grid.best_params_, grid.best_score_)
```

এই grid মানে ১৮টি combination × ৫ fold = **৯০টি model fit**। Grid দ্রুত বড় হয়, তাই ছোট রাখুন; বড় search-এ `RandomizedSearchCV` দ্রুততর।

## সোনালি নিয়ম

- **Test set একবারই** ছোঁবেন, একদম শেষে।
- Scaling/imputation **Pipeline-এর ভিতরে** রাখুন, নইলে fold-এর মধ্যে তথ্য leak হয় — [Ridge/Lasso](/bn/posts/ridge-vs-lasso-regularization.html)-র alpha-ও cross-validation দিয়েই বাছুন।
- ৫ বা ১০ fold সাধারণত সেরা ভারসাম্য।

এরপর label ছাড়া শেখা অ্যালগরিদম: [DBSCAN clustering](/bn/posts/dbscan-vs-kmeans-clustering.html)।

## হাতে-কলমে উদাহরণ

4টি learning rate, 3টি depth, 2টি leaf size মানে `24` combination; 5-fold-এ `120` fit। প্রতি fit 2 সেকেন্ড হলে প্রায় 4 মিনিট — grid চালানোর আগে এই হিসাব করুন।

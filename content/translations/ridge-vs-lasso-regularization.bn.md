---
title: "Ridge বনাম Lasso: ওভারফিটিং থামানোর রেগুলারাইজেশন"
excerpt: "Ridge (L2) ও Lasso (L1) পেনাল্টি কীভাবে কোএফিসিয়েন্ট ছোট করে এবং কোনটি কখন ব্যবহার করবেন — scikit-learn কোডসহ।"
badge: "মেশিন লার্নিং"
---
সাধারণ linear regression-এর একটি নীরব ব্যর্থতা আছে: যথেষ্ট ফিচার পেলে এটি training data-র noise পর্যন্ত মুখস্থ করে ফেলে, তারপর নতুন ডেটায় খারাপ করে। এটাই **overfitting**। **Regularization** বড় কোএফিসিয়েন্টের ওপর পেনাল্টি বসিয়ে এটি ঠেকায়। এই পোস্ট আমার রিপোর [Ridge and Lasso notebook](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/ML/Ridge_Lasso_Regression.ipynb) অনুসরণ করে, যেখানে Bangalore-এর বাড়ির দাম প্রেডিক্ট করা হয়েছে।

## দুই পেনাল্টি, দুই স্বভাব

- **Ridge (L2)**: কোএফিসিয়েন্টের *বর্গের* যোগফলের পেনাল্টি। সব কোএফিসিয়েন্ট শূন্যের দিকে ছোট হয়, কিন্তু প্রায় কখনোই ঠিক শূন্য হয় না।
- **Lasso (L1)**: *পরম মানের* যোগফলের পেনাল্টি। কিছু কোএফিসিয়েন্ট ঠিক **শূন্য** হয়ে যায় — অর্থাৎ feature selection নিজে থেকেই হয়।

পেনাল্টির শক্তি নিয়ন্ত্রণ করে `alpha`: 0 মানে সাধারণ regression, alpha বাড়লে মডেল সরল হয়, শেষে underfit করে।

## নিজে দেখুন: alpha টেনে কোএফিসিয়েন্ট দেখুন

নিচের সিমুলেশনে দুটো মডেলই লাইভ ফিট হয় — ৮টি ফিচার, কিন্তু সত্যিকারে কাজের মাত্র ৩টি (আসল ওজন 3, 1.5 ও 2; বাকিগুলো আসলে শূন্য)। **alpha** টানুন আর বারগুলো তুলনা করুন: Ridge (টিল) সবকিছু মসৃণভাবে ছোট করে, Lasso (সোনালি) অকাজের ফিচারগুলো ঠিক শূন্য করে বন্ধ করে দেয়। ডানদিকের প্যানেল validation error-এর U-আকৃতির curve।

{{sim:ridge-lasso}}

## কোড: ন্যায্য তুলনা

ফিচার একই স্কেলে না থাকলে পেনাল্টি অর্থহীন, তাই প্রতিটি মডেল `StandardScaler` pipeline-এ মোড়ানো:

```python
models = {
    'Linear': make_pipeline(StandardScaler(), LinearRegression()),
    'Ridge':  make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    'Lasso':  make_pipeline(StandardScaler(), Lasso(alpha=1.0, max_iter=10000)),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(name, 'R2 =', round(r2_score(y_test, pred), 4))
```

## কোনটি বাছবেন

Alpha কখনো test set দেখে বাছবেন না — [cross-validation](/bn/posts/cross-validation-and-gridsearch.html) দিয়ে `0.01, 0.1, 1, 10, 100` পরীক্ষা করুন। অনেক ফিচারে অল্প অল্প সিগন্যাল থাকলে **Ridge**, অল্প ফিচার গুরুত্বপূর্ণ হলে ও ব্যাখ্যাযোগ্য মডেল চাইলে **Lasso**, দুটোর মিশ্রণ চাইলে **ElasticNet**। এটি [gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html)-এর সঙ্গেও যুক্ত: পেনাল্টি প্রতিটি আপডেটে নিজের গ্র্যাডিয়েন্ট যোগ করে।

## হাতে-কলমে উদাহরণ

`alpha` মান `0.01, 0.1, 1, 10, 100` cross-validation দিয়ে পরীক্ষা করে validation RMSE দেখুন। Curve প্রথমে কমে, minimum-এ পৌঁছায়, তারপর underfit-এ বাড়ে। Validation minimum-এর alpha-ই বাছুন।

![Lasso কোএফিসিয়েন্ট পথ: alpha বাড়লে প্রতিটি ওজন বেঁকে ঠিক শূন্যে পৌঁছায়](/assets/images/ridge-lasso-paths.webp)

*চিত্র: Lasso coefficient paths — alpha বাড়লে ওজন শুধু ছোট হয় না, ঠিক শূন্যে পৌঁছে সেখানেই থাকে। ছবি: Chamaemelum, CC BY-SA 4.0, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Lassoreg.png) (আকার বদলানো)।*

![Alpha-র বিপরীতে cross-validation MSE, সেরা alpha-তে স্পষ্ট minimum](/assets/images/ridge-lasso-alpha.webp)

*চিত্র: 5-fold cross-validation MSE বনাম alpha — এই curve-এর minimum দেখেই alpha বাছতে হয়, test score দেখে নয়। ছবি: Chamaemelum, CC BY 4.0, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Optimalalpha.png) (আকার বদলানো)।*

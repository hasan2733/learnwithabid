---
title: "গ্র্যাডিয়েন্ট ডিসেন্ট: Batch vs SGD vs Mini-Batch"
excerpt: "গ্র্যাডিয়েন্ট ডিসেন্ট কীভাবে ওজন আপডেট করে এবং batch, stochastic ও mini-batch ধরনের পার্থক্য — NumPy কোডসহ।"
badge: "মেশিন লার্নিং"
---
প্রায় সব মেশিন-লার্নিং মডেল একইভাবে শেখে: প্রেডিকশন করা, ভুল মাপা, তারপর ওজনকে সেই দিকে ঠেলা যেদিকে ভুল কমে। এই ঠেলাই **গ্র্যাডিয়েন্ট ডিসেন্ট**। এই পোস্টে NumPy দিয়ে শুরু থেকে তৈরি করে এর তিনটি ধরন তুলনা করা হয়েছে — আমার Artificial Intelligence রিপোর [gradient descent notebook](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/Basic/gd_VS_sdg_VS_miniBatch%20.ipynb)-এর একই পরীক্ষা।

## আপডেট নিয়ম

```python
y_pred = X @ w + b
error = y - y_pred
w_grad = (-2 / len(X)) * (X.T @ error)
b_grad = (-2 / len(X)) * error.sum()
w -= learning_rate * w_grad
b -= learning_rate * b_grad
```

দুটি জিনিস ঠিক করে এটি কাজ করবে কিনা: **learning rate** (বেশি হলে cost বিস্ফোরিত হয়, কম হলে ধীরে শেখে) এবং **feature scaling**। Notebook-এ area ও bedroom `MinMaxScaler` দিয়ে স্কেল করা হয়েছে, কারণ হাজারে মাপা ফিচার গ্র্যাডিয়েন্টে আধিপত্য করবে।

## Batch, SGD ও Mini-Batch

- **Batch GD**: সব স্যাম্পল দিয়ে গ্র্যাডিয়েন্ট, তারপর এক আপডেট। Cost curve মসৃণ, কিন্তু বড় ডেটায় প্রতিটি ধাপ ব্যয়বহুল।
- **SGD**: একবারে একটি স্যাম্পল, প্রতি epoch-এ shuffle করে সব স্যাম্পল একবার করে। দ্রুত শুরু হয়, কিন্তু cost লাফালাফি করে। সেই noise কখনো shallow local minima থেকে বের হতে সাহায্য করে।
- **Mini-Batch GD**: ৩২–২৫৬ স্যাম্পলের ব্যাচে আপডেট — প্রায় সব deep-learning framework এটাই ব্যবহার করে। Vectorized math ও GPU-র জন্য ভালো, আবার ঘন ঘন আপডেটও হয়।

```python
for epoch in range(epochs):
    idx = rng.permutation(len(X))
    for start in range(0, len(X), batch_size):
        batch = idx[start:start + batch_size]
        error = y[batch] - (X[batch] @ w + b)
        w -= learning_rate * (-2 / len(batch)) * (X[batch].T @ error)
        b -= learning_rate * (-2 / len(batch)) * error.sum()
```

বাস্তবে mini-batch ব্যবহার করুন, ফিচার স্কেল করুন, আর সবার আগে learning rate টিউন করুন। এরপর পড়ুন [Ridge বনাম Lasso](/bn/posts/ridge-vs-lasso-regularization.html) ও [cross-validation](/bn/posts/cross-validation-and-gridsearch.html)।

## হাতে-কলমে উদাহরণ

একটি scaled sample `x=[0.5,0.25]`, target `y=0.8`, `w=[0.4,0.2]`, `b=0.1` হলে prediction `0.35`, error `0.45`। Learning rate `0.1` দিয়ে SGD আপডেটে ওজন হয় `[0.445, 0.2225]` — ছোট ছোট সংশোধনই পুরো training।

## সাধারণ জিজ্ঞাসা (FAQ)

### ব্যাচ, SGD নাকি মিনি-ব্যাচ — কোনটি ব্যবহার করব?
মিনি-ব্যাচ (মোটামুটি ৩২–২৫৬টি উদাহরণ) ব্যবহারিক ডিফল্ট: গ্রেডিয়েন্ট যথেষ্ট স্থিতিশীল, আপডেট যথেষ্ট দ্রুত, এবং GPU প্যারালালিজম ভালোভাবে কাজে লাগে। খাঁটি ব্যাচ ধীর; খাঁটি SGD বেশি নয়েজি।

### লার্নিং রেট খুব বড় বা খুব ছোট হলে কী হয়?
খুব বড় হলে লস লাফায় বা ডাইভার্জ করে; খুব ছোট হলে ট্রেইনিং হামাগুড়ি দেয় বা সমতল জায়গায় আটকে যায়। লস বিস্ফোরিত হলে রেট ১০ গুণ কমান; প্রায় না নড়লে ধীরে ধীরে বাড়ান।

### গ্রেডিয়েন্ট ডিসেন্ট কি সেরা মডেলের গ্যারান্টি দেয়?
লিনিয়ার ও লজিস্টিক রিগ্রেশনের মতো কনভেক্স সমস্যায় হ্যাঁ, এটি গ্লোবাল অপটিমামে পৌঁছায়। নিউরাল নেটওয়ার্কের লস সারফেস নন-কনভেক্স, তাই এটি ভালো একটি লোকাল সমাধান খোঁজে — বাস্তবে সাধারণত যথেষ্ট ভালো।

### প্রতি ইপকের আগে ডেটা শাফল করা হয় কেন?
শাফল করলে মডেল উদাহরণের ক্রম শিখে ফেলে না (যেমন আগে সব এক ক্লাসের), যা প্রতিটি মিনি-ব্যাচ গ্রেডিয়েন্টকে পক্ষপাতদুষ্ট করে ট্রেইনিং ধীর বা অস্থিতিশীল করত।

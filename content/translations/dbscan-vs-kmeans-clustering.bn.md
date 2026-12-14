---
title: "DBSCAN বনাম K-Means: আকার অনুযায়ী ক্লাস্টারিং"
excerpt: "K-means গোল ক্লাস্টার ধরে নেয় এবং আগে থেকে k লাগে। DBSCAN ঘনত্ব অনুসরণ করে, যেকোনো আকার খুঁজে পায়, আউটলায়ারকে নয়েজ বলে।"
badge: "মেশিন লার্নিং"
---
Label ছাড়া কোন পয়েন্টগুলো একসঙ্গে থাকে — এটাই clustering-এর প্রশ্ন। **K-means** kটি center বেছে প্রতিটি পয়েন্টকে নিকটতম center-এ দেয়: গোল, সমান আকারের blob-এর জন্য দারুণ, বাকি সবকিছুর জন্য শিক্ষণীয় ব্যর্থতা। **DBSCAN**-এর ধারণা আলাদা: ক্লাস্টার হলো যেখানে পয়েন্ট ঘনভাবে জমে আছে। এই পরীক্ষা আমার রিপোর [DBSCAN notebook](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/ML/DBSCAN_clustering.ipynb) থেকে।

## Two-moons পরীক্ষা

```python
X, _ = make_moons(n_samples=300, noise=0.08, random_state=42)
labels = DBSCAN(eps=0.15, min_samples=5).fit_predict(X)
print('Clusters found:', sorted(set(labels)))
print('Noise points:', (labels == -1).sum())
km_labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)
```

K-means দুটি moon-কেই মাঝখান দিয়ে কেটে ফেলে। DBSCAN প্রতিটি moon-এর বাঁক অনুসরণ করে এবং ছড়ানো পয়েন্টগুলোকে **noise** (`-1`) বলে চিহ্নিত করে।

## দুটি প্যারামিটার

- **`eps`** — neighbourhood-এর ব্যাসার্ধ। ছোট হলে ক্লাস্টার ভেঙে যায়, বড় হলে আলাদা ক্লাস্টার মিশে যায়।
- **`min_samples`** — core point হতে কত neighbour লাগবে।

ক্লাস্টারের সংখ্যা আপনাকে বাছতে হয় না — DBSCAN ঘনত্ব থেকে খুঁজে নেয়। তবে `eps` স্কেল-সংবেদনশীল: আগে ফিচার standardize করুন।

## কোনটি কখন

গোল ক্লাস্টার ও সব পয়েন্ট assign করা জরুরি হলে **K-means**; আকার অনিয়মিত হলে বা outlier চিহ্নিত করা দরকার হলে **DBSCAN**। আর [cross-validation](/bn/posts/cross-validation-and-gridsearch.html)-এর শিক্ষা মনে রাখুন: একটি lucky run-এ বিশ্বাস না করে কয়েকটি `eps` পরীক্ষা করুন।


{{sim:dbscan-kmeans}}

নিজে চেষ্টা করো: **eps** ছোট থেকে বড় করো। খুব ছোট হলে moon দুটো টুকরো আর noise হয়ে যায়; মাঝামাঝি DBSCAN দুটো moon-ই ফিরে পায়; খুব বড় হলে সব এক cluster-এ মিশে যায় — আর K-Means প্রতিটি k-তেই দুটো moon কেটে ফেলে।

![মূল ডায়াগ্রাম: DBSCAN-এর eps প্রতিবেশ — ব্যাসার্ধের ভিতরে যথেষ্ট প্রতিবেশীসহ core point, border point, এবং দূরে ধূসর noise point](/assets/figures/dbscan-eps-neighbourhood.svg)

*Figure: eps বৃত্তের ভিতরে core point-এর অন্তত min_samples প্রতিবেশী থাকে এবং সে cluster বাড়াতে পারে; border point যোগ দেয় কিন্তু বাড়াতে পারে না; খুব কম প্রতিবেশী থাকলে point-টি noise। LearnWithAbid-এর মূল ডায়াগ্রাম।*


{{sim:dbscan-kmeans}}

নিজে চেষ্টা করো: **eps** ছোট থেকে বড় করো। খুব ছোট হলে moon দুটো টুকরো আর noise হয়ে যায়; মাঝামাঝি DBSCAN দুটো moon-ই ফিরে পায়; খুব বড় হলে সব এক cluster-এ মিশে যায় — আর K-Means প্রতিটি k-তেই দুটো moon কেটে ফেলে।

![মূল ডায়াগ্রাম: DBSCAN-এর eps প্রতিবেশ — ব্যাসার্ধের ভিতরে যথেষ্ট প্রতিবেশীসহ core point, border point, এবং দূরে ধূসর noise point](/assets/figures/dbscan-eps-neighbourhood.svg)

*Figure: eps বৃত্তের ভিতরে core point-এর অন্তত min_samples প্রতিবেশী থাকে এবং সে cluster বাড়াতে পারে; border point যোগ দেয় কিন্তু বাড়াতে পারে না; খুব কম প্রতিবেশী থাকলে point-টি noise। LearnWithAbid-এর মূল ডায়াগ্রাম।*

## হাতে-কলমে উদাহরণ

`eps` মান `0.08, 0.15, 0.25, 0.4` চালিয়ে cluster সংখ্যা ও noise count লিখুন। ছোট eps ভেঙে ফেলে, মাঝারি মান দুটি moon পায়, বড় eps সব মিশিয়ে দেয়।

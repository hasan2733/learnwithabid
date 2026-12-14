---
title: "DBSCAN vs K-Means: Clustering Shapes, Not Just Centers"
date: 2026-12-10
updated: 2026-12-15
author: "Abid Hasan"
badge: "Machine Learning"
excerpt: "K-means assumes round clusters and needs k in advance. DBSCAN follows density, finds any shape, and labels outliers as noise — a side-by-side experiment."
seo_title: "DBSCAN vs K-Means Clustering Explained — LearnWithAbid"
seo_description: "DBSCAN density-based clustering vs K-means: eps and min_samples, noise points, arbitrary shapes, and a runnable make_moons comparison in scikit-learn."
tags: "DBSCAN, K-Means, Clustering, Unsupervised Learning, scikit-learn"
cover: "/assets/covers/dbscan-vs-kmeans-clustering.svg"
cover_alt: "DBSCAN versus K-Means cover illustration showing curved density clusters"
cover_alt_bn: "DBSCAN বনাম K-Means-এর কভার ছবি: বাঁকানো ঘনত্বভিত্তিক ক্লাস্টার"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "DBSCAN বনাম K-Means: আকার অনুযায়ী ক্লাস্টারিং"
excerpt_bn: "K-means গোল ক্লাস্টার ধরে নেয় এবং আগে থেকে k লাগে। DBSCAN ঘনত্ব অনুসরণ করে, যেকোনো আকার খুঁজে পায়, আউটলায়ারকে নয়েজ বলে।"
series: "Machine Learning Foundations"
series_order: 5
---
Clustering asks: which points belong together, with no labels to guide us? The famous answer, **K-means**, picks k centers and assigns every point to its nearest center. That works beautifully for round, similar-sized blobs — and fails instructively on everything else. **DBSCAN** takes a different idea: a cluster is a region where points are packed densely. This post reproduces the experiment from the [DBSCAN notebook](https://github.com/hasan2733/artificial-intelligence/blob/main/Notebooks/ML/DBSCAN_clustering.ipynb) in my Artificial Intelligence repo.

## The two-moons test

`make_moons` creates two interleaved half-moons — a shape with no meaningful center:

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN, KMeans

X, _ = make_moons(n_samples=300, noise=0.08, random_state=42)

db = DBSCAN(eps=0.15, min_samples=5)
labels = db.fit_predict(X)
print('Clusters found:', sorted(set(labels)))
print('Noise points:', (labels == -1).sum())

km_labels = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(X)
```

K-means, forced to draw a straight boundary between two centers, cuts both moons in half. DBSCAN follows the curve of each moon and labels the scattered points between them as **noise** (label `-1`) instead of forcing them into a cluster.

{{sim:dbscan-kmeans}}

Try it yourself: drag **eps** from small to large. Too small and the moons shatter into fragments and noise; in the middle DBSCAN recovers both moons; too large and everything merges into one cluster — while K-Means keeps cutting both moons in half at every k.


## The two parameters that matter

- **`eps`** — the neighbourhood radius. Too small and one cluster shatters into many; too large and separate clusters merge.
- **`min_samples`** — how many neighbours a point needs to be a *core point* that starts a dense region. Higher values demand denser clusters and produce more noise points.

You do **not** choose the number of clusters — DBSCAN discovers it from the density. The trade-off is that `eps` is scale-sensitive: standardize features first, and inspect a k-distance plot to pick a sensible radius rather than guessing.

![Original diagram showing a DBSCAN eps neighbourhood: a core point with enough neighbours inside the radius, border points, and a grey noise point far away](/assets/figures/dbscan-eps-neighbourhood.svg)

*Figure: Inside the eps circle, a core point has at least min_samples neighbours and can grow a cluster; border points join but cannot expand it; a point with too few neighbours is noise. Original diagram for LearnWithAbid.*


## When to use which

| | K-means | DBSCAN |
|---|---|---|
| Number of clusters | you choose k | discovered |
| Cluster shape | round, similar size | any shape |
| Outliers | forced into a cluster | labelled noise (`-1`) |
| Weakness | non-round shapes | varying density, high dimensions |

Reach for K-means when clusters are compact and you need every point assigned — customer segmentation, image colour quantization. Reach for DBSCAN when shapes are irregular or outliers are real and should be flagged, not hidden. And whichever you choose, remember the lesson from [cross-validation](/posts/cross-validation-and-gridsearch.html): validate your choices instead of trusting one lucky run — for clustering, try several `eps` values and watch how clusters merge, split, or dissolve into noise.

## Worked example: tuning eps

Run DBSCAN with `eps` values `0.08, 0.15, 0.25, 0.4` on the moons data and record clusters found plus noise count for each. Small eps fragments the moons and labels many points noise; a middle value recovers two moons; large eps merges everything into one cluster. That table is a far better justification for your chosen eps than a single screenshot.


![Diagram comparing DBSCAN following dense curved clusters with KMeans grouping points around round centroids](/assets/figures/dbscan-kmeans.svg)

*Figure: DBSCAN follows dense regions of any shape and can label sparse points as noise, while KMeans assumes round clusters around centroids — which is why the two-moons test separates them.*
Clustering is unsupervised; for a supervised contrast see [Logistic Regression](/posts/logistic-regression.html), and to merge the datasets you cluster, see [SQL JOINs Explained](/posts/sql-joins.html).

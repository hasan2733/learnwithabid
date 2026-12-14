---
title: "Explainable AI (XAI) Explained: Why Models Must Show Their Reasoning"
date: 2026-12-15
updated: 2026-12-15
author: "Abid Hasan"
badge: "Explainable AI"
category: "Machine Learning"
series: "Machine Learning"
excerpt: "A model can be accurate and still be untrustworthy. Learn how explainable AI opens the black box with local and global explanations, SHAP, LIME, and Grad-CAM."
seo_title: "Explainable AI (XAI) Explained | LearnWithAbid"
seo_description: "Learn what explainable AI is, black box vs glass box models, local vs global explanations, and how SHAP, LIME and Grad-CAM reveal model reasoning."
tags: "Explainable AI, XAI, SHAP, LIME, Grad-CAM, Interpretable Machine Learning"
cover: "/assets/images/explainable-ai-black-box-vs-glass-box.svg"
cover_credit: "Original diagram for LearnWithAbid."
cover_source_url: ""
cover_license: "Original diagram"
cover_alt: "Diagram comparing a black-box model that only outputs a prediction with a glass-box model showing feature contributions behind its decision"
cover_alt_bn: "শুধু ভবিষ্যদ্বাণী দেওয়া ব্ল্যাক-বক্স মডেলের সঙ্গে সিদ্ধান্তের পেছনে ফিচারের অবদান দেখানো গ্লাস-বক্স মডেলের তুলনামূলক চিত্র"
language: en
featured: false
draft: false
external_url: ""
title_bn: "এক্সপ্লেইনেবল এআই (XAI): মডেলকে কেন তার যুক্তি দেখাতে হবে"
excerpt_bn: "একটি মডেল নির্ভুল হলেও বিশ্বাসযোগ্য নাও হতে পারে। লোকাল ও গ্লোবাল ব্যাখ্যা এবং SHAP, LIME ও Grad-CAM দিয়ে কীভাবে ব্ল্যাক বক্স খোলা যায়, তা শিখুন।"
---

A model predicts that a loan application should be rejected. It may even be right. But if nobody can say *why* — which facts pushed the decision down, and what would have to change for approval — the applicant cannot fix anything, the bank cannot defend the decision, and a developer cannot tell whether the model learned a real pattern or a shortcut in the data. Explainable AI, usually shortened to XAI, is the set of ideas and tools for answering that "why" question honestly.

Accuracy says how often a model was right; explanation says what it relies on. You need both before trusting it with money, health, or hiring.

## Black box vs glass box

A **black-box model** takes inputs and returns a prediction, but its internal reasoning is hard for a person to follow. Large neural networks, gradient-boosted ensembles with thousands of trees, and many deep learning systems behave this way: the maths is known, yet no human can trace one decision through millions of interacting parameters.

A **glass-box model** is built so its reasoning can be inspected directly. A short decision tree, a sparse linear model, or a rule list lets you read the decision path step by step. [Logistic regression](/posts/logistic-regression.html) is a classic example: each coefficient shows the direction and relative strength of a feature's effect, so the explanation is part of the model itself.

![Original diagram comparing a black-box model that only outputs a prediction with a glass-box explanation showing feature contributions](/assets/images/explainable-ai-black-box-vs-glass-box.svg)

*Black box vs glass box: a prediction alone versus a prediction with visible reasons.*
*Source: Original diagram for LearnWithAbid.*

The question is whether extra accuracy from complexity is worth losing direct readability — and if you keep the complex model, whether an explanation method can recover enough understanding.

## Local vs global explanations

Explanations also differ in scope. A **local explanation** explains one prediction: why *this* applicant was rejected, why *this* image was labelled a cat. Local explanations support appeals, debugging of individual errors, and personalised advice about what to change.

A **global explanation** describes the model's overall behaviour: which features matter most across the whole dataset, and roughly how predictions change as a feature increases. Global explanations support model auditing, fairness checks, and deciding whether the model learned sensible patterns at all.

A feature can matter globally yet be irrelevant for one person, so always ask which question an explanation answers.

## Intrinsic vs post-hoc explanation

An **intrinsic** explanation comes from a model that is interpretable by design, like the coefficients of logistic regression or the splits of a small tree. There is no gap between the model and its explanation, because they are the same thing.

A **post-hoc** explanation is produced afterwards by a separate method that probes a trained model. You keep your powerful black box and attach an explainer that estimates which inputs influenced its output. This is flexible, but it introduces a new risk: the explanation is an approximation of the model, not the model itself. If the approximation is poor, a convincing-looking explanation can still be wrong.


## SHAP, LIME, and Grad-CAM at a glance

Three post-hoc methods appear again and again. This is only an overview; each deserves its own careful treatment in the next post.

**SHAP** assigns each feature a contribution to a prediction, grounded in Shapley values from game theory. Contributions can be read locally for one case or averaged globally, and they add up to the difference between the prediction and a baseline average prediction. Results depend on the baseline and on correlated features.

**LIME** explains one prediction by perturbing the input, watching how the model responds nearby, and fitting a simple interpretable model to that local behaviour. It is model-agnostic, but random sampling can make repeated runs differ unless settings are fixed.

**Grad-CAM** is built for image models. It uses gradients flowing into the last convolutional layer to build a heatmap of the regions that most influenced a class score. It is closely related to the gradient ideas behind [backpropagation](/posts/backpropagation.html), and it is also useful when inspecting attention-based image models such as the [Vision Transformer](/posts/vision-transformer-explained.html), although those need adapted methods.

![Grad-CAM heatmap example highlighting image regions that influenced a neural network prediction](/assets/images/explainable-ai-gradcam.webp)

*Grad-CAM heatmaps highlight the image regions that most influenced a neural network's prediction.*
*Source: Image: TomMarine (Grad-CAM/CAM), architecture by Guo et al., CC BY 4.0, via Wikimedia Commons (cropped and resized).*

A heatmap over the background or a watermark instead of the object warns of a shortcut.

## A worked example: explaining a loan decision

Suppose a model estimates this applicant's approval probability as 0.31, while the average applicant scores 0.62. A SHAP-style local explanation breaks the gap into feature contributions.

{{sim:xai}}

| Feature | Applicant value | Contribution |
| --- | --- | --- |
| Average applicant (baseline) | — | 0.62 |
| Credit history | 2 late payments | -0.18 |
| Debt-to-income ratio | 48% | -0.11 |
| Employment length | 6 years | +0.05 |
| Savings balance | Moderate | +0.03 |
| Recent credit inquiries | 4 in 3 months | -0.10 |
| **Final prediction** | — | **0.31** |

The contributions sum exactly: 0.62 − 0.18 − 0.11 + 0.05 + 0.03 − 0.10 = 0.31. Now the decision is discussable. The strongest negative factors are late payments and high debt relative to income, partly offset by stable employment. The applicant gets actionable steps instead of a bare rejection. Contributions describe what the *model* used, not what truly causes creditworthiness.

## Faithfulness: when explanations lie

An explanation is **faithful** if it reflects what the model actually did, not merely what sounds plausible to a person. Plausibility and faithfulness are different, and confusing them is dangerous.

Several pitfalls recur. Correlated features can split or steal credit from each other, so importance rankings shift with small data changes. LIME's random sampling can make explanations unstable. Grad-CAM heatmaps are coarse and can look convincing even when the highlighted region is not truly decisive. Explanations can even be manipulated to look innocent while a model behaves badly.

Sanity checks help: shuffle an important feature and confirm the prediction moves, compare similar cases, and test the explainer on randomised weights. Explanation quality deserves the same discipline as [cross-validation and GridSearch](/posts/cross-validation-and-gridsearch.html).

## When do you actually need an explanation?

A missed movie recommendation is low-stakes. Explanation is essential when decisions affect money, health, or opportunities, when reasons can be demanded, and when developers must debug failures rather than guess.

Ask who is affected if the model is wrong, whether they can challenge it, and whether it exploits a shortcut. If any answer is uncomfortable, explanation is part of the product.

## A simple starting point: permutation importance

Before reaching for advanced tools, try permutation importance: shuffle one feature at a time and measure how much performance drops. A big drop means the model genuinely depends on that feature.

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(
    model, X_test, y_test, n_repeats=10, random_state=42
)

for name, score in sorted(
    zip(X_test.columns, result.importances_mean),
    key=lambda pair: pair[1],
    reverse=True,
):
    print(f"{name}: {score:.3f}")
```

Correlated features weaken it — shuffling one of two similar features may show little drop — so treat it as a first audit.

## Common mistakes

- **Treating importance as causation.** A relied-on feature may be a proxy, not a cause.
- **Showing one explanation and stopping.** Check stability across runs and baselines.
- **Explaining with leaked features.** A feature unavailable at decision time explains nothing.
- **Justifying a bad model.** If explanations reveal shortcuts, fix the model.
- **Overwhelming the audience.** Give the top few reasons in plain language.

## Summary

Glass-box models are readable by design; black-box models need post-hoc methods such as SHAP, LIME, and Grad-CAM, checked for faithfulness. Local explanations justify single decisions, global ones audit overall behaviour. Start simple, and let the stakes decide how much explanation you owe.

## FAQ

### Does an explanation prove the model is correct?

No. An explanation shows what the model relied on, which helps you judge whether its reasoning is sensible. A model can explain a wrong prediction very clearly.

### Should I always prefer a glass-box model?

Prefer the simplest model that performs well enough for the stakes involved. If a readable model matches the black box, choose readability. If the black box is meaningfully better, keep it and invest in faithful post-hoc explanation.

### Which method should I learn first?

For tabular data, start with permutation importance, then SHAP. For images, start with Grad-CAM. The next post goes deeper into how SHAP, LIME, and Grad-CAM actually work.

---
title: "Federated Learning — An Advanced Guide for Hospitals"
date: 2026-11-17
updated: 2026-12-15
author: "Abid Hasan"
badge: "Federated Learning"
category: "Machine Learning"
series: "Federated Learning"
excerpt: "How hospitals train one shared model without sharing patient data: FedAvg step by step with a simulation, client drift, differential privacy and secure aggregation."
seo_title: "Advanced Federated Learning for Hospitals — LearnWithAbid"
seo_description: "Federated learning explained with a FedAvg simulation: how hospitals train together without sharing patient data, plus differential privacy and secure aggregation."
tags: "Federated Learning, FedAvg, Privacy, Hospitals, Differential Privacy, Secure Aggregation"
cover: "/assets/covers/federated-learning-guide.svg"
cover_alt: "Federated Learning cover illustration showing hospitals connected to a shared model"
cover_alt_bn: "ফেডারেটেড লার্নিংয়ের কভার ছবি: হাসপাতালগুলো একটি যৌথ মডেলের সঙ্গে যুক্ত"
language: "en"
featured: true
draft: false
external_url: ""
bn_url: "/blogs/Federated%20Learning%20Book.html"
title_bn: "ফেডারেটেড লার্নিং — হাসপাতালের জন্য উন্নত নির্দেশিকা"
excerpt_bn: "FedAvg থেকে FedOpt, গ্র্যাডিয়েন্ট-লিকেজ প্রতিরোধ, ডিফারেনশিয়াল প্রাইভেসি, Secure Aggregation, ব্লকচেইন FL, হোমোমরফিক এনক্রিপশন, পোস্ট-কোয়ান্টাম ক্রিপ্টোগ্রাফি ও মডেল কমপ্রেশন পর্যন্ত।"
---

Imagine four hospitals that each want a better model for predicting patient risk. Together they have plenty of data — but patient records cannot simply be pooled into one database. Privacy law, ethics and institutional policy forbid it, and rightly so. **Federated learning (FL)** solves this by flipping the usual arrangement: instead of bringing the data to the model, it brings the model to the data. Each hospital trains locally, sends only model weights to a central server, and receives back a stronger shared model. Raw records never leave the building.

This guide explains the core algorithm, **FedAvg**, with real numbers and an interactive simulation, then walks through the hard parts: hospitals whose patients look very different from each other, privacy attacks on the shared weights themselves, and the defenses — differential privacy, secure aggregation and friends. The complete long-form version is available in Bangla: use the **বাংলা** button at the top of this page.

## One federated round, in four moves

Every federated system, simple or advanced, repeats the same round:

1. **Broadcast** — the server sends the current global model to every participating hospital.
2. **Local training** — each hospital trains the model on its own patients for a few epochs, exactly like ordinary [gradient descent](/posts/gradient-descent-batch-sgd-mini-batch.html), except the data never moves.
3. **Upload** — hospitals send back only the updated weights (or the change in weights), never records.
4. **Aggregate** — the server averages the weights into a new global model, and the next round begins.

![Diagram of the federated learning process in four steps: the central server chooses a model, transmits it to worker nodes, nodes train locally on their own data, and the server pools the results into one global model without accessing any data](/assets/images/federated-learning-process.webp)

*Figure: The four moves of a federated round with a central orchestrator — broadcast, local training, upload, averaging.*
*Source: [Jeromemetronome, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Federated_learning_process_central_case.png), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) (converted to WebP).*

Try it yourself. In the simulation below, four hospitals with different patient counts and different patient mixes train together. Press **Next** to walk one round at a time, then raise the heterogeneity slider and watch the local models drift apart:

{{sim:federated}}

## FedAvg with real numbers

FedAvg (McMahan et al., 2017) averages client weights **weighted by how many examples each client trained on**:

`w_global = Σ (n_k / n) · w_k`

Suppose the global model starts at `w = [0, 0]` and, after local training, the four hospitals from the simulation upload these weights:

| Hospital | Patients | Uploaded weights | Weight in average |
|---|---|---|---|
| A | 120 | [0.48, 0.12] | 26% |
| B | 80 | [-0.18, 0.51] | 17% |
| C | 200 | [0.27, -0.36] | 43% |
| D | 60 | [-0.45, -0.24] | 13% |

The new global model is the patient-weighted mean: roughly **`w = [0.15, -0.07]`**. Notice two things. First, Hospital C pulls the average most because it contributed the most patients — that is deliberate, since its update is estimated from more data. Second, the hospitals disagree: B's model points one way, D's the opposite. That disagreement is **client drift**, and it is the central difficulty of federated learning.

In code, the server side of FedAvg is almost embarrassingly short:

```python
def fedavg(client_weights, client_sizes):
    total = sum(client_sizes)
    return [
        sum(n / total * w[i] for w, n in zip(client_weights, client_sizes))
        for i in range(len(client_weights[0]))
    ]
```

Everything interesting in FL research is about what happens around this average: who participates, how long they train, what they are allowed to reveal, and how the average copes when clients disagree.

## The hard part: non-IID data and client drift

Textbook machine learning assumes data is IID — independent and identically distributed, like shuffled cards from one deck. Hospital data is nothing like that. One hospital serves mostly elderly cardiac patients, another is a children's hospital, a third sees a rare disease the others never see. This is **non-IID** data, and it makes local training pull the model in conflicting directions. Train locally for too many epochs and each model becomes a specialist that has forgotten the others; average specialists naively and the global model can be worse than any of them.

The main fixes, in the order you will meet them in the literature:

- **FedProx** adds a proximal penalty that keeps local training from wandering too far from the global model — a leash whose length you tune.
- **SCAFFOLD** gives each client a control variate that estimates and corrects its drift direction, so local steps point more like the global gradient.
- **FedOpt** (FedAdam, FedYogi) treats the server aggregation itself as an optimization step with momentum and adaptive learning rates, which usually converges faster and more stably than plain averaging.
- **Fewer local epochs / more rounds** trades communication for stability: clients drift less, but you pay in network traffic and coordination.

There is no free lunch here — the heterogeneity slider in the simulation is exactly this trade-off. At 0% the hospitals agree and FedAvg converges quickly; at 100% drift dominates and progress crawls.

## Privacy: weights can leak too

"Only weights are shared" is not the same as "nothing private is shared". Two attacks matter:

- **Gradient/weight leakage** — with the right setup, an attacker who sees a client's update can reconstruct training inputs, sometimes recognisable medical images, by optimising dummy data until its gradient matches.
- **Membership inference** — probing the model can reveal whether a particular patient was in the training set, which for a rare-disease clinic is itself sensitive.

The standard defenses stack on top of FedAvg:

- **Differential privacy (DP-SGD)** clips each update and adds calibrated noise, giving a formal privacy budget (ε) that bounds what any single patient can influence. The privacy-noise slider in the simulation shows the cost: more noise, slower and noisier convergence.
- **Secure Aggregation** uses cryptographic masking so the server learns only the *sum* of updates, never any individual hospital's weights — even a curious server cannot run leakage attacks on one client.
- **Homomorphic encryption and SMPC** go further, computing the average directly on encrypted updates, at significant computational cost.
- **Blockchain-coordinated FL** replaces the trusted central server with an auditable ledger for round coordination and incentives.
- **Post-quantum cryptography** prepares the key exchange and signatures for a future with quantum attackers.
- **Model compression** (quantization, pruning, sparsification) shrinks each upload so rounds fit real hospital networks — a 100 MB model times hundreds of rounds is a genuine deployment problem.

## Common mistakes

- **Assuming FL alone equals privacy.** Without DP or secure aggregation, shared updates can leak. FL is a data-minimisation architecture, not a privacy proof.
- **Averaging without weighting.** A hospital with 60 patients should not count the same as one with 200 — unless you deliberately want fairness over statistical efficiency, in which case say so explicitly.
- **Too many local epochs on non-IID data.** More local training feels like more learning; past a point it is mostly drift.
- **Ignoring dropouts.** Hospitals go offline mid-round. Production FL must aggregate whoever replied and stay correct when clients vanish.
- **Reporting only global accuracy.** A model can improve on average while getting worse for the smallest hospital. Per-client evaluation is part of the method, not an afterthought.

## Summary

Federated learning trains a shared model while data stays home: broadcast, train locally, upload weights, average with patient-count weights, repeat. FedAvg is the simple core; client drift from non-IID hospital data is the main algorithmic challenge (FedProx, SCAFFOLD, FedOpt), and weight leakage is the main privacy challenge (differential privacy, secure aggregation, encryption). The Bangla edition of this guide goes chapter by chapter through the mathematics, threat models and deployment trade-offs — switch with the **বাংলা** button above.

## Frequently asked questions

### Does federated learning guarantee privacy?
No. It keeps raw data local, which removes the biggest risk, but model updates can still leak information through gradient-leakage and membership-inference attacks. Formal guarantees need differential privacy, and hiding individual updates from the server needs secure aggregation.

### Why weight the average by patient count?
An update trained on more patients is a less noisy estimate of a good model, so FedAvg weights each hospital by n_k/n. Equal weighting is possible when fairness between institutions matters more than statistical efficiency, but it should be a deliberate choice.

### What is client drift?
When hospitals have very different patient populations (non-IID data), local training pulls each model toward its own optimum and away from the others. Averaging drifted specialists can hurt the global model; FedProx, SCAFFOLD and fewer local epochs all fight drift.

### How is federated learning different from just sharing a trained model?
Sharing one hospital's finished model gives everyone that hospital's biases. Federated rounds repeatedly merge what *every* hospital learned, so the global model improves from all the data without any of it moving.

### বাংলায় প্রশ্নোত্তর

**ফেডারেটেড লার্নিং কি প্রাইভেসির গ্যারান্টি দেয়?** না। রোগীর ডেটা হাসপাতালেই থাকে, কিন্তু শেয়ার করা ওজন (weights) থেকে তথ্য লিক হতে পারে। আনুষ্ঠানিক গ্যারান্টির জন্য ডিফারেনশিয়াল প্রাইভেসি আর সার্ভারের কাছ থেকে আলাদা আপডেট লুকাতে Secure Aggregation লাগে।

**FedAvg-এ রোগীর সংখ্যা দিয়ে ওজন দেওয়া হয় কেন?** বেশি রোগীর ওপর প্রশিক্ষিত আপডেট বেশি নির্ভরযোগ্য, তাই প্রতিটি হাসপাতালের অবদান n_k/n অনুপাতে গণনা করা হয়।

**ক্লায়েন্ট ড্রিফট (client drift) কী?** হাসপাতালগুলোর রোগীর ধরন আলাদা হলে (non-IID ডেটা) প্রতিটি লোকাল মডেল নিজের দিকে টানে; এই টানাটানিই ড্রিফট, যা গ্লোবাল মডেলকে দুর্বল করতে পারে।

## References

- McMahan, B. et al. (2017). [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://arxiv.org/abs/1602.05629) — the FedAvg paper.
- Li, T. et al. (2020). [Federated Optimization in Heterogeneous Networks](https://arxiv.org/abs/1812.06127) — FedProx.
- Bonawitz, K. et al. (2017). [Practical Secure Aggregation for Privacy-Preserving Machine Learning](https://eprint.iacr.org/2017/281) — secure aggregation.

## Keep exploring

New to the training basics behind federated rounds? Start with [Backpropagation](/posts/backpropagation.html), [Gradient Descent](/posts/gradient-descent-batch-sgd-mini-batch.html), and [Cross-Validation and GridSearchCV](/posts/cross-validation-and-gridsearch.html).
</content:parameter>
</atem:invoke>
</atem:function_calls>
---
title: "Graph Convolutional Networks Explained: Learning from Neighbours"
date: 2026-12-15
updated: 2026-12-15
author: "Abid Hasan"
badge: "Machine Learning"
category: "Machine Learning"
series: "Machine Learning"
excerpt: "Graph Convolutional Networks from first principles: message passing, self-loops, normalisation, a worked neighbour-average example, and PyTorch Geometric code."
seo_title: "Graph Convolutional Networks Explained — LearnWithAbid"
seo_description: "Graph Convolutional Networks explained simply: message passing, self-loops, normalisation, a worked neighbour-average example and PyTorch Geometric code."
tags: "Graph Convolutional Networks, GCN, Graph Neural Networks, Machine Learning, PyTorch Geometric"
cover: "/assets/images/gcn-cover.svg"
cover_credit: "Original diagram for LearnWithAbid"
cover_source_url: ""
cover_license: "Original"
cover_alt: "Diagram of a graph where a central node gathers feature messages from its connected neighbours to update its own representation"
cover_alt_bn: "একটি গ্রাফের ছবি, যেখানে কেন্দ্রীয় নোড তার সংযুক্ত প্রতিবেশীদের কাছ থেকে ফিচার বার্তা নিয়ে নিজের রিপ্রেজেন্টেশন হালনাগাদ করছে"
language: "en"
featured: false
draft: false
external_url: ""
title_bn: "গ্রাফ কনভোলিউশনাল নেটওয়ার্ক: প্রতিবেশীদের কাছ থেকে শেখা"
excerpt_bn: "মেসেজ পাসিং, সেলফ-লুপ, নরমালাইজেশন, হাতে-কলমে প্রতিবেশী-গড়ের উদাহরণ আর PyTorch Geometric কোডসহ GCN সহজভাবে।"
---
Most machine learning data arrives as a neat table: one row per person, one column per feature. But much of the real world is not a table. People connect to friends, papers cite other papers, and atoms bond inside a molecule. *Who is connected to whom* carries information isolated rows throw away. A **Graph Convolutional Network (GCN)** is built for exactly this. Its core idea is simple: to understand a node, look at its neighbours, average what they tell you, and repeat. This post builds that idea with the formula, a hand-worked example, and PyTorch Geometric code.

## Why graphs need their own networks

A conventional network expects fixed-size input in a fixed order. An image fits: pixels sit on a regular grid, and a convolution slides the same filter everywhere. A graph breaks both assumptions. Nodes have different numbers of neighbours, neighbours have no natural ordering, and the structure varies between graphs. Flatten a social network into a table and you lose the friendships — often the most predictive part.

GCNs make the neighbourhood the unit of computation. Each node collects information from the nodes directly connected to it, using weights shared across all nodes. It works on graphs of any size, ignores neighbour ordering, and is the graph analogue of convolution — hence the name.

## Nodes, edges and features

A graph has three ingredients. **Nodes** are the things we care about: users, papers, atoms. **Edges** are their connections: friendships, citations, bonds. Each node also has a **feature vector** — for a paper, perhaps words from its abstract; for an atom, its element type.

Stack all node features into a matrix `H`, one row per node. Connections form the **adjacency matrix** `A`, where `A[i, j] = 1` if nodes `i` and `j` are connected. A GCN layer produces a new matrix `H'` where each node's row is enriched by its neighbours. Think of disciplined gossip: listen to immediate neighbours, update, repeat.

![Diagram of a graph convolutional network layer: a central node receives messages from its neighbours, averages them with its own features, and produces an updated representation](/assets/images/gcn-diagram.svg)

*Figure: One GCN layer. Each node gathers messages from its neighbours, combines them with its own features, and produces a new representation.*
*Source: Original diagram for LearnWithAbid.*

## Message passing: the heart of a GCN

One round of **message passing** has three steps. Every node sends its feature vector along each edge to its neighbours. Each node then aggregates the messages it receives, typically by averaging, so nodes with many or few neighbours both get a vector of the same size. Finally, a learned weight matrix and a non-linear activation such as ReLU transform the result into the node's new representation.

Two details matter. A node should not forget itself, so we add a **self-loop** — an edge from each node to itself — so its own features join the average. And raw averaging lets high-degree nodes dominate, so we **normalise** by degree, scaling messages down when either endpoint has many connections. Self-loops and normalisation keep numbers stable as layers stack.

## The GCN formula

Kipf and Welling (2017) compressed all of this into one equation:

```text
H' = sigma(D^-1/2 Ahat D^-1/2 H W)
```

Read it inside out. `Ahat` is the adjacency matrix with self-loops added (`A + I`). `D` is its diagonal degree matrix, and `D^-1/2` on both sides performs symmetric normalisation: each message is scaled by one over the square root of both endpoints' degrees, so popular nodes neither shout nor get shouted over. Multiplying by `H` mixes each node's features with its neighbours'. Then `W`, the learned weight matrix, transforms the result — this is where learning happens, trained by [backpropagation](/posts/backpropagation.html). Finally, `sigma` is an activation such as ReLU.

Keep the intuition: *average your neighbours, including yourself, with fair weights, then apply a learned transformation.* Compare a [vision transformer](/posts/vision-transformer-explained.html), where attention learns how much each patch listens to every other patch. A GCN instead fixes listening to the graph's edges with simple degree-based weights — cheaper, and often exactly the right prior.

## Worked example: averaging neighbours by hand

Node A has features `[1, 0]` and two neighbours: B with `[0, 1]` and C with `[1, 1]`. With a self-loop, A aggregates all three vectors:

```text
aggregate(A) = ([1, 0] + [0, 1] + [1, 1]) / 3 = [2/3, 2/3] ≈ [0.67, 0.67]
```

A started purely "type one" (`[1, 0]`); after one layer it blends its neighbourhood. If B and C belong to a known class, A's representation now resembles theirs, so a classifier will tend to label A the same way. Labels and features *diffuse* along edges — that is the whole trick. The real formula replaces division by 3 with degree-based weights and then applies `W`, but the averaging heart is exactly what you just did. Try changing a feature yourself:

{{sim:gcn}}

## Layers, receptive field and oversmoothing

Stacking layers widens the **receptive field**. One layer sees immediate neighbours; two layers see neighbours of neighbours, because those neighbours already absorbed their surroundings. In general, `k` layers reach `k` hops away. Two layers are often the sweet spot: enough context, without blurring everything together.

That blurring is **oversmoothing**. With too many layers, every node averages almost the whole graph, representations become nearly identical, and classification collapses. Deep GCNs therefore need residual connections or normalisation — or simply to stay shallow. More layers is a dial for how far information travels, not a guarantee of quality.

## Node classification, semi-supervised style

The classic task is **node classification**: label every node given labels for only a few. In a citation network, papers are nodes, citations are edges, and features come from abstracts. We might know the topic of 5% of papers and want the rest. This is **semi-supervised learning**: a small labelled set plus a large unlabelled graph.

A two-layer GCN outputs class scores for every node, but the loss is computed only on labelled nodes — the same cross-entropy used in [logistic regression](/posts/logistic-regression.html), which acts as the classifier head on graph-smoothed features. Gradients flow back through the aggregation, so the model learns transformations that help predict known labels, and diffusion along edges transfers that learning to unlabelled nodes.

## Code: a two-layer GCN in PyTorch Geometric

`GCNConv` implements the formula, self-loops and normalisation included:

```python
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

dataset = Planetoid(root="/tmp/Cora", name="Cora")
data = dataset[0]

class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)

model = GCN(dataset.num_features, 16, dataset.num_classes)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

for epoch in range(200):
    model.train(); optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward(); optimizer.step()

model.eval()
pred = model(data.x, data.edge_index).argmax(dim=1)
acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean()
print(f"Test accuracy: {acc:.3f}")
```

Little is graph-specific: `edge_index` lists connections, `GCNConv` passes messages, training is ordinary PyTorch.

## Applications

GCNs appear wherever connections matter. **Recommendation** models users and items as a graph, so products inherit signal from similar users. **Chemistry** treats molecules as atoms and bonds to predict properties. **Fraud detection** exploits fraudulent accounts linking to each other. Traffic, knowledge graphs, and social networks follow the same pattern: context is part of meaning.

## Limitations

The classic GCN assumes an undirected, unweighted graph where neighbours are usually similar — called homophily. When connected nodes tend to differ, plain averaging can hurt. GCNs also struggle with graphs too large for memory, edges carrying rich information, and graphs changing over time. Attention-based, sampling-based, and edge-aware architectures relax these assumptions at the cost of complexity. Knowing the plain GCN lets you judge when you need them.

## Common mistakes

**Forgetting self-loops.** Without them, a node's own features vanish and isolated nodes get all-zero representations. `GCNConv` adds them by default; hand-rolled versions often forget.

**Stacking too many layers.** Ten layers usually means oversmoothed, identical embeddings. Start with two and justify each extra layer.

**Leaking labels.** Unlabelled nodes may be present during training, but their labels must never enter the loss or features. Keep masks honest.

**Ignoring feature scale.** As with [logistic regression](/posts/logistic-regression.html), wildly different scales distort the average. Normalise node features first.

**Assuming neighbours are similar.** Check homophily first; if edges connect dissimilar nodes, a GCN may lose to a model ignoring the graph.

## Summary

A GCN learns from neighbours by message passing: average neighbours and yourself with degree-based normalisation, then apply a learned transformation. One layer sees one hop, two see two, and too many oversmooth. Trained semi-supervised on a handful of labels, it classifies the rest of the graph by letting information diffuse along edges. Master the hand-worked average and the one-line formula, and graph deep learning becomes variations on a theme you understand.

## FAQ

**How is a GCN different from a normal convolution?** Normal convolution slides over a regular grid. A GCN aggregates over irregular neighbourhoods of varying size, using edges to decide who contributes.

**Why average instead of summing?** Normalised averaging keeps scale stable however many neighbours a node has, so popular nodes do not dominate.

**How many layers should I use?** Start with two; add more only with a reason, watching for oversmoothing.

**Do I need labels for every node?** No. Semi-supervised classification from a small labelled subset is the classic setting.

## References

- Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
- PyTorch Geometric documentation: [GCNConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html) and the [documentation home](https://pytorch-geometric.readthedocs.io/).

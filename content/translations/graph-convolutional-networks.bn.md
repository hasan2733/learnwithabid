---
title: "Graph Convolutional Network ব্যাখ্যা: প্রতিবেশীর কাছ থেকে শেখা"
excerpt: "Graph Convolutional Network প্রতিটি node-এর নিজের feature-এর সঙ্গে প্রতিবেশীদের feature মিশিয়ে শেখে, ফলে সম্পর্কের গঠনই হয়ে ওঠে তথ্যের অংশ।"
category: "Graph Neural Networks"
series: "Graph Neural Networks"
badge: "Graph Neural Networks"
---
ছবি বা বাক্যের মতো সব data সারি আর কলামের ছকে সাজানো থাকে না। বন্ধুদের network, অণুর ভেতরের পরমাণু, গবেষণাপত্রের citation, রাস্তার মোড় — এসব ক্ষেত্রে কোন জিনিসটি কার সঙ্গে যুক্ত, সেটাই অনেক সময় সবচেয়ে গুরুত্বপূর্ণ তথ্য। **Graph Convolutional Network (GCN)** ঠিক এই ধরনের data-র জন্য তৈরি। এটি প্রতিটি node-এর নিজের feature-এর সঙ্গে তার প্রতিবেশীদের feature মিশিয়ে নতুন representation তৈরি করে। কয়েকটি layer পরে একটি node শুধু নিজের কথা নয়, আশপাশের এলাকার কথাও "জানে"।

## Graph কেন দরকার?

সাধারণ neural network ধরে নেয় input একটি নির্দিষ্ট আকারের vector বা grid। কিন্তু social network-এ একজন মানুষের বন্ধুসংখ্যা আরেকজনের চেয়ে অনেক বেশি হতে পারে, আর বন্ধুদের কোনো নির্দিষ্ট ক্রমও নেই। আবার শুধু প্রতিটি মানুষের profile feature দেখলে বোঝা যাবে না কে কার সঙ্গে যুক্ত। Graph এই সম্পর্কগুলোকে সরাসরি model-এর ভেতরে ঢুকিয়ে দেয়, যাতে শেখার সময় feature আর গঠন — দুটোই কাজে লাগে।

## Node, edge আর feature

একটি graph-এর তিনটি মৌলিক অংশ থাকে। **Node** হলো মূল একক — মানুষ, গবেষণাপত্র, পরমাণু বা শহর। **Edge** হলো দুটি node-এর মধ্যকার সম্পর্ক — বন্ধুত্ব, citation বা রাসায়নিক বন্ধন; edge-এর দিক থাকতেও পারে, নাও থাকতে পারে, এমনকি ওজনও থাকতে পারে। আর প্রতিটি node-এর থাকে **feature vector**: সংখ্যার একটি তালিকা যা node-টিকে বর্ণনা করে, যেমন গবেষণাপত্রের ক্ষেত্রে শব্দের উপস্থিতি, বা ব্যবহারকারীর ক্ষেত্রে বয়স ও আগ্রহ। সব node-এর feature মিলে তৈরি হয় feature matrix `X`, আর কোন node কার সঙ্গে যুক্ত তা লেখা থাকে **adjacency matrix** `A`-তে: `i` ও `j` যুক্ত থাকলে `A[i][j] = 1`, নইলে `0`। GCN-এর পুরো হিসাব এই দুটি matrix নিয়েই।

![Graph Convolutional Network-এর ডায়াগ্রাম: node, edge, প্রতিবেশীদের থেকে message passing এবং layer অনুযায়ী representation](/assets/images/gcn-diagram.svg)

*Figure: একটি GCN layer-এ প্রতিটি node প্রতিবেশীদের কাছ থেকে তথ্য সংগ্রহ করে নিজের representation হালনাগাদ করে। Source: Original diagram for LearnWithAbid.*

## Message passing: প্রতিবেশীর সঙ্গে কথা বলা

GCN-এর মূল ধারণার নাম **message passing**। প্রতিটি layer-এ প্রতিটি node তার প্রতিবেশীদের কাছে নিজের বর্তমান feature "বার্তা" হিসেবে পাঠায়, তারপর প্রাপ্ত বার্তাগুলো একত্র করে নিজের নতুন feature তৈরি করে। প্রথম layer-এর পর একটি node জানে তার সরাসরি প্রতিবেশীদের কথা। দ্বিতীয় layer-এ প্রতিবেশীরা তাদের প্রতিবেশীদের তথ্য নিয়ে আসে, ফলে node-টি দুই ধাপ দূরের এলাকার খবরও পায়। এভাবে layer বাড়ার সঙ্গে সঙ্গে প্রতিটি node-এর **receptive field** — অর্থাৎ যত দূরের তথ্য তার কাছে পৌঁছায় — বড় হতে থাকে।

{{sim:gcn}}

ওপরের simulation-এ layer সংখ্যা বদলে দেখুন: একটি node-এর তথ্য কত দূর পর্যন্ত ছড়ায়, আর বেশি layer দিলে সব node-এর রঙ কীভাবে একরকম হয়ে যেতে থাকে।

## Formula: এক layer-এর হিসাব

Kipf ও Welling-এর মূল GCN layer-এর formula হলো:

```text
H' = σ( Â X W )
```

এখানে `X` হলো node feature matrix, `W` হলো শেখা weight matrix যা feature-গুলোকে নতুন মাত্রায় রূপান্তর করে, `σ` হলো ReLU-এর মতো activation function, আর `Â` হলো adjacency matrix-এর একটি পরিমার্জিত রূপ। `Â X` গুণটির অর্থ হলো: প্রতিটি node-এর নতুন feature হবে তার প্রতিবেশীদের feature-এর সমষ্টি। তারপর `W` সেই সমষ্টিকে রূপান্তর করে এবং `σ` অরৈখিকতা যোগ করে।

## Self-loop: নিজের কথাও মনে রাখা

শুধু `A X` ব্যবহার করলে একটি node তার প্রতিবেশীদের feature পায়, কিন্তু নিজের feature হারিয়ে ফেলে। অথচ নিজের তথ্যই প্রায়ই সবচেয়ে গুরুত্বপূর্ণ। সমাধান হলো প্রতিটি node-এর সঙ্গে নিজেরই একটি edge যোগ করা, যার নাম **self-loop**। গাণিতিকভাবে `Ã = A + I`, যেখানে `I` হলো identity matrix। এখন প্রতিবেশীদের সমষ্টিতে node-টি নিজেও অন্তর্ভুক্ত থাকে, ফলে নতুন representation-এ নিজের ও প্রতিবেশীদের — দুই ধরনের তথ্যই থাকে।

## Normalization: বেশি প্রতিবেশী মানেই বেশি জোর নয়

দ্বিতীয় সমস্যা হলো মাত্রা। যার প্রতিবেশী পঞ্চাশজন, তার feature-এর সমষ্টি হবে বিশাল; যার প্রতিবেশী দুজন, তার সমষ্টি ছোট। এতে বেশি সংযুক্ত node-গুলো হিসাব দখল করে ফেলে এবং training অস্থির হয়ে ওঠে। তাই সমষ্টির বদলে গড়ের দিকে যাওয়া হয় — প্রতিটি node-এর অবদানকে তার degree (সংযোগসংখ্যা) দিয়ে ভাগ করে **normalization** করা হয়। GCN ব্যবহার করে symmetric normalization:

```text
Â = D̃^(-1/2) Ã D̃^(-1/2)
```

যেখানে `D̃` হলো `Ã`-এর degree matrix। সহজ ভাষায়, `i` থেকে `j`-তে যাওয়া বার্তার ওজন হয় `1 / √(degree(i) × degree(j))`। ফলে জনপ্রিয় node-এর বার্তা কিছুটা হালকা হয়, আর কম সংযুক্ত node-এর বার্তা তুলনামূলক জোর পায়।

## সংখ্যার উদাহরণ: তিনটি node

ধরা যাক তিনটি node একটি লাইনে যুক্ত: ১—২—৩, এবং প্রতিটির একটিমাত্র feature আছে: node ১-এর `2`, node ২-এর `4`, node ৩-এর `6`। Self-loop যোগ করলে প্রতিটি node নিজেকেও প্রতিবেশী হিসেবে পায়। সরলতার জন্য শুধু গড় নিলে node ২-এর নতুন মান হবে `(2 + 4 + 6) / 3 = 4`, node ১-এর হবে `(2 + 4) / 2 = 3`, আর node ৩-এর হবে `(4 + 6) / 2 = 5`। লক্ষ করুন, মানগুলো কাছাকাছি চলে এসেছে: প্রতিটি node এখন আশপাশের গড়ের দিকে সরে গেছে।

## Layer বাড়ালে: oversmoothing-এর ফাঁদ

Layer বাড়ালে দূরের তথ্য পাওয়া যায়, কিন্তু একটি সীমা আছে। প্রতিটি layer-এ node-গুলো প্রতিবেশীদের গড়ের দিকে সরে, তাই অনেক layer পরে সব node-এর representation প্রায় একই রকম হয়ে যায় — একে বলে **oversmoothing**। তখন node-গুলোকে আলাদা করে চেনাই কঠিন হয়ে পড়ে এবং accuracy কমতে থাকে। এ কারণেই বাস্তবে বেশিরভাগ GCN মাত্র দুই বা তিনটি layer ব্যবহার করে। আরও গভীর model দরকার হলে residual connection, normalization layer বা jumping knowledge-এর মতো কৌশল লাগে, যাতে আগের layer-এর স্বতন্ত্র তথ্য হারিয়ে না যায়।

## Node classification: সবচেয়ে পরিচিত কাজ

GCN-এর সবচেয়ে বিখ্যাত ব্যবহার **node classification**: কিছু node-এর label জানা আছে, বাকিগুলোর label অনুমান করতে হবে। যেমন citation network-এ কিছু গবেষণাপত্রের বিষয় জানা থাকলে বাকিগুলোর বিষয় বের করা। এখানে প্রায়ই **semi-supervised** পদ্ধতি চলে — label জানা node খুব কম হলেও পুরো graph-এর গঠন ও সব node-এর feature training-এ ব্যবহৃত হয়, কারণ message passing-এর মাধ্যমে label-এর ইঙ্গিত প্রতিবেশীদের কাছে ছড়িয়ে যায়। শেষ layer-এর output-এ softmax বসালে প্রতিটি node-এর জন্য প্রতিটি class-এর probability পাওয়া যায়।

## PyTorch Geometric-এ ছোট GCN

```python
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

# x: (num_nodes, in_dim), edge_index: (2, num_edges)
model = GCN(in_dim=16, hidden_dim=32, num_classes=4)
```

এখানে `GCNConv` নিজেই self-loop ও normalization সামলে নেয়, তাই আমাদের শুধু feature matrix `x` আর edge-এর তালিকা `edge_index` দিলেই চলে। লক্ষ করুন layer মাত্র দুটি — oversmoothing এড়াতে এটাই স্বাভাবিক পছন্দ। Training-এর সময় loss হিসাব হয় শুধু label জানা node-গুলোর ওপর, কিন্তু gradient পুরো graph জুড়ে ছড়ায়।

## কোথায় কাজে লাগে?

GCN ও তার উত্তরসূরিরা নানা ক্ষেত্রে ব্যবহৃত হয়। **Recommendation system**-এ ব্যবহারকারী ও পণ্যকে node ধরে তাদের সম্পর্ক থেকে পছন্দ অনুমান করা হয়। **Drug discovery**-তে অণুকে graph ধরে — পরমাণু node, বন্ধন edge — নতুন ওষুধের ধর্ম অনুমান করা হয়। **Traffic forecasting**-এ রাস্তার sensor-গুলো node, আর যানজটের ছড়িয়ে পড়া message passing দিয়ে ধরা যায়।

## সীমাবদ্ধতা

GCN-এর কিছু স্পষ্ট সীমা আছে। প্রথমত, এটি মূলত **transductive**: training-এর সময় পুরো graph দেখা লাগে, তাই একেবারে নতুন node এলে অনেক সময় আবার train করতে হয়। দ্বিতীয়ত, সব প্রতিবেশীকে প্রায় সমান গুরুত্ব দেওয়া হয়; কোন প্রতিবেশী বেশি প্রাসঙ্গিক তা শেখার ক্ষমতা মূল GCN-এ নেই — এই ঘাটতি পূরণ করতেই পরে Graph Attention Network (GAT) এসেছে। তৃতীয়ত, বড় graph-এ পুরো adjacency matrix নিয়ে হিসাব ব্যয়বহুল, তাই sampling-ভিত্তিক পদ্ধতি লাগে। চতুর্থত, প্রতিবেশীরা ভিন্ন class-এর হলে (heterophily) গড় করা উল্টো ক্ষতি করতে পারে।

## সাধারণ ভুল

- **Self-loop ও normalization বাদ দেওয়া**, ফলে নিজের feature হারানো ও অস্থির training।
- ভালো ফলের আশায় **অনেক বেশি layer** বসানো, অথচ oversmoothing-এ সব representation এক হয়ে যাওয়া।
- Edge-এর **দিক (direction) উপেক্ষা করা** — citation-এ "কে কাকে cite করেছে" গুরুত্বপূর্ণ হতে পারে।
- Train ও test node-এর মধ্যে তথ্য ফাঁস হওয়া (**data leakage**) খেয়াল না করা, বিশেষ করে feature তৈরির সময়।
- Graph-এর গঠন কাজে লাগে কিনা যাচাই না করে GCN বসানো; কখনো কখনো শুধু feature-ভিত্তিক সাধারণ model-ই যথেষ্ট ভালো করে।

## সারসংক্ষেপ

Graph Convolutional Network graph-এর গঠনকে সরাসরি শেখার প্রক্রিয়ায় ঢুকিয়ে দেয়: প্রতিটি layer-এ node-রা প্রতিবেশীদের feature সংগ্রহ করে, self-loop নিজের তথ্য ধরে রাখে, normalization বেশি সংযুক্ত node-এর আধিপত্য কমায়, আর দুই-তিন layer-এর মধ্যেই দূরের প্রসঙ্গ পৌঁছে যায়। এর শক্তি সম্পর্ক-নির্ভর data-তে, আর দুর্বলতা oversmoothing, নতুন node সামলানো এবং সব প্রতিবেশীকে সমান ধরা। এই ভিত্তির ওপর দাঁড়িয়েই পরে attention, sampling ও আরও গভীর architecture এসেছে — তাই GCN বোঝা মানেই আধুনিক graph neural network-এর দরজা খোলা।

## প্রায়শই জিজ্ঞাসিত প্রশ্ন (FAQ)

**GCN আর CNN-এর মধ্যে পার্থক্য কী?**
CNN নিয়মিত grid-এ নির্দিষ্ট আকারের filter চালায়; GCN অনিয়মিত graph-এ edge ধরে প্রতিবেশীদের তথ্য মেশায়, যেখানে প্রতিবেশীর সংখ্যা node ভেদে বদলায়।

**কয়টি layer ব্যবহার করা উচিত?**
সাধারণত দুই বা তিনটি। এর বেশি হলে oversmoothing-এর ঝুঁকি বাড়ে, যদি না residual connection-এর মতো ব্যবস্থা থাকে।

**Label খুব কম থাকলেও কি GCN চলবে?**
হ্যাঁ, node classification-এ semi-supervised পদ্ধতিতে অল্প label দিয়েই ভালো ফল পাওয়া যায়, কারণ graph-এর গঠন তথ্য ছড়িয়ে দেয়।

## সম্পর্কিত লেখা

- এই ব্লগে সম্পর্কিত: weight optimise করা নিয়ে [gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html) এবং সৎ মূল্যায়ন নিয়ে [cross-validation](/bn/posts/cross-validation-and-gridsearch.html)।

## তথ্যসূত্র

- Thomas N. Kipf ও Max Welling, "Semi-Supervised Classification with Graph Convolutional Networks", ICLR 2017 — [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)।
- Petar Veličković ও অন্যান্য, "Graph Attention Networks", ICLR 2018 — [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)।

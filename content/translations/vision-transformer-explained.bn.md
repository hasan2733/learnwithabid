---
title: "Vision Transformer ব্যাখ্যা: ছবি যখন patch-এর sequence"
excerpt: "Vision Transformer ছবিকে patch-এ কেটে প্রতিটিকে token বানায়, তারপর self-attention দিয়ে ছবির প্রতিটি অংশের সঙ্গে বাকি অংশের সম্পর্ক শেখে।"
category: "Computer Vision"
series: "Computer Vision"
badge: "Computer Vision"
---
Convolutional neural network বা CNN ছবি পড়ে ছোট ছোট filter দিয়ে। Filter-গুলো পাশাপাশি থাকা pixel-এর ওপর দিয়ে সরে যায়, প্রথম layer-গুলো edge আর texture খুঁজে পায়, আর অনেক গভীরে গিয়ে সেই ছোট ছোট সূত্র মিলে object তৈরি হয়। **Vision Transformer (ViT)** প্রায় উল্টো পথে হাঁটে। এটি ছবিকে সমান মাপের patch-এর grid-এ কেটে ফেলে, প্রতিটি patch-কে বাক্যের শব্দের মতো একটি token হিসেবে ধরে, এবং Transformer encoder দিয়ে প্রথম layer থেকেই প্রতিটি patch-কে বাকি সব patch-এর সঙ্গে তুলনা করে। এই একটি নকশাগত সিদ্ধান্ত থেকেই ViT-এর শক্তি এবং তার বিপুল data-র চাহিদা — দুটোই বোঝা যায়।

## ভাষার ধারণা ছবিতে কেন?

Transformer তৈরি হয়েছিল sequence নিয়ে কাজ করার জন্য, যেখানে self-attention প্রতিটি token-কে শুধু প্রতিবেশীর কাছ থেকে নয়, পুরো sequence থেকে তথ্য সংগ্রহ করতে দেয়। ছবি স্বভাবত sequence নয়, কিন্তু তাকে sequence বানানো যায়। একটি ছবিকে নির্দিষ্ট মাপের বর্গক্ষেত্রে ভাগ করলে সেই টুকরোগুলোকে বাঁ থেকে ডানে ও ওপর থেকে নিচে সাজানো যায়, প্রতিটিকে vector-এ রূপান্তর করা যায়, এবং text-এর জন্য সফল encoder দিয়েই চালানো যায়।

এখানে মূল বিনিময়টি হলো built-in ধারণা বা **inductive bias**। CNN শুরু থেকেই কিছু কার্যকর অনুমান নিয়ে আসে: কাছাকাছি pixel পরস্পর সম্পর্কিত, একই pattern ছবির যেকোনো জায়গায় থাকতে পারে, এবং feature ধাপে ধাপে edge থেকে object-এর দিকে গড়ে ওঠে। এই অনুমানগুলো CNN-কে কম data-তেও কার্যকর করে। ViT প্রায় শুধু এটুকুই ধরে নেয় যে ছবিকে patch-এর দ্বিমাত্রিক grid-এ কাটা যায়। কোন patch কার প্রতিবেশী, চোখ কেন নাকের ওপরে থাকে, পুনরাবৃত্ত texture কেন অর্থবহ — এসব তাকে *শিখতে* হয়। ছোট dataset-এ এই স্বাধীনতা বোঝা হয়ে দাঁড়ায়। বিশাল dataset-এ সেটাই শক্তি, কারণ model মানুষের বানানো নির্দিষ্ট ধারণায় আটকে থাকে না।

## ধাপ ১: ছবিকে patch-এ কাটা

ধরা যাক ছবির height `H`, width `W`, colour channel তিনটি, এবং প্রতিটি বর্গ patch-এর বাহু `P`। তাহলে patch-এর সংখ্যা:

```text
N = (H × W) / P²
```

প্রতিটি patch-এ থাকে `P × P × 3`টি সংখ্যা। সেটিকে flatten করে একটি vector বানিয়ে একটি shared linear projection-এর মধ্য দিয়ে পাঠানো হয়। এই projection-এর নাম **patch embedding**, আর এটি patch-কে Transformer-এর কাজের প্রস্থ `D`-তে রূপান্তর করে। বাস্তবে এটি প্রায়ই এমন convolution দিয়ে করা হয় যার kernel size ও stride দুটোই `P`; ফলে patch কাটা আর embedding তৈরি একসঙ্গেই হয়ে যায়।

### হাতে-কলমে উদাহরণ: ViT-B/16-এর shape

`224 × 224 × 3` মাপের ছবি আর `16 × 16` patch নেওয়া যাক। প্রতি দিকে `224 / 16 = 14`টি patch পাওয়া যায়, তাই মোট `N = 14 × 14 = 196`টি patch। একটি flattened patch-এ থাকে `16 × 16 × 3 = 768`টি মান। Base configuration-এ embedding-এর প্রস্থও `D = 768`, ফলে patch embedding-গুলো মিলে হয় `196 × 768` matrix: ১৯৬টি token, প্রতিটির বর্ণনায় ৭৬৮টি শেখা feature।

Patch-এর মাপ 32 করলে token কমে দাঁড়ায় ৪৯টিতে। হিসাব সস্তা হয়, কিন্তু প্রতিটি token এখন বড় এলাকার সারসংক্ষেপ, তাই attention শুরু হওয়ার আগেই সূক্ষ্ম detail হারিয়ে যেতে পারে। অর্থাৎ patch size শুধু একটি সংখ্যা নয়; এটি resolution আর খরচের মধ্যে ভারসাম্যের নিয়ন্ত্রক।

{{sim:vit}}

ওপরের simulation-এ patch size বদলে দেখুন: encoder-কে কতগুলো token তুলনা করতে হচ্ছে, আর প্রতিটি token-এর ভেতরে কতটা detail টিকে থাকছে।

## ধাপ ২: class token ও অবস্থানের তথ্য

শুধু attention জানলে patch কোথা থেকে এসেছে তা বোঝা যায় না। Patch-গুলোর ক্রম এলোমেলো করে দিলেও তুলনার সেট একই থাকবে, অথচ ছবির ক্ষেত্রে তা ভুল: গাড়ির নিচে থাকা চাকা আর আকাশে ভাসা চাকার অর্থ এক নয়। তাই ViT প্রতিটি token-এর সঙ্গে একটি শেখা **positional embedding** যোগ করে — grid-এর প্রতিটি অবস্থানের জন্য একটি করে vector। এতে model শিখতে পারে কোন অবস্থানগুলো প্রতিবেশী, classification-এর জন্য মাঝখান কেন প্রায়ই গুরুত্বপূর্ণ, ইত্যাদি।

Sequence-এর একেবারে শুরুতে বসে আরও একটি শেখা vector: **class token** বা `[CLS]` token। এর সঙ্গে কোনো pixel-এর সরাসরি সম্পর্ক নেই। Encoder-এর layer-গুলোতে এটি সব patch token-এর দিকে attention দেয় এবং ধীরে ধীরে পুরো ছবির সারসংক্ষেপ সংগ্রহ করে। শেষে শুধু এই token-টিকেই ছোট classification head-এ পাঠানো হয় — সাধারণত layer normalisation, linear layer ও softmax — যেখান থেকে প্রতিটি class-এর probability বের হয়।

আমাদের উদাহরণে token এখন `196 + 1 = 197`টি, তাই encoder-এর input shape `197 × 768`, এবং positional embedding table-এও ১৯৭টি row থাকতে হবে। এই `+1` ভুলে যাওয়া নতুনদের খুব পরিচিত shape bug।

![Vision Transformer-এর আর্কিটেকচার: প্যাচ এমবেডিং, পজিশনাল এমবেডিং, মাল্টি-হেড অ্যাটেনশন, নর্ম ও MLP ব্লকসহ Transformer এনকোডার](/assets/images/vision-transformer-explained-diagram.webp)

*Figure: Inside the encoder: multi-head attention lets every patch look at every other patch. Source: Image: Aston Zhang, Zachary C. Lipton, Mu Li and Alexander J. Smola (Dive into Deep Learning), CC BY-SA 4.0, via Wikimedia Commons (resized).*

## ধাপ ৩: self-attention-এ patch-দের কথোপকথন

প্রতিটি encoder block-এর ভেতরে প্রতিটি token শেখা projection দিয়ে তিনটি vector তৈরি করে: **query** `Q` (আমি কী খুঁজছি?), **key** `K` (আমার কাছে কী আছে?) এবং **value** `V` (নির্বাচিত হলে আমি কোন তথ্য পাঠাব?)। Attention query-র সঙ্গে key-গুলোর তুলনা করে, softmax দিয়ে score-কে weight-এ বদলায়, তারপর value-গুলোর weighted মিশ্রণ ফেরত দেয়:

```text
Attention(Q, K, V) = softmax(QKᵀ / √dₖ) V
```

`√dₖ` দিয়ে ভাগ করা হয় যাতে dot product অতিরিক্ত বড় হয়ে softmax প্রায় একটিমাত্র উত্তরে আটকে না যায় এবং gradient ছোট হয়ে না পড়ে। ছোট একটি সংখ্যার উদাহরণে বিষয়টি পরিষ্কার হয়। ধরা যাক একটি patch অন্য দুটি patch-এর জন্য score পেল `[2, 0]`। Softmax এগুলোকে প্রায় `[0.88, 0.12]` weight-এ বদলে দেয়, কারণ `e² / (e² + e⁰) ≈ 0.88`। ওই patch দুটির value যদি হয় `10` ও `0`, তাহলে ফলাফল `0.88 × 10 + 0.12 × 0 = 8.8`। আসল model-এ value একক সংখ্যা নয়, vector; কিন্তু যুক্তি একই — প্রাসঙ্গিক patch জোরালোভাবে অবদান রাখে, অপ্রাসঙ্গিক patch মিলিয়ে যায়।

**Multi-head attention** এমন কয়েকটি তুলনা সমান্তরালে চালায়, প্রতিটির নিজস্ব projection থাকে। একটি head দূরবর্তী আকৃতি দেখতে পারে, আরেকটি রঙের মিল, আরেকটি পুনরাবৃত্ত texture। সব head-এর output জোড়া দিয়ে আবার `D` প্রস্থে project করা হয়। এরপর প্রতিটি token আলাদাভাবে feed-forward network বা MLP-র মধ্য দিয়ে যায়, যেখানে GELU activation থাকে। দুটি অংশের চারপাশেই residual connection থাকে এবং স্থিতিশীল training-এর জন্য layer normalisation ব্যবহৃত হয়।

এমন বারোটি block পরপর বসালে patch-এর representation বারবার পরিশোধিত হয়: প্রথম দিকের layer স্থানীয় texture গুছিয়ে নিতে পারে, পরের layer পুরো object ও দৃশ্যের বিন্যাস নিয়ে ভাবতে পারে। প্রতিটি token প্রথম থেকেই সব token-এর দিকে তাকাতে পারে বলে global context প্রথম layer থেকেই পাওয়া যায়। CNN-তে receptive field ধীরে ধীরে বড় হয়; এখানে তা নয়।

তবে এই global নাগালের দাম আছে। Attention সব token-জোড়া তুলনা করে, তাই খরচ মোটামুটি `N²` হারে বাড়ে। Patch-এর মাপ অর্ধেক করলে token চার গুণ হয় এবং attention-জোড়া প্রায় ষোলো গুণ বেড়ে যায়। তাই high-resolution ViT-তে সতর্ক engineering লাগে, আর ছোট patch মানেই সবসময় ভালো নয়।

## PyTorch-এ ছোট patch embedding

```python
import torch
from torch import nn

class PatchEmbed(nn.Module):
    def __init__(self, patch=16, dim=768):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x):                 # x: (B, 3, 224, 224)
        x = self.proj(x)                  # (B, 768, 14, 14)
        return x.flatten(2).transpose(1, 2)  # (B, 196, 768)

tokens = PatchEmbed()(torch.randn(2, 3, 224, 224))
assert tokens.shape == (2, 196, 768)
```

এই assertion সাজসজ্জা নয়। নতুনদের বেশিরভাগ ViT bug-ই shape bug, আর embedding-এর ঠিক পরেই token সংখ্যা ও প্রস্থ যাচাই করলে সেগুলো encoder-এর গভীরে গিয়ে বিভ্রান্তিকর error হওয়ার আগেই ধরা পড়ে। পূর্ণ model-এ এরপর learnable class token যোগ হয়, positional embedding মেশে, `nn.TransformerEncoder` চলে, এবং শূন্য নম্বর token থেকে classification হয়।

## Training, fine-tuning ও resolution বদল

ViT সাধারণত বড় image collection-এ pre-train করে তারপর নতুন classification head দিয়ে নির্দিষ্ট কাজে fine-tune করা হয়। Fine-tuning-এ প্রায়ই pre-training-এর চেয়ে বড় input resolution ব্যবহার করা হয়, ফলে patch বেড়ে যায়। যেমন patch size 16 রেখে `224 × 224` থেকে `384 × 384`-এ গেলে grid `14 × 14` থেকে `24 × 24` হয়ে যায়। তখন শেখা positional embedding নতুন grid-এর সঙ্গে মেলে না। সমাধান হলো সেগুলোকে আবার দ্বিমাত্রিক আকারে সাজিয়ে bilinear interpolation দিয়ে resize করা, আর class token-এর position আলাদা রাখা। এই ধাপ বাদ দিলে হয় model crash করবে, নয়তো স্থানিক তথ্য নীরবে এলোমেলো হয়ে যাবে।

কোনটি আগে বেছে নেওয়া উচিত — ViT না CNN — তা অনেকটাই data-র পরিমাণের ওপর নির্ভর করে। প্রায় দশ লাখ ছবিতে ভালোভাবে tune করা CNN সাধারণত এগিয়ে থাকে, কারণ তার built-in অনুমান data-র ঘাটতি পূরণ করে। Pre-training data কোটি কোটি ছবিতে পৌঁছালে ViT ধরে ফেলে এবং এগিয়েও যেতে পারে, কারণ attention নির্দিষ্ট local filter-এর চেয়ে সমৃদ্ধ সম্পর্ক শিখতে পারে। শক্তিশালী augmentation, regularisation ও distillation ছোট data-র ব্যবধান অনেক কমিয়েছে, তবু মূল শিক্ষা একই: কম অনুমান মানে বেশি প্রমাণের প্রয়োজন।

## সাধারণ ভুল

- **ছোট dataset-এ scratch থেকে training** করে সিদ্ধান্ত নেওয়া যে vision-এ Transformer কাজ করে না। Pre-trained model ব্যবহার করুন, distillation বা hybrid model দেখুন, অথবা CNN বেছে নিন।
- Positional embedding-এর মাপ ঠিক করার সময় **class token ভুলে যাওয়া**, ফলে off-by-one shape error।
- Detail-এর আশায় **অতিরিক্ত ছোট patch** বেছে নেওয়া, কিন্তু quadratic attention খরচ ও memory-র হিসাব না করা।
- Positional embedding interpolate না করে **input resolution বদলে ফেলা**, অথবা class token-এর row-কেও patch grid-এর সঙ্গে interpolate করা।
- **Attention map-কে যুক্তির প্রমাণ** ধরে নেওয়া। এটি দেখায় তথ্য কোথা দিয়ে গেছে, সিদ্ধান্তের নিশ্চিত ব্যাখ্যা নয়।
- Pre-training ও fine-tuning-এর মধ্যে **preprocessing-এর অমিল** — আলাদা normalisation বা channel order নীরবে accuracy কমিয়ে দেয়।

## সারসংক্ষেপ

Vision Transformer ছবিকে sequence-এ বদলে দেয়: patch-এ কাটে, প্রতিটি patch embed করে, অবস্থানের তথ্য ও class token যোগ করে, স্তরে স্তরে self-attention দিয়ে global তথ্য বিনিময় করে, এবং class token থেকে classification করে। এর দুর্বলতা ও শক্তি একই বৈশিষ্ট্য থেকে আসে — ছবির গঠন সম্পর্কে খুব কম কিছুই hard-code করা। Data কম থাকলে CNN-এর অনুমান সাহায্য করে; data ও compute প্রচুর থাকলে ViT নিজের visual ব্যাকরণ শিখে চমৎকারভাবে scale করে। একই token-ভিত্তিক নকশা detection, segmentation, video এবং image–text model-এও স্বাভাবিকভাবে বিস্তৃত হয়।

![Vision Transformer-এর প্রি-ট্রেনিং ডায়াগ্রাম: ছবির প্যাচ থেকে ক্রস-এনট্রপি লস পর্যন্ত](/assets/images/vision-transformer-pipeline.svg)

*Figure: Pre-training a ViT end to end, with annotations. Source: Original diagram for LearnWithAbid.*

## আরও পড়ুন

- [An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — মূল ViT paper।
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — ViT যে Transformer architecture ধার করেছে।
- [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877) — ছোট dataset-এ distillation কীভাবে সাহায্য করে।
- এই ব্লগে সম্পর্কিত: weight optimise করা নিয়ে [gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html) এবং সৎ মূল্যায়ন নিয়ে [cross-validation](/bn/posts/cross-validation-and-gridsearch.html)।

## সাধারণ ভুল

- **ছোট dataset-এ scratch থেকে training** করে সিদ্ধান্ত নেওয়া যে vision-এ Transformer কাজ করে না। Pre-trained model ব্যবহার করুন, distillation বা hybrid model দেখুন, অথবা CNN বেছে নিন।
- Positional embedding-এর মাপ ঠিক করার সময় **class token ভুলে যাওয়া**, ফলে off-by-one shape error।
- Detail-এর আশায় **অতিরিক্ত ছোট patch** বেছে নেওয়া, কিন্তু quadratic attention খরচ ও memory-র হিসাব না করা।
- Positional embedding interpolate না করে **input resolution বদলে ফেলা**, অথবা class token-এর row-কেও patch grid-এর সঙ্গে interpolate করা।
- **Attention map-কে যুক্তির প্রমাণ** ধরে নেওয়া। এটি দেখায় তথ্য কোথা দিয়ে গেছে, সিদ্ধান্তের নিশ্চিত ব্যাখ্যা নয়।
- Pre-training ও fine-tuning-এর মধ্যে **preprocessing-এর অমিল** — আলাদা normalisation বা channel order নীরবে accuracy কমিয়ে দেয়।

## সারসংক্ষেপ

Vision Transformer ছবিকে sequence-এ বদলে দেয়: patch-এ কাটে, প্রতিটি patch embed করে, অবস্থানের তথ্য ও class token যোগ করে, স্তরে স্তরে self-attention দিয়ে global তথ্য বিনিময় করে, এবং class token থেকে classification করে। এর দুর্বলতা ও শক্তি একই বৈশিষ্ট্য থেকে আসে — ছবির গঠন সম্পর্কে খুব কম কিছুই hard-code করা। Data কম থাকলে CNN-এর অনুমান সাহায্য করে; data ও compute প্রচুর থাকলে ViT নিজের visual ব্যাকরণ শিখে চমৎকারভাবে scale করে। একই token-ভিত্তিক নকশা detection, segmentation, video এবং image–text model-এও স্বাভাবিকভাবে বিস্তৃত হয়।

![Vision Transformer-এর প্রি-ট্রেনিং ডায়াগ্রাম: ছবির প্যাচ থেকে ক্রস-এনট্রপি লস পর্যন্ত](/assets/images/vision-transformer-pipeline.svg)

*Figure: Pre-training a ViT end to end, with annotations. Source: Original diagram for LearnWithAbid.*

## আরও পড়ুন

- [An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) — মূল ViT paper।
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — ViT যে Transformer architecture ধার করেছে।
- [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877) — ছোট dataset-এ distillation কীভাবে সাহায্য করে।
- এই ব্লগে সম্পর্কিত: weight optimise করা নিয়ে [gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html) এবং সৎ মূল্যায়ন নিয়ে [cross-validation](/bn/posts/cross-validation-and-gridsearch.html)।

## সাধারণ জিজ্ঞাসা (FAQ)

### কনভোলিউশন ছাড়া Vision Transformer ছবি দেখে কীভাবে?
এটি ছবিকে নির্দিষ্ট আকারের প্যাচে (সাধারণত 16×16 পিক্সেল) কাটে, প্রতিটি প্যাচকে ভেক্টরে রূপ দেয়, পজিশন এমবেডিং যোগ করে, তারপর সেলফ-অ্যাটেনশন দিয়ে প্রতিটি প্যাচকে অন্য সব প্যাচের সঙ্গে তুলনা করে। গ্লোবাল কনটেক্সট আসে অ্যাটেনশন থেকে, স্তূপীকৃত লোকাল ফিল্টার থেকে নয়।

### ViT-এর এত বেশি ট্রেইনিং ডেটা লাগে কেন?
কনভোলিউশনে লোকালিটি আগে থেকেই তৈরি থাকে; ViT-কে ডেটা থেকে শিখতে হয় যে কাছের প্যাচগুলো গুরুত্বপূর্ণ। ছোট ডেটাসেটে এটি CNN-এর চেয়ে খারাপ করে, কিন্তু বড় আকারের প্রিট্রেইনিংয়ে সমান বা ভালো ফল দেয়।

### ক্লাস টোকেনের কাজ কী?
এটি প্যাচ সিকোয়েন্সের শুরুতে যোগ করা একটি শেখার যোগ্য অতিরিক্ত টোকেন। ট্রান্সফরমার লেয়ারগুলোর পর এর চূড়ান্ত ভেক্টর পুরো ছবির সারসংক্ষেপ ধরে এবং ক্লাসিফিকেশন হেডে যায়।

### ViT নাকি CNN — কোনটি বেছে নেব?
ছোট ডেটাসেট ও এজ ডিভাইসে CNN নিরাপদ। বড় প্রিট্রেইনিং থাকলে, গ্লোবাল কনটেক্সট গুরুত্বপূর্ণ হলে এবং ছবি ও টেক্সটে একই আর্কিটেকচার চাইলে ViT এগিয়ে।

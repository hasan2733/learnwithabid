---
title: "Latent Diffusion ব্যাখ্যা: সংকুচিত space-এ ছবি তৈরি"
excerpt: "Latent diffusion ব্যয়বহুল denoising প্রক্রিয়াটি লক্ষ লক্ষ pixel থেকে ছোট সংকুচিত representation-এ নিয়ে যায়, তারপর ফলাফল decode করে ছবি বানায়।"
category: "Generative AI"
series: "Generative AI"
badge: "Generative AI"
---
Diffusion model ছবি তৈরি শেখে ধ্বংসকে উল্টে দিয়ে। Training-এর সময় আসল ছবিতে ধীরে ধীরে Gaussian noise মেশানো হয়, যতক্ষণ না চেনার মতো কিছুই অবশিষ্ট থাকে; model শেখে সেই ধ্বংসকে ছোট ছোট ধাপে উল্টে দিতে। Generation শুরু হয় বিশুদ্ধ noise থেকে, তারপর বারবার denoising করে ছবি ফুটে ওঠে। ধারণাটি চমৎকারভাবে কাজ করে — কিন্তু সরাসরি pixel-এর ওপর করলে তা ব্যয়বহুল, কারণ কয়েক ডজন ধাপের প্রতিটিতেই পুরো resolution-এর ছবি process করতে হয়। **Latent diffusion** একই ধারণা রেখে কাজের জায়গা বদলে দেয়: ছবির ছোট, সংকুচিত representation-এর ভেতরে denoising করা হয়, আর একেবারে শেষে একবারই pixel-এ ফিরে যাওয়া হয়। বহুল ব্যবহৃত text-to-image system-গুলোর পেছনে এই নকশাই রয়েছে।

## সংকোচনের কৌশল: আগে autoencoder

Latent diffusion-এ দুটি শেখা অংশ থাকে, যেগুলো ধাপে ধাপে train করা হয়। প্রথমটি **autoencoder**, সাধারণত variational autoencoder বা VAE, যার একটি encoder ও একটি decoder আছে। Encoder ছবি `x`-কে সংক্ষিপ্ত **latent** tensor `z`-তে রূপান্তর করে; decoder `z` থেকে আবার এমন ছবি বানায় যা `x`-এর যতটা সম্ভব কাছাকাছি:

```text
z = Encoder(x)        x̂ = Decoder(z)
```

Autoencoder এমনভাবে train করা হয় যাতে perceptually গুরুত্বপূর্ণ গঠন — আকৃতি, রঙ, বিন্যাস, texture — সংকোচনের পরেও টিকে থাকে, আর চোখে ধরা পড়ে না এমন pixel-স্তরের detail বাদ যায়। এই শ্রমবিভাজনই মূল কথা। Diffusion model-কে pixel space-এর ক্ষুদ্র high-frequency noise নিয়ে ক্ষমতা খরচ করতে হয় না; সে এমন representation-এ কাজ করে যেখানে যা অবশিষ্ট থাকে তার বেশিরভাগই অর্থবহ।

### হাতে-কলমে উদাহরণ: latent কতটা ছোট?

`512 × 512` মাপের রঙিন ছবিতে সংখ্যা থাকে `512 × 512 × 3 = 786,432`টি। প্রচলিত latent-diffusion autoencoder প্রতি spatial দিকে 8 গুণ downsample করে এবং 4টি latent channel ব্যবহার করে, ফলে latent হয় `64 × 64 × 4 = 16,384`টি সংখ্যা। অর্থাৎ **48 গুণ কম মান**, আর denoising network-কে যে spatial grid process করতে হয় তা 262,144 অবস্থান থেকে কমে 4,096-এ নেমে আসে — 64 গুণ কম। Denoising network প্রতিটি sampling ধাপে চলে বলে এই সংকোচনই সাধারণ hardware-এ generation-কে বাস্তবসম্মত করে তোলে।

তবে এর একটি মূল্য আছে: fidelity-র একটি ঊর্ধ্বসীমা তৈরি হয়। Decoder যা পুনর্গঠন করতে পারে না — খুব ছোট লেখা, সূক্ষ্ম পুনরাবৃত্ত pattern, মুখের হুবহু detail — diffusion model যত ভালোই হোক, generated output-এ তা নিখুঁতভাবে আসতে পারে না।

{{sim:diffusion}}

ওপরের simulation-এ latent grid-এ noise ঢোকানো ও বের করা ধাপে ধাপে দেখুন, এবং লক্ষ করুন শেষ decode-এর আগে model একটিও pixel আলাদাভাবে সম্পাদনা করে না।

## Forward process: schedule অনুযায়ী noise যোগ

Diffusion training-এ পরিষ্কার latent `z₀`-কে সরাসরি সূত্র দিয়ে দূষিত করা হয়। এলোমেলোভাবে বেছে নেওয়া timestep `t`-এর জন্য noisy latent হলো আসল latent ও নতুন Gaussian noise `ε`-এর weighted মিশ্রণ:

```text
zₜ = √(ᾱₜ) · z₀ + √(1 − ᾱₜ) · ε,     ε ~ N(0, I)
```

এখানে `ᾱₜ` আসে নির্দিষ্ট **noise schedule** থেকে: ছোট `t`-তে এটি 1-এর কাছাকাছি (সামান্য দূষণ), বড় `t`-তে 0-এর কাছাকাছি (প্রায় বিশুদ্ধ noise)। এই সূত্র সরাসরি যেকোনো timestep-এ লাফ দিতে পারে বলে training-এ শত শত দূষণ-ধাপ simulate করতে হয় না — একটি `t` বেছে নেওয়া হয়, একবার মেশানো হয়, তারপর network-কে পরিষ্কার করতে বলা হয়।

ছোট একটি সংখ্যার উদাহরণ: ধরা যাক `ᾱₜ = 0.64`, কোনো একটি latent মান `z₀ = 2.0`, আর সেখানে sampled noise `ε = −0.5`। তাহলে `√0.64 = 0.8` এবং `√(1 − 0.64) = 0.6`, সুতরাং `zₜ = 0.8 × 2.0 + 0.6 × (−0.5) = 1.6 − 0.3 = 1.3`। Signal এখনো প্রাধান্য পাচ্ছে, কিন্তু noise-এর দিকে টানা হয়েছে। পরের কোনো timestep-এ `ᾱₜ = 0.04` হলে একই মান দাঁড়াত `0.2 × 2.0 + 0.98 × (−0.5) ≈ −0.09` — আসল তথ্য প্রায় মুছেই গেছে। শেখার কাজটি এই পুরো পরিসর জুড়েই চলতে হয়: হালকা noise মসৃণ করা থেকে শুরু করে এলোমেলো noise থেকে গঠন কল্পনা করা পর্যন্ত।

## Reverse process: ছবি নয়, noise অনুমান করা

Denoising network — সাধারণত attention layerসহ U-Net — input হিসেবে পায় noisy latent `zₜ`, timestep `t`, এবং text prompt-এর মতো conditioning। সরাসরি পরিষ্কার ছবি output না দিয়ে এটিকে সাধারণত যোগ করা noise-টি অনুমান করতে train করা হয়। Training objective হলো সরল squared error:

```text
Loss = ‖ ε − ε_θ(zₜ, t, condition) ‖²
```

Noise অনুমান করা গাণিতিকভাবে সুবিধাজনক: অনুমান করা noise ও schedule থেকে পরিষ্কার latent-এর ধারণা পাওয়া যায়, তারপর sampler এক ধাপ এগিয়ে সামান্য কম noisy latent `zₜ₋₁`-তে যেতে পারে। এই ধাপ বারবার চালালে — প্রায়ই ২০ থেকে ৫০ বার, দ্রুত sampler-এ আরও কম — বিশুদ্ধ Gaussian noise ধীরে ধীরে সুসংগত latent-এ পরিণত হয়, যাকে decoder শেষে pixel-এ রূপান্তর করে। প্রতিটি ধাপে শুধু সামান্য noise সরাতে হয়, যা একবারে সম্পূর্ণ ছবি বানানোর চেয়ে অনেক সহজ শেখার সমস্যা।

Timestep input-টিও গুরুত্বপূর্ণ, কারণ noise-এর মাত্রা অনুযায়ী সঠিক আচরণ বদলায়: প্রথম দিকের ধাপে সামগ্রিক বিন্যাস ঠিক হয়, শেষের ধাপে texture ও edge পরিশোধিত হয়।

![Stable Diffusion-এর আর্কিটেকচার: পিক্সেল স্পেস এনকোডার ও ডিকোডার, ডিনয়েজিং U-Netসহ ল্যাটেন্ট-স্পেস ডিফিউশন প্রক্রিয়া এবং কন্ডিশনিং ইনপুট](/assets/images/latent-diffusion-explained-diagram.webp)

*Figure: The original latent-diffusion architecture: diffusion in latent space, conditioning through cross-attention. Source: Image: Machine Vision and Learning Group, LMU Munich, MIT licence, via Wikimedia Commons (upscaled 2× from a small original, converted to WebP).*

## Conditioning: prompt যেভাবে generation চালায়

Text-to-image model-এ একটি text encoder prompt-কে embedding-এ রূপান্তর করে। U-Net-এর ভেতরে **cross-attention** latent অবস্থানগুলোকে সেই text embedding-এর দিকে query করতে দেয়, ফলে গড়ে ওঠা ছবির বিভিন্ন অঞ্চল "cat", "chair" বা "sunset"-এর মতো শব্দের সঙ্গে মিলতে পারে। একই ব্যবস্থা অন্য conditioning-ও সমর্থন করে — depth map, sketch বা অন্য ছবি — শুধু conditioning signal বদলে বা যোগ করে।

Sampling-এর সময় **classifier-free guidance** prompt-এর প্রভাব শক্তিশালী করে। Model দুবার noise অনুমান করে — একবার promptসহ, একবার খালি promptসহ — তারপর unconditional অনুমান থেকে দূরে extrapolate করে:

```text
ε_guided = ε_uncond + s · (ε_cond − ε_uncond)
```

Guidance scale `s` একটি নিয়ন্ত্রক। খুব কম হলে ছবি prompt উপেক্ষা করতে পারে; খুব বেশি হলে রঙ oversaturate হয়, contrast ভেঙে পড়ে এবং artefact দেখা দেয়, কারণ sampler latent-কে স্বাভাবিক ছবির distribution থেকে বাইরে ঠেলে দিচ্ছে। অনেক model-এর ক্ষেত্রে 5–9-এর আশপাশে শুরু করা প্রচলিত, কিন্তু সঠিক মান model ও sampler অনুযায়ী বদলায়; এটিকে প্রকৃতির ধ্রুবক না ভেবে পরীক্ষার বিষয় ভাবা উচিত।

## ছোট code: এক ধাপ forward noising

```python
import torch

def add_noise(z0, alpha_bar_t, generator=None):
    """z0: clean latent, e.g. shape (1, 4, 64, 64)."""
    eps = torch.randn(z0.shape, generator=generator)
    zt = alpha_bar_t.sqrt() * z0 + (1 - alpha_bar_t).sqrt() * eps
    return zt, eps  # the network learns to predict eps from zt

z0 = torch.randn(1, 4, 64, 64)          # stand-in for Encoder(image)
zt, eps = add_noise(z0, torch.tensor(0.64))
assert zt.shape == z0.shape == (1, 4, 64, 64)
```

সত্যি বলতে training-এর প্রাণ এটাই: একটি latent নেওয়া, একটি timestep বেছে নেওয়া, জানা noise মেশানো, এবং network-এর noise অনুমান ভুল হলে শাস্তি দেওয়া। বাকি সব — U-Net, cross-attention, guidance, scheduler — এই সরল regression সমস্যার চারপাশের যন্ত্রপাতি। Latent-এর shape লক্ষ করুন: `64 × 64` grid-এ 4টি channel, পূর্ণ resolution-এ 3টি channel নয়। Pixel-আকৃতির tensor latent model-এ ঢোকালে বা ভুল channel সংখ্যা দিয়ে decode করলে হয় সঙ্গে সঙ্গে error হবে, নয়তো আবর্জনা বের হবে।

একটি বাস্তবসম্মত বিষয় জোর দিয়ে বলা দরকার: অনেক implementation diffusion-এর আগে latent-কে নির্দিষ্ট **scaling factor** দিয়ে গুণ করে এবং decode-এর আগে ভাগ করে, যাতে latent মানের variance noise schedule-এর প্রত্যাশা অনুযায়ী থাকে। Scaling উল্টাতে ভুলে যাওয়া পরিচিত bug — sampling ঠিক থাকলেও ছবি ফ্যাকাশে বা বিকৃত হয়ে যায়।

## কেন এটি এত ভালো কাজ করে — আর কোথায় হোঁচট খায়

Latent diffusion সফল কারণ এটি দায়িত্ব ভাগ করে দেয়। Autoencoder একবার perceptual সংকোচন সামলায়; diffusion model 48 গুণ ছোট space-এ composition ও অর্থ নিয়ে ক্ষমতা খরচ করে; conditioning আসে attention দিয়ে, যা নমনীয় এবং end-to-end trainable। ফলাফল হলো pixel-space খরচের ভগ্নাংশে উচ্চমানের generation, সঙ্গে সহজ পুনর্ব্যবহার: একই latent space inpainting, image-to-image editing ও upscaling variant সমর্থন করে।

সীমাবদ্ধতাগুলোও একই নকশা থেকে আসে। Decoder সূক্ষ্ম detail-এর সীমা বেঁধে দেয়, তাই ছোট লেখা ও জটিল pattern প্রায়ই গলে যায়। Sampling সস্তা হলেও training-এর জন্য এখনো বড় image–text dataset ও যথেষ্ট compute লাগে। Sampling ধাপে ধাপে হয় বলে একটিমাত্র forward pass-এর চেয়ে latency বেশি, আর প্রতিটি অতিরিক্ত ধাপ সময়ের বিনিময়ে মান কেনে। Model আত্মবিশ্বাসী কিন্তু ভুল বিষয়বস্তুও তৈরি করতে পারে — অতিরিক্ত আঙুল, অসম্ভব object, পক্ষপাতদুষ্ট বা মুখস্থ করা ছবি — কারণ এটি সত্য নয়, সম্ভাব্যতা model করে। তাই output মূল্যায়নে কয়েকটি পছন্দের seed দেখাই যথেষ্ট নয়; prompt-এর সঙ্গে মিল, seed অনুযায়ী বৈচিত্র্য এবং ব্যর্থতার ক্ষেত্রগুলো ইচ্ছাকৃতভাবে যাচাই করা উচিত।

## সাধারণ ভুল

- Sampling খুব তাড়াতাড়ি থামিয়ে **এখনো noisy latent decode করা**, তারপর ঝাপসা ছবির জন্য decoder-কে দোষ দেওয়া।
- Decode-এর আগে **latent scaling factor ভুলে যাওয়া**, অথবা দুবার প্রয়োগ করা।
- "আরও prompt" পেতে **guidance অতিরিক্ত বাড়িয়ে দেওয়া**, ফলে oversaturated ও artefact-ভরা ছবি।
- **অমিল scheduler-এর সঙ্গে খুব কম step** ব্যবহার করা; step সংখ্যা ও scheduler একসঙ্গে বেছে নিতে হয়।
- সংকুচিত latent থেকে **pixel-নিখুঁত লেখা বা logo** আশা করা — তথ্যটি autoencoder পার হয়েই আসতে নাও পারে।
- শুধু prompt বদলে সেটিকে **পরীক্ষা বলে চালানো**; setting তুলনার সময় seed স্থির রাখুন, দৃঢ়তা বিচারের সময় seed বদলান।

## সারসংক্ষেপ

Latent diffusion ছবিকে ছোট latent tensor-এ সংকুচিত করে, text বা অন্য conditioning-এর অধীনে সেই space-এর ভেতরে schedule অনুযায়ী Gaussian noise সরাতে শেখে, এবং পরিষ্কার latent-কে আবার pixel-এ decode করে। Forward সূত্র signal ও noise-কে সরাসরি মেশায়, network noise অনুমান করতে শেখে, আর guidance sampling-কে prompt-এর দিকে চালায়। সংকোচনই পুরো পদ্ধতিটিকে সাশ্রয়ী করে — আবার সেটাই সূক্ষ্মতম detail-এর সীমা বেঁধে দেয়। এই বিনিময় বুঝলেই আধুনিক text-to-image tool-এর গতি এবং তাদের চেনা ব্যর্থতা, দুটোই ব্যাখ্যা করা যায়।

![ল্যাটেন্ট ডিফিউশনের ফ্লোচার্ট: ল্যাটেন্ট সিড ও ব্যবহারকারীর প্রম্পট টেক্সট-কন্ডিশনড ল্যাটেন্ট U-Net-এ যায়, বারবার শিডিউলার ধাপের পর ভ্যারিয়েশনাল অটোএনকোডার ডিকোডার আউটপুট ছবি তৈরি করে](/assets/images/latent-diffusion-pipeline.svg)

*Figure: The same pipeline as a flowchart, from latent seed and prompt to decoded image. Source: Original diagram for LearnWithAbid.*

## আরও পড়ুন

- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) — মূল latent diffusion paper।
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — diffusion training ও sampling-এর ভিত্তি।
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) — sampling-এর সময় ব্যবহৃত guidance পদ্ধতি।
- এই ব্লগে সম্পর্কিত: conditioning-এ পুনর্ব্যবহৃত attention ধারণা নিয়ে [Vision Transformer](/bn/posts/vision-transformer-explained.html) এবং denoising network optimise করা নিয়ে [gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html)।

## সাধারণ ভুল

- Sampling খুব তাড়াতাড়ি থামিয়ে **এখনো noisy latent decode করা**, তারপর ঝাপসা ছবির জন্য decoder-কে দোষ দেওয়া।
- Decode-এর আগে **latent scaling factor ভুলে যাওয়া**, অথবা দুবার প্রয়োগ করা।
- "আরও prompt" পেতে **guidance অতিরিক্ত বাড়িয়ে দেওয়া**, ফলে oversaturated ও artefact-ভরা ছবি।
- **অমিল scheduler-এর সঙ্গে খুব কম step** ব্যবহার করা; step সংখ্যা ও scheduler একসঙ্গে বেছে নিতে হয়।
- সংকুচিত latent থেকে **pixel-নিখুঁত লেখা বা logo** আশা করা — তথ্যটি autoencoder পার হয়েই আসতে নাও পারে।
- শুধু prompt বদলে সেটিকে **পরীক্ষা বলে চালানো**; setting তুলনার সময় seed স্থির রাখুন, দৃঢ়তা বিচারের সময় seed বদলান।

## সারসংক্ষেপ

Latent diffusion ছবিকে ছোট latent tensor-এ সংকুচিত করে, text বা অন্য conditioning-এর অধীনে সেই space-এর ভেতরে schedule অনুযায়ী Gaussian noise সরাতে শেখে, এবং পরিষ্কার latent-কে আবার pixel-এ decode করে। Forward সূত্র signal ও noise-কে সরাসরি মেশায়, network noise অনুমান করতে শেখে, আর guidance sampling-কে prompt-এর দিকে চালায়। সংকোচনই পুরো পদ্ধতিটিকে সাশ্রয়ী করে — আবার সেটাই সূক্ষ্মতম detail-এর সীমা বেঁধে দেয়। এই বিনিময় বুঝলেই আধুনিক text-to-image tool-এর গতি এবং তাদের চেনা ব্যর্থতা, দুটোই ব্যাখ্যা করা যায়।

![ল্যাটেন্ট ডিফিউশনের ফ্লোচার্ট: ল্যাটেন্ট সিড ও ব্যবহারকারীর প্রম্পট টেক্সট-কন্ডিশনড ল্যাটেন্ট U-Net-এ যায়, বারবার শিডিউলার ধাপের পর ভ্যারিয়েশনাল অটোএনকোডার ডিকোডার আউটপুট ছবি তৈরি করে](/assets/images/latent-diffusion-pipeline.svg)

*Figure: The same pipeline as a flowchart, from latent seed and prompt to decoded image. Source: Original diagram for LearnWithAbid.*

## আরও পড়ুন

- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) — মূল latent diffusion paper।
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — diffusion training ও sampling-এর ভিত্তি।
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) — sampling-এর সময় ব্যবহৃত guidance পদ্ধতি।
- এই ব্লগে সম্পর্কিত: conditioning-এ পুনর্ব্যবহৃত attention ধারণা নিয়ে [Vision Transformer](/bn/posts/vision-transformer-explained.html) এবং denoising network optimise করা নিয়ে [gradient descent](/bn/posts/gradient-descent-batch-sgd-mini-batch.html)।

## সাধারণ জিজ্ঞাসা (FAQ)

### পিক্সেল-স্পেস ডিফিউশনের চেয়ে ল্যাটেন্ট ডিফিউশন দ্রুত কেন?
ডিনয়েজিং হয় সংকুচিত ল্যাটেন্ট স্পেসে, যা সাধারণত ছবির চেয়ে প্রতিটি মাত্রায় প্রায় ৮ গুণ ছোট, তাই প্রতিটি ধাপ অনেক সস্তা। ডিকোডার শেষ ল্যাটেন্টকে মাত্র একবার পিক্সেলে রূপ দেয়।

### টেক্সট প্রম্পটের ভূমিকা কী?
টেক্সট এনকোডার প্রম্পটকে এমবেডিংয়ে রূপ দেয়, আর ডিনয়েজিং নেটওয়ার্কের ক্রস-অ্যাটেনশন প্রতিটি ধাপকে ওই বর্ণনার সঙ্গে মেলা ছবির দিকে চালিত করে। গাইড্যান্স স্কেল ঠিক করে প্রম্পট কতটা কঠোরভাবে মানা হবে।

### তৈরি হাত ও লেখা প্রায়ই ভুল হয় কেন?
মডেল পরিসংখ্যানগত প্যাটার্ন শেখে, শারীরস্থান বা বানানের নিয়ম নয়। বিরল বিন্যাস ও হুবহু অক্ষরের আকার ট্রেইনিং ডেটায় দুর্বলভাবে থাকে, তাই স্যাম্পলার দেখতে বিশ্বাসযোগ্য কিন্তু ভুল বিবরণ বানিয়ে ফেলে।

### ট্রেইনিংয়ে যোগ করা নয়েজ আর জেনারেশনের নয়েজ কি একই?
ট্রেইনিংয়ে জানা পরিমাণ নয়েজ যোগ করে মডেলকে তা অনুমান করতে শেখানো হয়। জেনারেশন শুরু হয় পুরোপুরি এলোমেলো নয়েজ থেকে এবং ধাপে ধাপে তা সরায় — তাই একই প্রম্পটে ভিন্ন সিডে ভিন্ন ছবি আসে।

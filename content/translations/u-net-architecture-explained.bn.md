---
title: "U-Net আর্কিটেকচার ব্যাখ্যা: নির্ভুল সেগমেন্টেশনের জন্য স্কিপ কানেকশন"
excerpt: "প্রথম নীতি থেকে U-Net আর্কিটেকচার ব্যাখ্যা: সংকোচন ও সম্প্রসারণ পথ, স্কিপ কানেকশন এবং কনক্যাটেনেশন কীভাবে পিক্সেল-নির্ভুল সেগমেন্টেশন ম্যাপ তৈরি করে — টেনসর শেপ ও PyTorch কোডসহ।"
badge: "কম্পিউটার ভিশন"
category: "Computer Vision"
series: "Computer Vision"
---
ছবি দেখে শুধু বলা যে এতে টিউমার আছে, আর ঠিক কোন জায়গায় আছে তা আঁকিয়ে দেখানো—দুটি কাজ এক নয়। দ্বিতীয়টির নাম segmentation: ছবির প্রতিটি pixel-কে একটি class দেওয়া হয়, যেমন background, টিউমার বা সুস্থ tissue। এই কাজের সবচেয়ে পরিচিত architecture-গুলোর একটি U-Net। নাম এসেছে আকৃতি থেকে: বাম দিকে তথ্য ধীরে ধীরে সংকুচিত হয়, মাঝখানে সবচেয়ে ছোট হয়, তারপর ডান দিকে আবার বড় হয়ে মূল ছবির আকারে ফিরে আসে—দেখতে ইংরেজি U অক্ষরের মতো।

U-Net প্রথম জনপ্রিয় হয় medical image segmentation-এ, যেখানে অল্প annotated ছবি দিয়েও নিখুঁত সীমানা দরকার ছিল। আজ এটি satellite ছবিতে রাস্তা আলাদা করা থেকে diffusion model-এ noise অনুমান পর্যন্ত নানা কাজে ব্যবহৃত হয়। এই লেখায় encoder, bottleneck, decoder ও skip connection ধাপে ধাপে বুঝব, একটি shape example দিয়ে হিসাব মেলাব, এবং loss ও সাধারণ ভুল নিয়ে আলোচনা করব।

![U-Net আর্কিটেকচারের এনকোডার, বটলনেক, ডিকোডার ও স্কিপ কানেকশন](/assets/images/u-net-diagram.webp)

*Figure: বামে encoder ছবিকে সংকুচিত করে, মাঝে bottleneck, ডানে decoder আবার বড় করে; অনুভূমিক রেখাগুলো skip connection। Source: Image: Mehrdad Yazdani, CC BY-SA 4.0, via Wikimedia Commons (resized on a white background).*

## Segmentation-এ কেন U-Net দরকার

সাধারণ classification network ছবিকে ক্রমাগত ছোট করে শেষে একটি উত্তর দেয়: “টিউমার আছে।” এতে বড় ধারণাটি ধরা পড়ে, কিন্তু কোন pixel কোথায় ছিল, সেই সূক্ষ্ম তথ্য হারিয়ে যায়। অথচ segmentation-এর output নিজেই একটি ছবি—input-এর সমান আকারের mask, যেখানে প্রতিটি pixel-এর class বলা থাকে। তাই network-কে একসঙ্গে দুটি বিপরীত কাজ করতে হয়: পুরো ছবি দেখে প্রসঙ্গ বোঝা, আবার প্রতিটি pixel-এর নিখুঁত অবস্থান মনে রাখা।

শুধু ছোট করে আবার বড় করলে সীমানা ঝাপসা হয়, কারণ হারানো খুঁটিনাটি ফিরে আসে না। U-Net সমাধান করে দুইভাবে: decoder ধাপে ধাপে আকার ফিরিয়ে আনে, আর skip connection দিয়ে encoder-এর প্রতিটি ধাপের বিস্তারিত feature map সরাসরি decoder-এর সমান আকারের ধাপে পাঠানো হয়। ফলে network প্রসঙ্গও পায়, খুঁটিনাটিও পায়। এই ভারসাম্যই U-Net-এর মূল শক্তি, এবং এ কারণে অল্প data থাকলেও এটি প্রায়ই ভালো ফল দেয়।

{{sim:u-net}}

## Encoder: Contracting Path

Encoder হলো U-এর বাম দিক। প্রতিটি ধাপে সাধারণত দুটি convolution layer থাকে, মাঝে ReLU-এর মতো activation, তারপর downsampling—সাধারণত max pooling বা strided convolution। Downsampling-এ উচ্চতা ও প্রস্থ অর্ধেক হয়, কিন্তু channel সংখ্যা দ্বিগুণ করা হয়: জায়গা কমে, তবে প্রতিটি জায়গা সম্পর্কে তথ্যের ধরন বাড়ে।

প্রথম ধাপগুলো শেখে edge, রঙের পরিবর্তন ও ছোট texture। যত গভীরে যাওয়া যায়, প্রতিটি feature তত বড় এলাকার দিকে তাকায়—receptive field বড় হয়। গভীর ধাপে network শুধু একটি দাগ দেখে না; বোঝে দাগটি কোনো অঙ্গের সীমানা নাকি কোনো বস্তুর অংশ। সহজ ভাষায়, encoder “কোথায়” প্রশ্নের বদলে ক্রমশ “কী” প্রশ্নের উত্তরে মন দেয়।

## Bottleneck: সবচেয়ে নিচের ধাপ

Encoder-এর শেষে bottleneck, U-এর সবচেয়ে ছোট অংশ। এখানে feature map-এর আকার সবচেয়ে কম, channel সবচেয়ে বেশি। পুরো ছবির সারমর্ম যেন এখানে জমা থাকে: কোন বস্তু আছে, মোটামুটি কোথায়, আশপাশের প্রসঙ্গ কী। Bottleneck গভীর হলে বড় প্রসঙ্গ ধরা যায়, তবে বেশি ছোট করলে ছোট বস্তু হারিয়েও যেতে পারে।

অনেক আধুনিক রূপে এখানে attention বা residual block যোগ করা হয়, যাতে দূরবর্তী অংশের সম্পর্ক ধরা সহজ হয়। Transformer-ভিত্তিক ধারণা বুঝতে [Vision Transformer নিয়ে আমাদের লেখাটি](/bn/posts/vision-transformer-explained.html) পড়তে পারেন। মূল U-Net-এ bottleneck সরল: কয়েকটি convolution, যারা সংকুচিত তথ্যকে অর্থবহ করে decoder-এর হাতে তুলে দেয়।

## Decoder: Expanding Path

Decoder হলো U-এর ডান দিক, expanding path। কাজ encoder-এর উল্টো: ছোট feature map ধাপে ধাপে বড় করে মূল আকারে ফিরিয়ে আনা। প্রতিটি ধাপে upsampling হয়—transposed convolution, অথবা bilinear upsampling-এর পর convolution—যাতে উচ্চতা ও প্রস্থ দ্বিগুণ হয়, আর channel সাধারণত অর্ধেক করা হয়।

কিন্তু শুধু বড় করলেই নিখুঁত mask মেলে না, কারণ bottleneck প্রসঙ্গ জানে, সীমানার খুঁটিনাটি জানে না। তাই প্রতিটি ধাপে encoder-এর সমান আকারের feature map এনে জুড়ে convolution দিয়ে মেশানো হয়। শেষে 1×1 convolution প্রতিটি pixel-এর জন্য class অনুযায়ী score দেয়: binary segmentation-এ একটি channel ও sigmoid, একাধিক class-এ প্রতিটি class-এর channel ও softmax।

## Skip Connection ও Concatenation

Skip connection U-Net-এর সবচেয়ে গুরুত্বপূর্ণ ধারণা। Encoder-এর প্রতিটি ধাপের output মাঝের ধাপ এড়িয়ে সরাসরি decoder-এর একই আকারের ধাপে যায়। Decoder তখন দুটি তথ্য পায়: নিচ থেকে গভীর প্রসঙ্গ, পাশ থেকে সূক্ষ্ম সীমানা ও texture। ফলে mask-এর ধার নিখুঁত হয়, ছোট বস্তুও হারায় না। Training-এর সময় gradient পৌঁছানোর ছোট পথও তৈরি হয়, তাই গভীর network সহজে শেখে।

একটি সূক্ষ্ম পার্থক্য মনে রাখা জরুরি। ResNet-ধাঁচের network-এ skip connection সাধারণত addition করে—দুটি feature map যোগ হয়। U-Net-এ হয় concatenation: feature map দুটি channel বরাবর পাশাপাশি জোড়া হয়। Decoder-এ 128 channel থাকলে encoder থেকে আরও 128 এলে মোট 256 channel হয়, তারপর convolution শেখে কোন তথ্য কতটা গুরুত্বপূর্ণ। তথ্য আলাদা থাকে বলে network নিজে বেছে নিতে পারে, তবে channel বাড়ায় computation ও memory-ও বাড়ে।

## Worked Example: 256×256 ছবির Shape

ধরুন input grayscale ছবি, 256×256, channel 1টি। প্রতিটি encoder ধাপে আকার অর্ধেক, channel দ্বিগুণ:

| ধাপ | আকার (H×W) | Channel |
|---|---|---|
| Input | 256×256 | 1 |
| Encoder 1 | 256×256 | 64 |
| Encoder 2 | 128×128 | 128 |
| Encoder 3 | 64×64 | 256 |
| Encoder 4 | 32×32 | 512 |
| Bottleneck | 16×16 | 1024 |
| Decoder 4 | 32×32 | 512 |
| Decoder 3 | 64×64 | 256 |
| Decoder 2 | 128×128 | 128 |
| Decoder 1 | 256×256 | 64 |
| Output mask | 256×256 | 1 বা class সংখ্যা |

লক্ষ করুন, আকার 256, 128, 64, 32 হয়ে bottleneck-এ 16, channel 64, 128, 256, 512 হয়ে 1024। Decoder উল্টো পথে ফেরে। প্রতিটি decoder ধাপে skip connection থেকে সমান আকারের encoder feature এসে concatenation হয়; যেমন Decoder 2-তে 128 channel-এর সঙ্গে আরও 128 জুড়ে সাময়িকভাবে 256 হয়, convolution তা আবার 128-এ নামায়। Shape মেলানোই বাস্তবায়নের সবচেয়ে ব্যবহারিক অংশ: আকার না মিললে concatenation সম্ভব নয়। তাই code-এ প্রতিটি ধাপের shape print করে দেখা ভালো অভ্যাস।

## Loss Function: Dice ও IoU

Pixel-wise cross-entropy ব্যবহার করা যায়, কিন্তু সমস্যা আছে। ছবির মাত্র ২ শতাংশ pixel টিউমার হলে, সব pixel-কে background বললেই ৯৮ শতাংশ accuracy মেলে, অথচ আসল কাজ হয় না। এই class imbalance সামলাতে overlap-ভিত্তিক loss ব্যবহার হয়।

Dice coefficient মাপে predicted ও আসল mask-এর মিল: overlap-এর দ্বিগুণ ভাগ দুটির মোট আকার। মান 1 মানে পুরো মিল, 0 মানে মিল নেই; Dice loss হলো 1 থেকে এই মান বাদ। IoU বা Jaccard index হলো overlap ভাগ union। উদাহরণ: আসল mask-এ 100 pixel, অনুমান 120, মিল 80 হলে Dice = 160/220 ≈ 0.73, IoU = 80/140 ≈ 0.57। দুটিই ছোট বস্তুতে সংবেদনশীল, কারণ বিশাল background হিসাব ফাঁকি দিতে পারে না। বাস্তবে প্রায়ই Dice ও cross-entropy মিশিয়ে ব্যবহার হয়, আর মূল্যায়নে accuracy-র বদলে Dice বা IoU জানানোই সৎ পদ্ধতি।

## Medical Imaging-এ ব্যবহার

U-Net-এর জন্মই medical imaging-এর প্রয়োজনে। MRI বা CT scan-এ টিউমার ও অঙ্গের সীমানা আঁকা, microscope ছবিতে cell আলাদা করা, retina-য় রক্তনালী চিহ্নিত করা—এসব কাজে এটি দীর্ঘদিনের নির্ভরযোগ্য মানদণ্ড। কারণ তিনটি: skip connection নিখুঁত সীমানা দেয়; অল্প annotated data-তেও augmentation ব্যবহার করে ভালো ফল মেলে, যা জরুরি কারণ হাতে mask আঁকা ব্যয়বহুল; আর একই ধারণা 3D volume-এর জন্য বাড়িয়ে 3D U-Net বানানো যায়।

তবে ভালো Dice score মানেই নিরাপদ চিকিৎসা-সিদ্ধান্ত নয়। ভিন্ন scanner বা ভিন্ন রোগীগোষ্ঠীতে ফল খারাপ হতে পারে, তাই আলাদা data-তে যাচাই ও বিশেষজ্ঞের তদারকি অপরিহার্য।

## Diffusion Model-এর ভেতরে U-Net

আজ U-Net-এর সবচেয়ে আলোচিত ব্যবহার diffusion model-এর ভেতরে। এখানে ছবিতে ধাপে ধাপে noise যোগ করে এলোমেলো করা হয়, তারপর network শেখে উল্টো পথে noise সরাতে। প্রতিটি ধাপে বলতে হয়, noisy ছবির কোথায় কতটা noise আছে। এই output-ও input-এর সমান আকারের ছবি—ঠিক mask-এর মতো। তাই U-Net স্বাভাবিক পছন্দ: encoder প্রসঙ্গ বোঝে, skip connection খুঁটিনাটি ধরে, decoder প্রতিটি pixel-এর noise অনুমান দেয়।

Diffusion-এর U-Net-এ বাড়তি থাকে time embedding, লেখার শর্তের জন্য cross-attention ও residual block। Latent diffusion-এ প্রক্রিয়াটি pixel-এর বদলে সংকুচিত latent space-এ ঘটে, ফলে computation কমে; বিস্তারিত [Latent Diffusion নিয়ে আমাদের লেখায়](/bn/posts/latent-diffusion-explained.html)। মূল কাঠামো কিন্তু সেই একই U আকৃতি।

## সাধারণ ভুল

প্রথম ভুল, shape না মেলানো: input-এর আকার ধাপের সংখ্যা দিয়ে ভাগযোগ্য না হলে concatenation-এ আকার মিলবে না; resize, pad বা crop করতে হয়। দ্বিতীয়, শুধু accuracy দেখা; class imbalance থাকলে Dice বা IoU ছাড়া ফল বোঝা যায় না। তৃতীয়, addition ও concatenation গুলিয়ে channel-এর হিসাব ভুল করা।

চতুর্থ, mask resize-এ bilinear interpolation ব্যবহার করা, এতে class-এর মান ভেঙে ভগ্নাংশ হয়; mask-এর জন্য nearest-neighbour উচিত। পঞ্চম, augmentation ছবিতে করে mask-এ না করা, বা উল্টোটা। ষষ্ঠ, sigmoid বা softmax দুবার প্রয়োগ করা। সবশেষে, অতিরিক্ত গভীর network বানিয়ে ছোট বস্তু হারিয়ে ফেলা; data ও বস্তুর আকার অনুযায়ী গভীরতা বেছে নিতে হয়।

## FAQ

**প্রশ্ন ১: U-Net আর সাধারণ encoder-decoder-এর পার্থক্য কী?**
Skip connection। সাধারণ encoder-decoder-এ সব তথ্য bottleneck হয়ে যায়, খুঁটিনাটি হারায়। U-Net-এ প্রতিটি ধাপের বিস্তারিত তথ্য সরাসরি decoder-এ পৌঁছায়, তাই সীমানা নিখুঁত থাকে।

**প্রশ্ন ২: Input কি সবসময় 256×256 হতেই হবে?**
না, U-Net fully convolutional বলে নানা আকার নিতে পারে। তবে চারটি downsampling থাকলে আকার 16 দিয়ে ভাগযোগ্য হওয়া সুবিধাজনক।

**প্রশ্ন ৩: অল্প data থাকলে কি কাজ করবে?**
তুলনামূলকভাবে হ্যাঁ, এটাই এর শক্তি। তবে augmentation, উপযুক্ত loss ও সতর্ক validation ছাড়া ভালো ফল আশা করা ঠিক নয়; pretrained encoder-ও ভালো বিকল্প।

## সারসংক্ষেপ

U-Net-এর ধারণা সরল কিন্তু শক্তিশালী: encoder সংকুচিত করে প্রসঙ্গ বোঝে, bottleneck সারমর্ম ধরে, decoder আকার ফিরিয়ে আনে, আর skip connection-এর concatenation হারানো খুঁটিনাটি ফিরিয়ে দেয়। তাই এটি medical segmentation থেকে diffusion model পর্যন্ত টিকে আছে। বাস্তবায়নে shape-এর হিসাব, Dice বা IoU loss, এবং mask preprocessing—এই তিন জায়গায় মনোযোগ দিলেই বেশিরভাগ সমস্যা এড়ানো যায়।

---
title: "CSS অ্যানিমেশন: ওয়েব পেজকে জীবন্ত করা"
excerpt: "JavaScript ছাড়াই আকর্ষণীয় CSS অ্যানিমেশন তৈরি করা শিখুন। পোর্টফোলিওতে ভিজ্যুয়াল আকর্ষণ যোগ করার জন্য দারুণ।"
badge: "CSS"
---
JavaScript ছাড়াই আকর্ষণীয় CSS অ্যানিমেশন তৈরি করা যায়। CSS অ্যানিমেশন এখন অনেক শক্তিশালী — যা একসময় শুধু JavaScript দিয়েই সম্ভব ছিল।

## CSS অ্যানিমেশন বোঝা

CSS অ্যানিমেশন প্রপার্টির মানের মধ্যে ট্রানজিশন অ্যানিমেট করে। এর দুটি প্রধান অংশ: **Keyframes** (অ্যানিমেশনের ধাপ) এবং **Animation properties** (কীভাবে প্রয়োগ হবে)।

## বেসিক সিনট্যাক্স

```css
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(20px); }
  to { opacity: 1; transform: translateY(0); }
}
.element { animation: fadeIn 0.6s ease-out forwards; }
```

## গুরুত্বপূর্ণ প্রপার্টি

| প্রপার্টি | বর্ণনা |
|----------|-------------|
| `animation-name` | Keyframes-এর নাম |
| `animation-duration` | অ্যানিমেশন কতক্ষণ চলবে |
| `animation-timing-function` | গতি বাড়া-কমার ধরন |
| `animation-delay` | শুরু হওয়ার আগে অপেক্ষা |
| `animation-iteration-count` | কতবার চলবে |

## নিজে দেখুন: ইজিং রেস

চারটি বল, একই duration, চারটি timing function। **Play** চাপুন: সবাই `0%` keyframe থেকে শুরু করে একসাথে `100%`-এ শেষ হয় — easing শুধু মাঝখানের গতি বদলায়। Progress slider টেনে একই মুহূর্তে কোন বল কোথায় আছে তুলনা করুন।

{{sim:css}}

![একই duration-এ linear, ease, ease-in-out ও bounce timing function-এর easing curve ডায়াগ্রাম](/assets/images/css-animations-easing.svg)

*Figure: একই duration, আলাদা easing। Curve-এর উচ্চতা মানে মানের পরিবর্তন কতটা হয়েছে; ঢাল মানে ওই মুহূর্তের গতি।*
*Source: Original diagram for LearnWithAbid.*

## ব্যবহারিক টিপস

- মসৃণ পারফরম্যান্সের জন্য `transform` ও `opacity` অ্যানিমেট করুন; layout প্রপার্টি এড়িয়ে চলুন।
- ব্যবহারকারীর পছন্দকে সম্মান করুন: `prefers-reduced-motion` মিডিয়া কুয়েরি দিয়ে অ্যানিমেশন কমিয়ে দিন।
- ছোট, অর্থবহ অ্যানিমেশন ব্যবহার করুন — প্রতিটি নড়াচড়ার একটি উদ্দেশ্য থাকা উচিত।

CSS অ্যানিমেশন দিয়ে পোর্টফোলিও ও ওয়েবসাইটকে জীবন্ত করা যায়, কোনো JavaScript লাইব্রেরি ছাড়াই।

## আরও পড়ুন

- [GitHub Pages দিয়ে শুরু করা](/bn/posts/github-pages.html) — অ্যানিমেশন করা পেজটি ফ্রিতে প্রকাশ করুন।
- [সব LearnWithAbid আর্টিকেল](/blogs.html)

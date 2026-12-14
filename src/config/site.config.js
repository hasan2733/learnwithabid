'use strict';
/**
 * Single source of truth for site identity, SEO defaults and advertising.
 *
 * ADSENSE SETUP (Allu): ads stay OFF until real IDs are added here.
 *   1. enabled: true
 *   2. publisherId: 'ca-pub-XXXXXXXXXXXXXXXX'  (from AdSense account)
 *   3. slots: paste each ad-unit slot ID, e.g. home: '1234567890'
 *   4. Add the matching line to /ads.txt (see that file).
 * Never invent IDs: empty values render no ad script and no visible box.
 */
module.exports = {
  name: 'LearnWithAbid',
  url: 'https://learnwithabid.tech',
  description: 'Machine learning, neural networks, federated learning and web development explained with code, diagrams and interactive simulations — by Abid Hasan.',
  language: 'en',
  locale: 'en_US',
  ogImage: '/assets/images/og-default.png',
  author: {
    name: 'Abid Hasan',
    url: 'https://abidhasan27.me',
    github: 'https://github.com/hasan2733',
    linkedin: 'https://www.linkedin.com/in/abidhasan720',
    avatar: 'https://avatars.githubusercontent.com/u/155909255?v=4&s=160',
    role: 'CSE undergraduate at Southeast University · ML & web developer',
    roleBn: 'সাউথইস্ট ইউনিভার্সিটির CSE শিক্ষার্থী · ML ও ওয়েব ডেভেলপার',
    bio: 'I explain machine learning, neural networks, federated learning and web development with code, diagrams and interactive simulations — the way I wish someone had explained them to me.',
    bioBn: 'আমি মেশিন লার্নিং, নিউরাল নেটওয়ার্ক, ফেডারেটেড লার্নিং আর ওয়েব ডেভেলপমেন্ট কোড, ডায়াগ্রাম ও ইন্টারঅ্যাক্টিভ সিমুলেশন দিয়ে বোঝাই — যেভাবে আমি নিজে বুঝতে চেয়েছিলাম।',
  },
  // NEWSLETTER / RSS (no spam): RSS is the default subscribe path — no
  // account, no email collected, no tracking. Email stays OFF until Allu
  // creates a provider account (e.g. Buttondown) and pastes its public
  // form action URL here; never invent one. Empty = no email form shown.
  newsletter: {
    feedUrl: 'https://learnwithabid.tech/feed.xml',
    providerFormAction: '',
  },
  ads: {
    enabled: false,
    publisherId: '',
    slots: { home: '', blogIndex: '', articleTop: '', articleInContent: '', articleBottom: '', legacyArticle: '' },
  },
};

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
  },
  ads: {
    enabled: false,
    publisherId: '',
    slots: { home: '', blogIndex: '', articleTop: '', articleInContent: '', articleBottom: '', legacyArticle: '' },
  },
};

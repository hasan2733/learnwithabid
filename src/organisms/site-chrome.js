'use strict';
const site = require('../config/site.config');
const { esc, badge, dateTime, coverSrcset } = require('../atoms/html');
const { blogCard } = require('../molecules/post-card');
/** Organisms: header, footer, article hero, related posts. */
const header = (altUrl = '', lang = 'en') => {
  // Article pages get a real crawlable language anchor (hreflang) to the
  // translated URL; pages without one keep the JS toggle button.
  const toggle = altUrl
    ? `<a class="lang-toggle" href="${esc(altUrl)}" hreflang="${lang === 'bn' ? 'en' : 'bn'}" lang="${lang === 'bn' ? 'en' : 'bn'}" data-alt-url="${esc(altUrl)}" aria-label="${lang === 'bn' ? 'Read in English' : 'বাংলায় পড়ুন'}">${lang === 'bn' ? 'English' : 'বাংলা'}</a>`
    : `<button type="button" class="lang-toggle" data-alt-url="" aria-pressed="false">বাংলা</button>`;
  return `<header><div class="nav"><a class="brand" href="/">LearnWithAbid</a>
<nav class="nav-links" aria-label="Primary"><a href="/">Home</a><a href="/blogs.html">Blog</a><a href="/#about">About</a><a href="${site.author.url}" target="_blank" rel="noopener noreferrer">Portfolio</a>${toggle}</nav></div></header>`;
};
const footer = () => `<footer class="site-footer"><div class="footer-inner">
  <div class="footer-col footer-about">
    <a class="footer-brand" href="/"><img class="brand-logo" src="/assets/icons/logo.svg" alt="" width="38" height="38"><span>LearnWithAbid</span></a>
    <p>Tech blog for developers — federated learning, AI security, privacy, blockchain, cryptography and machine learning, explained with code and experiments.</p>
  </div>
  <nav class="footer-col" aria-label="Explore"><h2>Explore</h2><ul>
    <li><a href="/">Home</a></li><li><a href="/blogs.html">All Blogs</a></li>
    <li><a href="/#about">About</a></li><li><a href="/feed.html">RSS Feed</a></li></ul></nav>
  <nav class="footer-col" aria-label="Elsewhere"><h2>Elsewhere</h2><ul>
    <li><a href="${site.author.url}" target="_blank" rel="noopener noreferrer">Portfolio</a></li>
    <li><a href="${site.author.github}" target="_blank" rel="noopener noreferrer">GitHub</a></li>
    <li><a href="https://hasan2733.github.io/artificial-intelligence" target="_blank" rel="noopener noreferrer">AI Learning Path</a></li></ul></nav>
</div><div class="footer-bottom"><span>© ${new Date().getUTCFullYear()} LearnWithAbid. Tech blog for developers.</span><span>learnwithabid.tech</span></div></footer>`;
const articleHero = p => `<div class="article-hero">${badge(p.badge)}
<h1>${esc(p.title)}</h1>
<p class="meta">By <a href="${site.author.url}" rel="author">${esc(p.author)}</a> · ${dateTime(p.date)}${p.updated && p.updated !== p.date ? ` · Updated ${dateTime(p.updated)}` : ''} · ${p.readingMinutes} min read</p>
${p.cover ? `<figure class="cover-figure"><img class="cover" src="${esc(p.cover)}"${coverSrcset(p.cover, '(max-width: 1020px) 100vw, 860px')} alt="${esc(p.coverAlt)}" width="1200" height="630" fetchpriority="high" decoding="async">${p.coverCredit ? `<figcaption class="cover-credit">${p.coverSourceUrl ? `<a href="${esc(p.coverSourceUrl)}" target="_blank" rel="noopener noreferrer">${esc(p.coverCredit)}</a>` : esc(p.coverCredit)}</figcaption>` : ''}</figure>` : ''}</div>`;
const relatedPosts = (p, posts) => {
  const rel = posts.filter(o => o.slug !== p.slug && o.tags.some(t => p.tags.includes(t)))
    .concat(posts.filter(o => o.slug !== p.slug)).filter((v, i, a) => a.indexOf(v) === i).slice(0, 3);
  if (!rel.length) return '';
  const bn = p.language === 'bn';
  return `<section class="related" aria-labelledby="related-title"><h2 id="related-title">${bn ? 'সম্পর্কিত আর্টিকেল' : 'Related articles'}</h2>
  <div class="related-grid blog-grid">${rel.map(o => blogCard(o, bn ? 'bn' : 'en')).join('')}</div>
  <p class="all-posts"><a class="all-posts-btn" href="/blogs.html">${bn ? '← সব পোস্ট' : '← All posts'}</a></p></section>`;
};
module.exports = { header, footer, articleHero, relatedPosts };

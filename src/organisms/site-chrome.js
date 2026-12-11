'use strict';
const site = require('../config/site.config');
const { esc, badge, dateTime } = require('../atoms/html');
/** Organisms: header, footer, article hero, related posts. */
const header = (altUrl = '') => `<header><div class="nav"><a class="brand" href="/"><img class="brand-logo" src="/assets/icons/logo.svg" alt="" width="38" height="38">LearnWithAbid</a>
<nav class="nav-links" aria-label="Primary"><a href="/">Home</a><a href="/blogs.html">Blog</a><a href="/#about">About</a><a href="${site.author.url}" target="_blank" rel="noopener noreferrer">Portfolio</a><button type="button" class="lang-toggle" data-alt-url="${esc(altUrl)}" aria-pressed="false">বাংলা</button></nav></div></header>`;
const footer = () => `<footer><img class="brand-logo" src="/assets/icons/logo.svg" alt="" width="30" height="30"> © ${new Date().getUTCFullYear()} LearnWithAbid · <a href="${site.author.url}" target="_blank" rel="noopener noreferrer">Portfolio</a><a href="${site.author.github}" target="_blank" rel="noopener noreferrer">GitHub</a><a href="/feed.xml">RSS</a></footer>`;
const articleHero = p => `<div class="article-hero">${badge(p.badge)}
<h1>${esc(p.title)}</h1>
<p class="meta">By <a href="${site.author.url}" rel="author">${esc(p.author)}</a> · ${dateTime(p.date)}${p.updated && p.updated !== p.date ? ` · Updated ${dateTime(p.updated)}` : ''} · ${p.readingMinutes} min read</p>
${p.cover ? `<img class="cover" src="${esc(p.cover)}" alt="${esc(p.coverAlt)}" fetchpriority="high" decoding="async">` : ''}</div>`;
const relatedPosts = (p, posts) => {
  const rel = posts.filter(o => o.slug !== p.slug && o.tags.some(t => p.tags.includes(t)))
    .concat(posts.filter(o => o.slug !== p.slug)).filter((v, i, a) => a.indexOf(v) === i).slice(0, 3);
  if (!rel.length) return '';
  const bn = p.language === 'bn';
  const card = o => `<article class="related-card">
    ${o.cover ? `<a href="${esc(o.url)}" tabindex="-1" aria-hidden="true"><img class="card-cover" src="${esc(o.cover)}" alt="${esc(o.coverAlt)}" width="1200" height="630" loading="lazy" decoding="async"></a>` : ''}
    <div class="related-body">
      <div class="related-meta"><span class="badge">${esc(o.badge)}</span>${dateTime(o.date)}</div>
      <h3><a href="${esc(o.url)}"${bn && o.titleBn ? ` data-bn="${esc(o.titleBn)}"` : ''}>${esc(bn && o.titleBn ? o.titleBn : o.title)}</a></h3>
      <p${bn && o.excerptBn ? ` data-bn="${esc(o.excerptBn)}"` : ''}>${esc(bn && o.excerptBn ? o.excerptBn : o.excerpt)}</p>
      <a class="related-read" href="${esc(o.url)}">${bn ? 'আর্টিকেল পড়ুন →' : 'Read article →'}</a>
    </div></article>`;
  return `<section class="related" aria-labelledby="related-title"><h2 id="related-title">${bn ? 'সম্পর্কিত আর্টিকেল' : 'Related articles'}</h2>
  <div class="related-grid">${rel.map(card).join('')}</div>
  <p class="all-posts"><a class="all-posts-btn" href="/blogs.html">${bn ? '← সব পোস্ট' : '← All posts'}</a></p></section>`;
};
module.exports = { header, footer, articleHero, relatedPosts };

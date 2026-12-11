'use strict';
const site = require('../config/site.config');
const { esc, badge, dateTime } = require('../atoms/html');
const { blogCard } = require('../molecules/post-card');
/** Organisms: header, footer, article hero, related posts. */
const header = (altUrl = '') => `<header><div class="nav"><a class="brand" href="/">LearnWithAbid</a>
<nav class="nav-links" aria-label="Primary"><a href="/">Home</a><a href="/blogs.html">Blog</a><a href="/#about">About</a><a href="${site.author.url}" target="_blank" rel="noopener noreferrer">Portfolio</a><button type="button" class="lang-toggle" data-alt-url="${esc(altUrl)}" aria-pressed="false">বাংলা</button></nav></div></header>`;
const footer = () => `<footer>© ${new Date().getUTCFullYear()} LearnWithAbid · <a href="${site.author.url}" target="_blank" rel="noopener noreferrer">Portfolio</a><a href="${site.author.github}" target="_blank" rel="noopener noreferrer">GitHub</a><a href="/feed.xml">RSS</a></footer>`;
const articleHero = p => `<div class="article-hero">${badge(p.badge)}
<h1>${esc(p.title)}</h1>
<p class="meta">By <a href="${site.author.url}" rel="author">${esc(p.author)}</a> · ${dateTime(p.date)}${p.updated && p.updated !== p.date ? ` · Updated ${dateTime(p.updated)}` : ''} · ${p.readingMinutes} min read</p>
${p.cover ? `<img class="cover" src="${esc(p.cover)}" alt="${esc(p.coverAlt)}" fetchpriority="high" decoding="async">` : ''}</div>`;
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

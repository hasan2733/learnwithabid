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
<nav class="nav-links" aria-label="Primary"><a href="/">Home</a><a href="/blogs.html">Blog</a><a href="/glossary.html">Glossary</a><a href="${lang === 'bn' ? '/bn/about.html' : '/about.html'}">About</a><a href="${site.author.url}" target="_blank" rel="noopener noreferrer">Portfolio</a>${toggle}</nav></div></header>`;
};

/** Subscribe box: RSS-first, no spam. No email is collected unless a real
 *  provider form action is configured (site.config newsletter). */
const subscribeBox = (lang = 'en') => {
  const bn = lang === 'bn'; const feed = site.newsletter.feedUrl;
  const enc = encodeURIComponent(feed);
  const readers = [
    [`https://feedly.com/i/subscription/feed%2F${enc}`, 'Feedly'],
    [`https://www.inoreader.com/feed/${enc}`, 'Inoreader'],
    [`https://newsblur.com/?url=${enc}`, 'NewsBlur'],
  ];
  const emailForm = site.newsletter.providerFormAction ? `
  <form class="subscribe-email" method="post" action="${esc(site.newsletter.providerFormAction)}" target="_blank" rel="noopener">
    <label for="subscribe-email-input">${bn ? 'ইমেইলে পেতে চান?' : 'Prefer email?'}</label>
    <div class="subscribe-row"><input id="subscribe-email-input" type="email" name="email" required autocomplete="email" inputmode="email" placeholder="you@example.com">
    <button type="submit">${bn ? 'সাবস্ক্রাইব' : 'Subscribe'}</button></div>
    <p class="subscribe-note">${bn ? 'শুধু নতুন আর্টিকেলের খবর। যেকোনো সময় আনসাবস্ক্রাইব করা যাবে।' : 'Only new-article updates. Unsubscribe anytime.'}</p>
  </form>` : '';
  return `<section class="subscribe-box" aria-labelledby="subscribe-title">
  <p class="subscribe-kicker">${bn ? 'নতুন আর্টিকেল মিস করবেন না' : 'Never miss a new article'}</p>
  <h2 id="subscribe-title">${bn ? 'RSS দিয়ে সাবস্ক্রাইব করুন' : 'Subscribe via RSS'}</h2>
  <p class="subscribe-promise">${bn
    ? 'কোনো অ্যাকাউন্ট লাগবে না, ইমেইলও দিতে হবে না। শুধু নতুন আর্টিকেল প্রকাশ হলেই আপনার ফিড রিডারে দেখা যাবে — স্প্যাম নয়, ট্র্যাকিং নয়, যেকোনো সময় বন্ধ করা যাবে।'
    : 'No account, no email address, no tracking. New articles simply appear in your feed reader — no spam, and you can stop anytime.'}</p>
  <div class="subscribe-row">
    <label class="subscribe-feed-label" for="subscribe-feed-url">${bn ? 'ফিড URL' : 'Feed URL'}</label>
    <input id="subscribe-feed-url" class="subscribe-feed-url" type="text" readonly value="${esc(feed)}" aria-label="${bn ? 'RSS ফিড URL' : 'RSS feed URL'}">
    <button type="button" class="subscribe-copy" data-copy-feed="${esc(feed)}">${bn ? 'কপি করুন' : 'Copy'}</button>
  </div>
  <p class="subscribe-status" role="status" aria-live="polite" data-copy-status></p>
  <ul class="subscribe-readers">${readers.map(([href, label]) => `<li><a href="${href}" target="_blank" rel="noopener noreferrer">${bn ? `${label}-এ যোগ করুন` : `Add to ${label}`}</a></li>`).join('')}</ul>
  ${emailForm}
</section>`;
};
const subscribeStrip = () => `<div class="subscribe-strip">
  <p><strong>New articles, no spam.</strong> Subscribe via RSS — no account or email needed.</p>
  <p class="subscribe-strip-actions"><a class="subscribe-strip-btn" href="/feed.html">Subscribe</a>
  <button type="button" class="subscribe-strip-copy" data-copy-feed="${esc(site.newsletter.feedUrl)}">Copy feed URL</button></p>
  <p class="subscribe-status" role="status" aria-live="polite" data-copy-status></p>
</div>`;

const footer = () => `<footer class="site-footer">${subscribeStrip()}<div class="footer-inner">
  <div class="footer-col footer-about">
    <a class="footer-brand" href="/"><img class="brand-logo" src="/assets/icons/logo.svg" alt="" width="38" height="38"><span>LearnWithAbid</span></a>
    <p>Tech blog for developers — federated learning, AI security, privacy, blockchain, cryptography and machine learning, explained with code and experiments.</p>
  </div>
  <nav class="footer-col" aria-label="Explore"><h2>Explore</h2><ul>
    <li><a href="/">Home</a></li><li><a href="/blogs.html">All Blogs</a></li><li><a href="/glossary.html">ML Glossary (বাংলা)</a></li><li><a href="/computer-vision.html">Computer Vision</a></li><li><a href="/databases.html">Databases</a></li>
    <li><a href="/about.html">About the Author</a></li><li><a href="/feed.html">RSS Feed</a></li></ul></nav>
  <nav class="footer-col" aria-label="Elsewhere"><h2>Elsewhere</h2><ul>
    <li><a href="${site.author.url}" target="_blank" rel="noopener noreferrer">Portfolio</a></li>
    <li><a href="${site.author.github}" target="_blank" rel="noopener noreferrer">GitHub</a></li>
    <li><a href="https://hasan2733.github.io/artificial-intelligence" target="_blank" rel="noopener noreferrer">AI Learning Path</a></li></ul></nav>
</div><div class="footer-bottom"><span>© ${new Date().getUTCFullYear()} LearnWithAbid. Tech blog for developers.</span><span>learnwithabid.tech</span></div></footer>`;
const articleHero = p => `<div class="article-hero">${badge(p.badge)}
<h1>${esc(p.title)}</h1>
<p class="meta">By <a href="${p.language === 'bn' ? '/bn/about.html' : '/about.html'}" rel="author">${esc(p.author)}</a> · ${dateTime(p.date)}${p.updated && p.updated !== p.date ? ` · Updated ${dateTime(p.updated)}` : ''} · ${p.readingMinutes} min read</p>
${p.cover ? `<figure class="cover-figure"><img class="cover" src="${esc(p.cover)}"${coverSrcset(p.cover, '(max-width: 1020px) 100vw, 860px')} alt="${esc(p.coverAlt)}" width="1200" height="630" fetchpriority="high" decoding="async">${p.coverCredit ? `<figcaption class="cover-credit">${p.coverSourceUrl ? `<a href="${esc(p.coverSourceUrl)}" target="_blank" rel="noopener noreferrer">${esc(p.coverCredit)}</a>` : esc(p.coverCredit)}</figcaption>` : ''}</figure>` : ''}</div>`;
const authorBox = p => {
  const bn = p.language === 'bn'; const a = site.author;
  const links = [[bn ? '/bn/about.html' : '/about.html', bn ? 'লেখক সম্পর্কে' : 'About the author'], [a.url, 'Portfolio'], [a.github, 'GitHub'], [a.linkedin, 'LinkedIn'],
    ['/blogs.html', bn ? 'সব আর্টিকেল' : 'All articles']].filter(([href]) => href);
  return `<section class="author-box" aria-labelledby="author-box-title">
  <img class="author-box-avatar" src="${esc(a.avatar)}" alt="${esc(a.name)}" width="72" height="72" loading="lazy" decoding="async">
  <div class="author-box-body">
    <p class="author-box-kicker">${bn ? 'লিখেছেন' : 'Written by'}</p>
    <h2 id="author-box-title"><a href="${bn ? '/bn/about.html' : '/about.html'}" rel="author">${esc(a.name)}</a></h2>
    <p class="author-box-role">${esc(bn ? a.roleBn : a.role)}</p>
    <p class="author-box-bio">${esc(bn ? a.bioBn : a.bio)}</p>
    <ul class="author-box-links">${links.map(([href, label]) => `<li><a href="${esc(href)}"${href.startsWith('http') ? ' target="_blank" rel="noopener noreferrer"' : ''}>${esc(label)}</a></li>`).join('')}</ul>
  </div>
</section>`;
};
/** Relevance score: same series > shared tags > same category > same badge. */
const relatedScore = (p, o) => {
  const norm = t => String(t).trim().toLowerCase();
  const mine = new Set((p.tags || []).map(norm));
  let score = (o.tags || []).filter(t => mine.has(norm(t))).length * 3;
  if (p.series && o.series === p.series) score += 6;
  if (p.category && o.category === p.category) score += 4;
  if (p.badge && o.badge === p.badge) score += 2;
  // An in-body link either way is the strongest editorial relevance signal.
  const linked = (body, post) => body && [post.url, post.bnUrl, post.enUrl].some(u => u && body.includes(u));
  if (linked(p.body, o) || linked(o.body, p)) score += 5;
  return score;
};
const relatedPosts = (p, posts) => {
  const others = posts.filter(o => o.slug !== p.slug);
  const ranked = others.map(o => ({ o, score: relatedScore(p, o) }))
    .sort((x, y) => y.score - x.score || String(y.o.date).localeCompare(String(x.o.date)));
  const rel = ranked.filter(r => r.score > 0).slice(0, 3).map(r => r.o);
  for (const r of ranked) { if (rel.length >= 3) break; if (!rel.includes(r.o)) rel.push(r.o); }
  if (!rel.length) return '';
  const bn = p.language === 'bn';
  return `<section class="related" aria-labelledby="related-title"><h2 id="related-title">${bn ? 'সম্পর্কিত আর্টিকেল' : 'Related articles'}</h2>
  <div class="related-grid blog-grid">${rel.map(o => blogCard(o, bn ? 'bn' : 'en')).join('')}</div>
  <p class="all-posts"><a class="all-posts-btn" href="/blogs.html">${bn ? '← সব পোস্ট' : '← All posts'}</a></p></section>`;
};
module.exports = { header, footer, articleHero, relatedPosts, authorBox, relatedScore, subscribeBox };

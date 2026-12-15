'use strict';
/**
 * Page builder (atomic design): config → atoms → molecules → organisms →
 * templates → pages. Regenerates cards, article pages, legacy-page SEO/ads,
 * About anchor fix, sitemap, robots and feed. Zero dependencies.
 */
const fs = require('fs'); const path = require('path');
const site = require('../config/site.config');
const { loadPosts } = require('../lib/posts');
const { homeSeo, blogIndexSeo, articleSeo, injectSeo } = require('../lib/seo');
const { sitemap, robots, feed } = require('../lib/feeds');
const { homeCard, blogIndexCard } = require('../molecules/post-card');
const { adSlot, adsEnabled } = require('../molecules/ad-slot');
const { articlePage } = require('../templates/article-template');
const { aboutPage } = require('../templates/about-template');
const { databasesPillarPage } = require('../templates/databases-pillar');
const { computerVisionPage } = require('../templates/pillar-template');
const { footer } = require('../organisms/site-chrome');
const { loadTranslations, attachTranslations } = require('../lib/translations');
const uiDict = require('../i18n/ui.json');

function injectBetween(html, marker, inner) {
  const re = new RegExp(`(<!-- ${marker}:START -->)[\\s\\S]*?(<!-- ${marker}:END -->)`);
  if (!re.test(html)) throw new Error(`Missing ${marker} markers`);
  return html.replace(re, `$1\n${inner}\n        $2`);
}
function injectAd(html, name) {
  const slot = adSlot(name);
  const marker = new RegExp(`<!-- ad-slot:${name}[^>]*-->|<aside class="ad-slot" data-ad-slot="${name}"[\\s\\S]*?</aside>`);
  if (marker.test(html)) return html.replace(marker, slot);
  return html.replace(/<footer[\s>]/i, `${slot}\n  <footer `).replace('<footer  ', '<footer ');
}
function ensureAdsScript(html) {
  html = html.replace(/<script src="\/assets\/js\/ads\.js" defer><\/script>\n?/g, '');
  return adsEnabled() ? html.replace(/<\/body>/i, '<script src="/assets/js/ads.js" defer></script>\n</body>') : html;
}
/** About fix: nav links to #about / index.html#about, so the About section
 *  must carry id="about" (it was missing on home) and be scroll-offset. */
function fixAbout(html) {
  let s = html;
  if (!/id="about"/.test(s)) {
    s = s.replace(/(<section[^>]*>\s*<div[^>]*>\s*<div class="about">)/, m => m.replace('<section', '<section id="about"'));
    if (!/id="about"/.test(s)) s = s.replace(/<div class="about">/, '<div class="about" id="about">');
  }
  if (!/#about\{scroll-margin-top/.test(s)) s = s.replace(/<\/style>/i, '#about{scroll-margin-top:96px}\n  </style>');
  s = s.replace(/<a href="#about">About<\/a>/, '<a href="#about" aria-label="About Abid Hasan">About</a>');
  return s;
}
function injectI18n(html, altUrl = '', altLang = 'bn') {
  let s = html.replace(/<span class="logo">A<\/span>/g, '<img class="brand-logo" src="/assets/icons/logo.svg" alt="" width="42" height="42">');
  s = s.replace(/<button type="button" class="lang-toggle"[^>]*>[\s\S]*?<\/button>/g, '');
  s = s.replace(/<a class="lang-toggle"[^>]*>[\s\S]*?<\/a>/g, '');
  const btn = altUrl
    ? `<a class="lang-toggle" href="${altUrl}" hreflang="${altLang}" lang="${altLang}" data-alt-url="${altUrl}" aria-label="${altLang === 'en' ? 'Read in English' : 'বাংলায় পড়ুন'}" style="font:inherit;font-weight:700;cursor:pointer;border:2px solid var(--line,#ddd5c3);background:transparent;color:inherit;border-radius:999px;padding:6px 14px;text-decoration:none">${altLang === 'en' ? 'English' : 'বাংলা'}</a>`
    : `<button type="button" class="lang-toggle" data-alt-url="" aria-pressed="false" style="font:inherit;font-weight:700;cursor:pointer;border:2px solid var(--line,#ddd5c3);background:transparent;color:inherit;border-radius:999px;padding:6px 14px">বাংলা</button>`;
  s = s.replace(/(<nav class="nav-links"[^>]*>[\s\S]*?)(<\/nav>)/, `$1${btn}$2`);
  s = s.replace(/<script src="\/assets\/js\/(?:translations|i18n)\.js" defer><\/script>\n?/g, '');
  return s.replace(/<\/body>/i, '<script src="/assets/js/translations.js" defer></script>\n<script src="/assets/js/i18n.js" defer></script>\n</body>');
}
function englishHero(html, posts) {
  const f = posts[0]; /* featured = newest post */
  if (!f) return html;
  return html
    .replace(/<h2 class="card-title"[^>]*>[\s\S]*?<\/h2>/, `<h2 class="card-title" data-bn="${f.titleBn || f.title}">${f.title}</h2>`)
    .replace(/<p class="card-desc"[^>]*>[\s\S]*?<\/p>/, `<p class="card-desc" data-bn="${f.excerptBn || f.excerpt}">${f.excerpt}</p>`)
    .replace(/(<div class="badge-row">)[\s\S]*?(<\/div>)/, `$1${(f.tags || []).slice(0, 5).map(t => `<span class="badge">${t}</span>`).join('')}$2`)
    .replace(/(<a href=")[^"]*(" class="btn btn-primary" style="margin-top:18px)/, `$1${f.url.replace(/^\//, '')}$2`);
}
function blogTools(posts) {
  const ORDER = ["Neural Networks", "Computer Vision", "Generative AI", "Machine Learning", "Databases", "Web Development", "Science"];
  const cats = [...new Set(posts.map(p => p.category))].sort((a, b) =>
    (ORDER.indexOf(a) < 0 ? 99 : ORDER.indexOf(a)) - (ORDER.indexOf(b) < 0 ? 99 : ORDER.indexOf(b)) || a.localeCompare(b));
  const btn = (cat, n, pressed) => `<button type="button" class="topic-btn" data-topic="${cat === 'All' ? 'all' : cat.toLowerCase()}" aria-pressed="${pressed}">${cat}<span class="topic-count">${n}</span></button>`;
  const nav = btn('All', posts.length, 'true') + cats.map(c => btn(c, posts.filter(p => p.category === c).length, 'false')).join('');
  return `<nav class="topic-nav" data-topic-bar aria-label="Browse by topic">${nav}</nav><div class="blog-tools"><div class="blog-search"><input data-blog-search type="search" inputmode="search" enterkeyhint="search" autocomplete="off" placeholder="Search articles…" aria-label="Search articles"></div><span class="blog-count" data-blog-count role="status" aria-live="polite">${posts.length} articles</span><select data-blog-sort aria-label="Sort articles"><option value="newest">Newest</option><option value="oldest">Oldest</option><option value="title">Title</option><option value="shortest">Shortest read</option></select></div><p class="blog-empty" data-blog-empty hidden>No articles match. Try another topic or search.</p>`;
}
function patchStaticPage(base, file, seoBlock, title, cardsHtml, adName, posts = []) {
  const fp = path.join(base, file);
  let s = fs.readFileSync(fp, 'utf8');
  s = injectBetween(s, 'POSTS', cardsHtml);
  if (file === 'blogs.html') {
    s = s.replace(/<div class="lwa-blog-tools">[\s\S]*?<\/select><\/div>\s*/g, '');
    s = s.replace(/<nav[^>]*data-topic-bar[\s\S]*?<p class="(?:lwa-)?blog-empty"[^>]*>[\s\S]*?<\/p>\n?/, '');
    s = s.replace(/<link rel="stylesheet" href="\/assets\/css\/premium\.css[^"]*">\n?/g, '');
    s = s.replace(/<\/head>/i, '<link rel="stylesheet" href="/assets/css/premium.css?v=9">\n</head>');
    s = s.replace(/(<div class="blog-grid">)/, `${blogTools(posts)}\n      $1`);
  }
  s = s.replace(/<script src="\/assets\/js\/(?:premium|simulations)\.js" defer><\/script>\n?/g, '');
  if (file === 'blogs.html') s = s.replace(/<\/body>/i, '<script src="/assets/js/premium.js" defer></script>\n</body>');
  s = s.replace(/family=Hind\+Siliguri:wght@[0-9;]+&family=Noto\+Serif\+Bengali:wght@[0-9;]+&family=IBM\+Plex\+Mono:wght@[0-9;]+/, 'family=Hind+Siliguri:wght@400;600;700&family=Noto+Serif+Bengali:wght@600;700;800&family=IBM+Plex+Mono:wght@400');
  s = injectSeo(s, seoBlock, title);
  s = fixAbout(s);
  s = s.replace(/href="\/?#about"/g, 'href="/about.html"');
  if (file === 'index.html' && !s.includes('More about me')) {
    s = s.replace(/(<a href="https:\/\/www\.linkedin\.com\/in\/abidhasan720" class="btn btn-outline"[^>]*>LinkedIn<\/a>)/,
      '$1\n              <a href="/about.html" class="btn btn-outline">More about me →</a>');
  }
  s = injectAd(s, adName);
  s = s.replace(/<footer[\s\S]*?<\/footer>/i, footer());
  s = injectI18n(s);
  s = ensureAdsScript(s);
  if (!/class="skip-link"/.test(s)) s = s.replace(/<body[^>]*>/i, m => `${m}\n  <a class="skip-link" href="#home">Skip to content</a>`);
  s = s.replace('<main class="hero" id="home">', '<main class="hero" id="home" tabindex="-1">');
  fs.writeFileSync(fp, s);
}
function patchLegacy(base, post) {
  const legacyUrl = post?.externalUrl || post?.bnUrl;
  if (!legacyUrl?.startsWith('/')) return;
  const rel = decodeURIComponent(legacyUrl.slice(1));
  const fp = path.join(base, rel);
  if (!fs.existsSync(fp)) return;
  let s = fs.readFileSync(fp, 'utf8');
  const bnView = { ...post, coverAlt: post.coverAltBn || post.coverAlt, title: post.titleBn || post.title, seoTitle: `${post.titleBn || post.title} — LearnWithAbid`, seoDescription: post.excerptBn || post.excerpt, language: 'bn', url: post.bnUrl, canonical: `${site.url}${post.bnUrl}` };
  s = injectSeo(s, articleSeo(bnView, [{ lang: 'en', url: post.enUrl }, { lang: 'bn', url: post.bnUrl }, { lang: 'x-default', url: post.enUrl }]), bnView.seoTitle);
  if (!/brand-logo/.test(s)) s = s.replace(/<body[^>]*>/i, m => `${m}<header class="header"><div class="nav"><a class="brand" href="/"><img class="brand-logo" src="/assets/icons/logo.svg" alt="" width="38" height="38"><span>LearnWithAbid</span></a><nav class="nav-links" aria-label="Primary"><a href="/">Home</a><a href="/blogs.html">Blog</a><a href="/about.html">About</a></nav></div></header>`);
  s = s.replace(/<footer[\s\S]*?<\/footer>/i, footer());
  if (!/site-footer/.test(s)) s = s.replace(/<\/body>/i, `${footer()}\n</body>`);
  s = injectAd(s, 'legacyArticle');
  s = injectI18n(s, post.enUrl, 'en');
  if (!/class="lang-toggle"/.test(s)) s = s.replace(/<body[^>]*>/i, m => `${m}<p style="text-align:right;padding:12px 20px;margin:0"><a class="lang-toggle" href="${post.enUrl}" hreflang="en" lang="en" data-alt-url="${post.enUrl}" aria-label="Read in English">English</a></p>`);
  s = ensureAdsScript(s);
  if (!/class="skip-link"/.test(s)) s = s.replace(/<body[^>]*>/i, m => `${m}<a class="skip-link" href="#main-content">মূল কনটেন্টে যান</a>`);
  if (!/id="main-content"/.test(s)) s = s.replace(/<main\b/i, '<main id="main-content" tabindex="-1"');
  fs.writeFileSync(fp, s);
}
function build(base) {
  const posts = attachTranslations(loadPosts(base), loadTranslations(base));
  { const fp = path.join(base, 'index.html'); fs.writeFileSync(fp, englishHero(fs.readFileSync(fp, 'utf8'), posts)); }
  patchStaticPage(base, 'index.html', homeSeo(), `${site.name} — Tech Blog by ${site.author.name}`, posts.map(homeCard).join('\n'), 'home');
  patchStaticPage(base, 'blogs.html', blogIndexSeo(posts), `All Blogs — ${site.name}`, posts.map(blogIndexCard).join('\n'), 'blogIndex', posts);
  const blogsFp = path.join(base, 'blogs.html');
  fs.writeFileSync(blogsFp, fs.readFileSync(blogsFp, 'utf8')
    .replace(/<b id="postCount">\d+<\/b> Posts?/, `<b id="postCount">${posts.length}</b> Posts`)
    .replace(/<b(?: id="topicCount")?>\d+<\/b> Topics/, `<b id="topicCount">${new Set(posts.map(p => p.category)).size}</b> Topics`));
  fs.mkdirSync(path.join(base, 'posts'), { recursive: true });
  for (const p of posts) {
    if (p.externalUrl) patchLegacy(base, p);
    else fs.writeFileSync(path.join(base, 'posts', `${p.slug}.html`), articlePage(p, posts, 'en'));
    if (p.translation) {
      fs.mkdirSync(path.join(base, 'bn/posts'), { recursive: true });
      fs.writeFileSync(path.join(base, 'bn/posts', `${p.slug}.html`), articlePage(p, posts, 'bn'));
    }
    if (p.bnUrl && !p.translation) patchLegacy(base, p);
  }
  fs.writeFileSync(path.join(base, 'computer-vision.html'), computerVisionPage(posts));
  fs.writeFileSync(path.join(base, 'databases.html'), databasesPillarPage(posts, 'en'));
  fs.mkdirSync(path.join(base, 'bn'), { recursive: true });
  fs.writeFileSync(path.join(base, 'bn/databases.html'), databasesPillarPage(posts, 'bn'));
  const dict = { ...uiDict };
  for (const p of posts) { if (p.titleBn) dict[p.title] = p.titleBn; if (p.excerptBn) dict[p.excerpt] = p.excerptBn; }
  fs.mkdirSync(path.join(base, 'assets/js'), { recursive: true });
  fs.writeFileSync(path.join(base, 'assets/js/translations.js'),
    `'use strict';\n/* Generated by build from src/i18n/ui.json + post translations. */\nwindow.LWA_I18N = ${JSON.stringify(dict)};\n`);
  fs.writeFileSync(path.join(base, 'about.html'), aboutPage('en', posts));
  fs.mkdirSync(path.join(base, 'bn'), { recursive: true });
  fs.writeFileSync(path.join(base, 'bn/about.html'), aboutPage('bn', posts));
  fs.writeFileSync(path.join(base, 'sitemap.xml'), sitemap(posts));
  fs.writeFileSync(path.join(base, 'robots.txt'), robots());
  fs.writeFileSync(path.join(base, 'feed.xml'), feed(posts));
  console.log(`Built ${posts.length} posts (${posts.filter(p => !p.externalUrl).length} templated articles, ${posts.filter(p => p.externalUrl).length} legacy patched), ads ${adsEnabled() ? 'ON' : 'off (no IDs)'}.`);
}
module.exports = { build, fixAbout };

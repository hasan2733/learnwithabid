'use strict';
const site = require('../config/site.config');
const { esc } = require('../atoms/html');
const { adsEnabled } = require('../molecules/ad-slot');
const abs = u => /^https?:\/\//.test(u || '') ? u : `${site.url}${String(u || '').startsWith('/') ? '' : '/'}${u || ''}`;
const jsonLd = obj => `<script type="application/ld+json">${JSON.stringify(obj).replace(/</g, '\\u003c')}</script>`;
const person = { '@type': 'Person', '@id': `${site.url}/#author`, name: site.author.name,
  url: `${site.url}/about.html`, mainEntityOfPage: `${site.url}/about.html`,
  image: site.author.avatar, jobTitle: 'Computer Science & Engineering undergraduate',
  description: site.author.bio,
  alumniOf: { '@type': 'CollegeOrUniversity', name: 'Southeast University' },
  knowsAbout: ['Machine Learning', 'Neural Networks', 'Federated Learning', 'Explainable AI', 'Computer Vision', 'Generative AI', 'SQL', 'Web Development'],
  sameAs: [site.author.url, site.author.github, site.author.linkedin].filter(Boolean) };
const website = { '@type': 'WebSite', '@id': `${site.url}/#website`, name: site.name, url: `${site.url}/`, description: site.description, inLanguage: ['en', 'bn'], author: { '@id': person['@id'] }, publisher: { '@id': person['@id'] },
  potentialAction: { '@type': 'SearchAction', target: { '@type': 'EntryPoint', urlTemplate: `${site.url}/blogs.html?q={search_term_string}` }, 'query-input': 'required name=search_term_string' } };
const blog = { '@type': 'Blog', '@id': `${site.url}/blogs.html#blog`, name: site.name, url: `${site.url}/blogs.html`, description: site.description, inLanguage: ['en', 'bn'], isPartOf: { '@id': website['@id'] }, author: { '@id': person['@id'] }, publisher: { '@id': person['@id'] } };
/** Social crawlers ignore SVG og:images, so SVG covers map to a PNG card. */
const ogImageFor = p => !p.cover ? site.ogImage : (/\.svg$/i.test(p.cover) ? `/assets/images/og/${p.slug}.png` : p.cover);
const clip = (t, n = 160) => { t = String(t || '').trim(); if (t.length <= n) return t; const cut = t.slice(0, n - 1); return `${cut.slice(0, cut.lastIndexOf(' '))}…`; };
const crumbs = items => ({ '@type': 'BreadcrumbList', itemListElement: items.map((it, i) => ({ '@type': 'ListItem', position: i + 1, name: it.name, item: abs(it.url) })) });
/** Full SEO head block shared by home, blog index, articles and legacy page. */
function seoHead({ title, description, canonical, type = 'website', image = site.ogImage, imageAlt = '', keywords = [], published = '', updated = '', lang = 'en', graph = [], alternates = [], section = '', tags = [] }) {
  const desc = clip(description || site.description);
  const img = image ? abs(image) : '';
  return `<!-- SEO:START -->
<meta name="description" content="${esc(desc)}">
<meta name="author" content="${esc(site.author.name)}">
<meta name="robots" content="index,follow,max-image-preview:large,max-snippet:-1,max-video-preview:-1">
${keywords.length ? `<meta name="keywords" content="${esc(keywords.join(', '))}">\n` : ''}<link rel="canonical" href="${esc(canonical)}">
${alternates.map(a => `<link rel="alternate" hreflang="${esc(a.lang)}" href="${esc(abs(a.url))}">`).join('\n')}${alternates.length ? '\n' : ''}
<link rel="alternate" type="application/rss+xml" title="${esc(site.name)} RSS" href="${site.url}/feed.xml">
<meta name="theme-color" content="#0e6b62">
<link rel="icon" href="/assets/icons/favicon-32.png" type="image/png">
<link rel="icon" href="/assets/icons/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/assets/icons/apple-touch-icon.png">
<link rel="manifest" href="/assets/icons/manifest.webmanifest">
<meta name="application-name" content="${esc(site.name)}">
<meta name="apple-mobile-web-app-title" content="${esc(site.name)}">
<meta property="og:site_name" content="${esc(site.name)}">
<meta property="og:title" content="${esc(title)}">
<meta property="og:description" content="${esc(desc)}">
<meta property="og:type" content="${esc(type)}">
<meta property="og:url" content="${esc(canonical)}">
<meta property="og:locale" content="${lang === 'bn' ? 'bn_BD' : site.locale}">
${img ? `<meta property="og:image" content="${esc(img)}">\n<meta property="og:image:width" content="1200">\n<meta property="og:image:height" content="630">\n<meta property="og:image:alt" content="${esc(imageAlt || title)}">\n` : ''}<meta property="og:locale:alternate" content="${lang === 'bn' ? site.locale : 'bn_BD'}">\n${published ? `<meta property="article:published_time" content="${esc(published)}">\n<meta property="article:modified_time" content="${esc(updated || published)}">\n<meta property="article:author" content="${esc(site.author.url)}">\n${section ? `<meta property="article:section" content="${esc(section)}">\n` : ''}${tags.map(t => `<meta property="article:tag" content="${esc(t)}">`).join('\n')}${tags.length ? '\n' : ''}` : ''}<meta name="twitter:card" content="${img ? 'summary_large_image' : 'summary'}">
<meta name="twitter:title" content="${esc(title)}">
<meta name="twitter:description" content="${esc(desc)}">
${img ? `<meta name="twitter:image" content="${esc(img)}">\n<meta name="twitter:image:alt" content="${esc(imageAlt || title)}">\n` : ''}${adsEnabled() ? '<link rel="stylesheet" href="/assets/css/ads.css">\n' : ''}<link rel="stylesheet" href="/assets/css/site-polish.css?v=11">
${jsonLd({ '@context': 'https://schema.org', '@graph': graph })}
<!-- SEO:END -->`;
}
function homeSeo() {
  return seoHead({ title: `${site.name} — Tech Blog by ${site.author.name}`, description: site.description, canonical: `${site.url}/`,
    keywords: ['federated learning', 'AI security', 'privacy', 'blockchain', 'cryptography', 'web development'],
    graph: [website, person, blog] });
}
function blogIndexSeo(posts) {
  return seoHead({ title: `All Blogs — ${site.name}`, description: `Every article on ${site.name}: ${posts.map(p => p.badge).filter((v, i, a) => a.indexOf(v) === i).join(', ')}.`,
    canonical: `${site.url}/blogs.html`, keywords: [...new Set(posts.flatMap(p => p.tags))].slice(0, 12),
    graph: [website, person, blog,
      { '@type': 'CollectionPage', '@id': `${site.url}/blogs.html#webpage`, url: `${site.url}/blogs.html`, name: `All Blogs — ${site.name}`, isPartOf: { '@id': website['@id'] }, about: { '@id': blog['@id'] }, inLanguage: 'en', mainEntity: { '@id': `${site.url}/blogs.html#itemlist` } },
      crumbs([{ name: 'Home', url: '/' }, { name: 'Blog', url: '/blogs.html' }]),
      { '@type': 'ItemList', '@id': `${site.url}/blogs.html#itemlist`, name: `All articles on ${site.name}`, numberOfItems: posts.length, itemListOrder: 'https://schema.org/ItemListOrderDescending', itemListElement: posts.map((p, i) => ({ '@type': 'ListItem', position: i + 1, name: p.title, item: abs(p.url) })) }] });
}
function articleSeo(p, alternates = []) {
  const og = ogImageFor(p);
  const words = String(p.body || '').split(/\s+/).filter(Boolean).length;
  const article = { '@type': 'BlogPosting', '@id': `${p.canonical}#article`, headline: p.title, description: p.seoDescription, url: p.canonical,
    datePublished: p.date, dateModified: p.updated || p.date, inLanguage: p.language, keywords: p.tags.join(', '),
    articleSection: p.category || p.badge, author: { '@id': person['@id'] }, publisher: { '@id': person['@id'] },
    isPartOf: { '@id': blog['@id'] }, mainEntityOfPage: { '@type': 'WebPage', '@id': p.canonical },
    ...(words ? { wordCount: words, timeRequired: `PT${p.readingMinutes || Math.max(1, Math.round(words / 200))}M` } : {}),
    thumbnailUrl: abs(og), image: { '@type': 'ImageObject', '@id': `${p.canonical}#primaryimage`, url: abs(og), contentUrl: abs(og), width: 1200, height: 630, caption: p.coverAlt || p.title } };
  return seoHead({ title: p.seoTitle, description: p.seoDescription, canonical: p.canonical, type: 'article',
    image: og, imageAlt: p.coverAlt, keywords: p.tags, published: p.date, updated: p.updated, lang: p.language,
    section: p.category || p.badge, tags: p.tags,
    alternates, graph: [website, person, blog, article, crumbs([{ name: 'Home', url: '/' }, { name: 'Blog', url: '/blogs.html' }, { name: p.title, url: p.url }])] });
}

function pillarSeo(posts) {
  const url = `${site.url}/computer-vision.html`;
  return seoHead({ title: `Computer Vision and Generative AI Explained — ${site.name}`,
    description: 'Computer vision and generative AI explained visually: CNNs, Vision Transformers, segmentation, YOLO, CLIP and latent diffusion — with diagrams, code, simulations and Bangla versions.',
    canonical: url, image: '/assets/images/vision-transformer-explained-cover.webp',
    imageAlt: 'Vision Transformer cover illustration showing an image divided into patches connected by attention lines',
    keywords: ['computer vision', 'generative AI', 'Vision Transformer', 'CNN', 'image segmentation', 'YOLO', 'latent diffusion', 'CLIP'],
    graph: [website, person, blog,
      { '@type': 'CollectionPage', '@id': `${url}#webpage`, url, name: `Computer Vision and Generative AI Explained — ${site.name}`, isPartOf: { '@id': website['@id'] }, about: { '@id': blog['@id'] }, inLanguage: ['en', 'bn'], mainEntity: { '@id': `${url}#itemlist` } },
      crumbs([{ name: 'Home', url: '/' }, { name: 'Blog', url: '/blogs.html' }, { name: 'Computer Vision', url: '/computer-vision.html' }]),
      { '@type': 'ItemList', '@id': `${url}#itemlist`, name: 'Computer vision and generative AI articles', numberOfItems: posts.length, itemListElement: posts.map((p, i) => ({ '@type': 'ListItem', position: i + 1, name: p.title, item: abs(p.url) })) }] });
}
/** Databases pillar hub (CollectionPage + ItemList), EN + BN. */
function databasesSeo(dbPosts, lang = 'en') {
  const bn = lang === 'bn';
  const url = bn ? '/bn/databases.html' : '/databases.html';
  const title = bn ? 'ডেটাবেস ব্যাখ্যা: SQL JOIN, Indexing ও ডিজাইন — LearnWithAbid'
    : 'Databases Explained: SQL JOINs, Indexing & Design — LearnWithAbid';
  const description = bn
    ? 'নতুনদের ডেটাবেস টিউটোরিয়াল: SQL JOIN, indexing, normalization ও ডিজাইন — worked example, ডায়াগ্রাম আর সিমুলেশনসহ, বাংলায়।'
    : 'Database tutorial for beginners: SQL JOINs, indexing, normalization and design explained with worked examples, diagrams and interactive simulations.';
  const cover = (dbPosts.find(p => p.cover) || {}).cover || site.ogImage;
  return seoHead({ title, description, canonical: `${site.url}${url}`, lang,
    image: cover, imageAlt: bn ? 'ডেটাবেস টেবিল ও SQL JOIN-এর ছবি' : 'Database tables and SQL joins illustration',
    keywords: ['database tutorial for beginners', 'sql joins explained', 'sql indexing explained', 'database normalization', 'mysql tutorial', 'ডেটাবেস টিউটোরিয়াল'],
    alternates: [{ lang: 'en', url: '/databases.html' }, { lang: 'bn', url: '/bn/databases.html' }, { lang: 'x-default', url: '/databases.html' }],
    graph: [website, person, blog,
      { '@type': 'CollectionPage', '@id': `${site.url}${url}#webpage`, url: `${site.url}${url}`, name: title, description, isPartOf: { '@id': website['@id'] }, about: { '@id': blog['@id'] }, inLanguage: lang, mainEntity: { '@id': `${site.url}${url}#itemlist` } },
      crumbs([{ name: 'Home', url: '/' }, { name: 'Blog', url: '/blogs.html' }, { name: 'Databases', url }]),
      { '@type': 'ItemList', '@id': `${site.url}${url}#itemlist`, name: bn ? 'ডেটাবেস আর্টিকেল' : 'Database articles', numberOfItems: dbPosts.length, itemListOrder: 'https://schema.org/ItemListOrderAscending', itemListElement: dbPosts.map((p, i) => ({ '@type': 'ListItem', position: i + 1, name: bn && p.titleBn ? p.titleBn : p.title, item: abs(bn && p.bnUrl ? p.bnUrl : p.url) })) }] });
}
/** Replace/insert the SEO block in an existing static page, de-duplicating tags. */
function injectSeo(html, block, title) {
  let s = html.replace(/<title>[\s\S]*?<\/title>/i, `<title>${esc(title)}</title>`);
  s = s.replace(/<!-- SEO:START -->[\s\S]*?<!-- SEO:END -->\n?/, '');
  s = s.replace(/<meta[^>]+(?:name="(?:description|author|robots|keywords|theme-color|twitter:[^"]+)"|property="(?:og:[^"]+|article:[^"]+)")[^>]*>\n?/gi, '');
  s = s.replace(/<link[^>]+rel="(?:canonical|alternate|icon|apple-touch-icon|manifest)"[^>]*>\n?/gi, '');
  return s.replace(/<\/head>/i, `${block}\n</head>`);
}
function aboutSeo(lang = 'en') {
  const bn = lang === 'bn';
  const url = bn ? '/bn/about.html' : '/about.html';
  const title = bn ? 'আবিদ হাসান সম্পর্কে — LearnWithAbid-এর লেখক' : 'About Abid Hasan — Author of LearnWithAbid';
  return seoHead({ title,
    description: bn
      ? 'আবিদ হাসান — সাউথইস্ট ইউনিভার্সিটির CSE শিক্ষার্থী, ওপেন-সোর্স কন্ট্রিবিউটর ও LearnWithAbid-এর লেখক। মেশিন লার্নিং, ফেডারেটেড লার্নিং ও ওয়েব ডেভেলপমেন্ট কোড, ডায়াগ্রাম ও সিমুলেশন দিয়ে বোঝান।'
      : 'Abid Hasan is a CSE undergraduate at Southeast University, open-source contributor and author of LearnWithAbid — machine learning, federated learning and web development explained with code, diagrams and simulations.',
    canonical: abs(url), type: 'profile', lang,
    keywords: ['Abid Hasan', 'LearnWithAbid', 'machine learning blog', 'federated learning', 'Southeast University'],
    alternates: [{ lang: 'en', url: '/about.html' }, { lang: 'bn', url: '/bn/about.html' }, { lang: 'x-default', url: '/about.html' }],
    graph: [website, person, blog,
      { '@type': 'ProfilePage', '@id': `${abs(url)}#webpage`, url: abs(url), name: title,
        isPartOf: { '@id': website['@id'] }, inLanguage: bn ? 'bn' : 'en',
        mainEntity: { '@id': person['@id'] } },
      crumbs([{ name: 'Home', url: '/' }, { name: bn ? 'লেখক সম্পর্কে' : 'About', url }])] });
}
module.exports = { seoHead, homeSeo, blogIndexSeo, articleSeo, pillarSeo, aboutSeo, databasesSeo, injectSeo, abs };

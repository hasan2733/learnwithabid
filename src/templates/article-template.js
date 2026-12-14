'use strict';
const { esc, slugify } = require('../atoms/html');
const { articleSeo } = require('../lib/seo');
const { markdown } = require('../lib/markdown');
const { breadcrumbs, tagList } = require('../molecules/breadcrumbs');
const { adSlot, adsEnabled } = require('../molecules/ad-slot');
const { header, footer, articleHero, relatedPosts, authorBox, subscribeBox } = require('../organisms/site-chrome');
/** THE one article template — every post, English primary + Bangla variant. */
function insertInContentAd(html) {
  const slot = adSlot('articleInContent');
  let seen = 0;
  return html.replace(/<\/p>/g, m => (++seen === 3 ? `</p>\n${slot}` : m));
}
function articlePage(p, posts, lang = 'en') {
  const bn = lang === 'bn';
  const view = bn && p.translation ? { ...p, title: p.translation.title || p.titleBn || p.title,
    excerpt: p.translation.excerpt || p.excerptBn || p.excerpt, badge: p.translation.badge || p.badge,
    seoTitle: `${p.translation.title || p.title} — LearnWithAbid`, seoDescription: p.translation.excerpt || p.excerpt,
    language: 'bn', url: p.bnUrl, canonical: `https://learnwithabid.tech${p.bnUrl}`, body: p.translation.body,
    coverAlt: p.translation.coverAlt || p.coverAltBn || p.coverAlt } : p;
  const alternates = p.bnUrl ? [{ lang: 'en', url: p.enUrl || p.url }, { lang: 'bn', url: p.bnUrl }, { lang: 'x-default', url: p.enUrl || p.url }] : [];
  const altUrl = bn ? (p.enUrl || p.url) : p.bnUrl;
  const body = insertInContentAd(markdown(view.body));
  const tocItems = [...String(view.body).matchAll(/^(#{2,3})\s+(.+)$/gm)].map(m => ({ depth: m[1].length, text: m[2].replace(/\*\*/g, '').trim() }));
  const tocHtml = tocItems.length > 1 ? `<p class="toc-title">${bn ? 'এই পেজে' : 'On this page'}</p><ol>${tocItems.map(h => `<li><a href="#${slugify(h.text)}" data-depth="${h.depth}" data-toc-link="${slugify(h.text)}">${esc(h.text)}</a></li>`).join('')}</ol>` : '';
  return `<!DOCTYPE html>
<html lang="${esc(view.language)}">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light">
<title>${esc(view.seoTitle)}</title>
${articleSeo(view, alternates)}
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;600;700&family=Noto+Serif+Bengali:wght@600;700;800&family=IBM+Plex+Mono:wght@400&display=swap" rel="stylesheet">
${view.cover ? `<link rel="preload" as="image" href="${esc(view.cover)}" fetchpriority="high">\n` : ''}<link rel="stylesheet" href="/assets/css/article.css">
<link rel="stylesheet" href="/assets/css/premium.css?v=6">
</head>
<body data-page-lang="${esc(view.language)}">
<a class="skip-link" href="#main-content">${bn ? 'মূল কনটেন্টে যান' : 'Skip to content'}</a>
${header(altUrl, bn ? 'bn' : 'en')}
<main class="article-main" id="main-content" tabindex="-1">
${breadcrumbs(view)}
${articleHero(view)}
${adSlot('articleTop')}
<div class="article-layout"><article>
${body}
</article><nav class="article-toc" data-toc aria-label="${bn ? 'সূচিপত্র' : 'Table of contents'}">${tocHtml}</nav></div>
${tagList(view)}
${authorBox(view)}
${subscribeBox(view.language)}
${adSlot('articleBottom')}
${relatedPosts(view, posts)}
</main>
${footer()}
${bn ? '' : '<script src="/assets/js/translations.js" defer></script>\n'}
<script src="/assets/js/i18n.js" defer></script>
<script src="/assets/js/premium.js" defer></script>
<script src="/assets/js/subscribe.js" defer></script>
${/\{\{sim:/.test(view.body) ? '<script src="/assets/js/simulations.js?v=2" defer></script>\n' : ''}
${adsEnabled() ? '<script src="/assets/js/ads.js" defer></script>' : ''}
</body>
</html>
`;
}
module.exports = { articlePage };

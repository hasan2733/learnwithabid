'use strict';
const { esc, dateTime, tag, coverSrcset } = require('../atoms/html');
/** THE one BlogCard component — identical on home, blog index and related. */
function blogCard(p, lang = 'en', index = 99) {
  const bn = lang === 'bn';
  const title = bn && p.titleBn ? p.titleBn : p.title;
  const excerpt = bn && p.excerptBn ? p.excerptBn : p.excerpt;
  const url = bn && p.bnUrl ? p.bnUrl : p.url;
  return `<article class="blog-card post-card" data-blog-card data-title="${esc(title)}" data-category="${esc(p.category||p.badge)}" data-tags="${esc(p.tags.join(','))}" data-series="${esc(p.series||'')}" data-date="${esc(p.date)}" data-reading="${p.readingMinutes}">
  ${p.cover ? `<a class="blog-card-media" href="${esc(url)}" tabindex="-1" aria-label="${bn ? 'আর্টিকেল পড়ুন' : 'Read article'}: ${esc(title)}"><img class="card-cover" src="${esc(p.cover)}"${coverSrcset(p.cover, '(max-width: 640px) calc(100vw - 32px), (max-width: 1020px) 50vw, 400px')} alt="" width="1200" height="630" ${index === 0 ? 'loading="eager" fetchpriority="high"' : 'loading="lazy"'} decoding="async"></a>` : ''}
  <div class="blog-card-body post-cover">
    <div class="blog-card-meta post-meta"><span class="post-tag">${esc(p.category || p.badge)}</span>${dateTime(p.date)}</div>
    <div class="tag-row">${p.tags.slice(0, 3).map(tag).join('')}</div>
    <h3 class="post-title"><a href="${esc(url)}"${p.titleBn ? ` data-bn="${esc(p.titleBn)}"` : ''}>${esc(title)}</a></h3>
    <p class="post-excerpt"${p.excerptBn ? ` data-bn="${esc(p.excerptBn)}"` : ''}>${esc(excerpt)}</p>
    <div class="blog-card-footer post-footer"><a class="read-more" href="${esc(url)}" aria-label="${bn ? 'আর্টিকেল পড়ুন' : 'Read article'}: ${esc(title)}">${bn ? 'আর্টিকেল পড়ুন' : 'Read article'}<span class="arrow"></span></a></div>
  </div>
</article>`;
}
const homeCard = (p, i) => blogCard(p, 'en', i);
const blogIndexCard = (p, i) => blogCard(p, 'en', i);
module.exports = { blogCard, homeCard, blogIndexCard };

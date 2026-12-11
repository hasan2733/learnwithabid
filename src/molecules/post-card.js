'use strict';
const { esc, dateTime, tag } = require('../atoms/html');
/** One card molecule, two layout variants — same data/form for every post. */
const coverImg = p => p.cover ? `<img class="card-cover" src="${esc(p.cover)}" alt="${esc(p.coverAlt)}" width="1200" height="630" loading="lazy" decoding="async">` : '';
const homeCard = p => `        <article class="post-card">
          ${coverImg(p)}
          <div class="post-cover">
            <div class="post-meta"><span class="post-tag">${esc(p.badge)}</span><span class="post-time">${dateTime(p.date)}</span></div>
            <h2 class="post-title"><a href="${esc(p.url)}"${p.titleBn ? ` data-bn="${esc(p.titleBn)}"` : ''}>${esc(p.title)}</a></h2>
            <p class="post-excerpt"${p.excerptBn ? ` data-bn="${esc(p.excerptBn)}"` : ''}>${esc(p.excerpt)}</p>
            <div class="post-footer"><a href="${esc(p.url)}" class="read-more" aria-label="Read article: ${esc(p.title)}">Read article<span class="arrow"></span></a></div>
          </div>
        </article>`;
const blogCard = p => `        <a class="post-card" href="${esc(p.url)}" aria-label="Read article: ${esc(p.title)}">
          ${coverImg(p)}
          <div class="post-cover"><div class="tag-row">${p.tags.slice(0, 3).map(tag).join('')}</div>
          <h3${p.titleBn ? ` data-bn="${esc(p.titleBn)}"` : ''}>${esc(p.title)}</h3>
          <p${p.excerptBn ? ` data-bn="${esc(p.excerptBn)}"` : ''}>${esc(p.excerpt)}</p>
          <div class="meta">${dateTime(p.date)}<span class="read">Read →</span></div></div>
        </a>`;
module.exports = { homeCard, blogCard };

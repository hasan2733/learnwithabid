'use strict';
const { esc } = require('../atoms/html');
const breadcrumbs = p => {
  const bn = p.language === 'bn';
  const isDb = String(p.category || p.badge || '').toLowerCase() === 'databases';
  const hub = isDb ? `<li><a href="${bn ? '/bn/databases.html' : '/databases.html'}">${bn ? 'ডেটাবেস' : 'Databases'}</a></li>` : '';
  return `<nav class="breadcrumbs" aria-label="Breadcrumb"><ol>
  <li><a href="/">${bn ? 'হোম' : 'Home'}</a></li><li><a href="/blogs.html">${bn ? 'ব্লগ' : 'Blog'}</a></li>${hub}
  <li aria-current="page">${esc(p.badge)}</li></ol></nav>`;
};
const tagList = p => p.tags.length ? `<nav class="tags" aria-label="Article tags">${p.tags.map(t => `<a rel="tag" href="/blogs.html?tag=${encodeURIComponent(t)}">${esc(t)}</a>`).join('')}</nav>` : '';
module.exports = { breadcrumbs, tagList };

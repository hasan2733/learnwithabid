'use strict';
const { esc } = require('../atoms/html');
const breadcrumbs = p => `<nav class="breadcrumbs" aria-label="Breadcrumb"><ol>
  <li><a href="/">Home</a></li><li><a href="/blogs.html">Blog</a></li>
  <li aria-current="page">${esc(p.badge)}</li></ol></nav>`;
const tagList = p => p.tags.length ? `<nav class="tags" aria-label="Article tags">${p.tags.map(t => `<a rel="tag" href="/blogs.html?tag=${encodeURIComponent(t)}">${esc(t)}</a>`).join('')}</nav>` : '';
module.exports = { breadcrumbs, tagList };

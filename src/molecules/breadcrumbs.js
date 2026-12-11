'use strict';
const { esc } = require('../atoms/html');
const breadcrumbs = p => `<nav class="breadcrumbs" aria-label="Breadcrumb"><ol>
  <li><a href="/">Home</a></li><li><a href="/blogs.html">Blog</a></li>
  <li aria-current="page">${esc(p.badge)}</li></ol></nav>`;
const tagList = p => p.tags.length ? `<div class="tags" aria-label="Tags">${p.tags.map(t => `<span>${esc(t)}</span>`).join('')}</div>` : '';
module.exports = { breadcrumbs, tagList };

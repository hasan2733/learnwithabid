'use strict';
/** Atoms: smallest reusable rendering primitives. */
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const badge = text => `<span class="badge">${esc(text || 'Article')}</span>`;
const tag = text => `<a class="tag" rel="tag" href="/blogs.html?tag=${encodeURIComponent(text)}" aria-label="More articles tagged ${esc(text)}">${esc(text)}</a>`;
function fmtDate(d) {
  const t = new Date(`${d}T00:00:00Z`);
  return Number.isNaN(t.getTime()) ? esc(d) : t.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
}
const dateTime = d => `<time datetime="${esc(d)}">${fmtDate(d)}</time>`;
const slugify = s => String(s || '').toLowerCase().normalize('NFKD').replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '') || 'section';
/** Covers that have 640w/800w WebP derivatives in assets/images (responsive srcset). */
const RESPONSIVE_COVERS = new Set([
  'backpropagation-cover', 'latent-diffusion-explained-cover', 'logistic-regression-cover',
  'pale-blue-dot-cover', 'sql-joins-cover', 'vision-transformer-explained-cover',
  'microprocessor-vs-microcontroller-cover','ridge-lasso-cover','q-learning-to-dqn-cover',
]);
function coverSrcset(cover, sizes) {
  const m = String(cover || '').match(/^(\/assets\/images\/)([a-z0-9-]+-cover)\.webp$/);
  if (!m || !RESPONSIVE_COVERS.has(m[2])) return '';
  const base = `${m[1]}${m[2]}`;
  return ` srcset="${base}-640.webp 640w, ${base}-800.webp 800w, ${base}.webp 1200w" sizes="${sizes}"`;
}
module.exports = { esc, badge, tag, fmtDate, dateTime, slugify, coverSrcset };

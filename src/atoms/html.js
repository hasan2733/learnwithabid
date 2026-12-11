'use strict';
/** Atoms: smallest reusable rendering primitives. */
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const badge = text => `<span class="badge">${esc(text || 'Article')}</span>`;
const tag = text => `<span class="tag">${esc(text)}</span>`;
function fmtDate(d) {
  const t = new Date(`${d}T00:00:00Z`);
  return Number.isNaN(t.getTime()) ? esc(d) : t.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
}
const dateTime = d => `<time datetime="${esc(d)}">${fmtDate(d)}</time>`;
const slugify = s => String(s || '').toLowerCase().normalize('NFKD').replace(/[^\p{L}\p{N}]+/gu, '-').replace(/^-+|-+$/g, '') || 'section';
module.exports = { esc, badge, tag, fmtDate, dateTime, slugify };

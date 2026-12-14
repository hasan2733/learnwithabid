'use strict';
const fs = require('fs'); const path = require('path');
const { parseFrontmatter } = require('./frontmatter');
/** Bangla translations live in content/translations/<slug>.bn.md
 *  (frontmatter: title, excerpt, badge; body: translated Markdown).
 *  Editable in Decap under "Bangla Translations". */
function loadTranslations(base) {
  const dir = path.join(base, 'content/translations');
  const map = {};
  if (!fs.existsSync(dir)) return map;
  for (const f of fs.readdirSync(dir).filter(x => x.endsWith('.bn.md'))) {
    const { data, body } = parseFrontmatter(fs.readFileSync(path.join(dir, f), 'utf8'), f);
    map[f.replace(/\.bn\.md$/, '')] = { title: data.title || '', excerpt: data.excerpt || '', badge: data.badge || '', coverAlt: data.cover_alt || '', body };
  }
  return map;
}
/** Attach translation info + alternate URLs to each post. */
function attachTranslations(posts, translations) {
  for (const p of posts) {
    const tr = translations[p.slug];
    if (tr) { p.titleBn = p.titleBn || tr.title; p.excerptBn = p.excerptBn || tr.excerpt; p.coverAltBn = p.coverAltBn || tr.coverAlt; p.translation = tr; }
    p.bnUrl = p.bnUrl || (tr ? `/bn/posts/${p.slug}.html` : '');
    p.enUrl = p.url;
  }
  return posts;
}
module.exports = { loadTranslations, attachTranslations };

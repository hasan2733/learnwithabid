'use strict';
const fs = require('fs'); const path = require('path');
const site = require('../config/site.config');
const { parseFrontmatter } = require('./frontmatter');
const { wordCount } = require('./markdown');
/** Normalize every post to ONE shape, whatever Decap/legacy frontmatter says. */
function normalize(data, slug, body) {
  const title = data.title || slug;
  const excerpt = data.excerpt || data.seo_description || '';
  const language = data.language || 'en'; // English is always the default/primary
  const url = data.external_url || `/posts/${slug}.html`;
  return {
    slug, title, body, url,
    date: data.date || '', updated: data.updated || data.date || '',
    author: data.author || site.author.name,
    badge: data.badge || 'Article', excerpt,
    category: data.category || ({'Machine Learning':'Machine Learning','Reinforcement Learning':'Machine Learning','Federated Learning':'Machine Learning','CSS':'Web Development','Tutorial':'Web Development','Astronomy & Philosophy':'Science'}[data.badge] || data.badge || 'Article'),
    series: data.series || '', seriesOrder: Number(data.series_order) || 0, coverCredit: data.cover_credit || '', coverSourceUrl: data.cover_source_url || '', coverLicense: data.cover_license || '', sim: data.sim || '',
    seoTitle: data.seo_title || `${title} — ${site.name}`,
    seoDescription: data.seo_description || excerpt,
    tags: String(data.tags || '').split(',').map(t => t.trim()).filter(Boolean),
    cover: data.cover || '', coverAlt: data.cover_alt || title, coverAltBn: data.cover_alt_bn || '',
    language, featured: data.featured === 'true', draft: data.draft === 'true',
    externalUrl: data.external_url || '', bnUrl: data.bn_url || '', titleBn: data.title_bn || '', excerptBn: data.excerpt_bn || '',
    canonical: data.canonical_url || `${site.url}${url}`,
    readingMinutes: Math.max(1, Math.round(wordCount(body) / 200)),
  };
}
function loadPosts(base) {
  const dir = path.join(base, 'content/posts');
  const posts = fs.readdirSync(dir).filter(f => f.endsWith('.md')).map(f => {
    const { data, body } = parseFrontmatter(fs.readFileSync(path.join(dir, f), 'utf8'), f);
    return normalize(data, f.replace(/\.md$/, '').replace(/^\d{4}-\d{2}-\d{2}-/, ''), body);
  }).filter(p => !p.draft).sort((a, b) => String(b.date).localeCompare(String(a.date)));
  if (!posts.length) throw new Error('No published posts found');
  return posts;
}
module.exports = { loadPosts, normalize };

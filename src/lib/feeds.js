'use strict';
const site = require('../config/site.config');
const { esc } = require('../atoms/html');
const { abs } = require('./seo');
function sitemap(posts) {
  const rows = [{ loc: `${site.url}/`, lastmod: posts[0]?.updated, priority: '1.0' },
    { loc: `${site.url}/blogs.html`, lastmod: posts[0]?.updated, priority: '0.9' },
    ...posts.map(p => ({ loc: p.canonical, lastmod: p.updated || p.date, priority: '0.8' })),
    ...posts.filter(p => p.bnUrl).map(p => ({ loc: abs(p.bnUrl), lastmod: p.updated || p.date, priority: '0.7' }))];
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n` +
    rows.map(r => `  <url><loc>${esc(r.loc)}</loc>${r.lastmod ? `<lastmod>${esc(r.lastmod)}</lastmod>` : ''}<priority>${r.priority}</priority></url>`).join('\n') + '\n</urlset>\n';
}
const robots = () => `User-agent: *\nAllow: /\nDisallow: /admin/\n\nSitemap: ${site.url}/sitemap.xml\n`;
function feed(posts) {
  return `<?xml version="1.0" encoding="UTF-8"?>\n<?xml-stylesheet type="text/xsl" href="/feed.xsl"?>\n<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom"><channel>` +
    `<title>${esc(site.name)}</title><link>${site.url}/</link><description>${esc(site.description)}</description>` +
    `<language>en</language><atom:link href="${site.url}/feed.xml" rel="self" type="application/rss+xml"/>\n` +
    posts.map(p => `<item><title>${esc(p.title)}</title><link>${esc(abs(p.url))}</link><guid isPermaLink="true">${esc(p.canonical)}</guid>` +
      `<description>${esc(p.excerpt)}</description>${p.tags.map(t => `<category>${esc(t)}</category>`).join('')}` +
      `<pubDate>${new Date(`${p.date}T00:00:00Z`).toUTCString()}</pubDate></item>`).join('\n') +
    '\n</channel></rss>\n';
}
module.exports = { sitemap, robots, feed };

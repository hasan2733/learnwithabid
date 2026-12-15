'use strict';
const site = require('../config/site.config');
const { esc } = require('../atoms/html');
const { abs } = require('./seo');
/** Image SEO: descriptive filenames + alt text are emitted as Google
 *  image-sitemap entries (cover + in-article figures) for every page. */
const humanizeFile = src => String(src || '').split('/').pop().replace(/\.[a-z0-9]+$/i, '')
  .replace(/[-_]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase()).trim();
function postImages(p, lang = 'en') {
  const seen = new Set(); const images = [];
  const add = (src, alt) => {
    if (!src) return;
    const loc = abs(src);
    if (seen.has(loc)) return;
    seen.add(loc);
    const caption = String(alt || '').trim() || humanizeFile(src);
    images.push({ loc, title: caption, caption });
  };
  add(p.cover, (lang === 'bn' && p.coverAltBn) || p.coverAlt || p.title);
  const body = lang === 'bn' && p.translation ? p.translation.body : p.body;
  for (const m of String(body || '').matchAll(/!\[([^\]]*)\]\((https?:[^)\s]+|\/[^)\s]+)\)/g)) add(m[2], m[1]);
  return images;
}
const imageTags = images => (images || []).map(i =>
  `<image:image><image:loc>${esc(i.loc)}</image:loc><image:title>${esc(i.title)}</image:title><image:caption>${esc(i.caption)}</image:caption></image:image>`).join('');
function sitemap(posts) {
  const alt = p => p.bnUrl ? [['en', abs(p.enUrl || p.url)], ['bn', abs(p.bnUrl)], ['x-default', abs(p.enUrl || p.url)]] : [];
  const covers = posts.map(p => postImages(p)[0]).filter(Boolean);
  const aboutAlt = [['en', `${site.url}/about.html`], ['bn', `${site.url}/bn/about.html`], ['x-default', `${site.url}/about.html`]];
  const rows = [{ loc: `${site.url}/`, lastmod: posts[0]?.updated, images: covers },
    { loc: `${site.url}/about.html`, lastmod: posts[0]?.updated, alt: aboutAlt },
    { loc: `${site.url}/bn/about.html`, lastmod: posts[0]?.updated, alt: aboutAlt },
    { loc: `${site.url}/blogs.html`, lastmod: posts[0]?.updated, images: covers },
    { loc: `${site.url}/databases.html`, lastmod: posts.filter(p => String(p.category || p.badge || '').toLowerCase() === 'databases')[0]?.updated || posts[0]?.updated, alt: [['en', `${site.url}/databases.html`], ['bn', `${site.url}/bn/databases.html`], ['x-default', `${site.url}/databases.html`]], images: posts.filter(p => String(p.category || p.badge || '').toLowerCase() === 'databases').map(p => postImages(p)[0]).filter(Boolean) },
    { loc: `${site.url}/bn/databases.html`, lastmod: posts.filter(p => String(p.category || p.badge || '').toLowerCase() === 'databases')[0]?.updated || posts[0]?.updated, alt: [['en', `${site.url}/databases.html`], ['bn', `${site.url}/bn/databases.html`], ['x-default', `${site.url}/databases.html`]], images: posts.filter(p => String(p.category || p.badge || '').toLowerCase() === 'databases').map(p => postImages(p, 'bn')[0]).filter(Boolean) },
    { loc: `${site.url}/glossary.html`, lastmod: posts[0]?.updated },
    { loc: `${site.url}/embedded-iot.html`, lastmod: posts[0]?.updated, alt: [['en', `${site.url}/embedded-iot.html`], ['bn', `${site.url}/bn/embedded-iot.html`], ['x-default', `${site.url}/embedded-iot.html`]] },
    { loc: `${site.url}/bn/embedded-iot.html`, lastmod: posts[0]?.updated, alt: [['en', `${site.url}/embedded-iot.html`], ['bn', `${site.url}/bn/embedded-iot.html`], ['x-default', `${site.url}/embedded-iot.html`]] },
    { loc: `${site.url}/feed.html`, lastmod: posts[0]?.updated },
    { loc: `${site.url}/computer-vision.html`, lastmod: posts[0]?.updated, images: posts.filter(p => ['Computer Vision', 'Generative AI'].includes(p.category)).map(p => postImages(p)[0]).filter(Boolean) },
    ...posts.map(p => ({ loc: p.canonical, lastmod: p.updated || p.date, alt: alt(p), images: postImages(p) })),
    ...posts.filter(p => p.bnUrl).map(p => ({ loc: abs(p.bnUrl), lastmod: p.updated || p.date, alt: alt(p), images: postImages(p, 'bn') }))];
  return `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">\n` +
    rows.map(r => `  <url><loc>${esc(r.loc)}</loc>${r.lastmod ? `<lastmod>${esc(r.lastmod)}</lastmod>` : ''}` +
      (r.alt || []).map(([lang, href]) => `<xhtml:link rel="alternate" hreflang="${lang}" href="${esc(href)}"/>`).join('') +
      imageTags(r.images) + '</url>').join('\n') + '\n</urlset>\n';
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

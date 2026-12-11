// LearnWithAbid static build — zero dependencies.
// Reads content/posts/*.md (edited via /admin Decap CMS), regenerates:
//   - post cards inside index.html / blogs.html (between POSTS markers)
//   - posts/<slug>.html article pages (skipped for external_url posts)
//   - sitemap.xml, robots.txt, feed.xml
const fs = require('fs');
const path = require('path');
const BASE = __dirname;
const SITE = 'https://learnwithabid.tech';

const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

function parsePost(file) {
  const raw = fs.readFileSync(file, 'utf8');
  const m = raw.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (!m) throw new Error(`Missing frontmatter: ${file}`);
  const data = {};
  let key = null;
  for (const line of m[1].split('\n')) {
    const kv = line.match(/^([A-Za-z_]+):\s?(.*)$/);
    if (kv) { key = kv[1]; data[key] = kv[2].trim(); }
    else if (key && /^\s+/.test(line)) data[key] += ' ' + line.trim();
  }
  for (const k of Object.keys(data)) {
    let v = data[k];
    if (/^".*"$/.test(v) || /^'.*'$/.test(v)) v = v.slice(1, -1);
    data[k] = v;
  }
  const slug = path.basename(file, '.md').replace(/^\d{4}-\d{2}-\d{2}-/, '');
  return { ...data, slug, body: m[2].trim(),
    tags: String(data.tags || '').split(',').map(t => t.trim()).filter(Boolean),
    draft: data.draft === 'true', featured: data.featured === 'true',
    url: data.external_url || `/posts/${slug}.html` };
}

// Minimal, safe Markdown subset (everything is HTML-escaped first).
function inline(s) {
  return esc(s)
    .replace(/!\[([^\]]*)\]\((https?:[^)\s]+|\/[^)\s]+)\)/g, '<img src="$2" alt="$1" loading="lazy">')
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+|\/[^)\s]+|#[^)\s]+)\)/g, '<a href="$2">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}
function md(src) {
  const out = []; let list = null, code = null, quote = [];
  const flushList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  const flushQuote = () => { if (quote.length) { out.push(`<blockquote>${quote.map(inline).join('<br>')}</blockquote>`); quote = []; } };
  for (const line of src.split('\n')) {
    if (code !== null) { if (/^```/.test(line)) { out.push(`<pre><code>${esc(code.join('\n'))}</code></pre>`); code = null; } else code.push(line); continue; }
    if (/^```/.test(line)) { flushList(); flushQuote(); code = []; continue; }
    const h = line.match(/^(#{1,4})\s+(.*)/);
    if (h) { flushList(); flushQuote(); const n = Math.min(h[1].length + 1, 4); out.push(`<h${n}>${inline(h[2].replace(/\*\*/g, ''))}</h${n}>`); continue; }
    if (/^\s*---+\s*$/.test(line)) { flushList(); flushQuote(); out.push('<hr>'); continue; }
    if (/^>\s?/.test(line)) { flushList(); quote.push(line.replace(/^>\s?/, '')); continue; }
    const li = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)/);
    if (li) { flushQuote(); const t = /^\s*\d+\./.test(line) ? 'ol' : 'ul'; if (list !== t) { flushList(); out.push(`<${t}>`); list = t; } out.push(`<li>${inline(li[1])}</li>`); continue; }
    flushList(); flushQuote();
    if (line.trim()) out.push(`<p>${inline(line.trim())}</p>`);
  }
  flushList(); flushQuote();
  if (code !== null) out.push(`<pre><code>${esc(code.join('\n'))}</code></pre>`);
  return out.join('\n');
}

const postsDir = path.join(BASE, 'content/posts');
const posts = fs.readdirSync(postsDir).filter(f => f.endsWith('.md'))
  .map(f => parsePost(path.join(postsDir, f)))
  .filter(p => !p.draft)
  .sort((a, b) => String(b.date).localeCompare(String(a.date)));
if (!posts.length) throw new Error('No published posts found');

const fmtDate = d => { const t = new Date(d + 'T00:00:00Z'); return isNaN(t) ? esc(d) : t.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }); };

const cardHome = p => `        <article class="post-card">
          <div class="post-cover">
            <div class="post-meta"><span class="post-tag">${esc(p.badge || 'Article')}</span><span class="post-time">${fmtDate(p.date)}</span></div>
            <h2 class="post-title">${esc(p.title)}</h2>
            <p class="post-excerpt">${esc(p.excerpt)}</p>
            <div class="post-footer"><a href="${esc(p.url)}" class="read-more">Read article<span class="arrow"></span></a></div>
          </div>
        </article>`;

const cardBlog = p => `        <a class="post-card" href="${esc(p.url)}">
          <div class="tag-row">${p.tags.slice(0, 3).map(t => `<span class="tag">${esc(t)}</span>`).join('')}</div>
          <h3>${esc(p.title)}</h3>
          <p>${esc(p.excerpt)}</p>
          <div class="meta"><span>${fmtDate(p.date)}</span><span class="read">Read →</span></div>
        </a>`;

function inject(file, marker, html) {
  const fp = path.join(BASE, file);
  let s = fs.readFileSync(fp, 'utf8');
  const re = new RegExp(`(<!-- ${marker}:START -->)[\\s\\S]*?(<!-- ${marker}:END -->)`);
  if (!re.test(s)) throw new Error(`${file}: missing ${marker} markers`);
  s = s.replace(re, `$1\n${html}\n        $2`);
  fs.writeFileSync(fp, s);
}
inject('index.html', 'POSTS', posts.map(cardHome).join('\n'));
inject('blogs.html', 'POSTS', posts.map(cardBlog).join('\n'));
{ // post count pill
  const fp = path.join(BASE, 'blogs.html'); let s = fs.readFileSync(fp, 'utf8');
  s = s.replace(/<b id="postCount">\d+<\/b> Posts?/, `<b id="postCount">${posts.length}</b> Posts`);
  fs.writeFileSync(fp, s);
}

// Article pages
const articleCss = `:root{--bg:#f7f4ec;--paper:#fffdf7;--ink:#1c2430;--ink-soft:#3d4756;--muted:#6b7686;--accent:#0e6b62;--accent-soft:#e3efe9;--line:#ddd5c3;--code-bg:#f0ead9;--serif:"Noto Serif Bengali",serif;--sans:"Hind Siliguri",system-ui,sans-serif;--mono:"IBM Plex Mono",monospace}
@media(prefers-color-scheme:dark){:root{--bg:#10141a;--paper:#171d26;--ink:#e8e4d8;--ink-soft:#c4cbd6;--muted:#8b95a5;--accent:#3fbfae;--accent-soft:#14332e;--line:#2a3342;--code-bg:#1c2430}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);line-height:1.75}
a{color:var(--accent)}header{border-bottom:1px solid var(--line);background:var(--paper)}
.nav{max-width:900px;margin:0 auto;padding:14px 20px;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
.brand{font-family:var(--serif);font-weight:700;color:var(--ink);text-decoration:none;font-size:1.15rem}
.nav-links a{margin-left:18px;text-decoration:none;color:var(--ink-soft);font-weight:600}
main{max-width:780px;margin:0 auto;padding:40px 20px 70px}
.badge{display:inline-block;background:var(--accent-soft);color:var(--accent);padding:2px 12px;border-radius:999px;font-size:.85rem;font-weight:700}
h1{font-family:var(--serif);line-height:1.3;font-size:2.1rem;margin:.5em 0 .3em}
.meta{color:var(--muted);margin-bottom:28px}.cover{width:100%;border-radius:14px;margin:10px 0 26px}
article h2,article h3,article h4{font-family:var(--serif);line-height:1.4;margin:1.6em 0 .5em}
article img{max-width:100%;border-radius:10px}code{font-family:var(--mono);background:var(--code-bg);padding:1px 6px;border-radius:5px;font-size:.92em}
pre{background:var(--code-bg);padding:16px;border-radius:10px;overflow-x:auto}pre code{background:none;padding:0}
blockquote{border-left:4px solid var(--accent);margin:1.2em 0;padding:.4em 1em;color:var(--ink-soft);background:var(--paper)}
.tags{margin-top:36px}.tags span{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:2px 12px;margin:0 6px 8px 0;font-size:.85rem;color:var(--ink-soft)}
footer{border-top:1px solid var(--line);padding:22px 20px;text-align:center;color:var(--muted)}footer a{margin:0 10px}`;

fs.mkdirSync(path.join(BASE, 'posts'), { recursive: true });
for (const p of posts) {
  if (p.external_url) continue;
  const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>${esc(p.title)} — LearnWithAbid</title>
<meta name="description" content="${esc(p.excerpt)}">
<link rel="canonical" href="${SITE}${esc(p.url)}">
<meta property="og:title" content="${esc(p.title)}"><meta property="og:description" content="${esc(p.excerpt)}"><meta property="og:type" content="article">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@300;400;500;600;700&family=Noto+Serif+Bengali:wght@500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>${articleCss}</style>
</head>
<body>
<header><div class="nav"><a class="brand" href="/">LearnWithAbid</a>
<nav class="nav-links"><a href="/">Home</a><a href="/blogs.html">Blog</a><a href="https://abidhasan27.me" target="_blank" rel="noopener">Portfolio</a></nav></div></header>
<main>
<span class="badge">${esc(p.badge || 'Article')}</span>
<h1>${esc(p.title)}</h1>
<p class="meta">${fmtDate(p.date)} · Abid Hasan</p>
${p.cover ? `<img class="cover" src="${esc(p.cover)}" alt="">` : ''}
<article>
${md(p.body)}
</article>
<div class="tags">${p.tags.map(t => `<span>${esc(t)}</span>`).join('')}</div>
<p><a href="/blogs.html">← All posts</a></p>
</main>
<footer>© LearnWithAbid · <a href="https://abidhasan27.me">Portfolio</a><a href="https://github.com/hasan2733">GitHub</a></footer>
</body>
</html>
`;
  fs.writeFileSync(path.join(BASE, 'posts', p.slug + '.html'), html);
}

// sitemap / robots / feed
const urls = ['/', '/blogs.html', ...posts.map(p => p.url)];
fs.writeFileSync(path.join(BASE, 'sitemap.xml'),
  `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n` +
  urls.map(u => `  <url><loc>${SITE}${esc(u)}</loc></url>`).join('\n') + `\n</urlset>\n`);
fs.writeFileSync(path.join(BASE, 'robots.txt'), `User-agent: *\nAllow: /\nDisallow: /admin/\nSitemap: ${SITE}/sitemap.xml\n`);
fs.writeFileSync(path.join(BASE, 'feed.xml'),
  `<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0"><channel><title>LearnWithAbid</title><link>${SITE}/</link><description>Tech blog by Abid Hasan</description>\n` +
  posts.map(p => `<item><title>${esc(p.title)}</title><link>${SITE}${esc(p.url)}</link><description>${esc(p.excerpt)}</description><pubDate>${new Date(p.date + 'T00:00:00Z').toUTCString()}</pubDate></item>`).join('\n') +
  `\n</channel></rss>\n`);
console.log(`Built ${posts.length} posts (${posts.filter(p => !p.external_url).length} article pages).`);

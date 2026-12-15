'use strict';
const { esc, slugify } = require('../atoms/html');
/* Intrinsic sizes so width/height reserve the true ratio (no CLS, no letterbox). */
const IMG_SIZE = {
  '/assets/images/backpropagation-diagram.webp': [1200, 700],
  '/assets/images/latent-diffusion-explained-diagram.webp': [870, 426],
  '/assets/images/logistic-regression-diagram.webp': [1100, 761],
  '/assets/images/sql-joins-diagram.webp': [1200, 700],
  '/assets/images/vision-transformer-explained-diagram.webp': [1000, 949],
  '/assets/images/ridge-lasso-paths.webp': [1200, 776],
  '/assets/images/ridge-lasso-alpha.webp': [1200, 785],
  '/assets/images/federated-learning-process.webp': [906, 435],
  '/assets/images/u-net-diagram.webp': [711, 360],
  '/assets/images/css-animations-easing.svg': [1200, 675],
  '/assets/images/gcn-diagram.svg': [1200, 675],
  '/assets/images/explainable-ai-gradcam.webp': [1200, 700],
  '/assets/images/dbscan-eps-neighbourhood.svg': [1200, 630],
  '/assets/images/q-learning-to-dqn-diagram.svg': [1200, 700],
};
const imgTag = (alt, src) => { const [w, h] = IMG_SIZE[src] || (src.includes('/assets/figures/') ? [960, 540] : [1200, 560]);
  const clean = String(alt || '').trim();
  const generic = /^(image|photo|picture|diagram|figure|cover|img|screenshot)$/i.test(clean);
  const text = clean && !generic ? clean : src.split('/').pop().replace(/\.[a-z0-9]+$/i, '')
    .replace(/[-_]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
  // Image SEO guard above: never ship empty/generic alt; descriptive
  // kebab-case filenames (sql-joins-diagram.webp) become the fallback alt.
  return `<img src="${src}" alt="${text}" width="${w}" height="${h}" loading="lazy" decoding="async">`; };
/** Safe Markdown subset: HTML is escaped first, then formatting applied.
 *  Supports headings (with ids), tables, lists, quotes, code, images, links.
 *  The first H1 is dropped because the article template renders the title. */
function inline(s) {
  return esc(s)
    .replace(/!\[([^\]]*)\]\((https?:[^)\s]+|\/[^)\s]+)\)/g, (m, alt, src) => imgTag(alt, src))
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\[([^\]]+)\]\((\/[^)\s]+|#[^)\s]+|[^)\s]+\.html(?:#[^)\s]+)?)\)/g, '<a href="$2">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');
}
const cells = line => line.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
function markdown(src) {
  const out = []; let list = null, code = null, quote = [], table = [], droppedH1 = false;
  const flushList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  const flushQuote = () => { if (quote.length) { out.push(`<blockquote>${quote.map(inline).join('<br>')}</blockquote>`); quote = []; } };
  const flushTable = () => {
    if (!table.length) return;
    const [head, ...rows] = table;
    out.push('<div class="table-wrap"><table><thead><tr>' + head.map(c => `<th scope="col">${inline(c)}</th>`).join('') + '</tr></thead><tbody>' +
      rows.map(r => '<tr>' + r.map(c => `<td>${inline(c)}</td>`).join('') + '</tr>').join('') + '</tbody></table></div>');
    table = [];
  };
  const flushAll = () => { flushList(); flushQuote(); flushTable(); };
  for (const line of String(src).replace(/<!--\s*FIGURE:[\s\S]*?-->/g, '').split(/\r?\n/)) {
    const sim = line.trim().match(/^\{\{sim:([a-z-]+)\}\}$/);
    if (sim && code === null) { flushAll(); const name = {'sql-joins':'sql','logistic-regression':'logistic'}[sim[1]] || sim[1]; out.push(`<div data-sim="${name}"></div>`); continue; }
    if (code !== null) { if (/^```/.test(line)) { out.push(`<pre><code class="language-${esc(code.lang||'text')}">${esc(code.join('\n'))}</code></pre>`); code = null; } else code.push(line); continue; }
    const fence = line.match(/^```(\w+)?/); if (fence) { flushAll(); code = []; code.lang = fence[1] || ''; continue; }
    if (/^\s*\|.*\|\s*$/.test(line)) {
      if (/^\s*\|[\s:|-]+\|\s*$/.test(line)) continue;
      flushList(); flushQuote(); table.push(cells(line)); continue;
    }
    flushTable();
    const h = line.match(/^(#{1,4})\s+(.*)/);
    if (h) {
      flushList(); flushQuote();
      if (h[1].length === 1 && !droppedH1) { droppedH1 = true; continue; }
      const n = Math.min(Math.max(h[1].length, 2), 4);
      const text = h[2].replace(/\*\*/g, '');
      out.push(`<h${n} id="${slugify(text)}">${inline(text)}</h${n}>`); continue;
    }
    if (/^\s*---+\s*$/.test(line)) { flushAll(); out.push('<hr>'); continue; }
    if (/^>\s?/.test(line)) { flushList(); quote.push(line.replace(/^>\s?/, '')); continue; }
    const li = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)/);
    if (li) { flushQuote(); const t = /^\s*\d+\./.test(line) ? 'ol' : 'ul'; if (list !== t) { flushList(); out.push(`<${t}>`); list = t; } out.push(`<li>${inline(li[1])}</li>`); continue; }
    flushList(); flushQuote();
    const imgOnly = line.trim().match(/^!\[([^\]]*)\]\((\/[^)\s]+)\)$/);
    if (imgOnly) { out.push(`<figure><a href="${imgOnly[2]}" aria-label="Enlarge figure">${imgTag(imgOnly[1], imgOnly[2])}</a></figure>`); continue; }
    if (line.trim()) out.push(`<p>${inline(line.trim())}</p>`);
  }
  flushAll();
  if (code !== null) out.push(`<pre><code>${esc(code.join('\n'))}</code></pre>`);
  return out.join('\n');
}
const wordCount = s => String(s).replace(/[#>*`\-|\[\]()]/g, ' ').split(/\s+/).filter(Boolean).length;
module.exports = { markdown, inline, wordCount };

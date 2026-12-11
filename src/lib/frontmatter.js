'use strict';
/** Minimal YAML-frontmatter parser for the flat fields Decap writes. */
function parseFrontmatter(raw, file = 'post') {
  const m = String(raw).match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/);
  if (!m) throw new Error(`Missing frontmatter: ${file}`);
  const data = {}; let key = null;
  for (const line of m[1].split(/\r?\n/)) {
    const kv = line.match(/^([A-Za-z_]+):\s?(.*)$/);
    if (kv) { key = kv[1]; data[key] = kv[2].trim(); }
    else if (key && /^\s+/.test(line)) data[key] += ` ${line.trim()}`;
  }
  for (const k of Object.keys(data)) {
    let v = data[k];
    if (/^".*"$/.test(v) || /^'.*'$/.test(v)) v = v.slice(1, -1);
    data[k] = v;
  }
  return { data, body: m[2].trim() };
}
module.exports = { parseFrontmatter };

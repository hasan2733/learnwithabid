# PWA / offline — LearnWithAbid

- Manifest: `assets/icons/manifest.webmanifest` (linked from every page head via `src/lib/seo.js`), icons 192/512 PNG + SVG logo, theme `#0e6b62`, background `#f7f4ec`, shortcuts to All blogs + Backpropagation.
- Service worker: `/sw.js`, registered from `assets/js/i18n.js` (loaded site-wide; skipped in `/admin/`).
  - Precache: home, blogs, offline page, manifest/icons, core CSS/JS.
  - Navigations: network-first, then cached page, then `/offline.html`.
  - Images: cache-first. Other same-origin assets: stale-while-revalidate.
  - Cross-origin (Google Fonts) and `/admin/` are never intercepted.
- Offline page: `/offline.html` (noindex, EN + Bangla, auto-reloads when back online).
- Updating: bump `VERSION` in `sw.js` to purge old caches on the next visit.
- Installability needs HTTPS (GitHub Pages custom domain already serves it) + a visit in Chrome/Edge; iOS uses Share → Add to Home Screen.

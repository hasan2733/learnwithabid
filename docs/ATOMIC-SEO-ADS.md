# Atomic structure, SEO and ads

## Atomic design layout

- `src/config/site.config.js` — site identity, SEO defaults, **ad IDs**
- `src/atoms/` — `html.js`: escape, badge, tag, date, slugify
- `src/molecules/` — post cards, breadcrumbs/tag list, **ad slot**
- `src/organisms/` — header, footer, article hero, related posts
- `src/templates/article-template.js` — the ONE template every post uses
- `src/pages/build-site.js` — page builder (home, blog index, articles,
  legacy-page patch, About anchor fix, sitemap/robots/feed)
- `src/lib/` — frontmatter, Markdown, post normalization, SEO, feeds
- `assets/css/article.css`, `assets/css/ads.css`, `assets/js/ads.js`

Every post has the same frontmatter form (see `admin/config.yml`):
title, date, updated, author, badge, excerpt, seo_title, seo_description,
tags, cover, cover_alt, language, featured, draft, external_url, body.
Missing optional fields get safe defaults at build time, so old and new
posts always render in the same form. The legacy Federated Learning HTML
keeps its URL and receives the same SEO head + ad slot during build.

## SEO included

Per-page title/description/canonical/robots, Open Graph, Twitter cards,
JSON-LD (`WebSite`, `Person`, `Blog`, `BlogPosting`, `BreadcrumbList`,
`ItemList`), RSS alternate link, `sitemap.xml` with lastmod/priority,
`robots.txt`, `feed.xml` with categories, semantic headings with ids,
image alt text, breadcrumbs and related-article internal links.
The About nav anchor (`#about`) is fixed at build time and scroll-offset.

## Turning ads on (needs Allu's AdSense IDs)

1. Get approved in Google AdSense for `learnwithabid.tech`.
2. In `src/config/site.config.js` set `ads.enabled: true`,
   `ads.publisherId: 'ca-pub-…'`, and each `ads.slots.*` ID.
3. Add the real line to `/ads.txt`.
4. Push — slots (home, blog index, article top/in-content/bottom, legacy)
   appear in reserved, labelled boxes with no layout shift.

Until then no ad script loads and no empty boxes show.

## Language (English default / Bangla toggle)

English is the default everywhere. The **বাংলা** button in the nav switches
UI, About, blog listing and cards to Bangla (dictionary in
`src/i18n/ui.json`, generated to `assets/js/translations.js`); the choice
persists in `localStorage`. Articles have real translated versions:
English at `/posts/<slug>.html`, Bangla at `/bn/posts/<slug>.html` from
`content/translations/<slug>.bn.md` (editable in Decap under
"Bangla Translations"), linked with `hreflang` en/bn/x-default and
self-canonicals. The Federated Learning guide is English-primary at
`/posts/federated-learning-guide.html`; its full Bangla book keeps the
legacy URL as the Bangla version.

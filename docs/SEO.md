# LearnWithAbid SEO — what is done, and what only Allu can do

Technical SEO is implemented in the build (`src/lib/seo.js`, `src/lib/feeds.js`):
canonical + hreflang (en/bn/x-default) on every article, Open Graph/Twitter cards
with 1200×630 raster images (SVG covers map to `assets/images/og/<slug>.png`),
BlogPosting/WebSite/Person/Breadcrumb JSON-LD, sitemap with hreflang alternates,
robots.txt, RSS, custom 404, lazy images with dimensions, cover preload.
No one can guarantee Google rankings; the steps below are how the site gets
discovered, indexed and measured.

## Allu: one-time setup (15 minutes)

1. **Google Search Console** — https://search.google.com/search-console
   - Add property → **Domain** → `learnwithabid.tech`.
   - Verify with the DNS TXT record Google shows (add it where the domain's DNS
     is managed), or use the URL-prefix property + HTML tag if DNS is awkward.
   - Sitemaps → submit `https://learnwithabid.tech/sitemap.xml`.
   - URL Inspection → paste each new article URL → **Request indexing**
     (a few per day; start with Backpropagation, SQL JOINs, Logistic Regression).
2. **Bing Webmaster Tools** — https://www.bing.com/webmasters
   - Import the site from Google Search Console (one click), submit the same sitemap.
3. **www subdomain** — `www.learnwithabid.tech` currently does not resolve.
   Add a DNS CNAME `www` → `hasan2733.github.io`, then in the repo
   Settings → Pages set the custom domain (GitHub redirects www → apex).
4. **Backlinks you control** — link the blog from your portfolio
   (abidhasan27.me), GitHub profile README, LinkedIn profile/featured section,
   and the artificial-intelligence repo README. One relevant link beats ten
   random ones.

## Every new article

- Title = the search phrase first ("SQL JOINs Explained with Examples").
- `seo_description` 140–160 characters, one clear promise.
- Link 2–3 related older articles inside the text (and update one old article
  to link back). Internal links are how Google finds and weighs pages.
- Real/sourced cover image with descriptive `cover_alt`.
- After publishing: Search Console → URL Inspection → Request indexing.
- Share it once where the audience is (LinkedIn, a relevant community) with a
  genuine summary — not link spam.

## Monthly check (Search Console → Performance)

- Queries with impressions but low CTR → improve that article's title/description.
- Pages stuck "Discovered – currently not indexed" → add internal links to them.
- Average position 8–20 queries → expand that article (more examples, FAQ-style
  headings) instead of writing a new one.

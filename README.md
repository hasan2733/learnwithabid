# LearnWithAbid

Tech blog of Abid Hasan — **https://learnwithabid.tech**
Portfolio lives separately at https://abidhasan27.me; its Blog link points here,
so all articles live in one place on this domain.

## Writing / editing posts (admin panel)

1. Open **https://learnwithabid.tech/admin/**
2. Log in with GitHub (account `hasan2733`).
3. **Blog Posts → New Blog Post**, write in the editor, then **Publish**.
4. The post is committed to `content/posts/`; GitHub Actions rebuilds the
   site and it goes live in about a minute.

Every post uses the same form (title, date, updated, author, badge, excerpt,
SEO title/description, tags, cover + alt text, language, featured, draft)
and renders through one article template. Drafts stay hidden; images upload
to `assets/uploads/`.

## Atomic structure, SEO and ads

The build is split into atomic modules — config → atoms → molecules →
organisms → templates → pages — under `src/`. SEO (meta/canonical/Open
Graph/Twitter/JSON-LD/sitemap/robots/RSS) is generated for home, blog index,
every article and the legacy Federated Learning page (same URL).

Ad slots (home, blog index, article top/in-content/bottom, legacy) are
built in but **off** until real AdSense IDs are added. See
[`docs/ATOMIC-SEO-ADS.md`](docs/ATOMIC-SEO-ADS.md) for the layout and the
exact steps/IDs needed to turn ads on.

## Local preview

```bash
node build.js
python3 -m http.server 8000   # then open http://localhost:8000
```

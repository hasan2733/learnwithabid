# LearnWithAbid

Tech blog of Abid Hasan — **https://learnwithabid.tech**
Portfolio lives separately at https://abidhasan27.me; its Blog link points here,
so all articles live in one place on this domain.

## Writing / editing posts (admin panel)

1. Open **https://learnwithabid.tech/admin/**
2. Log in with GitHub (account `hasan2733`).
3. **Blog Posts → New Blog Post**, write in the editor, then **Publish**.
4. The post is committed to `content/posts/` in this repo; GitHub Actions
   rebuilds the site and it goes live in about a minute.

Drafts: tick **Draft** to hide a post from the site.
Images: upload in the editor; they are stored in `assets/uploads/`.

## How it works

- Static site on GitHub Pages (custom domain via `CNAME`).
- `content/posts/*.md` — one Markdown file per post (frontmatter + body).
  The legacy Federated Learning guide stays as HTML in `blogs/` and is listed
  via its `external_url`.
- `node build.js` (zero dependencies) regenerates post cards in `index.html`
  / `blogs.html`, article pages in `posts/`, plus `sitemap.xml`, `robots.txt`,
  and `feed.xml`.
- Admin is Decap CMS (`admin/`) with the GitHub backend. Authentication uses
  the same OAuth proxy Worker as the portfolio admin
  (`decap-proxy.abidhasan27.workers.dev`); no secrets are stored in this repo.
  If login ever fails with a domain/origin error, add `learnwithabid.tech`
  to that Worker's allowed domains.

## Local preview

```bash
node build.js
python3 -m http.server 8000   # then open http://localhost:8000
```

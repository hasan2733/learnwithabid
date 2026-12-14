# IndexNow setup

IndexNow lets us tell participating search engines (Bing, Yandex, Naver,
Seznam) about new or updated pages immediately instead of waiting for a
crawl. Google does **not** use IndexNow — Google discovery still goes
through the sitemap in Search Console (see `docs/SEO.md`).

## How it works here

- `5dd75d57a0e941f57d59b92676c4060e.txt` in the repo root is the ownership
  proof. It is served at
  `https://learnwithabid.tech/5dd75d57a0e941f57d59b92676c4060e.txt` and
  contains the key. The key is **public by design**, not a secret — anyone
  can read it, and that is how IndexNow verifies we own the domain. No
  GitHub Actions secret is involved.
- `scripts/indexnow-ping.mjs` fetches the live `sitemap.xml`, keeps only
  `https://learnwithabid.tech` URLs, verifies the key file is live, then
  POSTs the list to `https://api.indexnow.org/indexnow`.
- `.github/workflows/indexnow.yml` runs the script automatically after
  every successful "Build and deploy LearnWithAbid" run, so publishing a
  post pings the engines with no manual step.

## Manual use

```bash
node scripts/indexnow-ping.mjs --dry-run          # preview, send nothing
node scripts/indexnow-ping.mjs                    # ping whole sitemap
node scripts/indexnow-ping.mjs https://learnwithabid.tech/posts/backpropagation.html
```

Or in GitHub: Actions → "IndexNow ping" → Run workflow, optionally with
specific URLs.

## Safety behaviour

- Only `https://learnwithabid.tech` URLs are ever submitted; anything else
  is dropped.
- The ping is skipped (workflow stays green) if the key file is not live
  yet, e.g. mid-deploy. The next deploy pings again.
- HTTP 200/202 from IndexNow means accepted. 403/422 usually means the key
  file is missing or mismatched — check the key file URL above loads and
  contains exactly the key.
- Submitting the full sitemap (~30 URLs) after each deploy is within
  IndexNow limits (10,000 URLs per request) and normal practice for a
  small site. Avoid running the manual ping in a loop; repeated identical
  submissions can be rate-limited (HTTP 429).

## Rotating the key

Generate a new key (`openssl rand -hex 16`), replace the root key file
with `<new-key>.txt` containing the new key, update this doc, deploy, then
run the workflow manually once. The script finds the key file by name, so
no code change is needed.

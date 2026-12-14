# Newsletter / RSS subscribe (no spam)

## Current setup
- **RSS-first:** subscribe box at the end of every article (EN + BN), a
  compact strip in the site footer, and a subscribe section on `/feed.html`.
- Copy-feed-URL button (`assets/js/subscribe.js`) + one-click reader links
  (Feedly, Inoreader, NewsBlur). No account, no email collected, no tracking.
- Promise shown to readers: only new articles, stop anytime.

## Email newsletter (off until Allu sets it up)
Email is **not** collected anywhere right now — a form without a real
provider would silently lose subscribers. To enable:
1. Create an account with a provider (e.g. Buttondown — free tier, RSS-to-email).
2. Point its RSS-to-email at `https://learnwithabid.tech/feed.xml`, or copy
   the public form action URL.
3. Paste that URL into `newsletter.providerFormAction` in
   `src/config/site.config.js` and rebuild. The email form then appears
   inside the subscribe box automatically.
4. Keep double opt-in ON and one-click unsubscribe in every email.
   Never buy/import lists, never email more than new-article updates.

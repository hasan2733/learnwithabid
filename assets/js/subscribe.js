'use strict';
/* Copy-feed-URL buttons (subscribe box + footer strip). No tracking. */
document.addEventListener('click', async event => {
  const btn = event.target.closest('[data-copy-feed]');
  if (!btn) return;
  const url = btn.getAttribute('data-copy-feed');
  const scope = btn.closest('.subscribe-box, .subscribe-strip, main') || document;
  const status = scope.querySelector('[data-copy-status]');
  const input = scope.querySelector('.subscribe-feed-url');
  let ok = false;
  try { await navigator.clipboard.writeText(url); ok = true; }
  catch {
    if (input) { input.focus(); input.select(); try { ok = document.execCommand('copy'); } catch { ok = false; } }
  }
  if (status) status.textContent = ok
    ? 'Feed URL copied — paste it into your feed reader.'
    : 'Copy failed — select the feed URL and copy it manually.';
  if (ok) { const old = btn.textContent; btn.textContent = 'Copied ✓'; setTimeout(() => { btn.textContent = old; }, 2000); }
});

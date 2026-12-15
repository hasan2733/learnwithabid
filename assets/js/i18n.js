'use strict';
/* EN (default) / BN toggle. UI strings come from window.LWA_I18N (generated
   at build from src/i18n/ui.json + post translations). Choice persists in
   localStorage. Article pages also link to their translated URL version. */
(function () {
  var KEY = 'learnwithabid-lang';
  var dict = window.LWA_I18N || {};
  var originals = new WeakMap();
  function current() { try { return localStorage.getItem(KEY) === 'bn' ? 'bn' : 'en'; } catch (e) { return 'en'; } }
  function apply(lang) {
    /* Capture original EN before any translation, else toggling back
       restores the Bangla text (BN duplication/stuck labels). */
    document.querySelectorAll('[data-bn]').forEach(function (el) {
      if (!el.dataset.en) el.dataset.en = el.textContent;
    });
    document.documentElement.lang = lang === 'bn' ? 'bn' : (document.body.dataset.pageLang || 'en');
    var walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) { return n.parentElement && !/SCRIPT|STYLE|CODE|PRE/.test(n.parentElement.tagName) && !n.parentElement.closest('[data-bn]') ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT; }
    });
    var nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach(function (n) {
      if (!originals.has(n)) originals.set(n, n.nodeValue);
      var orig = originals.get(n); var trimmed = orig.trim();
      n.nodeValue = lang === 'bn' && dict[trimmed] ? orig.replace(trimmed, dict[trimmed]) : orig;
    });
    document.querySelectorAll('[data-bn]').forEach(function (el) {
      if (!el.dataset.en) el.dataset.en = el.textContent;
      el.textContent = lang === 'bn' ? el.dataset.bn : el.dataset.en;
    });
    document.querySelectorAll('.lang-toggle').forEach(function (b) {
      if (b.tagName === 'A') return; /* language anchor: label/href are fixed */
      b.textContent = lang === 'bn' ? 'English' : 'বাংলা';
      b.setAttribute('aria-label', lang === 'bn' ? 'Switch to English' : 'বাংলায় অনুবাদ করুন');
      b.setAttribute('aria-pressed', lang === 'bn' ? 'true' : 'false');
    });
  }
  (function () { /* defer: DOM already parsed, apply before first paint */
    /* Keep exactly one language toggle per header (builders could inject
       a second one next to the static nav toggle). */
    document.querySelectorAll('.header,header').forEach(function (h) {
      var seen = false;
      h.querySelectorAll('.lang-toggle').forEach(function (b) {
        if (seen) b.remove(); else seen = true;
      });
    });
    apply(current());
    document.querySelectorAll('.lang-toggle').forEach(function (b) {
      b.addEventListener('click', function () {
        if (b.tagName === 'A') { /* persist choice, then follow the anchor */
          try { localStorage.setItem(KEY, b.getAttribute('hreflang') === 'bn' ? 'bn' : 'en'); } catch (e) {}
          return;
        }
        var next = current() === 'bn' ? 'en' : 'bn';
        try { localStorage.setItem(KEY, next); } catch (e) {}
        var alt = b.dataset.altUrl;
        if (alt) { location.href = alt; return; }
        apply(next);
      });
    });
  })();
})();
/* PWA: register the offline service worker (this script loads on every page).
   Skipped on localhost file previews and inside the Decap CMS admin. */
(function () {
  if (!('serviceWorker' in navigator)) return;
  if (location.protocol !== 'https:' && location.hostname !== 'localhost') return;
  if (location.pathname.indexOf('/admin/') === 0) return;
  window.addEventListener('load', function () {
    navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(function () {});
  });
})();

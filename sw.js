'use strict';
/* LearnWithAbid service worker: offline reading for visited pages.
   Navigations are network-first (fresh content wins), static assets are
   stale-while-revalidate, images are cache-first. Bump VERSION to purge. */
var VERSION = 'lwa-v1';
var CORE = VERSION + '-core';
var PAGES = VERSION + '-pages';
var ASSETS = VERSION + '-assets';
var PRECACHE = [
  '/', '/index.html', '/blogs.html', '/offline.html',
  '/assets/icons/manifest.webmanifest',
  '/assets/icons/icon-192.png', '/assets/icons/icon-512.png',
  '/assets/icons/logo.svg', '/assets/icons/favicon.svg',
  '/assets/css/article.css', '/assets/css/premium.css', '/assets/css/site-polish.css',
  '/assets/js/i18n.js', '/assets/js/translations.js', '/assets/js/premium.js'
];
self.addEventListener('install', function (event) {
  event.waitUntil(
    caches.open(CORE)
      .then(function (cache) {
        return Promise.all(PRECACHE.map(function (url) {
          return cache.add(url).catch(function () { /* one miss must not block install */ });
        }));
      })
      .then(function () { return self.skipWaiting(); })
  );
});
self.addEventListener('activate', function (event) {
  event.waitUntil(
    caches.keys()
      .then(function (keys) {
        return Promise.all(keys.filter(function (k) { return k.indexOf(VERSION) !== 0; })
          .map(function (k) { return caches.delete(k); }));
      })
      .then(function () { return self.clients.claim(); })
  );
});
function put(cacheName, request, response) {
  if (response && response.ok) {
    var copy = response.clone();
    caches.open(cacheName).then(function (cache) { cache.put(request, copy); });
  }
  return response;
}
self.addEventListener('fetch', function (event) {
  var req = event.request;
  if (req.method !== 'GET') return;
  var url = new URL(req.url);
  if (url.origin !== self.location.origin) return; /* fonts/CDN: browser default */
  if (url.pathname.indexOf('/admin/') === 0) return; /* CMS must stay live */
  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then(function (res) { return put(PAGES, req, res); })
        .catch(function () {
          return caches.match(req, { ignoreSearch: true })
            .then(function (hit) { return hit || caches.match('/offline.html'); });
        })
    );
    return;
  }
  if (req.destination === 'image') {
    event.respondWith(
      caches.match(req).then(function (hit) {
        return hit || fetch(req).then(function (res) { return put(ASSETS, req, res); });
      })
    );
    return;
  }
  event.respondWith(
    caches.match(req).then(function (hit) {
      var network = fetch(req)
        .then(function (res) { return put(ASSETS, req, res); })
        .catch(function () { return hit; });
      return hit || network;
    })
  );
});

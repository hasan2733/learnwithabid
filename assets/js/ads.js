'use strict';
/* Loads AdSense only when a real publisher ID is present in a rendered slot.
   With ads disabled in src/config/site.config.js this file is not even
   included in pages, and it no-ops if included without valid slots. */
(function () {
  var slots = document.querySelectorAll('ins.adsbygoogle[data-ad-client^="ca-pub-"]');
  if (!slots.length) return;
  var client = slots[0].getAttribute('data-ad-client');
  var s = document.createElement('script');
  s.async = true;
  s.crossOrigin = 'anonymous';
  s.src = 'https://pagead2.googlesyndication.com/pagead/js/adsbygoogle.js?client=' + encodeURIComponent(client);
  s.onload = function () {
    slots.forEach(function () { (window.adsbygoogle = window.adsbygoogle || []).push({}); });
  };
  document.head.appendChild(s);
})();

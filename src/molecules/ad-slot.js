'use strict';
const site = require('../config/site.config');
const { esc } = require('../atoms/html');
const validPublisher = id => /^ca-pub-\d+$/.test(id || '');
const validSlot = id => /^\d+$/.test(id || '');
/**
 * Ad molecule. Renders NOTHING visible until real AdSense IDs are configured
 * in src/config/site.config.js — then a reserved, labelled, min-height box
 * (no layout shift) that /assets/js/ads.js fills.
 */
function adSlot(name) {
  const { enabled, publisherId, slots } = site.ads;
  const slot = slots[name] || '';
  if (!enabled || !validPublisher(publisherId) || !validSlot(slot)) {
    return `<!-- ad-slot:${name} disabled (add AdSense IDs in src/config/site.config.js) -->`;
  }
  return `<aside class="ad-slot" data-ad-slot="${esc(name)}" aria-label="Advertisement">
  <span class="ad-label">Advertisement</span>
  <ins class="adsbygoogle" style="display:block" data-ad-client="${esc(publisherId)}" data-ad-slot="${esc(slot)}" data-ad-format="auto" data-full-width-responsive="true"></ins>
</aside>`;
}
const adsEnabled = () => site.ads.enabled && validPublisher(site.ads.publisherId) && Object.values(site.ads.slots).some(validSlot);
module.exports = { adSlot, adsEnabled };

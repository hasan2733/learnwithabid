#!/usr/bin/env node
// IndexNow ping for LearnWithAbid (Bing/Yandex/Naver/Seznam; Google does not use IndexNow).
//
// Usage:
//   node scripts/indexnow-ping.mjs                 # ping every URL in the live sitemap
//   node scripts/indexnow-ping.mjs <url> [<url>…]  # ping only the given URLs
//   node scripts/indexnow-ping.mjs --dry-run       # print payload, send nothing
//
// The key is public by design: IndexNow verifies ownership by fetching
// https://learnwithabid.tech/<key>.txt, which must contain the key.
// It is not a secret and needs no GitHub Actions secret.

import { readdirSync } from "node:fs";

const HOST = "learnwithabid.tech";
const SITEMAP_URL = `https://${HOST}/sitemap.xml`;
const ENDPOINT = "https://api.indexnow.org/indexnow";
const MAX_URLS = 10000; // IndexNow per-request limit

function findKey() {
  if (process.env.INDEXNOW_KEY) return process.env.INDEXNOW_KEY.trim();
  const file = readdirSync(process.cwd()).find((name) =>
    /^[a-f0-9]{32}\.txt$/.test(name),
  );
  if (!file) {
    throw new Error(
      "No IndexNow key file (<32-hex>.txt) in repo root and INDEXNOW_KEY is not set.",
    );
  }
  return file.replace(/\.txt$/, "");
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function fetchText(url) {
  const res = await fetch(url, { headers: { "user-agent": "LearnWithAbid-IndexNow/1.0" } });
  if (!res.ok) throw new Error(`GET ${url} -> HTTP ${res.status}`);
  return res.text();
}

// Only ever submit URLs on our own host; drop anything else.
function cleanUrls(urls) {
  const seen = new Set();
  for (const raw of urls) {
    let url;
    try {
      url = new URL(raw.trim());
    } catch {
      continue;
    }
    if (url.protocol !== "https:" || url.hostname !== HOST) continue;
    url.hash = "";
    seen.add(url.toString());
  }
  return [...seen].slice(0, MAX_URLS);
}

async function sitemapUrls() {
  const xml = await fetchText(SITEMAP_URL);
  return cleanUrls([...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]));
}

// Confirm the deployed key file matches before pinging, so a ping never
// fires against a half-deployed site. Retries cover Pages CDN lag.
async function verifyKeyLive(key, keyLocation) {
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const body = (await fetchText(keyLocation)).trim();
      if (body === key) return true;
      console.warn(`Key file content mismatch (attempt ${attempt}).`);
    } catch (err) {
      console.warn(`Key file not reachable yet (attempt ${attempt}): ${err.message}`);
    }
    if (attempt < 3) await sleep(10000);
  }
  return false;
}

async function main() {
  const args = process.argv.slice(2);
  const dryRun = args.includes("--dry-run");
  const given = args.filter((a) => a !== "--dry-run");

  const key = findKey();
  const keyLocation = `https://${HOST}/${key}.txt`;
  const urlList = given.length ? cleanUrls(given) : await sitemapUrls();

  if (!urlList.length) {
    console.log("No URLs to submit; nothing to do.");
    return;
  }

  const payload = { host: HOST, key, keyLocation, urlList };
  console.log(`IndexNow: ${urlList.length} URL(s) for ${HOST}`);
  urlList.forEach((u) => console.log(`  ${u}`));

  if (dryRun) {
    console.log("Dry run — payload not sent.");
    return;
  }

  if (!(await verifyKeyLive(key, keyLocation))) {
    // Fail soft: the key file may not be deployed yet. The next deploy
    // (or a manual workflow run) will ping again.
    console.warn("Skipping ping: key file is not live yet. Re-run after deploy.");
    return;
  }

  const res = await fetch(ENDPOINT, {
    method: "POST",
    headers: { "content-type": "application/json; charset=utf-8" },
    body: JSON.stringify(payload),
  });
  // 200 = accepted, 202 = accepted, key validation pending.
  if (res.status === 200 || res.status === 202) {
    console.log(`IndexNow accepted the submission (HTTP ${res.status}).`);
    return;
  }
  const body = await res.text().catch(() => "");
  console.warn(`IndexNow returned HTTP ${res.status}: ${body.slice(0, 300)}`);
  console.warn("Not failing the workflow; check docs/INDEXNOW.md if this repeats.");
}

main().catch((err) => {
  console.error(`IndexNow ping failed: ${err.message}`);
  process.exitCode = 1;
});

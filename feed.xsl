<?xml version="1.0" encoding="UTF-8"?>
<xsl:stylesheet version="1.0" xmlns:xsl="http://www.w3.org/1999/XSL/Transform">
<xsl:output method="html" encoding="UTF-8" doctype-system="about:legacy-compat"/>
<xsl:template match="/rss/channel">
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title><xsl:value-of select="title"/> — RSS Feed</title>
<link rel="icon" href="/assets/icons/favicon-32.png" type="image/png"/>
<style>body{margin:0;background:#f7f4ec;color:#173f3a;font-family:Georgia,serif}main{max-width:860px;margin:0 auto;padding:48px 20px 64px}h1{font-size:clamp(2rem,6vw,3.4rem);margin:.2em 0}.kicker{letter-spacing:.18em;text-transform:uppercase;color:#0e6b62;font:700 .8rem Arial}.note{background:#e3efe9;border:1px solid #bcd8d1;border-radius:16px;padding:16px 20px;font:1rem/1.6 Arial}code{background:#fff;padding:2px 7px;border-radius:6px}article{background:#fffdf7;border:1px solid #e5ddcb;border-radius:18px;padding:24px;margin:18px 0;box-shadow:0 8px 28px rgba(23,63,58,.07)}h2{margin:.25em 0;font-size:1.55rem;line-height:1.25}a{color:#0e6b62}time,.cats{font:.85rem Arial;color:#68756f}p{font:1.05rem/1.65 Arial;color:#33413d}.cats span{display:inline-block;background:#f1ead9;border-radius:999px;padding:3px 10px;margin:4px 4px 0 0}</style>
</head><body><main>
<p class="kicker">RSS Feed</p>
<h1><xsl:value-of select="title"/></h1>
<p><xsl:value-of select="description"/></p>
<p class="note">This is a human-readable view of the RSS feed. To subscribe in a feed reader, copy this URL: <code>https://learnwithabid.tech/feed.xml</code></p>
<xsl:for-each select="item">
<article><time><xsl:value-of select="pubDate"/></time>
<h2><a><xsl:attribute name="href"><xsl:value-of select="link"/></xsl:attribute><xsl:value-of select="title"/></a></h2>
<p><xsl:value-of select="description"/></p>
<p class="cats"><xsl:for-each select="category"><span><xsl:value-of select="."/></span></xsl:for-each></p>
<p><a><xsl:attribute name="href"><xsl:value-of select="link"/></xsl:attribute>Read article →</a></p></article>
</xsl:for-each>
<p><a href="/">← Back to LearnWithAbid</a></p>
</main></body></html>
</xsl:template>
</xsl:stylesheet>

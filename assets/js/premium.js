/* LearnWithAbid blog extras — minimal progressive enhancement.
   Article pages: TOC sidebar + scrollspy, math rendering, code copy.
   Blogs page only: W3Schools-style topic nav + search + sort, filtering
   the existing card grid in place. No layout restructuring, no reveal
   animations, no progress pill. Every feature no-ops without its hooks. */
(function () {
  "use strict";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var esc = function (s) { return String(s).replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; }); };
  var slug = function (s) { return s.toLowerCase().trim().replace(/[^\w\s-]/g, "").replace(/\s+/g, "-") || "section"; };

  /* ---------- TOC sidebar + scrollspy ---------- */
  function toc() {
    var host = $("[data-toc]"), article = $(".article-layout article");
    if (!host || !article) return;
    var heads = $$("h2, h3", article).filter(function (h) { return h.textContent.trim(); });
    if (heads.length < 2) { host.hidden = true; return; }
    var seen = {};
    if (!host.querySelector("[data-toc-link]")) host.innerHTML = '<p class="toc-title">On this page</p><ol>' + heads.map(function (h) {
      if (!h.id) { var base = slug(h.textContent), id = base, n = 2;
        while (seen[id] || document.getElementById(id)) id = base + "-" + n++;
        h.id = id; }
      seen[h.id] = 1;
      return '<li><a href="#' + h.id + '" data-depth="' + h.tagName[1] +
        '" data-toc-link="' + h.id + '">' + esc(h.textContent.trim()) + "</a></li>";
    }).join("") + "</ol>";
    var links = {}; $$("[data-toc-link]", host).forEach(function (a) { links[a.dataset.tocLink] = a; });
    if ("IntersectionObserver" in window) {
      var visible = {};
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { visible[e.target.id] = e.isIntersecting; });
        var first = heads.filter(function (h) { return visible[h.id]; })[0];
        if (first) Object.keys(links).forEach(function (k) {
          links[k].classList.toggle("is-active", k === first.id); });
      }, { rootMargin: "-15% 0px -70% 0px" });
      heads.forEach(function (h) { io.observe(h); });
    }
  }

  /* ---------- lightweight math (no CDN) ---------- */
  var SYM = { alpha:"α",beta:"β",gamma:"γ",delta:"δ",epsilon:"ε",varepsilon:"ε",zeta:"ζ",eta:"η",
    theta:"θ",lambda:"λ",mu:"μ",nu:"ν",pi:"π",rho:"ρ",sigma:"σ",tau:"τ",phi:"φ",varphi:"φ",
    chi:"χ",psi:"ψ",omega:"ω",Gamma:"Γ",Delta:"Δ",Theta:"Θ",Lambda:"Λ",Sigma:"Σ",Phi:"Φ",
    Omega:"Ω",infty:"∞",partial:"∂",nabla:"∇",times:"×",cdot:"·",div:"÷",pm:"±",mp:"∓",
    leq:"≤",le:"≤",geq:"≥",ge:"≥",neq:"≠",ne:"≠",approx:"≈",equiv:"≡",propto:"∝",
    rightarrow:"→",to:"→",leftarrow:"←",Rightarrow:"⇒",leftrightarrow:"↔",mapsto:"↦",
    in:"∈",notin:"∉",subset:"⊂",subseteq:"⊆",cup:"∪",cap:"∩",emptyset:"∅",forall:"∀",
    exists:"∃",sum:"∑",prod:"∏",int:"∫",oint:"∮",ell:"ℓ",prime:"′",degree:"°",
    langle:"⟨",rangle:"⟩",langle2:"⟨",mid:"∣",parallel:"∥",perp:"⊥",sim:"∼",simeq:"≃",
    log:"log",ln:"ln",exp:"exp",sin:"sin",cos:"cos",tan:"tan",min:"min",max:"max",
    argmax:"arg max",argmin:"arg min",lim:"lim",det:"det",tr:"tr",softmax:"softmax",
    sigmoid:"σ",ReLU:"ReLU",E:"𝔼",R:"ℝ",N:"ℕ",Z:"ℤ" };
  var BIG = { sum:1, prod:1, int:1, oint:1 };
  function texToHtml(src) {
    var i = 0, s = String(src);
    function group() { /* {..} or single token */
      if (s[i] === "{") { i++; var out = parse("}"); if (s[i] === "}") i++; return out; }
      if (s[i] === "\\") return command();
      return esc(s[i++] || "");
    }
    function command() {
      var m = /^\\([a-zA-Z]+|.)/.exec(s.slice(i)); if (!m) { i++; return ""; }
      i += m[0].length; var name = m[1];
      if (name === "frac" || name === "dfrac" || name === "tfrac")
        return '<span class="frac"><span>' + group() + "</span><span>" + group() + "</span></span>";
      if (name === "sqrt") { var opt = "";
        if (s[i] === "[") { var j = s.indexOf("]", i); opt = "<sup>" + esc(s.slice(i + 1, j)) + "</sup>"; i = j + 1; }
        return opt + "√<span class=\"sqrt\">" + group() + "</span>"; }
      if (name === "hat" || name === "bar" || name === "tilde" || name === "vec")
        return '<span class="' + name + '">' + group() + "</span>";
      if (name === "mathbf" || name === "boldsymbol") return "<strong>" + group() + "</strong>";
      if (name === "mathrm" || name === "text" || name === "operatorname")
        return '<span class="rm">' + group() + "</span>";
      if (name === "mathit") return "<em>" + group() + "</em>";
      if (name === "left" || name === "right") return esc(s[i++] || "");
      if (name === "begin" || name === "end") { /* matrix env */
        var env = /^\{(\w+)\}/.exec(s.slice(i)); if (env) i += env[0].length;
        if (name === "end") return "";
        var end = s.indexOf("\\end", i), body = s.slice(i, end < 0 ? s.length : end);
        i = end < 0 ? s.length : end;
        var rows = body.split("\\\\").map(function (r) {
          return r.split("&").map(function (c) { return "<span>" + texToHtml(c.trim()) + "</span>"; }).join("");
        });
        var cols = Math.max.apply(null, rows.map(function (r) { return (r.match(/<span>/g) || []).length; }).concat(1));
        return '<span class="matrix" style="grid-template-columns:repeat(' + cols + ',auto)">' + rows.join("") + "</span>";
      }
      if (name === "," || name === ";" || name === " " || name === "!") return name === "!" ? "" : "&thinsp;";
      if (SYM[name] !== undefined) {
        var cls = BIG[name] ? "big" : (/^(log|ln|exp|sin|cos|tan|min|max|lim|det|tr|softmax|ReLU|arg)/.test(name) ? "op" : "");
        return cls ? '<span class="' + cls + '">' + SYM[name] + "</span>" : SYM[name];
      }
      return '<span class="rm">' + esc(name) + "</span>";
    }
    function parse(stop) {
      var out = "";
      while (i < s.length && s[i] !== stop) {
        var c = s[i];
        if (c === "\\") out += command();
        else if (c === "^") { i++; out += "<sup>" + group() + "</sup>"; }
        else if (c === "_") { i++; out += "<sub>" + group() + "</sub>"; }
        else if (c === "{") out += group();
        else if (c === "}") { if (!stop) i++; else break; }
        else if ("=<>+-*/|()[]:;,.!?".indexOf(c) >= 0) { out += '<span class="op">' + esc(c) + "</span>"; i++; }
        else { out += esc(c); i++; }
      }
      return out;
    }
    return parse(null);
  }
  function renderMath() {
    var scope = $(".article-layout article"); if (!scope) return;
    var walker = document.createTreeWalker(scope, NodeFilter.SHOW_TEXT, {
      acceptNode: function (n) {
        if (!/[$\\]/.test(n.nodeValue)) return NodeFilter.FILTER_REJECT;
        if (n.parentElement.closest("code,pre,script,style,.lwa-math,a")) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      }});
    var nodes = []; while (walker.nextNode()) nodes.push(walker.currentNode);
    var RE = /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^$\n]+?\$)/g;
    nodes.forEach(function (node) {
      if (!RE.test(node.nodeValue)) return; RE.lastIndex = 0;
      var frag = document.createDocumentFragment(), last = 0, m;
      while ((m = RE.exec(node.nodeValue))) {
        frag.append(node.nodeValue.slice(last, m.index));
        var raw = m[0], display = raw.startsWith("$$") || raw.startsWith("\\[");
        var tex = raw.replace(/^\$\$|\$\$$/g, "").replace(/^\$|\$$/g, "")
                     .replace(/^\\\(|\\\)$/g, "").replace(/^\\\[|\\\]$/g, "");
        var span = document.createElement("span");
        span.className = "lwa-math" + (display ? " lwa-math-display" : "");
        span.setAttribute("role", "math"); span.setAttribute("aria-label", tex);
        span.innerHTML = texToHtml(tex); frag.append(span); last = m.index + raw.length;
      }
      frag.append(node.nodeValue.slice(last)); node.replaceWith(frag);
    });
  }

  /* ---------- code copy button (no restyle) ---------- */
  function codeCopy() {
    $$(".article-layout article pre").forEach(function (pre) {
      if (pre.parentElement.classList.contains("code-wrap")) return;
      var wrap = document.createElement("div"); wrap.className = "code-wrap";
      pre.replaceWith(wrap); wrap.appendChild(pre);
      var btn = document.createElement("button");
      btn.type = "button"; btn.className = "code-copy"; btn.textContent = "Copy";
      btn.setAttribute("aria-label", "Copy code to clipboard");
      btn.addEventListener("click", function () {
        var raw = pre.textContent.replace(/\n$/, "");
        function done(ok) { btn.textContent = ok ? "Copied ✓" : "Copy failed";
          setTimeout(function () { btn.textContent = "Copy"; }, 1800); }
        if (navigator.clipboard && navigator.clipboard.writeText)
          navigator.clipboard.writeText(raw).then(function () { done(true); }, function () { done(false); });
        else done(false);
      });
      wrap.appendChild(btn);
    });
  }

  /* ---------- blogs page: topic nav + search + sort (in place) ---------- */
  function blogFilter() {
    var search = $("[data-blog-search]"); if (!search) return; /* blogs page only */
    var cards = $$("[data-blog-card]"); if (!cards.length) return;
    var grid = cards[0].parentElement;
    var sort = $("[data-blog-sort]"), count = $("[data-blog-count]"),
        empty = $("[data-blog-empty]"), nav = $("[data-topic-bar]");
    var ORDER = ["Neural Networks", "Computer Vision", "Generative AI",
      "Machine Learning", "Databases", "Web Development", "Science"];
    var cats = [];
    cards.forEach(function (c, i) {
      c._idx = i;
      c._hay = [c.dataset.title, c.dataset.category, c.dataset.tags, c.textContent]
        .join(" ").toLowerCase();
      var cat = (c.dataset.category || "More").trim();
      if (cats.indexOf(cat) < 0) cats.push(cat);
    });
    cats.sort(function (a, b) {
      var ia = ORDER.indexOf(a), ib = ORDER.indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
    });
    var state = { q: "", cat: "all", sort: "newest", tag: "", series: "" };
    var params = new URLSearchParams(location.search);
    state.q = params.get("q") || ""; state.cat = (params.get("cat") || "all").toLowerCase();
    state.tag = params.get("tag") || ""; state.series = params.get("series") || "";
    if (state.q) search.value = state.q;
    if (nav) {
      nav.className = "topic-nav"; nav.setAttribute("aria-label", "Browse by topic");
      if (!nav.querySelector("[data-topic]")) nav.innerHTML = ["All"].concat(cats).map(function (cat) {
        var n = cat === "All" ? cards.length : cards.filter(function (c) {
          return (c.dataset.category || "").trim() === cat; }).length;
        return '<button type="button" class="topic-btn" data-topic="' +
          esc(cat === "All" ? "all" : cat.toLowerCase()) + '" aria-pressed="false">' +
          esc(cat) + '<span class="topic-count">' + n + "</span></button>";
      }).join("");
      nav.addEventListener("click", function (e) {
        var b = e.target.closest("[data-topic]"); if (!b) return;
        state.cat = b.dataset.topic; apply(true);
      });
    }
    var chip = document.createElement("div"); chip.className = "active-filter"; chip.hidden = true;
    if (count && count.parentElement) count.parentElement.insertAdjacentElement("afterend", chip);
    function renderChip() {
      var parts = [];
      if (state.tag) parts.push(["tag", "Tag: " + state.tag]);
      if (state.series) parts.push(["series", "Series: " + state.series]);
      chip.hidden = !parts.length;
      chip.innerHTML = parts.map(function (x) {
        return '<span class="active-filter-chip">' + esc(x[1]) +
          ' <button type="button" data-clear-filter="' + x[0] + '" aria-label="Clear ' + x[0] + ' filter">\u00d7</button></span>';
      }).join("");
    }
    chip.addEventListener("click", function (e) {
      var b = e.target.closest("[data-clear-filter]"); if (!b) return;
      state[b.dataset.clearFilter] = ""; apply(true);
    });
    grid.addEventListener("click", function (e) {
      var a = e.target.closest('a[href*="tag="]'); if (!a) return;
      var tag = new URL(a.href, location.href).searchParams.get("tag"); if (!tag) return;
      e.preventDefault(); state.tag = tag; apply(true);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    function apply(push) {
      var terms = state.q.trim().toLowerCase().split(/\s+/).filter(Boolean), shown = 0;
      cards.slice().sort(function (a, b) {
        if (state.sort === "oldest") return (a.dataset.date || "").localeCompare(b.dataset.date || "");
        if (state.sort === "title") return (a.dataset.title || "").localeCompare(b.dataset.title || "");
        if (state.sort === "shortest") return (+a.dataset.reading || 99) - (+b.dataset.reading || 99);
        return (b.dataset.date || "").localeCompare(a.dataset.date || "") || a._idx - b._idx;
      }).forEach(function (c) {
        var tags = (c.dataset.tags || "").split(",").map(function (x) { return x.trim().toLowerCase(); });
        var ok = terms.every(function (t) { return c._hay.indexOf(t) >= 0; }) &&
          (state.cat === "all" || (c.dataset.category || "").trim().toLowerCase() === state.cat) &&
          (!state.tag || tags.indexOf(state.tag.toLowerCase()) >= 0) &&
          (!state.series || (c.dataset.series || "").trim().toLowerCase() === state.series.toLowerCase());
        c.hidden = !ok; if (ok) shown++;
        grid.appendChild(c); /* sorted order, same grid */
      });
      if (count) count.textContent = shown + (shown === 1 ? " article" : " articles") +
        (shown !== cards.length ? " of " + cards.length : "");
      if (empty) empty.hidden = shown !== 0;
      renderChip();
      if (nav) $$("[data-topic]", nav).forEach(function (b) {
        b.setAttribute("aria-pressed", String(b.dataset.topic === state.cat)); });
      if (push && history.replaceState) {
        var p = new URLSearchParams();
        if (state.q) p.set("q", state.q);
        if (state.cat !== "all") p.set("cat", state.cat);
        if (state.tag) p.set("tag", state.tag);
        if (state.series) p.set("series", state.series);
        history.replaceState(null, "", location.pathname + (p.toString() ? "?" + p : ""));
      }
    }
    var deb;
    search.addEventListener("input", function () {
      clearTimeout(deb);
      deb = setTimeout(function () { state.q = search.value; apply(true); }, 120);
    });
    if (sort) sort.addEventListener("change", function () { state.sort = sort.value; apply(false); });
    if (state.q || state.cat !== "all" || state.tag || state.series) apply(false); else { if (count) count.textContent = cards.length + " articles"; if (nav) $$("[data-topic]", nav).forEach(function(b){b.setAttribute("aria-pressed", String(b.dataset.topic===state.cat));}); }
  }

  function init() { toc(); renderMath(); codeCopy(); blogFilter(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

/* Share buttons + copy link (article pages only) */
(function () {
  "use strict";
  function initShare() {
    var main = document.querySelector("main.article-main");
    if (!main || document.querySelector(".share-bar")) return;
    var h1 = main.querySelector("h1");
    if (!h1) return;
    var bn = (document.documentElement.lang || "").toLowerCase().indexOf("bn") === 0 ||
      location.pathname.indexOf("/bn/") === 0;
    var canonical = document.querySelector('link[rel="canonical"]');
    var url = (canonical && canonical.href) || location.href.split("#")[0];
    var title = h1.textContent.trim();
    var u = encodeURIComponent(url), t = encodeURIComponent(title);
    var L = bn
      ? { label: "শেয়ার করুন", copy: "লিংক কপি করুন", copied: "কপি হয়েছে ✓", share: "শেয়ার", via: "দিয়ে শেয়ার করুন" }
      : { label: "Share this article", copy: "Copy link", copied: "Copied ✓", share: "Share", via: "Share on" };
    var style = document.createElement("style");
    style.textContent =
      ".share-bar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:28px 0 4px;padding:18px 20px;background:var(--paper,#fffdf7);border:1px solid var(--line,#ddd5c3);border-radius:16px;box-shadow:0 2px 6px rgba(28,36,48,.06)}" +
      ".share-bar__label{font-weight:800;color:var(--ink,#1c2430);margin-right:2px}" +
      ".share-btn{display:inline-flex;align-items:center;gap:8px;min-height:44px;padding:9px 16px;border:1px solid var(--line,#ddd5c3);border-radius:999px;background:var(--bg,#f7f4ec);color:var(--ink,#1c2430);font:inherit;font-weight:700;font-size:.95rem;text-decoration:none;cursor:pointer}" +
      ".share-btn:hover{border-color:var(--accent,#0e6b62);color:var(--accent,#0e6b62)}" +
      ".share-btn svg{width:17px;height:17px;flex:none;fill:currentColor}" +
      ".share-btn--copy{background:var(--accent,#0e6b62);border-color:var(--accent,#0e6b62);color:#fff}" +
      ".share-btn--copy:hover{color:#fff;opacity:.92}" +
      "@media(max-width:620px){.share-bar{padding:16px}.share-bar__label{flex:1 1 100%}}";
    document.head.appendChild(style);
    var icons = {
      x: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18.9 2H22l-6.8 7.8L23.2 22h-6.3l-4.9-6.4L6.4 22H3.3l7.3-8.3L2.8 2h6.4l4.4 5.9L18.9 2zm-1.1 18h1.7L7.1 3.9H5.3L17.8 20z"/></svg>',
      fb: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M13.5 22v-8h2.7l.4-3.1h-3.1V8.9c0-.9.3-1.5 1.6-1.5h1.6V4.6c-.3 0-1.2-.1-2.3-.1-2.3 0-3.9 1.4-3.9 4v2.4H7.8V14h2.7v8h3z"/></svg>',
      li: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4.98 3.5a2.5 2.5 0 1 1 0 5 2.5 2.5 0 0 1 0-5zM3 9h4v12H3zM9.5 9h3.8v1.7h.1c.5-1 1.8-2 3.8-2 4 0 4.8 2.7 4.8 6.1V21h-4v-5.5c0-1.3 0-3-1.9-3s-2.1 1.4-2.1 2.9V21h-4z"/></svg>',
      wa: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2a10 10 0 0 0-8.6 15.1L2 22l5-1.3A10 10 0 1 0 12 2zm5.2 14.2c-.2.6-1.3 1.2-1.8 1.2-.5.1-1 .2-3.4-.7-2.9-1.2-4.7-4.1-4.9-4.3-.1-.2-1.1-1.5-1.1-2.9s.7-2 1-2.3c.2-.3.5-.3.7-.3h.5c.2 0 .4 0 .6.5l.9 2.1c.1.2.1.4 0 .6l-.4.6-.4.5c-.1.1-.3.3-.1.6.2.3.8 1.4 1.8 2.2 1.2 1.1 2.3 1.5 2.6 1.6.3.1.5.1.7-.1l1-1.2c.2-.3.4-.2.7-.1l2.1 1c.3.2.5.3.6.4 0 .1 0 .7-.2 1.3z"/></svg>',
      link: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M10.6 13.4a4 4 0 0 0 5.7 0l3-3a4 4 0 1 0-5.7-5.7l-1.5 1.5 1.4 1.4 1.5-1.5a2 2 0 1 1 2.9 2.9l-3 3a2 2 0 0 1-2.9 0l-1.4 1.4zM13.4 10.6a4 4 0 0 0-5.7 0l-3 3a4 4 0 1 0 5.7 5.7l1.5-1.5-1.4-1.4-1.5 1.5a2 2 0 1 1-2.9-2.9l3-3a2 2 0 0 1 2.9 0l1.4-1.4z"/></svg>'
    };
    var bar = document.createElement("div");
    bar.className = "share-bar";
    bar.setAttribute("aria-label", L.label);
    var html = '<span class="share-bar__label">' + L.label + "</span>";
    var targets = [
      ["X", icons.x, "https://twitter.com/intent/tweet?text=" + t + "&url=" + u],
      ["Facebook", icons.fb, "https://www.facebook.com/sharer/sharer.php?u=" + u],
      ["LinkedIn", icons.li, "https://www.linkedin.com/sharing/share-offsite/?url=" + u],
      ["WhatsApp", icons.wa, "https://wa.me/?text=" + t + "%20" + u]
    ];
    targets.forEach(function (x) {
      html += '<a class="share-btn" href="' + x[2] + '" target="_blank" rel="noopener noreferrer" aria-label="' +
        L.via + " " + x[0] + '">' + x[1] + x[0] + "</a>";
    });
    html += '<button type="button" class="share-btn share-btn--copy">' + icons.link +
      '<span class="share-copy-text">' + L.copy + "</span></button>";
    if (navigator.share) {
      html += '<button type="button" class="share-btn share-btn--native">' + L.share + "…</button>";
    }
    bar.innerHTML = html;
    var copyBtn = bar.querySelector(".share-btn--copy");
    var copyText = bar.querySelector(".share-copy-text");
    copyBtn.addEventListener("click", function () {
      function done() {
        copyText.textContent = L.copied;
        setTimeout(function () { copyText.textContent = L.copy; }, 2200);
      }
      function fallback() {
        var ta = document.createElement("textarea");
        ta.value = url; ta.style.position = "fixed"; ta.style.opacity = "0";
        document.body.appendChild(ta); ta.select();
        try { document.execCommand("copy"); done(); } catch (e) { /* leave label unchanged */ }
        ta.remove();
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(url).then(done, fallback);
      } else fallback();
    });
    var nativeBtn = bar.querySelector(".share-btn--native");
    if (nativeBtn) nativeBtn.addEventListener("click", function () {
      navigator.share({ title: title, url: url }).catch(function () {});
    });
    var anchor = main.querySelector(".author-box") || main.querySelector(".related");
    if (anchor && anchor.parentNode) anchor.parentNode.insertBefore(bar, anchor);
    else main.appendChild(bar);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initShare);
  else initShare();
})();

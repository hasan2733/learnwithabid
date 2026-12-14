/* LearnWithAbid premium enhancements — standalone, zero dependencies, no CDN.
   Progressive: every feature no-ops when its hooks are absent.
   Hooks: .lwa-article / [data-article], [data-toc], [data-reading-progress],
   $..$ $$..$$ \(..\) \[..\] or .math[data-tex], pre>code, figure/img[data-credit],
   [data-blog-search] [data-blog-filter] [data-blog-series] [data-blog-sort] [data-blog-card] */
(function () {
  "use strict";
  document.documentElement.classList.add("js");
  var REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var esc = function (s) { return s.replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; }); };
  var slug = function (s) { return s.toLowerCase().trim().replace(/[^\w\s-]/g, "").replace(/\s+/g, "-") || "section"; };

  /* ---------------- reading progress ---------------- */
  function progress(article) {
    if (!article || $(".lwa-progress")) return;
    var wrap = document.createElement("div");
    wrap.className = "lwa-progress"; wrap.setAttribute("aria-hidden", "true");
    wrap.innerHTML = '<div class="lwa-progress__bar"></div>';
    var label = document.createElement("div");
    label.className = "lwa-progress__label"; label.setAttribute("aria-hidden", "true");
    document.body.append(wrap, label);
    var bar = wrap.firstChild, ticking = false;
    function update() {
      ticking = false;
      var r = article.getBoundingClientRect(), total = article.offsetHeight - innerHeight;
      var done = total > 0 ? Math.min(1, Math.max(0, -r.top / total)) : 1;
      bar.style.width = (done * 100).toFixed(1) + "%";
      label.textContent = Math.round(done * 100) + "% read";
      label.classList.toggle("is-visible", done > 0.02 && done < 0.99);
    }
    addEventListener("scroll", function () {
      if (!ticking) { ticking = true; requestAnimationFrame(update); }
    }, { passive: true });
    addEventListener("resize", update, { passive: true }); update();
  }

  /* ---------------- TOC + scrollspy ---------------- */
  function toc(article) {
    var host = $("[data-toc]");
    if (!article) return;
    var heads = $$("h2, h3", article).filter(function (h) { return h.textContent.trim(); });
    if (heads.length < 2) { if (host) host.hidden = true; return; }
    if (!host) { /* auto-create beside article when layout wrapper exists */
      var layout = article.closest(".lwa-layout"); if (!layout) return;
      host = document.createElement("nav"); host.setAttribute("data-toc", ""); layout.appendChild(host);
    }
    host.classList.add("lwa-toc"); host.setAttribute("aria-label", "Table of contents");
    var seen = {}, items = heads.map(function (h) {
      if (!h.id) { var base = slug(h.textContent), id = base, n = 2;
        while (seen[id] || document.getElementById(id)) id = base + "-" + n++;
        h.id = id; }
      seen[h.id] = 1;
      if (!h.querySelector(".lwa-anchor")) {
        var a = document.createElement("a"); a.className = "lwa-anchor"; a.href = "#" + h.id;
        a.textContent = "#"; a.setAttribute("aria-label", "Link to " + h.textContent.trim());
        h.appendChild(a);
      }
      return '<li><a href="#' + h.id + '" data-depth="' + h.tagName[1] + '" data-toc-link="' +
        h.id + '">' + esc(h.textContent.replace(/#$/, "").trim()) + "</a></li>";
    });
    var words = article.textContent.trim().split(/\s+/).length;
    host.innerHTML = '<p class="lwa-toc__title">On this page</p><ol>' + items.join("") +
      '</ol><p class="lwa-toc__meta">' + heads.length + " sections · ~" +
      Math.max(1, Math.round(words / 200)) + " min read</p>";
    var links = {}; $$("[data-toc-link]", host).forEach(function (a) { links[a.dataset.tocLink] = a; });
    var current = null;
    function activate(id) {
      if (id === current || !links[id]) return; current = id;
      Object.keys(links).forEach(function (k) {
        links[k].classList.toggle("is-active", k === id);
        if (k === id) links[k].setAttribute("aria-current", "true");
        else links[k].removeAttribute("aria-current");
      });
    }
    if ("IntersectionObserver" in window) {
      var visible = {};
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) { visible[e.target.id] = e.isIntersecting; });
        var first = heads.filter(function (h) { return visible[h.id]; })[0];
        if (first) activate(first.id);
      }, { rootMargin: "-15% 0px -70% 0px" });
      heads.forEach(function (h) { io.observe(h); });
    }
    activate(heads[0].id);
    host.addEventListener("click", function (e) {
      var a = e.target.closest("a[href^='#']"); if (!a) return;
      var target = document.getElementById(a.getAttribute("href").slice(1)); if (!target) return;
      e.preventDefault();
      target.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" });
      history.replaceState(null, "", a.getAttribute("href"));
      target.setAttribute("tabindex", "-1"); target.focus({ preventScroll: true });
    });
  }

  /* ---------------- lightweight TeX-ish math (no CDN) ----------------
     Supports: \frac \sqrt \sum \prod \int \lim, ^ _, Greek, operators,
     \mathbf \mathrm \text \hat \bar \tilde \vec, \left( \right), matrices
     via \begin{pmatrix} a & b \\ c & d \end{pmatrix}. Unknown commands
     render as upright text — never throws, never injects raw HTML. */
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
  function renderMath(root) {
    root = root || document;
    $$(".math, [data-tex]", root).forEach(function (el) {
      if (el.dataset.lwaMath) return; el.dataset.lwaMath = "1";
      var tex = el.getAttribute("data-tex") || el.textContent.trim()
        .replace(/^\$\$|\$\$$/g, "").replace(/^\$|\$$/g, "").replace(/^\\\(|\\\)$/g, "").replace(/^\\\[|\\\]$/g, "");
      var display = el.classList.contains("math-display") || el.dataset.display !== undefined ||
        /^\$\$|^\\\[/.test(el.textContent.trim());
      el.classList.add("lwa-math"); if (display) el.classList.add("lwa-math-display");
      el.setAttribute("role", "math"); el.setAttribute("aria-label", tex);
      el.innerHTML = texToHtml(tex);
    });
    /* inline $..$ / $$..$$ / \(..\) / \[..\] inside prose (skip code/pre/script) */
    var scope = $(".lwa-article", root) || $("[data-article]", root);
    if (!scope) return;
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
        var span = document.createElement(display ? "span" : "span");
        span.className = "lwa-math" + (display ? " lwa-math-display" : "");
        span.setAttribute("role", "math"); span.setAttribute("aria-label", tex);
        span.innerHTML = texToHtml(tex); frag.append(span); last = m.index + raw.length;
      }
      frag.append(node.nodeValue.slice(last)); node.replaceWith(frag);
    });
  }

  /* ---------------- code: copy + basic highlight ---------------- */
  var KW = ("def return import from class if elif else for while in not and or None True False lambda with as pass break continue yield raise try except finally global assert del is print function const let var new typeof instanceof async await switch case default do void this self super public private static int float double char bool string void namespace using include SELECT FROM WHERE GROUP BY HAVING ORDER LIMIT JOIN LEFT RIGHT INNER ON AS INSERT INTO VALUES UPDATE SET DELETE CREATE TABLE AND OR NOT NULL PRIMARY KEY DISTINCT COUNT SUM AVG MAX MIN").split(" ");
  function highlight(code, lang) {
    var re = /(\/\/[^\n]*|#[^\n]*|--[^\n]*|\/\*[\s\S]*?\*\/)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)|\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b|([A-Za-z_][\w]*)(?=\s*\()|\b([A-Za-z_][\w]*)\b/g;
    return esc(code).replace(re, function (m, com, str, num, fn, word) {
      if (com) return '<span class="tok-c">' + m + "</span>";
      if (str) return '<span class="tok-s">' + m + "</span>";
      if (num) return '<span class="tok-n">' + m + "</span>";
      if (fn) return '<span class="tok-f">' + m + "</span>";
      if (word && KW.indexOf(lang === "sql" ? word.toUpperCase() : word) >= 0)
        return '<span class="tok-k">' + m + "</span>";
      return m;
    });
  }
  function codeBlocks(root) {
    $$("pre > code, pre[data-lang]", root || document).forEach(function (code) {
      var pre = code.tagName === "PRE" ? code : code.parentElement;
      if (pre.closest(".lwa-code") || pre.dataset.lwaCode) return; pre.dataset.lwaCode = "1";
      var lang = (pre.dataset.lang || (code.className.match(/language-([\w-]+)/) || [])[1] || "code").toLowerCase();
      var raw = (code.tagName === "CODE" ? code : pre).textContent.replace(/\n$/, "");
      var wrap = document.createElement("div"); wrap.className = "lwa-code";
      pre.replaceWith(wrap);
      wrap.innerHTML = '<div class="lwa-code__bar"><span>' + esc(lang) + '</span>' +
        '<button type="button" class="lwa-code-copy" aria-label="Copy code to clipboard">Copy</button></div>';
      wrap.appendChild(pre);
      var target = pre.querySelector("code") || pre;
      if (!pre.hasAttribute("data-no-highlight")) target.innerHTML = highlight(raw, lang);
      wrap.querySelector(".lwa-code-copy").addEventListener("click", function (btn) {
        var b = btn.currentTarget;
        function done(ok) { b.textContent = ok ? "Copied ✓" : "Copy failed";
          setTimeout(function () { b.textContent = "Copy"; }, 1800); }
        if (navigator.clipboard && navigator.clipboard.writeText)
          navigator.clipboard.writeText(raw).then(function () { done(true); }, function () { done(false); });
        else { var ta = document.createElement("textarea"); ta.value = raw; document.body.append(ta);
          ta.select(); try { done(document.execCommand("copy")); } catch (e) { done(false); } ta.remove(); }
      });
    });
  }

  /* ---------------- figure credits ---------------- */
  function figures(root) {
    $$("img[data-credit], figure[data-credit]", root || document).forEach(function (el) {
      var credit = el.dataset.credit, href = el.dataset.creditUrl;
      var fig = el.tagName === "FIGURE" ? el : el.closest("figure");
      if (!fig) { fig = document.createElement("figure"); fig.className = "lwa-figure";
        el.replaceWith(fig); fig.appendChild(el); }
      if (fig.querySelector(".lwa-credit")) return;
      var cap = fig.querySelector("figcaption");
      if (!cap) { cap = document.createElement("figcaption");
        if (el.getAttribute("alt")) cap.textContent = el.getAttribute("alt");
        fig.appendChild(cap); }
      var span = document.createElement("span"); span.className = "lwa-credit";
      span.innerHTML = "Credit: " + (href ? '<a href="' + esc(href) + '" rel="noopener">' + esc(credit) + "</a>" : esc(credit));
      cap.appendChild(span);
    });
  }


  /* ---------------- scroll reveal (reduced-motion / no-IO safe) ---------------- */
  function reveal(root) {
    var els = $$("[data-reveal], [data-blog-card], .lwa-sim, .lwa-article figure, .lwa-blog-section", root || document)
      .filter(function (el) { return !el.classList.contains("lwa-reveal"); });
    els.forEach(function (el, i) {
      el.classList.add("lwa-reveal");
      el.style.setProperty("--lwa-i", String(i % 6));
    });
    if (REDUCED || !("IntersectionObserver" in window)) {
      els.forEach(function (el) { el.classList.add("is-in"); }); return;
    }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("is-in"); io.unobserve(e.target); }
      });
    }, { threshold: 0.08, rootMargin: "0px 0px -6% 0px" });
    els.forEach(function (el) { io.observe(el); });
  }

  /* ---------------- blog index: search / filter / series / sort ----------------
     Card contract: [data-blog-card] data-title data-category data-tags="a,b"
     data-series data-date="YYYY-MM-DD" data-reading="6"  (textContent is searched too)
     Controls: input[data-blog-search], button[data-blog-filter="category:ai"] or
     [data-blog-filter-group="category"]>button[data-value], same for series,
     select[data-blog-sort], [data-blog-count], [data-blog-empty]. State syncs to ?q=&cat=&series= */
  function blogIndex() {
    var cards = $$("[data-blog-card]"); if (!cards.length) return;
    var search = $("[data-blog-search]"), sort = $("[data-blog-sort]"),
        count = $("[data-blog-count]"), empty = $("[data-blog-empty]");
    var state = { q: "", category: "all", tag: "all", series: "all", sort: "newest" };
    var params = new URLSearchParams(location.search);
    state.q = params.get("q") || ""; state.category = params.get("cat") || "all";
    state.series = params.get("series") || "all"; state.tag = params.get("tag") || "all";
    if (search && state.q) search.value = state.q;
    cards.forEach(function (c, idx) {
      c._idx = idx;
      c._hay = [c.dataset.title, c.dataset.category, c.dataset.tags, c.dataset.series,
        c.textContent].join(" ").toLowerCase();
      if (c.dataset.series && !c.querySelector(".lwa-series-badge")) {
        var badge = document.createElement("span"); badge.className = "lwa-series-badge";
        badge.textContent = c.dataset.series + (c.dataset.seriesPart ? " · Part " + c.dataset.seriesPart : "");
        var slot = c.querySelector("[data-series-slot]") || c; slot.prepend(badge);
      }
    });
    /* ---- sticky topic bar + category sections (auto-built from cards) ---- */
    var TOPIC_ORDER = ["Neural Networks","Computer Vision","Generative AI","Machine Learning",
      "Databases","Data Science","Web Development","Cloud Computing","Programming"];
    var TOPIC_DESC = {
      "Neural Networks":"How networks learn — neurons, backpropagation and training, from first principles.",
      "Computer Vision":"Teaching machines to see: CNNs, Vision Transformers and attention over images.",
      "Generative AI":"Diffusion, transformers and the models that create text, images and code.",
      "Machine Learning":"The classical toolkit — regression, trees, evaluation and honest validation.",
      "Databases":"SQL, indexing and query planning: how data is stored, found and shaped.",
      "Data Science":"Pandas, statistics and turning messy data into decisions.",
      "Web Development":"Building for the browser — HTML, CSS, JavaScript and the modern stack.",
      "Cloud Computing":"Virtualisation, containers, Kubernetes and storage in the cloud.",
      "Programming":"Languages, algorithms and the craft of writing clear code." };
    var catOf = function (c) { return (c.dataset.category || "More articles").trim(); };
    var categories = [];
    cards.forEach(function (c) { if (categories.indexOf(catOf(c)) < 0) categories.push(catOf(c)); });
    categories.sort(function (a, b) {
      var ia = TOPIC_ORDER.indexOf(a), ib = TOPIC_ORDER.indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
    });
    var host = cards[0].parentElement;
    var sectionsOn = categories.length > 1 && host.dataset.blogSections !== "off" &&
      !document.querySelector('[data-blog-sections="off"]');
    var sectionGrids = {}; /* lowercased category -> {section, grid, countEl} */
    if (sectionsOn) {
      host.classList.add("lwa-sections-host");
      categories.forEach(function (cat) {
        var inCat = cards.filter(function (c) { return catOf(c) === cat; });
        var desc = (inCat[0] && inCat[0].dataset.categoryDesc) || TOPIC_DESC[cat] || "";
        var sec = document.createElement("section");
        sec.className = "lwa-blog-section"; sec.dataset.categorySection = cat.toLowerCase();
        sec.setAttribute("aria-label", cat);
        sec.innerHTML = '<div class="lwa-blog-section__head"><h2 class="lwa-blog-section__title">' +
          esc(cat) + '</h2>' + (desc ? '<p class="lwa-blog-section__desc">' + esc(desc) + "</p>" : "") +
          '<span class="lwa-blog-section__count"></span></div><div class="lwa-blog-grid"></div>';
        host.appendChild(sec);
        sectionGrids[cat.toLowerCase()] = { section: sec, grid: sec.querySelector(".lwa-blog-grid"),
          countEl: sec.querySelector(".lwa-blog-section__count") };
      });
    }
    var topicBar = $("[data-topic-bar]");
    if (!topicBar && !document.querySelector('[data-topic-bar="off"]')) {
      topicBar = document.createElement("nav"); topicBar.setAttribute("data-topic-bar", "");
      var tools = $(".lwa-blog-tools");
      if (tools && tools.parentElement) tools.parentElement.insertBefore(topicBar, tools);
      else if (host.parentElement) host.parentElement.insertBefore(topicBar, host);
    }
    if (topicBar && topicBar.dataset.topicBar !== "off") {
      topicBar.classList.add("lwa-topic-bar");
      topicBar.setAttribute("aria-label", "Browse by topic");
      var topics = ["All"].concat(categories);
      topicBar.innerHTML = topics.map(function (cat) {
        var n = cat === "All" ? cards.length
          : cards.filter(function (c) { return catOf(c) === cat; }).length;
        return '<button type="button" class="lwa-topic" data-blog-filter="category:' +
          esc(cat === "All" ? "all" : cat.toLowerCase()) + '" aria-pressed="false">' + esc(cat) +
          '<span class="lwa-topic__count">' + n + "</span></button>";
      }).join("");
      topicBar.addEventListener("keydown", function (e) {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        var btns = $$(".lwa-topic", topicBar), i = btns.indexOf(document.activeElement);
        if (i < 0) return; e.preventDefault();
        btns[(i + (e.key === "ArrowRight" ? 1 : -1) + btns.length) % btns.length].focus();
      });
    }
    function chipState() {
      $$("[data-blog-filter],[data-blog-series]").forEach(function (b) {
        var raw = b.dataset.blogFilter || ("series:" + b.dataset.blogSeries);
        var parts = raw.split(":"), key = parts[0], val = parts.slice(1).join(":");
        var on = state[key] === val;
        b.setAttribute("aria-pressed", String(on));
        if (on && b.classList.contains("lwa-topic"))
          b.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "nearest", inline: "center" });
      });
    }
    function apply(push) {
      var q = state.q.trim().toLowerCase(), terms = q ? q.split(/\s+/) : [], shown = 0;
      var ordered = cards.slice().sort(function (a, b) {
        if (state.sort === "oldest") return (a.dataset.date || "").localeCompare(b.dataset.date || "");
        if (state.sort === "title") return (a.dataset.title || "").localeCompare(b.dataset.title || "");
        if (state.sort === "shortest") return (+a.dataset.reading || 99) - (+b.dataset.reading || 99);
        if (state.sort === "series") return (a.dataset.series || "~").localeCompare(b.dataset.series || "~") ||
          (+a.dataset.seriesPart || 0) - (+b.dataset.seriesPart || 0);
        return (b.dataset.date || "").localeCompare(a.dataset.date || "") || a._idx - b._idx;
      });
      var parent = host, perSection = {}, shownIdx = 0;
      ordered.forEach(function (c) {
        var tags = (c.dataset.tags || "").toLowerCase().split(/[,\s]+/);
        var ok = terms.every(function (t) { return c._hay.indexOf(t) >= 0; }) &&
          (state.category === "all" || (c.dataset.category || "").toLowerCase() === state.category) &&
          (state.series === "all" || (c.dataset.series || "").toLowerCase() === state.series) &&
          (state.tag === "all" || tags.indexOf(state.tag) >= 0);
        c.hidden = !ok;
        if (ok) { shown++; perSection[catOf(c).toLowerCase()] =
            (perSection[catOf(c).toLowerCase()] || 0) + 1;
          if (!REDUCED) { c.classList.remove("lwa-card-in"); void c.offsetWidth;
            c.style.setProperty("--lwa-i", String(shownIdx++ % 8)); c.classList.add("lwa-card-in"); } }
        var dest = sectionsOn && sectionGrids[catOf(c).toLowerCase()]
          ? sectionGrids[catOf(c).toLowerCase()].grid : parent;
        dest.appendChild(c); /* re-append in sorted order */
      });
      Object.keys(sectionGrids).forEach(function (k) {
        var n = perSection[k] || 0;
        sectionGrids[k].section.hidden = n === 0;
        sectionGrids[k].countEl.textContent = n + (n === 1 ? " article" : " articles");
      });
      if (count) count.textContent = shown + (shown === 1 ? " article" : " articles") +
        (shown !== cards.length ? " of " + cards.length : "");
      if (empty) empty.hidden = shown !== 0;
      chipState();
      if (push && history.replaceState) {
        var p = new URLSearchParams();
        if (state.q) p.set("q", state.q);
        if (state.category !== "all") p.set("cat", state.category);
        if (state.series !== "all") p.set("series", state.series);
        if (state.tag !== "all") p.set("tag", state.tag);
        history.replaceState(null, "", location.pathname + (p.toString() ? "?" + p : "") + location.hash);
      }
    }
    if (search) {
      var deb; search.addEventListener("input", function () {
        clearTimeout(deb); deb = setTimeout(function () { state.q = search.value; apply(true); }, 120);
      });
      document.addEventListener("keydown", function (e) {
        if (e.key === "/" && !/input|textarea|select/i.test(document.activeElement.tagName)) {
          e.preventDefault(); search.focus(); }
        if (e.key === "Escape" && document.activeElement === search) {
          search.value = ""; state.q = ""; apply(true); search.blur(); }
      });
    }
    document.addEventListener("click", function (e) {
      var b = e.target.closest("[data-blog-filter],[data-blog-series]"); if (!b) return;
      var raw = b.dataset.blogFilter || ("series:" + b.dataset.blogSeries);
      var parts = raw.split(":"), key = parts[0], val = parts.slice(1).join(":").toLowerCase();
      if (key in state) { state[key] = state[key] === val && val !== "all" ? "all" : val; apply(true); }
    });
    if (sort) sort.addEventListener("change", function () { state.sort = sort.value; apply(false); });
    apply(false);
  }

  function init(root) {
    root = root || document;
    var article = $(".lwa-article", root) || $("[data-article]", root) || $("article", root);
    renderMath(root); codeBlocks(root); figures(root); toc(article);
    if (article && ($("[data-reading-progress]", root) || article.classList.contains("lwa-article")))
      progress(article);
    blogIndex(); reveal(root);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { init(); });
  else init();
  window.LearnWithAbidPremium = { init: init, renderMath: renderMath, texToHtml: texToHtml,
    codeBlocks: codeBlocks, figures: figures, blogIndex: blogIndex, reveal: reveal };
})();

/* LearnWithAbid search autocomplete: suggestions from blog cards on the
   blogs page. Accessible combobox (aria-expanded/activedescendant),
   keyboard + mouse, match highlighting, recent searches, popular topics.
   Self-contained: injects its own CSS, no dependencies. */
(function () {
  "use strict";
  var input = document.querySelector("[data-blog-search]");
  if (!input) return;
  var coarse = window.matchMedia && window.matchMedia("(pointer:coarse)").matches;
  /* P2: never autofocus search on touch devices (keyboard pops on load). */
  input.removeAttribute("autofocus");
  if (coarse && document.activeElement === input) input.blur();
  var cards = Array.prototype.slice.call(document.querySelectorAll("[data-blog-card]"));
  if (!cards.length) return;
  var wrap = input.parentElement;
  wrap.classList.add("lwa-ac-wrap");

  var style = document.createElement("style");
  style.textContent =
    ".lwa-ac-wrap{position:relative}" +
    ".lwa-ac-list{position:absolute;left:0;right:0;top:calc(100% + 6px);z-index:60;margin:0;padding:6px;list-style:none;background:#fffdf8;border:1px solid #d8e2dc;border-radius:16px;box-shadow:0 18px 44px rgba(16,42,38,.18);max-height:380px;overflow:auto}" +
    ".lwa-ac-list[hidden]{display:none}" +
    ".lwa-ac-head{padding:8px 12px 4px;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#626e7e}" +
    ".lwa-ac-item{display:flex;gap:10px;align-items:baseline;padding:10px 12px;border-radius:10px;cursor:pointer;color:#17302b}" +
    ".lwa-ac-item[aria-selected='true']{background:#e3f2ee}" +
    ".lwa-ac-title{flex:1;min-width:0;font-weight:600;font-size:15px;line-height:1.35}" +
    ".lwa-ac-title mark{background:#ffe9a8;color:inherit;border-radius:3px;padding:0 1px}" +
    ".lwa-ac-cat{flex:0 0 auto;font-size:12px;font-weight:700;color:#0e6b62;background:#e3f2ee;border-radius:999px;padding:2px 9px}" +
    ".lwa-ac-item[aria-selected='true'] .lwa-ac-cat{background:#fffdf8}" +
    ".lwa-ac-clear{position:absolute;right:8px;top:50%;transform:translateY(-50%);width:44px;height:44px;border:0;border-radius:50%;background:transparent;color:#626e7e;font-size:18px;line-height:1;cursor:pointer}" +
    ".lwa-ac-clear:hover{background:#e3f2ee;color:#17302b}" +
    ".lwa-ac-wrap input{padding-right:44px!important}" +
    "@media(max-width:640px){.lwa-ac-list{max-height:60vh}.lwa-ac-cat{display:none}}";
  document.head.appendChild(style);

  var list = document.createElement("ul");
  list.className = "lwa-ac-list";
  list.id = "lwa-ac-list";
  list.setAttribute("role", "listbox");
  list.setAttribute("aria-label", "Search suggestions");
  list.hidden = true;
  wrap.appendChild(list);

  var clear = document.createElement("button");
  clear.type = "button";
  clear.className = "lwa-ac-clear";
  clear.setAttribute("aria-label", "Clear search");
  clear.textContent = "×";
  clear.hidden = !input.value;
  wrap.appendChild(clear);

  input.setAttribute("role", "combobox");
  input.setAttribute("aria-autocomplete", "list");
  input.setAttribute("aria-expanded", "false");
  input.setAttribute("aria-controls", "lwa-ac-list");
  input.setAttribute("aria-haspopup", "listbox");

  var items = cards.map(function (c) {
    var a = c.querySelector("a[href]");
    return {
      title: (c.dataset.title || "").trim(),
      category: (c.dataset.category || "").trim(),
      tags: (c.dataset.tags || "").trim(),
      href: a ? a.getAttribute("href") : null
    };
  }).filter(function (i) { return i.title && i.href; });

  var KEY = "lwa-recent-searches";
  function recents() {
    try { return JSON.parse(localStorage.getItem(KEY) || "[]"); } catch (e) { return []; }
  }
  function saveRecent(q) {
    q = q.trim(); if (!q) return;
    try {
      var r = recents().filter(function (x) { return x.toLowerCase() !== q.toLowerCase(); });
      r.unshift(q); localStorage.setItem(KEY, JSON.stringify(r.slice(0, 5)));
    } catch (e) {}
  }

  function esc(s) {
    return s.replace(/[&<>"']/g, function (m) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m];
    });
  }
  function highlight(title, q) {
    var i = title.toLowerCase().indexOf(q.toLowerCase());
    if (i < 0 || !q) return esc(title);
    return esc(title.slice(0, i)) + "<mark>" + esc(title.slice(i, i + q.length)) +
      "</mark>" + esc(title.slice(i + q.length));
  }
  function score(item, q) {
    var t = item.title.toLowerCase(), g = item.tags.toLowerCase(),
        c = item.category.toLowerCase();
    if (t.indexOf(q) === 0) return 0;
    if (t.indexOf(q) > 0) return 1;
    if (g.indexOf(q) >= 0) return 2;
    if (c.indexOf(q) >= 0) return 3;
    return -1;
  }

  var options = [], active = -1;
  function close() {
    list.hidden = true; active = -1; options = [];
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }
  function setActive(i) {
    active = i;
    Array.prototype.forEach.call(list.querySelectorAll(".lwa-ac-item"), function (el, j) {
      el.setAttribute("aria-selected", String(j === active));
      if (j === active) {
        input.setAttribute("aria-activedescendant", el.id);
        el.scrollIntoView({ block: "nearest" });
      }
    });
    if (active < 0) input.removeAttribute("aria-activedescendant");
  }
  function render(rows, head) {
    options = rows; active = -1;
    if (!rows.length) { close(); return; }
    list.innerHTML = (head ? '<li class="lwa-ac-head" aria-hidden="true">' + esc(head) + "</li>" : "") +
      rows.map(function (r, i) {
        return '<li class="lwa-ac-item" role="option" id="lwa-ac-opt-' + i +
          '" aria-selected="false" data-i="' + i + '">' +
          '<span class="lwa-ac-title">' + r.html + "</span>" +
          (r.cat ? '<span class="lwa-ac-cat">' + esc(r.cat) + "</span>" : "") + "</li>";
      }).join("");
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
  }
  function suggest() {
    var q = input.value.trim().toLowerCase();
    clear.hidden = !input.value;
    if (!q) {
      var r = recents();
      if (r.length) {
        render(r.map(function (x) {
          return { html: esc(x), cat: "Recent", query: x };
        }), "Recent searches");
      } else {
        var cats = [];
        items.forEach(function (i) { if (cats.indexOf(i.category) < 0) cats.push(i.category); });
        render(cats.slice(0, 7).map(function (c) {
          return { html: esc(c), cat: "Topic", query: c };
        }), "Popular topics");
      }
      return;
    }
    var hits = items.map(function (i) { return { i: i, s: score(i, q) }; })
      .filter(function (h) { return h.s >= 0; })
      .sort(function (a, b) { return a.s - b.s; })
      .slice(0, 8)
      .map(function (h) {
        return { html: highlight(h.i.title, q), cat: h.i.category, href: h.i.href };
      });
    render(hits, hits.length ? "Articles" : "");
  }
  function choose(row) {
    if (!row) return;
    if (row.href) { saveRecent(input.value || row.query || ""); location.href = row.href; return; }
    input.value = row.query || "";
    saveRecent(input.value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    close(); if (!coarse) input.focus(); else input.blur();
  }

  input.addEventListener("input", suggest);
  input.addEventListener("focus", suggest);
  input.addEventListener("keydown", function (e) {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (list.hidden) { suggest(); return; }
      var n = options.length; if (!n) return;
      setActive(e.key === "ArrowDown" ? (active + 1) % n : (active - 1 + n) % n);
    } else if (e.key === "Enter") {
      if (!list.hidden && active >= 0) { e.preventDefault(); choose(options[active]); }
      else { saveRecent(input.value); close(); }
    } else if (e.key === "Escape") {
      if (!list.hidden) { e.preventDefault(); close(); }
    } else if (e.key === "Tab") { close(); }
  });
  list.addEventListener("mousedown", function (e) {
    var el = e.target.closest(".lwa-ac-item"); if (!el) return;
    e.preventDefault(); choose(options[+el.dataset.i]);
  });
  list.addEventListener("mousemove", function (e) {
    var el = e.target.closest(".lwa-ac-item"); if (el) setActive(+el.dataset.i);
  });
  clear.addEventListener("click", function () {
    input.value = "";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    if (!coarse) { input.focus(); suggest(); }
  });
  document.addEventListener("click", function (e) {
    if (!wrap.contains(e.target)) close();
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
      if (coarse) return; e.preventDefault(); input.focus(); input.select();
    }
  });
})();

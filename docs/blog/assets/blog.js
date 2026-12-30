(function () {
  const root = document.documentElement;
  const langButtons = document.querySelectorAll("#langSwitch button[data-set-lang]");
  const searchTrigger = document.getElementById("searchTrigger");
  const searchPanel = document.getElementById("searchPanel");
  const searchInput = document.getElementById("searchInput");
  const searchResults = document.getElementById("searchResults");
  const searchEmpty = document.getElementById("searchEmpty");
  const postsShell = document.getElementById("postsShell");
  const collapseAllBtn = document.getElementById("collapseAllBtn");
  const densityButtons = document.querySelectorAll("#densitySwitch button[data-set-density]");
  const catFilterButtons = document.querySelectorAll("[data-cat-filter]");
  const catBlocks = document.querySelectorAll(".category-block[data-category]");
  const pageType = document.body.dataset.pageType || "index";
  const blogBase = document.body.dataset.blogBase || "./";
  const homeHrefBase = document.body.dataset.homeHref || "../";

  // Clear legacy localStorage key so root / blog visits always default to English
  try { localStorage.removeItem("dc_lang"); } catch (e) {}

  const params = new URLSearchParams(window.location.search);
  let lang = params.get("lang") === "zh" ? "zh" : "en";
  let activeCat = "all";
  let searchIndex = null;
  let tocObserver = null;

  function withLangParam(href, currentLang) {
    if (!href) return href;
    const hashIdx = href.indexOf("#");
    const basePart = hashIdx >= 0 ? href.slice(0, hashIdx) : href;
    const hashPart = hashIdx >= 0 ? href.slice(hashIdx) : "";
    const cleanBase = basePart.replace(/([?&])lang=(zh|en)(&|$)/, function (_, p1, _p2, p3) {
      return p3 ? p1 : "";
    }).replace(/[?&]$/, "");
    if (currentLang === "zh") {
      const sep = cleanBase.indexOf("?") >= 0 ? "&" : "?";
      return cleanBase + sep + "lang=zh" + hashPart;
    }
    return cleanBase + hashPart;
  }

  function updateLinks() {
    document.querySelectorAll("a[data-lang-link]").forEach(function (a) {
      const base = a.dataset.baseHref || a.getAttribute("href");
      if (!a.dataset.baseHref) a.dataset.baseHref = base;
      a.setAttribute("href", withLangParam(base, lang));
    });
  }

  function updateLangButtons() {
    langButtons.forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.dataset.setLang === lang ? "true" : "false");
    });
  }

  function setupTocSpy() {
    if (tocObserver) {
      tocObserver.disconnect();
      tocObserver = null;
    }
    if (pageType !== "post") return;

    const activePane = document.querySelector('.lang-pane[data-lang="' + lang + '"]');
    const activeToc = document.querySelector('.desktop-toc[data-lang="' + lang + '"]');
    if (!activePane || !activeToc) return;

    const headings = Array.from(activePane.querySelectorAll("h2[id], h3[id]"));
    const tocLinks = Array.from(activeToc.querySelectorAll("a[href^='#']"));
    if (!headings.length || !tocLinks.length || !("IntersectionObserver" in window)) return;

    const linkMap = new Map();
    tocLinks.forEach(function (a) {
      linkMap.set(a.getAttribute("href").slice(1), a);
    });

    function setActive(id) {
      tocLinks.forEach(function (a) { a.classList.remove("active"); });
      const target = linkMap.get(id);
      if (target) target.classList.add("active");
    }

    setActive(headings[0].id);

    tocObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          setActive(entry.target.id);
        }
      });
    }, { rootMargin: "-12% 0px -72% 0px", threshold: 0 });

    headings.forEach(function (h) { tocObserver.observe(h); });
  }

  function applyLang(next, syncUrl) {
    if (next !== "en" && next !== "zh") next = "en";
    lang = next;
    root.lang = lang === "zh" ? "zh-CN" : "en";

    const titleAttr = lang === "zh" ? document.body.dataset.titleZh : document.body.dataset.titleEn;
    if (titleAttr) document.title = titleAttr;

    document.querySelectorAll("[data-en][data-zh]").forEach(function (el) {
      el.innerHTML = el.dataset[lang];
    });

    document.querySelectorAll(".lang-pane[data-lang]").forEach(function (pane) {
      pane.hidden = pane.dataset.lang !== lang;
    });

    if (searchInput) {
      searchInput.placeholder = lang === "zh"
        ? "搜索文章标题、关键词或正文…"
        : "Search posts by title, topic, or keywords…";
    }

    updateLangButtons();
    updateLinks();
    updateIndexLabels();
    setupTocSpy();
    if (searchPanel && !searchPanel.hidden && searchInput) {
      renderSearch(searchInput.value);
    }

    if (syncUrl && window.history && window.history.replaceState) {
      const url = new URL(window.location.href);
      if (url.searchParams.has("lang")) {
        if (lang === "en") {
          url.searchParams.delete("lang");
        } else {
          url.searchParams.set("lang", lang);
        }
        window.history.replaceState(null, "", url.toString());
      }
    }
  }

  langButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const target = btn.dataset.setLang;
      if (target !== lang) {
        applyLang(target, true);
      }
    });
  });

  // Search functionality
  function escapeHtml(str) {
    return str.replace(/[&<>"']/g, function (ch) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch];
    });
  }

  function renderSearch(rawQuery) {
    if (!searchResults || !searchEmpty) return;
    const q = (rawQuery || "").trim().toLowerCase();
    searchResults.innerHTML = "";
    searchEmpty.hidden = true;

    if (!searchIndex) return;
    if (!q) {
      searchEmpty.textContent = lang === "zh"
        ? "输入关键词检索全部中英文笔记（支持按 / 快捷键打开）。"
        : "Type a keyword to search across all English and Chinese posts (press / to open).";
      searchEmpty.hidden = false;
      return;
    }

    const matches = searchIndex.filter(function (item) {
      const haystack = [
        item.title_en, item.title_zh,
        item.summary_en, item.summary_zh,
        item.category_en, item.category_zh,
        item.text_en, item.text_zh,
        item.date
      ].join(" ").toLowerCase();
      return haystack.indexOf(q) >= 0;
    });

    if (!matches.length) {
      searchEmpty.textContent = lang === "zh" ? "未找到匹配的文章。" : "No matching posts found.";
      searchEmpty.hidden = false;
      return;
    }

    matches.forEach(function (item) {
      const li = document.createElement("li");
      const title = lang === "zh" ? item.title_zh : item.title_en;
      const summary = lang === "zh" ? item.summary_zh : item.summary_en;
      const cat = lang === "zh" ? item.category_zh : item.category_en;
      const href = withLangParam(blogBase + item.slug + "/", lang);
      li.innerHTML =
        '<a class="search-result-link" href="' + escapeHtml(href) + '">' +
        '<div class="search-result-meta"><span class="search-result-cat">' + escapeHtml(cat) + '</span> · ' + escapeHtml(item.date) + '</div>' +
        '<div class="search-result-title">' + escapeHtml(title) + '</div>' +
        '<div class="search-result-excerpt">' + escapeHtml(summary) + '</div>' +
        '</a>';
      searchResults.appendChild(li);
    });
  }

  function loadSearchIndex() {
    if (searchIndex) return Promise.resolve(searchIndex);
    return fetch(blogBase + "search-index.json")
      .then(function (r) { return r.json(); })
      .then(function (data) {
        searchIndex = data;
        return data;
      })
      .catch(function () {
        searchIndex = [];
        return [];
      });
  }

  function toggleSearch(forceState) {
    if (!searchPanel || !searchTrigger) return;
    const willOpen = typeof forceState === "boolean" ? forceState : searchPanel.hidden;
    searchPanel.hidden = !willOpen;
    searchTrigger.setAttribute("aria-expanded", willOpen ? "true" : "false");
    if (willOpen) {
      loadSearchIndex().then(function () {
        if (searchInput) {
          renderSearch(searchInput.value);
          searchInput.focus();
        }
      });
    }
  }

  if (searchTrigger && searchPanel && searchInput) {
    searchTrigger.addEventListener("click", function () {
      toggleSearch();
    });
    searchInput.addEventListener("input", function () {
      renderSearch(searchInput.value);
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && !searchPanel.hidden) {
        toggleSearch(false);
        searchTrigger.focus();
      } else if (
        e.key === "/" &&
        searchPanel.hidden &&
        !e.metaKey && !e.ctrlKey && !e.altKey &&
        !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)
      ) {
        e.preventDefault();
        toggleSearch(true);
      }
    });
  }

  // ===== Index Controls: Category Filter, Collapsible Groups, Show More, Density =====
  function syncCollapseAllButton() {
    if (!collapseAllBtn || !catBlocks.length) return;
    if (activeCat !== "all") {
      collapseAllBtn.hidden = true;
      return;
    }
    collapseAllBtn.hidden = false;
    const allCollapsed = Array.from(catBlocks).every(function (b) {
      return b.dataset.collapsed === "true";
    });
    collapseAllBtn.dataset.state = allCollapsed ? "collapsed" : "expanded";
    collapseAllBtn.dataset.en = allCollapsed ? "Expand all" : "Collapse all";
    collapseAllBtn.dataset.zh = allCollapsed ? "全部展开" : "全部收起";
    collapseAllBtn.textContent = lang === "zh" ? collapseAllBtn.dataset.zh : collapseAllBtn.dataset.en;
  }

  function syncMoreButton(btn) {
    if (!btn) return;
    const expanded = btn.dataset.expanded === "true";
    const label = btn.querySelector(".cat-more-label");
    if (label) {
      const enText = expanded ? btn.dataset.lessEn : btn.dataset.moreEn;
      const zhText = expanded ? btn.dataset.lessZh : btn.dataset.moreZh;
      label.dataset.en = enText;
      label.dataset.zh = zhText;
      label.textContent = lang === "zh" ? zhText : enText;
    }
  }

  function updateIndexLabels() {
    if (pageType !== "index") return;
    syncCollapseAllButton();
    document.querySelectorAll(".cat-more-btn").forEach(syncMoreButton);
  }

  function setCategoryCollapsed(block, collapsed) {
    block.dataset.collapsed = collapsed ? "true" : "false";
    const toggle = block.querySelector(".category-toggle");
    if (toggle) toggle.setAttribute("aria-expanded", collapsed ? "false" : "true");
  }

  function applyCategoryFilter(catId, syncHash) {
    if (!postsShell || !catBlocks.length) return;
    const valid = catId === "all" || Array.from(catBlocks).some(function (b) {
      return b.dataset.category === catId;
    });
    activeCat = valid ? catId : "all";
    postsShell.dataset.activeCat = activeCat;

    catFilterButtons.forEach(function (btn) {
      const isMatch = btn.dataset.catFilter === activeCat;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-pressed", isMatch ? "true" : "false");
    });

    catBlocks.forEach(function (block) {
      const isSingle = activeCat !== "all";
      const visible = !isSingle || block.dataset.category === activeCat;
      block.hidden = !visible;

      const moreBtn = block.querySelector(".cat-more-btn");
      const extras = block.querySelectorAll(".post-extra");

      if (isSingle && visible) {
        setCategoryCollapsed(block, false);
        extras.forEach(function (row) { row.hidden = false; });
        if (moreBtn) moreBtn.hidden = true;
      } else if (!isSingle) {
        const expanded = moreBtn && moreBtn.dataset.expanded === "true";
        extras.forEach(function (row) { row.hidden = !expanded; });
        if (moreBtn) {
          moreBtn.hidden = false;
          syncMoreButton(moreBtn);
        }
      }
    });

    syncCollapseAllButton();

    if (syncHash && window.history && window.history.replaceState) {
      const url = new URL(window.location.href);
      url.hash = activeCat === "all" ? "" : "#" + activeCat;
      window.history.replaceState(null, "", url.toString());
    }
  }

  if (pageType === "index" && postsShell) {
    catFilterButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyCategoryFilter(btn.dataset.catFilter, true);
      });
    });

    catBlocks.forEach(function (block) {
      const toggle = block.querySelector(".category-toggle");
      if (toggle) {
        toggle.addEventListener("click", function () {
          const next = block.dataset.collapsed !== "true";
          setCategoryCollapsed(block, next);
          syncCollapseAllButton();
        });
      }
      const moreBtn = block.querySelector(".cat-more-btn");
      if (moreBtn) {
        moreBtn.addEventListener("click", function () {
          const willExpand = moreBtn.dataset.expanded !== "true";
          moreBtn.dataset.expanded = willExpand ? "true" : "false";
          block.querySelectorAll(".post-extra").forEach(function (row) {
            row.hidden = !willExpand;
          });
          syncMoreButton(moreBtn);
        });
      }
    });

    if (collapseAllBtn) {
      collapseAllBtn.addEventListener("click", function () {
        const shouldCollapse = collapseAllBtn.dataset.state !== "collapsed";
        catBlocks.forEach(function (block) {
          setCategoryCollapsed(block, shouldCollapse);
        });
        syncCollapseAllButton();
      });
    }

    densityButtons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        const nextDensity = btn.dataset.setDensity === "detailed" ? "detailed" : "compact";
        postsShell.dataset.density = nextDensity;
        densityButtons.forEach(function (b) {
          b.setAttribute("aria-pressed", b.dataset.setDensity === nextDensity ? "true" : "false");
        });
      });
    });

    const initHash = window.location.hash ? window.location.hash.slice(1) : "all";
    applyCategoryFilter(initHash || "all", false);

    window.addEventListener("hashchange", function () {
      const h = window.location.hash ? window.location.hash.slice(1) : "all";
      applyCategoryFilter(h || "all", false);
    });
  }

  // Render KaTeX math across both language panes so language toggle is instant
  function renderMath() {
    if (typeof window.renderMathInElement !== "function") return;
    const opts = {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false }
      ],
      throwOnError: false,
      strict: "ignore"
    };
    document.querySelectorAll(".prose, .toc-list").forEach(function (el) {
      window.renderMathInElement(el, opts);
    });
  }

  applyLang(lang, false);
  root.classList.remove("lang-pending");

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", renderMath);
  } else {
    renderMath();
  }
  window.addEventListener("load", renderMath);
})();

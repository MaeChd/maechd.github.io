#!/usr/bin/env python3
"""
Static bilingual blog generator for maechd.github.io.

Reads paired Markdown posts from `blog_posts/<slug>/{en.md,zh.md}` and emits:
  - docs/blog/index.html
  - docs/blog/<slug>/index.html
  - docs/blog/search-index.json
  - docs/zh/blog/index.html
"""

from __future__ import annotations

import html
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import yaml
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
POSTS_DIR = ROOT / "blog_posts"
OUT_DIR = ROOT / "docs" / "blog"
ZH_BLOG_DIR = ROOT / "docs" / "zh" / "blog"

SITE_URL = "https://maechd.github.io"
FAVICON_DATA_URI = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
    "%3Crect width='64' height='64' rx='12' fill='%23FAF9F5'/%3E"
    "%3Crect x='2' y='2' width='60' height='60' rx='10' fill='none' stroke='%23215963' "
    "stroke-opacity='0.28' stroke-width='2'/%3E"
    "%3Ctext x='32' y='44' text-anchor='middle' font-family='Georgia,serif' font-size='36' "
    "font-weight='600' fill='%23215963'%3ED%3C/text%3E%3C/svg%3E"
)

CATEGORIES = [
    {
        "id": "optimization",
        "anchor": "optimization",
        "en": "Optimization & Dynamics",
        "zh": "优化与训练动力学",
    },
    {
        "id": "systems",
        "anchor": "systems",
        "en": "Systems & Kernels",
        "zh": "系统与算子",
    },
    {
        "id": "architecture",
        "anchor": "architecture",
        "en": "Architecture & Inference",
        "zh": "架构与推理",
    },
    {
        "id": "essays",
        "anchor": "essays",
        "en": "Essays & Reading Notes",
        "zh": "随笔与摘录",
    },
]
CATEGORY_MAP = {c["id"]: c for c in CATEGORIES}

KATEX_VERSION = "0.16.21"
PREVIEW_LIMIT = 5


def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, re.DOTALL)
    if not match:
        raise ValueError("Markdown file missing YAML frontmatter")
    meta = yaml.safe_load(match.group(1))
    body = match.group(2).strip()
    return meta, body


def protect_math(md_text: str) -> tuple[str, list[tuple[str, bool, str]]]:
    """Replace $$...$$ and $...$ spans with placeholders before Markdown parsing."""
    tokens: list[tuple[str, bool, str]] = []

    def stash(is_display: bool, content: str) -> str:
        key = f"MATHPLACEHOLDERTOKEN{len(tokens)}END"
        tokens.append((key, is_display, content))
        return key

    # 1. Protect fenced code blocks first so $ inside code isn't treated as math
    code_stash: list[tuple[str, str]] = []

    def stash_code(m: re.Match[str]) -> str:
        key = f"CODEPLACEHOLDERTOKEN{len(code_stash)}END"
        code_stash.append((key, m.group(0)))
        return key

    text = re.sub(r"```[\s\S]*?```|`[^`\n]+`", stash_code, md_text)

    # 2. Display math: $$ ... $$ (multiline or single-line)
    def replace_display(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        return "\n\n" + stash(True, inner) + "\n\n"

    text = re.sub(r"\$\$([\s\S]+?)\$\$", replace_display, text)

    # 3. Inline math: $ ... $ (single line, no leading/trailing space right next to $)
    def replace_inline(m: re.Match[str]) -> str:
        inner = m.group(1)
        return stash(False, inner)

    text = re.sub(r"(?<!\\)\$(?!\$)(?!\s)([^\$\n]+?)(?<!\s)(?<!\\)\$", replace_inline, text)

    # Restore code blocks
    for key, raw_code in code_stash:
        text = text.replace(key, raw_code)

    return text, tokens


def restore_math(rendered_html: str, tokens: list[tuple[str, bool, str]]) -> str:
    """Restore stashed math spans with HTML-escaped TeX so <, >, & stay intact for KaTeX."""
    out = rendered_html
    for key, is_display, content in tokens:
        escaped = html.escape(content, quote=False)
        if is_display:
            block = f'<div class="math-block">$$\n{escaped}\n$$</div>'
            out = out.replace(f"<p>{key}</p>", block)
            out = out.replace(key, block)
        else:
            out = out.replace(key, f"${escaped}$")
    return out


def slugify_heading(text: str, prefix: str, seen: dict[str, int]) -> str:
    clean = re.sub(r"<[^>]+>", "", text)
    clean = re.sub(r"\$[^$]*\$", "", clean).strip().lower()
    ascii_part = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", clean).strip("-")
    if not ascii_part:
        ascii_part = "sec"
    base = f"{prefix}-{ascii_part}"
    count = seen.get(base, 0) + 1
    seen[base] = count
    return base if count == 1 else f"{base}-{count}"


def render_markdown(md_text: str, lang_prefix: str) -> tuple[str, list[dict[str, Any]], str]:
    protected, tokens = protect_math(md_text)
    md = MarkdownIt("commonmark", {"html": True, "typographer": False}).enable("table")
    rendered = md.render(protected)

    # Wrap tables in responsive container
    rendered = re.sub(r"<table>", '<div class="table-wrap"><table>', rendered)
    rendered = re.sub(r"</table>", "</table></div>", rendered)

    # Make external links open in a new tab cleanly
    rendered = re.sub(
        r'<a href="(https?://[^"]+)">',
        r'<a href="\1" target="_blank" rel="noopener">',
        rendered,
    )

    # Restore math spans
    rendered = restore_math(rendered, tokens)

    # Extract h2/h3 headings and inject unique IDs
    toc: list[dict[str, Any]] = []
    seen_ids: dict[str, int] = {}

    def add_heading_id(m: re.Match[str]) -> str:
        level = int(m.group(1))
        inner = m.group(2)
        hid = slugify_heading(inner, lang_prefix, seen_ids)
        plain_label = re.sub(r"<[^>]+>", "", inner)
        toc.append({"level": level, "id": hid, "text": plain_label})
        return f'<h{level} id="{hid}">{inner}</h{level}>'

    rendered = re.sub(r"<h([23])>(.*?)</h\1>", add_heading_id, rendered, flags=re.DOTALL)

    # Plain text excerpt for search index
    plain = re.sub(r"\$\$[\s\S]*?\$\$", " ", md_text)
    plain = re.sub(r"\$[^$\n]+\$", " ", plain)
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
    plain = re.sub(r"[#>*_`|\-]+", " ", plain)
    plain = re.sub(r"\s+", " ", plain).strip()

    return rendered, toc, plain


def estimate_read_minutes(md_text: str, lang: str) -> int:
    text = re.sub(r"\$\$[\s\S]*?\$\$", " math ", md_text)
    text = re.sub(r"\$[^$\n]+\$", " math ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    if lang == "zh":
        cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
        en_words = len(re.findall(r"[A-Za-z0-9]+", text))
        mins = (cjk / 360.0) + (en_words / 220.0)
    else:
        words = len(re.findall(r"\S+", text))
        mins = words / 210.0
    return max(2, int(math.ceil(mins)))


def build_toc_html(toc: list[dict[str, Any]], extra_class: str, lang: str) -> str:
    if not toc:
        return ""
    links = []
    for item in toc:
        sub_cls = ' class="toc-sub"' if item["level"] == 3 else ""
        links.append(f'<a href="#{item["id"]}"{sub_cls}>{html.escape(item["text"])}</a>')
    hidden_attr = " hidden" if lang == "zh" else ""
    return (
        f'<div class="toc-list lang-pane {extra_class}" data-lang="{lang}"{hidden_attr}>'
        + "\n".join(links)
        + "</div>"
    )


def lang_pending_snippet() -> str:
    return (
        '<script>\n'
        '  if (new URLSearchParams(window.location.search).get("lang") === "zh") {\n'
        '    document.documentElement.classList.add("lang-pending");\n'
        '  }\n'
        '</script>\n'
        '<noscript><style>html.lang-pending body { visibility: visible !important; }</style></noscript>'
    )


def top_nav_html(home_href: str, blog_href: str, on_blog_index: bool) -> str:
    current = ' aria-current="page"' if on_blog_index else ""
    return f"""    <nav class="top-nav" aria-label="Blog navigation">
      <a href="{home_href}" data-lang-link data-en="Home" data-zh="主页">Home</a>
      <a href="{blog_href}" data-lang-link{current} data-en="Blog" data-zh="博客">Blog</a>
      <button type="button" class="search-trigger" id="searchTrigger" aria-expanded="false" aria-controls="searchPanel" data-en="Search" data-zh="搜索">Search</button>
      <div class="lang-switch" id="langSwitch" role="group" aria-label="Language">
        <button type="button" data-set-lang="en" aria-pressed="true">EN</button>
        <button type="button" data-set-lang="zh" aria-pressed="false">中文</button>
      </div>
    </nav>

    <div class="search-panel" id="searchPanel" hidden>
      <div class="search-input-wrap">
        <input type="search" class="search-input" id="searchInput" autocomplete="off" placeholder="Search posts by title, topic, or keywords…" aria-label="Search blog posts" />
      </div>
      <p class="search-empty" id="searchEmpty" hidden></p>
      <ul class="search-results" id="searchResults"></ul>
    </div>"""


def build_index_page(posts: list[dict[str, Any]]) -> str:
    total_count = len(posts)
    sidebar_cat_buttons = [
        f'          <button type="button" class="cat-filter-btn active" data-cat-filter="all" aria-pressed="true">'
        f'<span data-en="All" data-zh="全部">All</span>'
        f'<span class="sidebar-count">{total_count}</span></button>'
    ]
    mobile_cat_buttons = [
        f'        <button type="button" class="cat-pill active" data-cat-filter="all" aria-pressed="true">'
        f'<span data-en="All" data-zh="全部">All</span>'
        f'<span class="pill-count">{total_count}</span></button>'
    ]
    cat_sections = []

    for cat in CATEGORIES:
        cat_posts = [p for p in posts if p["category"] == cat["id"]]
        if not cat_posts:
            continue

        sidebar_cat_buttons.append(
            f'          <button type="button" class="cat-filter-btn" data-cat-filter="{cat["id"]}" aria-pressed="false">'
            f'<span data-en="{html.escape(cat["en"])}" data-zh="{html.escape(cat["zh"])}">{html.escape(cat["en"])}</span>'
            f'<span class="sidebar-count">{len(cat_posts)}</span></button>'
        )
        mobile_cat_buttons.append(
            f'        <button type="button" class="cat-pill" data-cat-filter="{cat["id"]}" aria-pressed="false">'
            f'<span data-en="{html.escape(cat["en"])}" data-zh="{html.escape(cat["zh"])}">{html.escape(cat["en"])}</span>'
            f'<span class="pill-count">{len(cat_posts)}</span></button>'
        )

        rows = []
        extra_count = max(0, len(cat_posts) - PREVIEW_LIMIT)
        for idx, p in enumerate(cat_posts):
            is_extra = idx >= PREVIEW_LIMIT
            extra_cls = " post-extra" if is_extra else ""
            extra_attr = " hidden" if is_extra else ""
            rows.append(
                f"""          <li class="post-row{extra_cls}"{extra_attr}>
            <time datetime="{p['date']}">{p['date']}</time>
            <div class="post-row-body">
              <div class="post-row-head">
                <a class="post-row-title" href="{p['slug']}/" data-lang-link data-en="{html.escape(p['en']['title'])}" data-zh="{html.escape(p['zh']['title'])}">{html.escape(p['en']['title'])}</a>
                <span class="post-row-meta" data-en="{p['en']['read_min']} min" data-zh="约 {p['zh']['read_min']} 分钟">{p['en']['read_min']} min</span>
              </div>
              <p class="post-row-summary" data-en="{html.escape(p['en']['summary'])}" data-zh="{html.escape(p['zh']['summary'])}">{html.escape(p['en']['summary'])}</p>
            </div>
          </li>"""
            )

        more_btn_html = ""
        if extra_count > 0:
            en_more = f"Show {extra_count} more"
            zh_more = f"展开其余 {extra_count} 篇"
            more_btn_html = (
                f'\n        <button type="button" class="cat-more-btn" data-cat-more="{cat["id"]}" '
                f'data-expanded="false" data-extra-count="{extra_count}" '
                f'data-more-en="{en_more}" data-more-zh="{zh_more}" '
                f'data-less-en="Show fewer" data-less-zh="收起">'
                f'<span class="cat-more-label" data-en="{en_more}" data-zh="{zh_more}">{en_more}</span>'
                f'</button>'
            )

        cat_sections.append(
            f"""      <section class="category-block" id="{cat['anchor']}" data-category="{cat['id']}" data-collapsed="false">
        <button type="button" class="category-toggle" aria-expanded="true" aria-controls="list-{cat['id']}">
          <span class="category-chevron" aria-hidden="true"></span>
          <span class="category-heading" data-en="{html.escape(cat['en'])}" data-zh="{html.escape(cat['zh'])}">{html.escape(cat['en'])}</span>
          <span class="category-count">({len(cat_posts)})</span>
        </button>
        <div class="category-body" id="list-{cat['id']}">
          <ul class="post-list">
{chr(10).join(rows)}
          </ul>{more_btn_html}
        </div>
      </section>"""
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Blog — Da Chang</title>
<meta name="description" content="Research notes by Da Chang on large-model optimization geometry, training dynamics, and high-performance systems." />
<link rel="canonical" href="{SITE_URL}/blog/" />
<link rel="icon" type="image/svg+xml" href="{FAVICON_DATA_URI}" />
{lang_pending_snippet()}
<link rel="stylesheet" href="assets/blog.css" />
</head>
<body data-page-type="index" data-blog-base="./" data-home-href="../" data-title-en="Blog — Da Chang" data-title-zh="博客 — 昌达 (Da Chang)">

  <aside>
    <div class="aside-inner">
      <a class="author-card" href="../" data-lang-link>
        <div class="author-avatar">
          <img src="../img/me_v2.jpg" alt="Da Chang" />
        </div>
        <div class="author-name" data-en="Da Chang<small>昌达</small>" data-zh="昌 达<small>Da Chang</small>">Da Chang<small>昌达</small></div>
      </a>

      <div class="sidebar-section desktop-only">
        <h2 class="sidebar-title" data-en="Categories" data-zh="分类">Categories</h2>
        <div class="sidebar-nav" role="group" aria-label="Filter by category">
{chr(10).join(sidebar_cat_buttons)}
        </div>
      </div>
    </div>
  </aside>

  <main>
{top_nav_html("../", "./", on_blog_index=True)}

    <header class="blog-header">
      <h1 data-en="Blog" data-zh="博客">Blog</h1>
      <p class="blog-intro" data-en="Research notes on optimization geometry, training dynamics, and high-performance systems." data-zh="关于优化几何、训练动力学与高性能系统的研究笔记。">Research notes on optimization geometry, training dynamics, and high-performance systems.</p>
    </header>

    <div class="posts-toolbar">
      <h2 class="posts-heading" data-en="Posts" data-zh="全部文章">Posts</h2>
      <div class="posts-controls">
        <button type="button" class="collapse-all-btn" id="collapseAllBtn" data-state="expanded" data-en="Collapse all" data-zh="全部收起">Collapse all</button>
        <div class="density-switch" id="densitySwitch" role="group" aria-label="List density">
          <button type="button" data-set-density="compact" aria-pressed="true" data-en="Compact" data-zh="紧凑">Compact</button>
          <button type="button" data-set-density="detailed" aria-pressed="false" data-en="Summaries" data-zh="摘要">Summaries</button>
        </div>
      </div>
    </div>

    <div class="mobile-cat-bar" role="group" aria-label="Filter by category">
{chr(10).join(mobile_cat_buttons)}
    </div>

    <div class="posts-shell" id="postsShell" data-density="compact" data-active-cat="all">
{chr(10).join(cat_sections)}
    </div>
  </main>

  <footer class="footer">
    <span data-en="Da Chang · Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences" data-zh="昌达 · 中国科学院深圳先进技术研究院">Da Chang · Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences</span>
    <a href="../" data-lang-link data-en="← Academic Homepage" data-zh="← 返回个人主页">← Academic Homepage</a>
  </footer>

<script src="assets/blog.js"></script>
</body>
</html>
"""


def build_post_page(
    post: dict[str, Any],
    prev_post: dict[str, Any] | None,
    next_post: dict[str, Any] | None,
) -> str:
    cat = CATEGORY_MAP[post["category"]]
    desktop_toc_en = build_toc_html(post["en"]["toc"], "desktop-toc", "en")
    desktop_toc_zh = build_toc_html(post["zh"]["toc"], "desktop-toc", "zh")
    mobile_toc_en = build_toc_html(post["en"]["toc"], "mobile-toc-list", "en")
    mobile_toc_zh = build_toc_html(post["zh"]["toc"], "mobile-toc-list", "zh")

    has_toc = bool(post["en"]["toc"] or post["zh"]["toc"])
    sidebar_toc_block = ""
    mobile_toc_block = ""
    if has_toc:
        sidebar_toc_block = f"""      <div class="sidebar-section desktop-only">
        <h2 class="sidebar-title" data-en="On this page" data-zh="本页目录">On this page</h2>
        {desktop_toc_en}
        {desktop_toc_zh}
      </div>"""
        mobile_toc_block = f"""      <details class="mobile-toc">
        <summary data-en="On this page" data-zh="本页目录">On this page</summary>
        {mobile_toc_en}
        {mobile_toc_zh}
      </details>"""

    pager_items = []
    if next_post:
        pager_items.append(
            f'<a href="../{next_post["slug"]}/" data-lang-link '
            f'data-en="← Newer: {html.escape(next_post["en"]["title"])}" '
            f'data-zh="← 较新：{html.escape(next_post["zh"]["title"])}">'
            f'← Newer: {html.escape(next_post["en"]["title"])}</a>'
        )
    if prev_post:
        pager_items.append(
            f'<a href="../{prev_post["slug"]}/" data-lang-link '
            f'data-en="Older: {html.escape(prev_post["en"]["title"])} →" '
            f'data-zh="较早：{html.escape(prev_post["zh"]["title"])} →">'
            f'Older: {html.escape(prev_post["en"]["title"])} →</a>'
        )
    pager_html = (
        f'<div class="article-pager">{"".join(pager_items)}</div>' if pager_items else ""
    )

    title_en_full = f'{post["en"]["title"]} — Da Chang'
    title_zh_full = f'{post["zh"]["title"]} — 昌达 (Da Chang)'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title_en_full)}</title>
<meta name="description" content="{html.escape(post['en']['summary'])}" />
<link rel="canonical" href="{SITE_URL}/blog/{post['slug']}/" />
<link rel="icon" type="image/svg+xml" href="{FAVICON_DATA_URI}" />
{lang_pending_snippet()}
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@{KATEX_VERSION}/dist/katex.min.css" crossorigin="anonymous" />
<link rel="stylesheet" href="../assets/blog.css" />
<script defer src="https://cdn.jsdelivr.net/npm/katex@{KATEX_VERSION}/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@{KATEX_VERSION}/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
</head>
<body data-page-type="post" data-blog-base="../" data-home-href="../../" data-title-en="{html.escape(title_en_full)}" data-title-zh="{html.escape(title_zh_full)}">

  <aside>
    <div class="aside-inner">
      <a class="author-card" href="../../" data-lang-link>
        <div class="author-avatar">
          <img src="../../img/me_v2.jpg" alt="Da Chang" />
        </div>
        <div class="author-name" data-en="Da Chang<small>昌达</small>" data-zh="昌 达<small>Da Chang</small>">Da Chang<small>昌达</small></div>
      </a>

{sidebar_toc_block}
    </div>
  </aside>

  <main>
{top_nav_html("../../", "../", on_blog_index=False)}

    <article class="article-wrap">
      <div class="byline">
        <a class="byline-cat" href="../#{cat['anchor']}" data-lang-link data-en="{html.escape(cat['en'])}" data-zh="{html.escape(cat['zh'])}">{html.escape(cat['en'])}</a>
        <span aria-hidden="true">·</span>
        <time datetime="{post['date']}">{post['date']}</time>
        <span aria-hidden="true">·</span>
        <span data-en="{post['en']['read_min']} min read" data-zh="约 {post['zh']['read_min']} 分钟阅读">{post['en']['read_min']} min read</span>
      </div>

      <h1 class="article-title" data-en="{html.escape(post['en']['title'])}" data-zh="{html.escape(post['zh']['title'])}">{html.escape(post['en']['title'])}</h1>

{mobile_toc_block}

      <div class="prose lang-pane" data-lang="en">
{post['en']['html']}
      </div>

      <div class="prose lang-pane" data-lang="zh" hidden>
{post['zh']['html']}
      </div>

      <nav class="article-nav" aria-label="Post navigation">
        <a href="../" data-lang-link data-en="← All posts" data-zh="← 返回全部文章">← All posts</a>
        {pager_html}
      </nav>
    </article>
  </main>

  <footer class="footer">
    <span data-en="Da Chang · Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences" data-zh="昌达 · 中国科学院深圳先进技术研究院">Da Chang · Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences</span>
    <a href="../../" data-lang-link data-en="← Academic Homepage" data-zh="← 返回个人主页">← Academic Homepage</a>
  </footer>

<script src="../assets/blog.js"></script>
</body>
</html>
"""


def build_zh_blog_redirect() -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>博客 — 昌达 (Da Chang)</title>
<meta http-equiv="refresh" content="0; url=../../blog/?lang=zh" />
<link rel="canonical" href="{SITE_URL}/blog/?lang=zh" />
<script>window.location.replace("../../blog/?lang=zh");</script>
</head>
<body>
<p>正在跳转至中文博客… <a href="../../blog/?lang=zh">点击这里</a></p>
</body>
</html>
"""


def main() -> None:
    posts: list[dict[str, Any]] = []

    for post_dir in sorted(POSTS_DIR.iterdir()):
        if not post_dir.is_dir():
            continue
        en_file = post_dir / "en.md"
        zh_file = post_dir / "zh.md"
        if not en_file.exists() or not zh_file.exists():
            raise FileNotFoundError(f"Post directory {post_dir} must contain both en.md and zh.md")

        en_meta, en_body = parse_frontmatter(en_file.read_text(encoding="utf-8"))
        zh_meta, zh_body = parse_frontmatter(zh_file.read_text(encoding="utf-8"))

        slug = en_meta.get("slug") or post_dir.name
        category = en_meta["category"]
        if category not in CATEGORY_MAP:
            raise ValueError(f"Unknown category '{category}' in {post_dir}")

        en_html, en_toc, en_plain = render_markdown(en_body, "en")
        zh_html, zh_toc, zh_plain = render_markdown(zh_body, "zh")

        posts.append(
            {
                "dir": post_dir,
                "slug": slug,
                "date": str(en_meta["date"]),
                "updated": str(en_meta.get("updated", en_meta["date"])),
                "category": category,
                "en": {
                    "title": en_meta["title"],
                    "summary": en_meta["summary"],
                    "html": en_html,
                    "toc": en_toc,
                    "plain": en_plain,
                    "read_min": estimate_read_minutes(en_body, "en"),
                },
                "zh": {
                    "title": zh_meta["title"],
                    "summary": zh_meta["summary"],
                    "html": zh_html,
                    "toc": zh_toc,
                    "plain": zh_plain,
                    "read_min": estimate_read_minutes(zh_body, "zh"),
                },
            }
        )

    # Sort newest first (date desc, updated desc, slug asc)
    posts.sort(key=lambda p: (p["date"], p["updated"], p["slug"]), reverse=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ZH_BLOG_DIR.mkdir(parents=True, exist_ok=True)

    # Write blog index
    (OUT_DIR / "index.html").write_text(build_index_page(posts), encoding="utf-8")

    # Write /zh/blog/ redirect
    (ZH_BLOG_DIR / "index.html").write_text(build_zh_blog_redirect(), encoding="utf-8")

    # Write each post page
    for i, post in enumerate(posts):
        next_post = posts[i - 1] if i > 0 else None       # newer
        prev_post = posts[i + 1] if i + 1 < len(posts) else None  # older
        post_out = OUT_DIR / post["slug"]
        post_out.mkdir(parents=True, exist_ok=True)
        (post_out / "index.html").write_text(
            build_post_page(post, prev_post=prev_post, next_post=next_post),
            encoding="utf-8",
        )
        # Copy published image assets (skip .drawio editable sources)
        src_assets = post["dir"] / "assets"
        if src_assets.is_dir():
            dst_assets = post_out / "assets"
            dst_assets.mkdir(parents=True, exist_ok=True)
            for asset in src_assets.iterdir():
                if asset.is_file() and asset.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"}:
                    shutil.copy2(asset, dst_assets / asset.name)

    # Write search index
    search_records = []
    for p in posts:
        cat = CATEGORY_MAP[p["category"]]
        search_records.append(
            {
                "slug": p["slug"],
                "date": p["date"],
                "category": p["category"],
                "category_en": cat["en"],
                "category_zh": cat["zh"],
                "title_en": p["en"]["title"],
                "title_zh": p["zh"]["title"],
                "summary_en": p["en"]["summary"],
                "summary_zh": p["zh"]["summary"],
                "text_en": p["en"]["plain"][:4000],
                "text_zh": p["zh"]["plain"][:4000],
            }
        )
    (OUT_DIR / "search-index.json").write_text(
        json.dumps(search_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Built {len(posts)} bilingual blog posts into {OUT_DIR}")


if __name__ == "__main__":
    main()

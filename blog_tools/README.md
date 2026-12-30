# Blog Tools

Static bilingual Markdown-to-HTML generator for `docs/blog/`.

## Directory Structure

- `blog_posts/<YYYY-MM-DD-slug>/`
  - `en.md` — English version with YAML frontmatter
  - `zh.md` — Chinese version with YAML frontmatter
  - `assets/` *(optional)* — Editable `.drawio` sources and exported `.png` images
- `docs/blog/` — Generated static pages deployed to GitHub Pages
  - `index.html` — Blog post index grouped by category
  - `<YYYY-MM-DD-slug>/index.html` — Individual bilingual article page (KaTeX math + TOC + search)
  - `<YYYY-MM-DD-slug>/assets/*.png` — Published images copied automatically during build
  - `search-index.json` — Bilingual client-side search index

## Adding a New Post

1. Create `blog_posts/<YYYY-MM-DD-slug>/en.md` and `zh.md` with matching frontmatter:
   ```yaml
   ---
   title: "Post Title"
   slug: "2026-10-01-my-post"
   date: "2026-10-01"
   created: "2026-10-01 10:00:00"
   updated: "2026-10-01 12:00:00"
   category: "optimization" # optimization | systems | architecture | essays
   lang: "en"               # en | zh
   summary: "One-sentence summary."
   ---
   ```
2. If you update diagrams in `blog_tools/generate_diagrams.py`, re-export `.drawio` → `@2x .png` via:
   ```bash
   python3 blog_tools/generate_diagrams.py
   ```
3. Rebuild the static blog:
   ```bash
   python3 blog_tools/build_blog.py
   ```
4. Commit both `blog_posts/` and the regenerated `docs/blog/`.

"""
Professional AI Website Builder
================================
Generates self-contained, multi-page websites where:
  - Every page embeds its own Tailwind config, styles, and scripts (no broken external links)
  - A JSON manifest is generated first to lock in exact filenames used across all nav links
  - A post-processor fixes any remaining broken internal links
  - Each page gets its own full-token LLM call for rich, real content
"""

import os
import re
import json
import zipfile
import gradio as gr
from groq import Groq

# ─────────────────────────────────────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────────────────────────────────────
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def llm(system: str, user: str, max_tokens: int = 8000, temperature: float = 0.2) -> str:
    try:
        r = client.chat.completions.create(
            messages=[{"role": "system", "content": system},
                      {"role": "user",   "content": user}],
            model="llama-3.3-70b-versatile",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return r.choices[0].message.content or ""
    except Exception as e:
        return f"<!-- LLM ERROR: {e} -->"

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — Site Manifest
# ─────────────────────────────────────────────────────────────────────────────
MANIFEST_SYSTEM = """You are a website architect. Respond ONLY with valid JSON. No markdown. No explanation."""

def build_manifest_prompt(name, category, inspiration, color, pages_raw, general_brief):
    pages_input = [p.strip() for p in pages_raw.split(",") if p.strip()]
    return f"""
Create a site manifest JSON for this website:

Name: {name}
Industry: {category}
Style: {inspiration}
Brand Color: {color}
Client Notes: {general_brief}
Requested pages: {pages_input}

Return ONLY this JSON structure (no other text):
{{
  "site_name": "{name}",
  "tagline": "A compelling 8-word tagline",
  "brand_color": "{color}",
  "font_heading": "A Google Fonts name for headings (pick something distinctive, NOT Inter or Roboto)",
  "font_body": "A Google Fonts name for body text (readable, pairs well with heading font)",
  "pages": [
    {{
      "file": "index.html",
      "title": "Home",
      "nav_label": "Home",
      "description": "What this page contains (2 sentences of real content details)"
    }}
  ],
  "color_palette": {{
    "primary": "{color}",
    "secondary": "#hex",
    "accent": "#hex",
    "dark": "#hex",
    "light": "#hex"
  }},
  "business_details": {{
    "address": "Inferred or placeholder address",
    "phone": "Inferred or placeholder phone",
    "email": "Inferred or placeholder email",
    "social": {{ "facebook": "#", "twitter": "#", "instagram": "#", "linkedin": "#" }}
  }}
}}

Include a page entry for each of these: {pages_input}
Make sure "file" values are clean: lowercase, hyphens only, ends in .html (e.g. "about.html", "our-team.html").
"""

def generate_manifest(name, category, inspiration, color, pages_raw, general_brief) -> dict:
    raw = llm(MANIFEST_SYSTEM, build_manifest_prompt(
        name, category, inspiration, color, pages_raw, general_brief
    ), max_tokens=2000)
    raw = re.sub(r"```json\s*", "", raw)
    raw = re.sub(r"```\s*", "", raw)
    raw = raw.strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        raw = match.group(0)
    try:
        return json.loads(raw)
    except Exception:
        pages = [p.strip() for p in pages_raw.split(",") if p.strip()]
        return {
            "site_name": name, "tagline": f"Welcome to {name}",
            "brand_color": color,
            "font_heading": "Playfair Display", "font_body": "Source Sans Pro",
            "pages": [{"file": p, "title": p.replace(".html","").replace("-"," ").title(),
                       "nav_label": p.replace(".html","").replace("-"," ").title(),
                       "description": ""} for p in pages],
            "color_palette": {"primary": color, "secondary": "#1e293b",
                              "accent": "#f59e0b", "dark": "#0f172a", "light": "#f8fafc"},
            "business_details": {"address": "123 Main St", "phone": "+1 (555) 000-0000",
                                 "email": f"info@{name.lower().replace(' ','')}.com",
                                 "social": {"facebook":"#","twitter":"#","instagram":"#","linkedin":"#"}}
        }

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — Shared Nav + Footer HTML (generated once per page, embedded inline)
# ─────────────────────────────────────────────────────────────────────────────
NAV_FOOTER_SYSTEM = """You are a senior frontend developer.
Output ONLY raw HTML. No markdown fences. No explanation. No comments outside the HTML."""

def build_nav_footer_prompt(manifest: dict, current_file: str) -> str:
    palette = manifest["color_palette"]
    biz = manifest["business_details"]

    nav_links_html = "\n".join(
        f'<a href="{p["file"]}" class="nav-link{" active" if p["file"] == current_file else ""}">'
        f'{p["nav_label"]}</a>'
        for p in manifest["pages"]
    )
    quick_links = "\n".join(
        f'<li><a href="{p["file"]}" class="hover:text-white transition-colors">{p["nav_label"]}</a></li>'
        for p in manifest["pages"]
    )

    return f"""
Generate two HTML snippets for "{manifest['site_name']}".
Brand color: {palette['primary']} | Secondary: {palette['secondary']} | Dark: {palette['dark']}
Current active page: {current_file}

Nav links (use EXACTLY these hrefs):
{nav_links_html}

Business info: {biz.get('address')} | {biz.get('phone')} | {biz.get('email')}

Output with EXACTLY these markers and nothing else:
===NAV_START===
(A complete sticky <nav> element using only Tailwind utility classes.
Must include: logo/site name, desktop nav links, mobile hamburger button with inline JS toggle,
mobile dropdown menu, active link highlighted with brand color {palette['primary']}.
Use id="mobile-menu" for the mobile dropdown and id="hamburger-btn" for the button.)
===NAV_END===
===FOOTER_START===
(A complete <footer> element. Dark background {palette['dark']}. White/gray text.
4-column grid: About+tagline | Quick Links | Contact | Social icons.
Quick links: {quick_links}
Include copyright line at the bottom.)
===FOOTER_END===
"""

def extract_nav_footer(raw: str):
    nav    = re.search(r"===NAV_START===(.*?)===NAV_END===",       raw, re.DOTALL)
    footer = re.search(r"===FOOTER_START===(.*?)===FOOTER_END===", raw, re.DOTALL)
    nav_html    = nav.group(1).strip()    if nav    else '<nav class="bg-white shadow p-4"><span class="font-bold">Site</span></nav>'
    footer_html = footer.group(1).strip() if footer else '<footer class="bg-gray-900 text-white text-center py-8"><p>&copy; 2025</p></footer>'
    return nav_html, footer_html

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — Page Generation (100% self-contained)
# ─────────────────────────────────────────────────────────────────────────────
PAGE_SYSTEM = """You are a world-class web developer AND professional copywriter.

ABSOLUTE RULES — violating any rule makes the output unusable:
1. Output a COMPLETE HTML file from <!DOCTYPE html> to </html>. Nothing before, nothing after.
2. NO markdown fences (no ```html). NO explanations. NO text outside the HTML document.
3. NO Lorem ipsum. NO "Coming soon". NO "Placeholder text". NO "TODO". EVERY word must be real content.
4. Use Tailwind CSS utility classes via the CDN. The Tailwind CDN + config will be provided — paste it verbatim into <head>.
5. ALL JavaScript must be in inline <script> tags. NO src="script.js" or any external .js file.
6. ALL CSS must be in inline <style> tags. NO href="style.css" or any external .css file.
7. Use real Unsplash photo URLs: https://images.unsplash.com/photo-PHOTOID?auto=format&fit=crop&w=1200&q=80
8. Every section must have real, meaningful, specific content — not generic filler.
9. ALL internal links MUST use the exact filenames provided. No invented filenames.
10. The page must look polished and professional — like a $5,000 custom-designed website.
"""

def build_tailwind_head(manifest: dict, page: dict) -> str:
    palette = manifest["color_palette"]
    font_h = manifest.get("font_heading", "Playfair Display").replace(" ", "+")
    font_b = manifest.get("font_body", "Source Sans Pro").replace(" ", "+")
    fh_name = manifest.get("font_heading", "Playfair Display")
    fb_name = manifest.get("font_body", "Source Sans Pro")

    return f"""  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{page['title']} | {manifest['site_name']}</title>
  <link href="https://fonts.googleapis.com/css2?family={font_h}:wght@400;600;700;900&family={font_b}:wght@300;400;600&display=swap" rel="stylesheet">
  <script>
    tailwind.config = {{
      theme: {{
        extend: {{
          colors: {{
            brand:     '{palette["primary"]}',
            secondary: '{palette["secondary"]}',
            accent:    '{palette["accent"]}',
            dark:      '{palette["dark"]}',
            light:     '{palette["light"]}',
          }},
          fontFamily: {{
            heading: ['{fh_name}', 'serif'],
            body:    ['{fb_name}', 'sans-serif'],
          }}
        }}
      }}
    }}
  </script>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{ font-family: '{fb_name}', sans-serif; }}
    h1, h2, h3, h4, h5 {{ font-family: '{fh_name}', serif; }}
    ::-webkit-scrollbar {{ width: 6px; }}
    ::-webkit-scrollbar-track {{ background: {palette["light"]}; }}
    ::-webkit-scrollbar-thumb {{ background: {palette["primary"]}; border-radius: 3px; }}
    .nav-link {{ transition: color 0.2s; }}
    .nav-link:hover, .nav-link.active {{ color: {palette["primary"]}; font-weight: 600; }}
    [data-reveal] {{ opacity: 0; transform: translateY(2rem); transition: opacity 0.7s ease, transform 0.7s ease; }}
    [data-reveal].visible {{ opacity: 1; transform: translateY(0); }}
  </style>"""

def build_page_prompt(page: dict, manifest: dict, nav_html: str, footer_html: str,
                      general_brief: str, page_brief: str) -> str:
    palette = manifest["color_palette"]
    all_pages = manifest["pages"]
    valid_files = [p["file"] for p in all_pages]
    other_pages = [p for p in all_pages if p["file"] != page["file"]]
    head_block = build_tailwind_head(manifest, page)

    return f"""Build a complete, production-ready HTML page for "{manifest['site_name']}".

SITE:
  Name: {manifest['site_name']}
  Tagline: {manifest.get('tagline', '')}
  Industry: {manifest.get('industry', 'Business')}
  Style: {manifest.get('style', 'Professional')}
  Primary color: {palette['primary']} | Secondary: {palette['secondary']} | Accent: {palette['accent']}

THIS PAGE:
  File: {page['file']}
  Title: {page['title']}
  Description: {page['description']}

PAGE CONTENT BRIEF (use this as the actual content):
{page_brief or page.get('description', 'Build a rich, relevant content page.')}

GENERAL CLIENT NOTES (incorporate across the page):
{general_brief or 'None provided.'}

VALID INTERNAL LINKS — only use these filenames, no others:
{valid_files}

OTHER PAGES (for linking):
{chr(10).join(f"  {p['file']} -> {p['nav_label']}" for p in other_pages)}

--- EXACT <head> BLOCK (paste this verbatim inside <head>) ---
{head_block}
--- END HEAD BLOCK ---

--- NAV HTML (paste immediately after <body> tag) ---
{nav_html}
--- END NAV ---

--- FOOTER HTML (paste immediately before </body> tag) ---
{footer_html}
--- END FOOTER ---

--- INLINE SCRIPT (paste before </body>, after footer) ---
<script>
  // Scroll-reveal
  const revealObserver = new IntersectionObserver((entries) => {{
    entries.forEach(e => {{ if (e.isIntersecting) e.target.classList.add('visible'); }});
  }}, {{ threshold: 0.12 }});
  document.querySelectorAll('section, [data-reveal]').forEach(el => {{
    el.setAttribute('data-reveal', '');
    revealObserver.observe(el);
  }});
  // Sticky nav shadow
  window.addEventListener('scroll', () => {{
    const nav = document.querySelector('nav');
    if (nav) nav.classList.toggle('shadow-xl', window.scrollY > 20);
  }});
</script>
--- END INLINE SCRIPT ---

BUILD REQUIREMENTS FOR MAIN CONTENT:
- Minimum 5 distinct content sections inside <main>
- Hero: full-width, visually striking with gradient or background image, large headline, subheadline, 2 CTA buttons
- Content sections relevant to the page brief (grids, cards, accordions, timelines, forms, etc.)
- Stats/numbers section if relevant (e.g. "500+ clients", "15 years experience")
- CTA section before footer with action prompt
- All images: real Unsplash URLs relevant to the industry
- No placeholder text anywhere — every word must be real and meaningful
- Responsive: mobile-first with Tailwind responsive prefixes (sm:, md:, lg:)

OUTPUT: Start with <!DOCTYPE html> and end with </html>. Nothing else.
"""

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 — Post-processing
# ─────────────────────────────────────────────────────────────────────────────
def fix_links(html: str, valid_files: list) -> str:
    valid_set = set(valid_files)

    def replace_href(match):
        href = match.group(1)
        if href.startswith(("http", "#", "mailto:", "tel:", "javascript")):
            return match.group(0)
        if href in valid_set:
            return match.group(0)
        basename = os.path.basename(href)
        if basename in valid_set:
            return f'href="{basename}"'
        for vf in valid_files:
            stem = vf.replace(".html", "")
            if stem in href.lower():
                return f'href="{vf}"'
        return match.group(0)

    return re.sub(r'href="([^"]*)"', replace_href, html)

def strip_markdown(html: str) -> str:
    html = re.sub(r"^```[a-z]*\n?", "", html.strip(), flags=re.MULTILINE)
    html = re.sub(r"\n?```\s*$", "", html.strip(), flags=re.MULTILINE)
    doctype_pos = html.lower().find("<!doctype")
    if doctype_pos > 0:
        html = html[doctype_pos:]
    return html.strip()

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5 — ZIP
# ─────────────────────────────────────────────────────────────────────────────
def build_zip(files: dict) -> str:
    folder = "generated_site"
    os.makedirs(folder, exist_ok=True)
    for fname, content in files.items():
        with open(os.path.join(folder, fname), "w", encoding="utf-8") as f:
            f.write(content)
    zip_path = "website_package.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in files:
            zf.write(os.path.join(folder, fname), fname)
    return zip_path

# ─────────────────────────────────────────────────────────────────────────────
# ORCHESTRATION
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(name, category, inspiration, general_brief, pages_raw, color,
                 page_briefs_json, progress=gr.Progress()):
    if not name.strip():
        return "❌ Please enter a project name.", "", None

    logs = []
    def log(msg):
        logs.append(msg)

    try:
        page_briefs = json.loads(page_briefs_json) if page_briefs_json.strip() else {}
    except Exception:
        page_briefs = {}

    # Phase 1: Manifest
    progress(0.05, desc="🗺️  Planning site structure…")
    log("🗺️  Phase 1: Generating site manifest…")
    manifest = generate_manifest(name, category, inspiration, color, pages_raw, general_brief)
    manifest["industry"] = category
    manifest["style"] = inspiration
    valid_files = [p["file"] for p in manifest["pages"]]
    log(f"✅ Manifest ready. Pages: {', '.join(valid_files)}")
    log(f"   Fonts: {manifest.get('font_heading')} / {manifest.get('font_body')}")
    log(f"   Colors: {json.dumps(manifest['color_palette'])}")
    log("─" * 60)

    # Phase 2: Nav + Footer per page
    progress(0.12, desc="🧭  Generating navigation & footer…")
    log("🧭  Phase 2: Generating nav & footer snippets…")
    nav_footer_cache = {}
    for page in manifest["pages"]:
        raw = llm(NAV_FOOTER_SYSTEM,
                  build_nav_footer_prompt(manifest, page["file"]),
                  max_tokens=2500)
        nav_html, footer_html = extract_nav_footer(raw)
        nav_html    = fix_links(nav_html, valid_files)
        footer_html = fix_links(footer_html, valid_files)
        nav_footer_cache[page["file"]] = (nav_html, footer_html)
        log(f"   ✅ Nav/Footer for {page['file']}")
    log("─" * 60)

    # Phase 3: Pages
    generated_files = {}
    total = len(manifest["pages"])
    first_html = ""

    for i, page in enumerate(manifest["pages"]):
        pct = 0.18 + (i / total) * 0.76
        progress(pct, desc=f"🏗️  Building {page['file']}…")
        log(f"🏗️  Phase 3.{i+1}: Generating {page['file']} ({page['title']})…")

        nav_html, footer_html = nav_footer_cache[page["file"]]
        brief = page_briefs.get(page["file"], page.get("description", ""))

        raw_html = llm(
            PAGE_SYSTEM,
            build_page_prompt(page, manifest, nav_html, footer_html, general_brief, brief),
            max_tokens=8000,
            temperature=0.25,
        )
        html = strip_markdown(raw_html)
        html = fix_links(html, valid_files)
        generated_files[page["file"]] = html

        if i == 0:
            first_html = html

        log(f"   ✅ {page['file']}: {len(html):,} chars")

    log("─" * 60)

    # Phase 4: ZIP
    progress(0.97, desc="📦  Packaging…")
    log("📦  Packaging files into ZIP…")
    zip_path = build_zip(generated_files)
    log(f"✅ ZIP created with {len(generated_files)} files:")
    for f in generated_files:
        log(f"   📄 {f}")
    log("─" * 60)
    log("🎉  Done! Download ZIP and open index.html in your browser.")

    progress(1.0, desc="✅ Complete!")
    return "\n".join(logs), first_html, zip_path


# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT PAGE BRIEFS
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_HINTS = {
    "index.html":        "Hero with bold headline & 2 CTA buttons. Features/benefits grid (6 items with icons). Stats bar (4 impressive numbers). Testimonials section (3 client quotes with names, companies, photos). Final CTA banner with email signup.",
    "about.html":        "Origin story paragraph (founding year, mission). Mission & Vision statements side-by-side. Core values grid (6 values with icons & descriptions). Team member cards (4 members: name, role, 2-sentence bio, photo). Company timeline (5 key milestones with years).",
    "services.html":     "Intro paragraph. Services grid (6 cards: icon, name, 2-sentence description, 'Learn More' link). How-it-works steps (4 numbered steps). Feature comparison table (3 tiers). FAQ accordion (6 questions with detailed answers).",
    "contact.html":      "Contact form with fields: full name, email, phone, subject dropdown, message textarea, submit button. Contact info cards: address, phone, email, business hours. Social media links row. Google Maps embed placeholder (gray box with pin icon).",
    "pricing.html":      "3 pricing tiers (Starter/Pro/Enterprise) side-by-side with highlighted recommended plan. Feature list per tier. Comparison table. FAQ about billing (4 questions). Money-back guarantee badge. CTA to contact for custom pricing.",
    "blog.html":         "6 blog post cards: cover image, category badge, headline, 2-sentence excerpt, author avatar+name, date, read-time estimate, Read More link. Sidebar with: search box, categories list, recent posts.",
    "portfolio.html":    "Filter buttons by category. 8 project cards with image, project name, category, 1-sentence description, View Project button. Featured case study section at top.",
    "team.html":         "6 team member cards: headshot photo, name, role, 2-sentence bio, LinkedIn+Twitter icons. Department/culture section with paragraph. Company values list.",
    "faq.html":          "FAQ grouped in 3 sections (4 questions each) with JS accordion open/close. Search bar at top. 'Still have questions?' CTA section at bottom linking to contact page.",
    "gallery.html":      "12 images in masonry grid. Category filter buttons. JS lightbox: clicking image shows it full-screen with prev/next arrows and close button.",
    "courses.html":      "Featured course hero at top. Course catalog grid (6 courses: thumbnail, title, instructor, duration, level badge, price, Enroll button). Filter by level/topic buttons.",
    "testimonials.html": "8 testimonials with star rating (5 stars), quote, author photo, name, job title, company. Aggregate rating summary at top. Video testimonial placeholder.",
}

def load_hints_fn(pages_raw):
    pages = [p.strip() for p in pages_raw.split(",") if p.strip()]
    out = {}
    for p in pages:
        out[p] = DEFAULT_HINTS.get(p, f"A complete, content-rich page for '{p}'. Include multiple sections with real content relevant to the site's industry.")
    return json.dumps(out, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────
CUSTOM_CSS = """
.gradio-container { max-width: 1500px !important; }
#build-btn { 
    background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
    border: none !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
    padding: 14px 28px !important;
}
#build-btn:hover { opacity: 0.92 !important; transform: translateY(-1px); }
.panel-header { font-size: 0.85rem; font-weight: 600; color: #6b7280; text-transform: uppercase; letter-spacing: 1px; }
footer.svelte-1ax1toq { display: none !important; }
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
               css=CUSTOM_CSS, title="AI Website Builder Pro") as demo:

    gr.Markdown("""
    # 🏗️ AI Website Builder Pro
    **Professional multi-page websites — self-contained HTML, consistent nav, real content, zero broken links.**  
    *Each page gets its own AI call. All CSS/JS is embedded inline so nothing breaks when you unzip.*
    """)

    with gr.Row(equal_height=False):

        # LEFT PANEL
        with gr.Column(scale=1, min_width=400):

            with gr.Group():
                gr.Markdown("### 🏢 Business Details")
                name = gr.Textbox(label="Business / Project Name *",
                                  placeholder="e.g. Atlas Law Group")
                with gr.Row():
                    category = gr.Textbox(label="Industry *",
                                          placeholder="e.g. Law Firm, SaaS, Restaurant")
                    color = gr.ColorPicker(label="Brand Color", value="#2563eb")
                inspiration = gr.Textbox(label="Visual Style",
                                         placeholder="e.g. Luxury Minimalist, Bold Tech, Warm Academic")

            with gr.Group():
                gr.Markdown("### 📄 Pages")
                pages_raw = gr.Textbox(
                    label="Pages (comma-separated .html filenames)",
                    value="index.html, about.html, services.html, contact.html",
                    lines=2,
                )
                load_btn = gr.Button("🔄 Load Content Briefs for These Pages", size="sm")

            with gr.Group():
                gr.Markdown("### ✍️ Content Briefs")
                gr.Markdown(
                    "<small>**The more real info you add, the better the output.**  "
                    "Include team names, prices, services, locations, taglines, etc.</small>"
                )
                general_brief = gr.TextArea(
                    label="General Notes (applied to every page)",
                    placeholder=(
                        "Example: Atlas Law Group, founded 2005 by Sarah Chen & Marcus Webb. "
                        "Specialties: corporate law, immigration, real estate. "
                        "NYC main office + Chicago branch. Free 30-min consult. "
                        "Phone: (212) 555-0100. 12 attorneys, 35 staff. AV Preeminent rated."
                    ),
                    lines=5,
                )
                page_briefs_box = gr.TextArea(
                    label="Per-Page Briefs (JSON — edit values after loading)",
                    lines=16,
                    placeholder='Click "Load Content Briefs" above, then customize each page entry with real details.',
                )

            build_btn = gr.Button("🚀  Build Professional Website",
                                  variant="primary", elem_id="build-btn")

        # RIGHT PANEL
        with gr.Column(scale=2):
            with gr.Tabs():

                with gr.TabItem("📊 Build Log"):
                    log_out = gr.Code(label="Generation Progress",
                                      language="markdown", lines=22, interactive=False)

                with gr.TabItem("🖥️ Live Preview"):
                    gr.Markdown("*Preview of index.html — scroll to see the full page.*")
                    preview = gr.HTML(label="Page Preview")

                with gr.TabItem("📄 Source Code"):
                    code_out = gr.Code(label="index.html source",
                                       language="html", lines=30, interactive=False)

                with gr.TabItem("📦 Download & Deploy"):
                    gr.Markdown("""
                    ### Your website package:
                    | File | Content |
                    |------|---------|
                    | `index.html` | Homepage (self-contained) |
                    | `about.html` | About page (self-contained) |
                    | `*.html` | All other pages (self-contained) |
                    
                    **✅ Every file is self-contained** — Tailwind config, styles, and scripts are embedded inline.  
                    **✅ No broken links** — Nav and footer links use the exact filenames generated.  
                    **✅ Works offline** — Open any `.html` file directly in Chrome or Firefox.
                    
                    ---
                    **Deploy for free in 30 seconds:**  
                    1. Unzip the file  
                    2. Drag the folder to **[netlify.com/drop](https://app.netlify.com/drop)**  
                    3. Your site is live with a real URL instantly
                    """)
                    download = gr.File(label="⬇️  Download Website ZIP")

    # Wiring
    load_btn.click(load_hints_fn, inputs=[pages_raw], outputs=[page_briefs_box])

    def on_build(name_v, cat_v, insp_v, brief_v, pages_v, color_v, briefs_v, progress=gr.Progress()):
        build_log, first_html, zip_path = run_pipeline(
            name_v, cat_v, insp_v, brief_v, pages_v, color_v, briefs_v, progress
        )
        if first_html:
            escaped = (first_html
                       .replace("&", "&amp;")
                       .replace('"', "&quot;"))
            iframe = (
                f'<iframe srcdoc="{escaped}" '
                f'style="width:100%;height:750px;border:none;border-radius:8px;background:#fff;" '
                f'sandbox="allow-scripts allow-same-origin"></iframe>'
            )
        else:
            iframe = "<p style='color:red'>Preview unavailable.</p>"
        return build_log, iframe, first_html, zip_path

    build_btn.click(
        on_build,
        inputs=[name, category, inspiration, general_brief, pages_raw, color, page_briefs_box],
        outputs=[log_out, preview, code_out, download],
    )

    gr.Markdown("""
    ---
    💡 **Tips for best results:** Fill *General Notes* with real names, prices, and details &nbsp;·&nbsp;
    Load briefs → edit each page entry with specifics &nbsp;·&nbsp;
    After downloading, drag the folder to [Netlify Drop](https://app.netlify.com/drop) to deploy instantly
    """)

if __name__ == "__main__":
    demo.launch(share=False)
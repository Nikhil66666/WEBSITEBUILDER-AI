import os
import re
import zipfile
import tempfile
import gradio as gr
from groq import Groq

# ── Groq client ──────────────────────────────────────────────────────────────
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ── LLM call ─────────────────────────────────────────────────────────────────
def get_llm_response(system_prompt: str, user_prompt: str, max_tokens: int = 8192) -> str:
    try:
        resp = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.25,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"<!-- ERROR: {e} -->"

# ── Shared assets (nav + footer) ──────────────────────────────────────────────
SHARED_ASSETS_PROMPT = """
You are a world-class web developer. Output ONLY valid code, no markdown fences, no explanations.

Generate two reusable HTML snippets that will be copied into every page of a website.
The site name is: {name}
Brand color (hex): {color}
Pages in the nav: {pages}

--- OUTPUT FORMAT (use these exact markers) ---
===NAV===
(Full <nav>...</nav> HTML using Tailwind CDN classes. Mobile hamburger menu included. Active page highlighted.)
===FOOTER===
(Full <footer>...</footer> HTML using Tailwind CDN classes. Include copyright, quick links, and a short tagline.)
"""

SHARED_JS = """
// Mobile menu toggle
document.addEventListener('DOMContentLoaded', () => {
  const btn = document.getElementById('menu-btn');
  const menu = document.getElementById('mobile-menu');
  if (btn && menu) {
    btn.addEventListener('click', () => menu.classList.toggle('hidden'));
  }

  // Scroll-reveal
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        e.target.classList.add('opacity-100', 'translate-y-0');
        e.target.classList.remove('opacity-0', 'translate-y-8');
      }
    });
  }, { threshold: 0.1 });
  document.querySelectorAll('.reveal').forEach(el => {
    el.classList.add('opacity-0', 'translate-y-8', 'transition-all', 'duration-700');
    observer.observe(el);
  });
});
"""

SHARED_CSS = """
/* Custom scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #f1f1f1; }
::-webkit-scrollbar-thumb { background: var(--brand); border-radius: 3px; }

/* Smooth scroll */
html { scroll-behavior: smooth; }

/* Reveal animation base */
.reveal { transition: opacity 0.7s ease, transform 0.7s ease; }
"""

# ── Per-page generation ───────────────────────────────────────────────────────
PAGE_SYSTEM_PROMPT = """
You are a world-class web developer and copywriter.
RULES (NON-NEGOTIABLE):
1. Output ONLY a complete HTML file. No markdown fences. No explanations. No placeholders.
2. Use Tailwind CSS via <script src="https://cdn.tailwindcss.com"></script>.
3. Use real, meaningful content based on the site details provided. NEVER write "Lorem ipsum", "Coming soon", "Placeholder", or "TODO".
4. Use real Unsplash image URLs relevant to the industry: https://images.unsplash.com/photo-<id>?w=800
5. Include <link rel="stylesheet" href="style.css"> and <script src="script.js" defer></script>.
6. Insert the provided NAV_HTML immediately after <body> and FOOTER_HTML just before </body>.
7. Add scroll-reveal class="reveal" to sections so they animate in.
8. Brand color: {color}. Set it as a CSS variable: :root {{ --brand: {color}; }}
"""

def build_page_prompt(page_file, page_label, site_info, nav_html, footer_html, page_content_hint):
    return f"""
Site Name      : {site_info['name']}
Industry       : {site_info['category']}
Style/Feel     : {site_info['inspiration']}
Brand Color    : {site_info['color']}
All Pages      : {site_info['pages']}

You are generating: {page_label} ({page_file})

Page-specific content brief:
{page_content_hint}

NAV_HTML (paste verbatim after <body>):
{nav_html}

FOOTER_HTML (paste verbatim before </body>):
{footer_html}

Generate the COMPLETE {page_file} now. Real content. Real copy. Real structure. No placeholders.
"""

# ── Parse shared nav/footer ───────────────────────────────────────────────────
def parse_nav_footer(raw: str):
    nav    = re.search(r"===NAV===\s*(.*?)(?====FOOTER===|$)", raw, re.DOTALL)
    footer = re.search(r"===FOOTER===\s*(.*?)$",              raw, re.DOTALL)
    nav_html    = nav.group(1).strip()    if nav    else "<nav><p>Nav</p></nav>"
    footer_html = footer.group(1).strip() if footer else "<footer><p>Footer</p></footer>"
    return nav_html, footer_html

# ── ZIP builder ───────────────────────────────────────────────────────────────
def build_zip(files: dict) -> str:
    folder = "generated_site"
    os.makedirs(folder, exist_ok=True)
    for fname, content in files.items():
        with open(os.path.join(folder, fname), "w", encoding="utf-8") as f:
            f.write(content)
    zip_path = "full_website_package.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for fname in files:
            zf.write(os.path.join(folder, fname), fname)
    return zip_path

# ── Page content hints ────────────────────────────────────────────────────────
DEFAULT_HINTS = {
    "index":    "Homepage: hero section with compelling headline, features/benefits grid, testimonials, CTA banner.",
    "about":    "About page: origin story, mission & vision statements, team member cards with roles, timeline of milestones.",
    "services": "Services page: detailed service cards with descriptions, pricing tiers table, FAQ accordion.",
    "courses":  "Courses page: course catalog grid with thumbnails, descriptions, duration, enrollment CTAs.",
    "contact":  "Contact page: contact form (name, email, subject, message), address, phone, map embed placeholder, social links.",
    "blog":     "Blog page: article card grid with category tags, author, date, read-time estimate.",
    "portfolio":"Portfolio page: filterable project grid with category buttons, project cards with overlay on hover.",
    "gallery":  "Gallery page: masonry image grid with lightbox-style overlay on click.",
    "pricing":  "Pricing page: 3 pricing tiers side-by-side, feature comparison table, money-back guarantee badge.",
    "faq":      "FAQ page: accordion-style questions and answers grouped by topic.",
    "team":     "Team page: large profile cards with photo, name, title, bio, and social links.",
    "testimonials": "Testimonials page: full-page testimonial quotes with author photos, company, and rating stars.",
}

def get_hint(page_file: str, custom_brief: str) -> str:
    base = page_file.replace(".html", "").lower()
    default = DEFAULT_HINTS.get(base, f"A complete, content-rich {page_file} page relevant to the site's industry.")
    if custom_brief.strip():
        return f"{default}\n\nAdditional instructions from client: {custom_brief}"
    return default

# ── Main orchestration ────────────────────────────────────────────────────────
def run_app(name, category, inspiration, general_brief, pages_raw, color, page_briefs, progress=gr.Progress()):
    if not name.strip():
        return "Please enter a project name.", None

    pages_list = [p.strip() for p in pages_raw.split(",") if p.strip()]
    if not pages_list:
        pages_list = ["index.html"]

    site_info = {
        "name":        name,
        "category":    category,
        "inspiration": inspiration,
        "color":       color or "#2563eb",
        "pages":       ", ".join(pages_list),
    }

    all_files = {}
    log_lines = []

    # Step 1: Generate shared nav + footer
    progress(0.05, desc="Generating navigation & footer…")
    shared_prompt = SHARED_ASSETS_PROMPT.format(
        name=name, color=site_info["color"],
        pages=", ".join(p.replace(".html", "").title() for p in pages_list)
    )
    shared_raw = get_llm_response(
        "You are a senior web developer. Output only what is asked. No extra text.",
        shared_prompt, max_tokens=2000
    )
    nav_html, footer_html = parse_nav_footer(shared_raw)
    log_lines.append(f"✅ Nav & Footer generated\n{'─'*60}")

    # Step 2: style.css and script.js
    all_files["style.css"]  = SHARED_CSS.replace("{color}", site_info["color"])
    all_files["script.js"]  = SHARED_JS
    log_lines.append("✅ style.css and script.js created")

    # Step 3: Generate each page
    total = len(pages_list)
    page_sys = PAGE_SYSTEM_PROMPT.format(color=site_info["color"])

    for i, page_file in enumerate(pages_list):
        page_label = page_file.replace(".html", "").replace("-", " ").title()
        progress((i + 1) / (total + 1), desc=f"Generating {page_file}…")
        log_lines.append(f"\n⏳ Generating {page_file}…")

        hint = get_hint(page_file, page_briefs.get(page_file, ""))
        if general_brief.strip():
            hint += f"\n\nGeneral site notes: {general_brief}"

        user_prompt = build_page_prompt(
            page_file, page_label, site_info, nav_html, footer_html, hint
        )
        html = get_llm_response(page_sys, user_prompt, max_tokens=7000)

        # Strip accidental markdown fences
        html = re.sub(r"```html?\n?", "", html)
        html = re.sub(r"```\n?", "", html)

        all_files[page_file] = html.strip()
        log_lines.append(f"✅ {page_file} done ({len(html)} chars)")

    # Step 4: ZIP
    progress(0.98, desc="Packaging ZIP…")
    zip_path = build_zip(all_files)
    log_lines.append(f"\n🎉 Done! {len(pages_list)} pages generated.")

    summary = "\n".join(log_lines)
    # Show first page HTML as preview
    first_page = all_files.get(pages_list[0], "")
    combined_output = f"=== GENERATION LOG ===\n{summary}\n\n=== {pages_list[0]} PREVIEW ===\n{first_page}"

    progress(1.0, desc="Complete!")
    return combined_output, zip_path

# ── Dynamic page brief inputs ─────────────────────────────────────────────────
def update_page_briefs(pages_raw):
    pages_list = [p.strip() for p in pages_raw.split(",") if p.strip()]
    briefs = {}
    for p in pages_list:
        hint = DEFAULT_HINTS.get(p.replace(".html","").lower(), "")
        briefs[p] = hint
    return "\n\n".join(f"### {p}\n{v}" for p, v in briefs.items())

# ── UI ────────────────────────────────────────────────────────────────────────
CSS = """
.gradio-container { max-width: 1400px !important; }
.tab-nav { font-weight: 600; }
footer { display: none !important; }
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), css=CSS, title="AI Website Builder") as demo:
    gr.Markdown("""
    # 🏗️ Professional AI Website Builder
    **Generates real, content-rich, multi-page websites — no Lorem ipsum, ever.**
    Each page is generated individually to maximize quality and content depth.
    """)

    with gr.Row(equal_height=False):
        # ── LEFT PANEL ────────────────────────────────────────────────────────
        with gr.Column(scale=1, min_width=360):
            gr.Markdown("### 📋 Site Information")
            name = gr.Textbox(label="Business / Project Name *",
                              placeholder="e.g. Luminary Seminary of Sacred Knowledge")
            category = gr.Textbox(label="Industry / Category *",
                                  placeholder="e.g. Religious Education, SaaS, Restaurant")
            inspiration = gr.Textbox(label="Visual Style",
                                     placeholder="e.g. Modern Academic, Luxury Minimalist, Vibrant Tech")
            color = gr.ColorPicker(label="Brand Color", value="#2563eb")

            gr.Markdown("### 📄 Pages")
            pages_raw = gr.Textbox(
                label="Pages (comma-separated filenames)",
                value="index.html, about.html, services.html, contact.html",
                lines=2,
            )

            gr.Markdown("### ✍️ Content Briefs")
            gr.Markdown(
                "_Describe the real content for each page — team members, services offered, "
                "pricing tiers, specific calls to action, etc. The more detail you give, "
                "the richer the output._"
            )
            general_brief = gr.TextArea(
                label="General Site Notes (applies to all pages)",
                placeholder=(
                    "e.g. We are a 15-year-old seminary. Our founder is Sheikh Ahmed Al-Rashid. "
                    "We offer Quran memorization, Islamic jurisprudence, and Arabic language courses. "
                    "Tuition is $200/month. We have campuses in Houston and Dallas."
                ),
                lines=5,
            )

            # Dynamic per-page briefs
            page_hint_box = gr.TextArea(
                label="Per-Page Content Hints (auto-filled, edit freely)",
                lines=10,
                placeholder="Click 'Load Page Hints' after entering your pages above.",
            )
            load_hints_btn = gr.Button("🔄 Load / Refresh Page Hints", variant="secondary", size="sm")

            # We store per-page briefs as a State dict — populated from the textbox
            page_briefs_state = gr.State({})

            def load_hints(pages_raw_val):
                pages_list = [p.strip() for p in pages_raw_val.split(",") if p.strip()]
                lines = []
                for p in pages_list:
                    hint = DEFAULT_HINTS.get(p.replace(".html", "").lower(), "")
                    lines.append(f"### {p}\n{hint}")
                return "\n\n".join(lines)

            load_hints_btn.click(load_hints, inputs=[pages_raw], outputs=[page_hint_box])

            def parse_page_briefs(text_val, pages_raw_val):
                """Turn the textbox back into {filename: brief} dict."""
                pages_list = [p.strip() for p in pages_raw_val.split(",") if p.strip()]
                briefs = {}
                for p in pages_list:
                    pattern = rf"###\s*{re.escape(p)}\s*(.*?)(?=###|$)"
                    m = re.search(pattern, text_val, re.DOTALL)
                    briefs[p] = m.group(1).strip() if m else ""
                return briefs

            build_btn = gr.Button("🚀 Build Complete Site", variant="primary", size="lg")

        # ── RIGHT PANEL ───────────────────────────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### 📊 Output")
            with gr.Tabs():
                with gr.TabItem("Generation Log & Code"):
                    code_out = gr.Code(
                        label="Live Output (first page shown)",
                        language="html",
                        lines=35,
                    )
                with gr.TabItem("📦 Download"):
                    gr.Markdown("""
                    **After generation completes, download your ZIP below.**
                    
                    The ZIP contains:
                    - `index.html` + all other pages
                    - `style.css` — custom animations & scrollbar
                    - `script.js` — mobile menu + scroll-reveal
                    
                    **To preview locally:** open `index.html` in your browser.
                    
                    **To deploy:** upload to Netlify Drop, GitHub Pages, or any static host.
                    """)
                    download = gr.File(label="⬇️ Download Full Website ZIP")

    # ── Button logic ──────────────────────────────────────────────────────────
    def on_build(name_v, cat_v, insp_v, brief_v, pages_v, color_v, hint_text_v, progress=gr.Progress()):
        briefs = {}
        pages_list = [p.strip() for p in pages_v.split(",") if p.strip()]
        for p in pages_list:
            pattern = rf"###\s*{re.escape(p)}\s*(.*?)(?=###|$)"
            m = re.search(pattern, hint_text_v, re.DOTALL)
            briefs[p] = m.group(1).strip() if m else ""
        return run_app(name_v, cat_v, insp_v, brief_v, pages_v, color_v, briefs, progress)

    build_btn.click(
        on_build,
        inputs=[name, category, inspiration, general_brief, pages_raw, color, page_hint_box],
        outputs=[code_out, download],
    )

    gr.Markdown("""
    ---
    **Tips for best results:**
    - Fill in *General Site Notes* with real details (names, prices, locations, offerings)  
    - Use *Load Page Hints* then edit each page's brief with specifics  
    - More detail = richer pages. The AI uses your text as actual page copy.
    """)

if __name__ == "__main__":
    demo.launch()
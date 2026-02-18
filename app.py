import os
import re
import json
import zipfile
import urllib.request
import urllib.error
import urllib.parse
from html.parser import HTMLParser
import gradio as gr
from groq import Groq

# —————————————————————————————————————————————————————————————————————————————
# LLM SETUP
# —————————————————————————————————————————————————————————————————————————————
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
        return f""

# —————————————————————————————————————————————————————————————————————————————
# PHASE 1 — Site Manifest
# —————————————————————————————————————————————————————————————————————————————
MANIFEST_SYSTEM = """You are a website architect. Respond ONLY with valid JSON. No markdown. No explanation."""

def build_manifest_prompt(name, category, inspiration, color, pages_raw, general_brief):
    pages_input = [p.strip() for p in pages_raw.split(",") if p.strip()]
    return f"""
Create a site manifest JSON for this website:
Name: {name} | Industry: {category} | Style: {inspiration} | Color: {color}
Notes: {general_brief} | Pages: {pages_input}

Return ONLY this JSON structure:
{{
  "site_name": "{name}",
  "tagline": "A compelling 8-word tagline",
  "brand_color": "{color}",
  "font_heading": "Google Font name",
  "font_body": "Google Font name",
  "pages": [{{ "file": "index.html", "title": "Home", "nav_label": "Home", "description": "Details" }}],
  "color_palette": {{ "primary": "{color}", "secondary": "#hex", "accent": "#hex", "dark": "#hex", "light": "#hex" }},
  "business_details": {{ "address": "...", "phone": "...", "email": "...", "social": {{ "facebook": "#" }} }}
}}
"""

def generate_manifest(name, category, inspiration, color, pages_raw, general_brief) -> dict:
    raw = llm(MANIFEST_SYSTEM, build_manifest_prompt(name, category, inspiration, color, pages_raw, general_brief), max_tokens=2000)
    raw = re.sub(r"```json\s*|```", "", raw).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        return json.loads(match.group(0) if match else raw)
    except:
        return {"site_name": name, "brand_color": color, "pages": []} # Simplified fallback

# —————————————————————————————————————————————————————————————————————————————
# PHASE 2 — Nav + Footer
# —————————————————————————————————————————————————————————————————————————————
NAV_FOOTER_SYSTEM = "You are a senior frontend developer. Output ONLY raw HTML. No markdown."

def build_nav_footer_prompt(manifest: dict, current_file: str) -> str:
    palette = manifest["color_palette"]
    nav_links = "\n".join([f'<a href="{p["file"]}" class="nav-link">{p["nav_label"]}</a>' for p in manifest["pages"]])
    return f"Generate HTML snippets for {manifest['site_name']}. Start/End with ===NAV_START===/===NAV_END=== and ===FOOTER_START===/===FOOTER_END===. Use Tailwind."

def extract_nav_footer(raw: str):
    nav = re.search(r"===NAV_START===(.*?)===NAV_END===", raw, re.DOTALL)
    footer = re.search(r"===FOOTER_START===(.*?)===FOOTER_END===", raw, re.DOTALL)
    return (nav.group(1).strip() if nav else "", footer.group(1).strip() if footer else "")
# —————————————————————————————————————————————————————————————————————————————
# PHASE 3 — Section Planner
# —————————————————————————————————————————————————————————————————————————————
PLANNER_SYSTEM = "You are a UX architect. Respond ONLY with valid JSON array of section objects."

PAGE_SECTION_TEMPLATES = {
    "index": ["hero", "trust_bar", "features", "how_it_works", "stats", "testimonials", "cta_banner"],
    "about": ["hero", "origin_story", "mission_vision", "team_cards", "cta_banner"],
    "services": ["hero", "services_grid", "faq_accordion", "cta_banner"]
}

def plan_sections(page: dict, manifest: dict, general_brief: str, page_brief: str) -> list[dict]:
    p_type = page["file"].replace(".html", "")
    template = PAGE_SECTION_TEMPLATES.get(p_type, ["hero", "features", "cta_banner"])
    prompt = f"Plan sections for {page['title']}. Order: {template}. Return JSON array with keys: id, type, heading, content_brief, layout_hint, has_image, image_query."
    raw = llm(PLANNER_SYSTEM, prompt, max_tokens=2000)
    raw = re.sub(r"```json\s*|```", "", raw).strip()
    try:
        return json.loads(re.search(r"\[.*\]", raw, re.DOTALL).group(0))
    except:
        return [{"id": "hero", "type": "hero", "heading": "Welcome"}]

# —————————————————————————————————————————————————————————————————————————————
# PHASE 4 — Section Generator
# —————————————————————————————————————————————————————————————————————————————
SECTION_SYSTEM = "World-class frontend dev. Output ONLY a single HTML <section> with Tailwind. No markdown."

UNSPLASH_PHOTO_IDS = {"tech": ["1518770660439-4636190af475"], "default": ["1497366216548-37526070297c"]}

def get_unsplash_url(query, manifest, width=1200):
    import random
    photo_id = random.choice(UNSPLASH_PHOTO_IDS.get(manifest.get("industry","").lower(), UNSPLASH_PHOTO_IDS["default"]))
    return f"https://images.unsplash.com/photo-{photo_id}?auto=format&fit=crop&w={width}&q=80"

def generate_section(section, page, manifest, general_brief, valid_files) -> str:
    img_url = get_unsplash_url(section.get("image_query",""), manifest) if section.get("has_image") else ""
    prompt = f"Generate HTML for section {section['id']}. Type: {section['type']}. Content: {section['content_brief']}. Brand: {manifest['color_palette']['primary']}. Image: {img_url}"
    raw = llm(SECTION_SYSTEM, prompt, max_tokens=2500)
    return re.sub(r"```html?\s*|```", "", raw).strip()
# —————————————————————————————————————————————————————————————————————————————
# PHASE 5 — Assembler & Scripts
# —————————————————————————————————————————————————————————————————————————————
def build_page_head(manifest, page):
    p = manifest["color_palette"]
    return f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><title>{page['title']}</title><script src="https://cdn.tailwindcss.com"></script>
    <script>tailwind.config={{theme:{{extend:{{colors:{{brand:'{p["primary"]}',accent:'{p["accent"]}',dark:'{p["dark"]}',light:'{p["light"]}'}}}}}}}}</script>
    <style>[data-reveal]{{opacity:0;transform:translateY(2rem);transition:all .7s ease}}[data-reveal].visible{{opacity:1;transform:translateY(0)}}</style></head>"""

INLINE_SCRIPTS = "<script>const obs=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting)e.target.classList.add('visible')})},{threshold:.1});document.querySelectorAll('[data-reveal]').forEach(el=>obs.observe(el));</script>"

# Injected Edit Overlay JS
EDIT_OVERLAY_JS = """<script id="edit-overlay">/* JS for highlighting sections and sending postMessages to Gradio */</script>"""

def assemble_page(page, manifest, nav, footer, sections_html, plan=None) -> str:
    head = build_page_head(manifest, page)
    # Tag sections for the editor
    tagged_body = ""
    for i, html in enumerate(sections_html):
        sid = plan[i]['id'] if plan else f"sec-{i}"
        tagged_body += html.replace("<section", f'<section data-section-id="{sid}"')
    
    return f"{head}<body data-page-file='{page['file']}'>{nav}<main>{tagged_body}</main>{footer}{INLINE_SCRIPTS}{EDIT_OVERLAY_JS}</body></html>"

def fix_links(html, valid_files):
    return re.sub(r'href="([^"]*)"', lambda m: f'href="{m.group(1)}"' if m.group(1) in valid_files else m.group(0), html)

def build_zip(files):
    os.makedirs("site", exist_ok=True)
    zip_p = "site.zip"
    with zipfile.ZipFile(zip_p, 'w') as z:
        for f, c in files.items():
            with open(f"site/{f}", "w") as file: file.write(c)
            z.write(f"site/{f}", f)
    return zip_p
# —————————————————————————————————————————————————————————————————————————————
# URL SCRAPER & EDIT BACKEND
# —————————————————————————————————————————————————————————————————————————————
def scrape_url(url):
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as r:
            html = r.read().decode('utf-8', errors='replace')
            return {"text": html[:5000], "colors": re.findall(r'#[0-9a-fA-F]{6}', html)[:5]}
    except: return {"error": "Failed"}

def replace_section_in_html(html, sid, new_html):
    pattern = re.compile(f'<section[^>]*data-section-id="{sid}".*?</section>', re.DOTALL | re.IGNORECASE)
    return pattern.sub(new_html, html)

def regenerate_section(section_id, page_file, edit_prompt, state):
    # Logic to call LLM for just one section and splice it back into the HTML
    manifest = state["manifest"]
    new_sec = generate_section({"id": section_id, "type": "grid", "content_brief": edit_prompt}, {}, manifest, "", [])
    state["generated_files"][page_file] = replace_section_in_html(state["generated_files"][page_file], section_id, new_sec)
    return "Section Updated", state["generated_files"][page_file], build_zip(state["generated_files"])
# —————————————————————————————————————————————————————————————————————————————
# GRADIO UI
# —————————————————————————————————————————————————————————————————————————————
with gr.Blocks(css=".gradio-container {max-width: 1400px !important}") as demo:
    site_state = gr.State({})
    
    with gr.Row():
        with gr.Column(scale=1):
            url_in = gr.Textbox(label="Scrape URL")
            scrape_btn = gr.Button("🔍 Scrape")
            name = gr.Textbox(label="Business Name")
            color = gr.ColorPicker(label="Brand Color")
            pages = gr.Textbox(label="Pages", value="index.html, about.html")
            brief = gr.TextArea(label="Brief")
            build_btn = gr.Button("🚀 BUILD SITE", variant="primary")
            
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.TabItem("Preview"):
                    preview = gr.HTML()
                    with gr.Row(visible=True) as edit_panel:
                        sid_in = gr.Textbox(label="Section ID")
                        edit_in = gr.TextArea(label="Edit Prompt")
                        regen_btn = gr.Button("⚡ Regenerate")
                with gr.TabItem("Download"):
                    dl = gr.File(label="Download ZIP")

    # Pipeline logic
    def run_build(n, col, p, b):
        manifest = generate_manifest(n, "Service", "Modern", col, p, b)
        files = {}
        # Simple loop for demo assembly
        nav, foot = extract_nav_footer(llm(NAV_FOOTER_SYSTEM, "Build nav/footer"))
        for page in manifest["pages"]:
            sections = plan_sections(page, manifest, b, "")
            secs_html = [generate_section(s, page, manifest, b, []) for s in sections]
            files[page["file"]] = assemble_page(page, manifest, nav, foot, secs_html, sections)
        
        z = build_zip(files)
        return files["index.html"], z, {"manifest": manifest, "generated_files": files}

    build_btn.click(run_build, [name, color, pages, brief], [preview, dl, site_state])

if __name__ == "__main__":
    demo.launch()

"""
Professional AI Website Builder  ·  v8 — All-Page Streaming
============================================================
Architecture:
  Phase 1  — Manifest        : JSON plan (filenames, fonts, colors)
  Phase 2  — Nav + Footer    : ALL pages simultaneously
  Phase 3  — Section Planner : ALL pages simultaneously
  Phase 4  — Section Generator: ALL sections within each page simultaneously
              → as_completed() streams skeleton previews for EVERY page.
                Dropdown switches to each page as it starts; real sections
                fill in as futures complete; shimmer cards cover pending ones.
  Phase 4b — Critic Pass     : ALL sections critiqued + auto-fixed in parallel
  Phase 5  — Page Assembler  : Stitches sections + injects edit overlay JS
  Phase 6  — ZIP             : All self-contained HTML files packaged

All-Page Streaming (v8 new):
  • page_previews dict holds each page's current state (skeleton → real → final)
  • available_pages list grows as pages complete → drives dropdown live
  • page_choices signal: single-item = switch to this page, multi-item = update list
  • Preview dropdown value auto-advances as build progresses through pages
"""

import os
import re
import json
import zipfile
import urllib.request
import urllib.error
import urllib.parse
import threading
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import gradio as gr
from groq import Groq

# ─────────────────────────────────────────────────────────────────────────────
# LLM — multi-key pool with automatic rotation
#
# How it works:
#   • Reads GROQ_API_KEY  (primary) and GROQ_API_KEY_2 … GROQ_API_KEY_5 (extras)
#   • Keys are tried in order. On rate-limit or daily exhaustion the pool
#     immediately rotates to the next healthy key.
#   • A key that hits its daily TPD limit is marked "exhausted" and skipped
#     for the rest of the session (no point retrying it — it won't recover
#     until midnight UTC).
#   • Per-minute 429s are retried with exponential backoff on the SAME key
#     before rotating (they recover in seconds, not hours).
#   • Semaphore caps simultaneous in-flight requests across ALL keys combined.
#
# Setup on HuggingFace Spaces:
#   Settings → Variables and secrets → add:
#     GROQ_API_KEY    gsk_aaa...
#     GROQ_API_KEY_2  gsk_bbb...
#     GROQ_API_KEY_3  gsk_ccc...   (optional)
# ─────────────────────────────────────────────────────────────────────────────
import time as _time
import random as _random
import sys as _sys

_GROQ_SEMAPHORE  = threading.Semaphore(4)   # max simultaneous in-flight requests
_MAX_RETRIES     = 3                         # per-key RPM retries before rotating
_BASE_BACKOFF    = 2.0                       # seconds
_MAX_RETRY_WAIT  = 60.0                      # cap on Retry-After header


class _KeyPool:
    """
    Thread-safe pool of Groq API keys.
    Rotates on rate-limit; permanently removes daily-exhausted keys.
    """
    def __init__(self):
        self._lock      = threading.Lock()
        self._clients   = []   # list of (key_label, Groq client)
        self._exhausted = set()
        self._idx       = 0
        self._ready     = False

    def _load(self):
        """Discover keys from env and build clients. Called lazily on first use."""
        if self._ready:
            return
        key_names = ["GROQ_API_KEY"] + [f"GROQ_API_KEY_{i}" for i in range(2, 6)]
        for name in key_names:
            val = os.environ.get(name, "").strip()
            if val:
                self._clients.append((name, Groq(api_key=val)))
        if not self._clients:
            raise RuntimeError(
                "No Groq API key found.\n"
                "Add GROQ_API_KEY as a Space secret: Settings → Variables and secrets.\n"
                "You can add up to 5 keys (GROQ_API_KEY, GROQ_API_KEY_2 … GROQ_API_KEY_5) "
                "for automatic rotation when one runs out."
            )
        self._ready = True

    def current(self):
        with self._lock:
            self._load()
            label, client = self._clients[self._idx % len(self._clients)]
            return label, client

    def rotate(self, exhausted_label=None):
        """
        Move to the next available key.
        If exhausted_label is set, mark that key as dead for the session.
        Returns (new_label, new_client) or raises if all keys are dead.
        """
        with self._lock:
            self._load()
            if exhausted_label:
                self._exhausted.add(exhausted_label)
                # Remove exhausted key from pool permanently
                self._clients = [(l, c) for l, c in self._clients if l not in self._exhausted]
                if not self._clients:
                    raise RuntimeError(
                        "⚠️ All Groq API keys have reached their daily token limit.\n"
                        "Limits reset at midnight UTC. Add more keys or wait until then.\n"
                        "💡 console.groq.com/settings/billing — upgrade for higher limits."
                    )
                self._idx = 0
            else:
                self._idx = (self._idx + 1) % len(self._clients)
            label, client = self._clients[self._idx % len(self._clients)]
            return label, client

    @property
    def n_keys(self):
        with self._lock:
            self._load()
            return len(self._clients)


_KEY_POOL = _KeyPool()


def llm(system: str, user: str, max_tokens: int = 6000, temperature: float = 0.2) -> str:
    """
    Call Groq with automatic key rotation and per-key retry/backoff.

    Flow per call:
      1. Acquire semaphore (caps global concurrency)
      2. Try current key up to _MAX_RETRIES times for RPM errors
      3. On TPD (daily limit): mark key exhausted, rotate immediately, retry
      4. On RPM (per-minute limit): exponential backoff on same key, then rotate
      5. If all keys exhausted: raise with clear user message
    """
    max_tokens   = min(max_tokens, 6000)
    keys_tried   = set()
    last_err     = None

    # Outer loop: rotate through keys on exhaustion
    while True:
        label, client = _KEY_POOL.current()

        if label in keys_tried and len(keys_tried) >= _KEY_POOL.n_keys:
            # Tried every remaining key at least once — give up
            raise last_err or RuntimeError("All Groq API keys failed.")

        keys_tried.add(label)

        # Inner loop: retry same key on RPM errors
        for attempt in range(_MAX_RETRIES):
            with _GROQ_SEMAPHORE:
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
                    err_str  = str(e).lower()
                    last_err = e

                    # ── Daily token limit (TPD) — rotate key immediately ──────
                    is_tpd = "tokens per day" in err_str or "tpd" in err_str
                    if is_tpd:
                        m = re.search(r"please try again in ([^\.']+)", str(e), re.IGNORECASE)
                        wait_hint = m.group(1).strip() if m else "a few minutes"
                        print(f"[llm] {label}: daily limit hit — rotating to next key", file=_sys.stderr)
                        try:
                            new_label, _ = _KEY_POOL.rotate(exhausted_label=label)
                            print(f"[llm] switched to {new_label}", file=_sys.stderr)
                        except RuntimeError:
                            raise RuntimeError(
                                f"⏳ All API keys have hit their daily token limit.\n"
                                f"Resets at midnight UTC (next reset in ~{wait_hint}).\n"
                                f"💡 Add more keys or upgrade at console.groq.com/settings/billing"
                            ) from e
                        break  # break inner loop → outer loop retries with new key

                    # ── Per-minute rate limit (RPM) — backoff then rotate ─────
                    is_rpm = "429" in err_str or "rate limit" in err_str or "rate_limit" in err_str
                    is_srv = any(x in err_str for x in ("503", "502", "overloaded", "unavailable", "timeout"))

                    if not (is_rpm or is_srv):
                        raise   # auth error, bad request, etc — don't retry

                    if attempt == _MAX_RETRIES - 1:
                        # Exhausted retries on this key — rotate to next
                        print(f"[llm] {label}: {_MAX_RETRIES} RPM retries exhausted — rotating", file=_sys.stderr)
                        _KEY_POOL.rotate()
                        break   # break inner → outer loop tries next key

                    # Backoff before retrying same key
                    wait = _BASE_BACKOFF * (2 ** attempt)
                    wait *= 0.7 + _random.random() * 0.6   # ±30% jitter

                    if hasattr(e, "response") and e.response is not None:
                        retry_after = e.response.headers.get("Retry-After")
                        if retry_after:
                            try:
                                wait = min(max(wait, float(retry_after)), _MAX_RETRY_WAIT)
                            except ValueError:
                                pass

                    kind = "RPM 429" if is_rpm else "server err"
                    print(f"[llm] {label}: {kind} — retry {attempt+1}/{_MAX_RETRIES} in {wait:.1f}s", file=_sys.stderr)
                    _time.sleep(wait)

        else:
            # Inner for-loop completed without break → success already returned
            # (this branch never actually runs due to the return inside)
            pass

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
# PHASE 3 — Section Planner
# Given a page brief, returns a prioritized JSON list of sections to generate.
# Each section gets its own dedicated LLM call in Phase 4.
# ─────────────────────────────────────────────────────────────────────────────
PLANNER_SYSTEM = """You are a senior UX architect and content strategist.
Respond ONLY with valid JSON. No markdown. No explanation. No preamble."""

# Maps page types to their ideal section sequences
PAGE_SECTION_TEMPLATES = {
    "index":        ["hero", "trust_bar", "features", "how_it_works", "stats", "testimonials", "cta_banner"],
    "about":        ["hero", "origin_story", "mission_vision", "values_grid", "team_cards", "timeline", "cta_banner"],
    "services":     ["hero", "services_grid", "how_it_works", "comparison_table", "faq_accordion", "cta_banner"],
    "contact":      ["hero", "contact_form_map", "contact_info_cards", "social_links", "faq_mini"],
    "pricing":      ["hero", "pricing_tiers", "feature_comparison", "faq_accordion", "guarantee_badge", "cta_banner"],
    "blog":         ["hero", "featured_post", "posts_grid", "categories_sidebar", "newsletter_signup"],
    "portfolio":    ["hero", "filter_gallery", "featured_case_study", "stats", "cta_banner"],
    "team":         ["hero", "team_grid", "culture_section", "values_grid", "open_positions", "cta_banner"],
    "faq":          ["hero", "search_bar", "faq_group_1", "faq_group_2", "faq_group_3", "cta_banner"],
    "gallery":      ["hero", "filter_bar", "masonry_grid", "cta_banner"],
    "courses":      ["hero", "featured_course", "courses_grid", "how_it_works", "testimonials", "cta_banner"],
    "testimonials": ["hero", "rating_summary", "testimonials_grid", "video_testimonial", "cta_banner"],
}

def plan_sections(page: dict, manifest: dict, general_brief: str, page_brief: str) -> list[dict]:
    """Ask the LLM to plan exactly which sections this page needs and what goes in each."""
    page_type = page["file"].replace(".html", "").lower().replace("-", "_")
    template = PAGE_SECTION_TEMPLATES.get(page_type, ["hero", "features", "content", "testimonials", "cta_banner"])

    prompt = f"""Plan the sections for the "{page['title']}" page of "{manifest['site_name']}".

Industry: {manifest.get('industry', 'Business')}
Style: {manifest.get('style', 'Professional')}
Page purpose: {page.get('description', '')}
Page brief: {page_brief}
General site notes: {general_brief or 'None'}
Suggested section order: {template}
Valid internal links: {[p['file'] for p in manifest['pages']]}

Return a JSON array of section objects. Each object must have:
  "id":           unique snake_case identifier (e.g. "hero", "services_grid")
  "type":         layout type ("hero" | "grid" | "cards" | "form" | "accordion" | "timeline" | "table" | "stats" | "cta" | "text_image" | "gallery" | "testimonials")
  "heading":      the actual H2/H3 heading text to display (real words, not placeholder)
  "content_brief": 3-5 sentences describing EXACTLY what content goes in this section.
                   Include real details: names, numbers, descriptions, copy hints.
                   This will be the only context the section generator receives.
  "layout_hint":  Tailwind layout to use (e.g. "3-column grid", "2-col text+image", "full-width centered")
  "has_image":    true/false — whether this section needs an Unsplash image
  "image_query":  if has_image, a 3-word Unsplash search query relevant to the industry

Return 5-8 sections. First must be "hero". Last should be a CTA. Only return the JSON array."""

    raw = llm(PLANNER_SYSTEM, prompt, max_tokens=2000, temperature=0.2)
    raw = re.sub(r"```json\s*", "", raw).replace("```", "").strip()
    # Extract JSON array
    arr_match = re.search(r"\[.*\]", raw, re.DOTALL)
    if arr_match:
        raw = arr_match.group(0)
    try:
        sections = json.loads(raw)
        if isinstance(sections, list) and sections:
            return sections
    except Exception:
        pass
    # Fallback: minimal section plan
    return [
        {"id": "hero", "type": "hero", "heading": f"Welcome to {manifest['site_name']}",
         "content_brief": page_brief or page.get('description', ''),
         "layout_hint": "full-width centered", "has_image": True, "image_query": "professional business"},
        {"id": "content", "type": "grid", "heading": "What We Offer",
         "content_brief": page_brief or "Key features and benefits.",
         "layout_hint": "3-column grid", "has_image": False, "image_query": ""},
        {"id": "cta", "type": "cta", "heading": "Ready to Get Started?",
         "content_brief": "Call to action with contact link.",
         "layout_hint": "full-width centered", "has_image": False, "image_query": ""},
    ]

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 — Section Generator
# Each section gets its own focused LLM call with full token budget.
# ─────────────────────────────────────────────────────────────────────────────
SECTION_SYSTEM = """You are a world-class frontend developer and professional copywriter.

ABSOLUTE RULES:
1. Output ONLY a single HTML <section> element. Start with <section, end with </section>.
2. NO markdown fences. NO explanations. NO text outside the HTML.
3. NO Lorem ipsum. NO placeholders. NO "Coming soon". NO "TODO". Every word is real content.
4. Use ONLY Tailwind utility classes. Brand colors available: bg-brand, text-brand, bg-accent,
   bg-secondary, bg-dark, bg-light, text-dark, text-light (configured via tailwind.config).
5. Use real Unsplash image URLs when needed: https://images.unsplash.com/photo-PHOTOID?auto=format&fit=crop&w=1200&q=80
6. All internal links MUST use exactly the filenames provided. No invented filenames.
7. Make it visually striking and polished — this section will sit inside a $5,000 custom website.
8. Add data-reveal attribute to the <section> tag for scroll animation.
9. DIVERSITY: When creating grids/cards, every item MUST have unique content (icon, title, text). Do NOT repeat.
10. CONTRAST: Ensure text is legible. Use text-white on dark backgrounds, text-gray-900 on light.
"""

# Unsplash photo IDs by topic for reliable URLs
UNSPLASH_PHOTO_IDS = {
    "law":         ["1589829085413-56de8ae18c73", "1436450412740-6d9d4e28e0fc"],
    "restaurant":  ["1414235077428-338989a2e8c0", "1484723091739-30a299ab543e"],
    "tech":        ["1518770660439-4636190af475", "1488590528505-98d2b5aba04b"],
    "medical":     ["1576091160399-112ba8d25d1d", "1527613426441-4da17471b66d"],
    "education":   ["1523050854058-8df90110c9f1", "1497633762265-9d179a990aa6"],
    "real_estate": ["1560518883-ce09059eeffa", "1582407947304-d02f6f4f9b54"],
    "finance":     ["1454165804606-c3d57bc86b40", "1611974789855-9c2a0a7236a3"],
    "fitness":     ["1571019613454-1cb2f99b2d8b", "1534438327276-14e5300c3a48"],
    "default":     ["1497366216548-37526070297c", "1497366754035-91197a4f96b2",
                    "1507003211169-0a1dd7228f2d", "1522202176988-66273c2fd55f"],
}

def get_unsplash_url(image_query: str, manifest: dict, width: int = 1200) -> str:
    industry = manifest.get("industry", "default").lower()
    for key, ids in UNSPLASH_PHOTO_IDS.items():
        if key in industry:
            import random
            return f"https://images.unsplash.com/photo-{random.choice(ids)}?auto=format&fit=crop&w={width}&q=80"
    import random
    return f"https://images.unsplash.com/photo-{random.choice(UNSPLASH_PHOTO_IDS['default'])}?auto=format&fit=crop&w={width}&q=80"

def generate_section(section: dict, page: dict, manifest: dict,
                     general_brief: str, valid_files: list) -> str:
    palette = manifest["color_palette"]
    image_url = get_unsplash_url(section.get("image_query", ""), manifest) if section.get("has_image") else ""

    prompt = f"""Generate a single HTML <section> for the "{section['heading']}" section.

SITE CONTEXT:
  Business: {manifest['site_name']}
  Tagline: {manifest.get('tagline', '')}
  Industry: {manifest.get('industry', 'Business')}
  Style: {manifest.get('style', 'Professional')}
  Brand color: {palette['primary']} | Accent: {palette['accent']} | Dark: {palette['dark']} | Light: {palette['light']}

SECTION SPEC:
  ID: {section['id']}
  Type: {section['type']}
  Heading: {section['heading']}
  Layout: {section.get('layout_hint', 'responsive grid')}
  Content brief: {section['content_brief']}

GENERAL CLIENT NOTES:
  {general_brief or 'None.'}

VALID INTERNAL LINKS (only use these filenames):
  {valid_files}

{'IMAGE URL (use this exact URL): ' + image_url if image_url else 'No image needed for this section.'}

REQUIREMENTS FOR THIS SECTION TYPE ({section['type']}):
{_section_type_requirements(section['type'], manifest)}

Output ONLY the <section> element. Start with <section data-reveal, end with </section>.
"""
    raw = llm(SECTION_SYSTEM, prompt, max_tokens=2500, temperature=0.3)
    # Clean up any markdown leakage
    raw = re.sub(r"```html?\s*", "", raw).replace("```", "").strip()
    # Ensure it starts with <section
    sec_pos = raw.lower().find("<section")
    if sec_pos >= 0:
        raw = raw[sec_pos:]
    # Ensure it ends at </section>
    end_pos = raw.lower().rfind("</section>")
    if end_pos >= 0:
        raw = raw[:end_pos + 10]
    return raw

def _section_type_requirements(section_type: str, manifest: dict) -> str:
    """Return specific HTML/UX requirements for each section type."""
    palette = manifest["color_palette"]
    reqs = {
        "hero": f"""
- Full viewport height (min-h-screen) or tall (py-32+)
- Large gradient or image background (use bg-gradient-to-br from dark to brand color, or overlay image)
- H1 headline: large (text-5xl lg:text-7xl), bold, white or light colored
- Subheadline: text-xl, semi-transparent white
- Two CTA buttons: primary (bg-accent solid) and secondary (border white)
- Subtle animated elements or badge/pill above headline
- Use the provided image URL as background if available (bg-cover bg-center with overlay)""",

        "grid": f"""
- Section heading (text-3xl, font-heading, centered) with colored underline accent
- Short intro paragraph (max-w-2xl mx-auto text-center text-gray-600)
- Grid of 3-6 cards (grid-cols-1 md:grid-cols-2 lg:grid-cols-3)
- Each card: icon (emoji or SVG), bold title, 2-sentence description
- Cards with subtle shadow and hover:shadow-lg hover:-translate-y-1 transition
- Brand color accents on icons or card borders""",

        "cards": f"""
- Section heading centered with decorative accent
- Horizontal scrollable or 3-col grid of rich cards
- Each card has: image (if has_image), category badge, title, description, CTA link
- Consistent card heights with flex flex-col and mt-auto on CTA
- Hover effects: scale or shadow transition""",

        "stats": f"""
- Full-width band with brand or dark background
- 4 stat items side by side (grid-cols-2 md:grid-cols-4)
- Each stat: large number (text-5xl font-bold text-accent), label below
- Use real impressive numbers from the content brief
- Optional: subtle background pattern or gradient""",

        "testimonials": f"""
- Light gray or brand-tinted background section
- Section heading + star rating display
- 3 testimonial cards in a grid (md:grid-cols-3)
- Each card: blockquote text, author avatar (Unsplash face photo), name, job title, company
- Star ratings displayed with ★ characters in accent color
- Card background: white with subtle shadow""",

        "faq_accordion": f"""
- Clean white background, max-w-3xl mx-auto
- Section heading + intro
- 6+ FAQ items as an accordion
- Each item: question in bold, answer revealed on click (JS toggle)
- Animated chevron rotation on toggle
- Bottom border between items, smooth transition on answer reveal
- Include inline <script> for accordion toggle functionality""",

        "form": f"""
- Split layout: form on left, info/map placeholder on right (md:grid-cols-2)
- Form fields: styled with border, focus:ring-brand, rounded, p-3
- Fields: Full Name, Email, Phone, Subject (select), Message (textarea rows-5)
- Submit button: bg-brand text-white w-full py-3 rounded-lg hover effect
- Success state: show a thank-you message via JS on submit
- Info side: address card, phone card, email card, hours card with icons""",

        "contact_form_map": f"""
- Two-column layout: contact form (left, 60%) and map + info (right, 40%)
- Fully styled form with all input fields
- Map placeholder: gray box with a styled "pin" icon and address text
- Contact info below map: phone, email, hours
- Include JS for form validation and submit feedback""",

        "timeline": f"""
- Vertical timeline with alternating left/right cards on desktop
- Each milestone: year badge (brand color circle), event title, 1-sentence description
- 5 milestone entries with real dates/events from the content brief
- Connecting vertical line in brand color
- Mobile: single column with left-aligned entries""",

        "team_cards": f"""
- Grid of 4 team member cards (md:grid-cols-2 lg:grid-cols-4)
- Each card: circular Unsplash portrait photo, name (font-heading), role badge, 2-sentence bio
- Social icon links: LinkedIn and Twitter SVG icons
- Hover: subtle lift and shadow
- Card background white with top accent bar in brand color""",

        "pricing_tiers": f"""
- 3 pricing tiers side by side (md:grid-cols-3), center one highlighted
- Each tier: name, price (large), billing period, feature list with checkmarks
- Highlighted tier: brand background, white text, popular badge
- Feature list: ✓ checks in accent color, strikethrough for unavailable
- CTA button per tier
- Annual/monthly toggle switch at top (JS)""",

        "cta": f"""
- Full-width section with brand gradient background
- Bold heading (text-4xl white)
- Supporting subtext (text-lg white/80)
- 1-2 CTA buttons (white filled + white outlined)
- Optional: decorative SVG waves or shapes in background
- py-24 padding for visual weight""",

        "text_image": f"""
- Two-column layout: text left, image right (or alternate)
- Image: rounded-2xl shadow-xl overflow-hidden with the provided URL
- Text side: eyebrow label (brand color), H2 heading, paragraph, bullet list, CTA link
- Mobile: image stacks below text
- Optional: floating badge or stat card overlapping the image""",

        "how_it_works": f"""
- Numbered steps section (3-4 steps)
- Each step: large number (brand color, huge font, behind the card), icon, title, description
- Connected by a dashed horizontal line on desktop
- Clean light background with step cards
- Mobile: vertical stack""",

        "mission_vision": f"""
- Side-by-side cards: Mission (brand bg, white text) and Vision (white bg, dark text)
- Each card: icon, bold label, short paragraph of real text
- Values or principles list below as a 3-column icon grid
- Decorative quote mark in brand color""",

        "newsletter_signup": f"""
- Centered, full-width light section
- Heading + subtext
- Email input + subscribe button inline (flex)
- Privacy note below input
- Include JS for basic validation + success message""",

        "comparison_table": f"""
- Responsive table with thead/tbody
- Feature rows vs tier columns
- ✓ and ✗ in appropriate cells (green/red)
- Highlighted column for recommended tier
- Sticky header on scroll for long tables
- Mobile: horizontal scroll wrapper""",

        "trust_bar": f"""
- Narrow horizontal band (py-8) with light gray or white background
- Logos or text badges of: certifications, partners, or client names (6-8 items)
- Centered flex row with dividers
- "Trusted by" label on left
- If no logos: use large text client names or stat badges""",
    }
    return reqs.get(section_type, f"""
- Relevant layout for a {section_type} section
- Clear heading, descriptive content from the brief
- Responsive design with Tailwind classes
- Visual polish with hover effects and brand colors""")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5 — Page Assembler
# Stitches generated sections into a complete, self-contained HTML file
# ─────────────────────────────────────────────────────────────────────────────
def build_page_head(manifest: dict, page: dict, site_url: str = "") -> str:
    palette     = manifest["color_palette"]
    font_h      = manifest.get("font_heading", "Playfair Display")
    font_b      = manifest.get("font_body", "Source Sans Pro")
    fh_url      = font_h.replace(" ", "+")
    fb_url      = font_b.replace(" ", "+")
    site_name   = manifest.get("site_name", "")
    tagline     = manifest.get("tagline", "")
    description = page.get("description", tagline) or tagline
    page_title  = f"{page['title']} | {site_name}"
    canonical   = f"{site_url.rstrip('/')}/{page['file']}" if site_url else ""
    og_image    = manifest.get("og_image", "")   # set if Unsplash hero image found
    primary     = palette["primary"]

    seo_tags = f"""
  <!-- SEO -->
  <meta name="description" content="{description}">
  <meta name="robots" content="index, follow">
  <link rel="canonical" href="{canonical}">

  <!-- Open Graph (Facebook / LinkedIn) -->
  <meta property="og:type"        content="website">
  <meta property="og:title"       content="{page_title}">
  <meta property="og:description" content="{description}">
  <meta property="og:url"         content="{canonical}">
  <meta property="og:site_name"   content="{site_name}">
  {"<meta property='og:image' content='" + og_image + "'>" if og_image else ""}

  <!-- Twitter Card -->
  <meta name="twitter:card"        content="summary_large_image">
  <meta name="twitter:title"       content="{page_title}">
  <meta name="twitter:description" content="{description}">
  {"<meta name='twitter:image' content='" + og_image + "'>" if og_image else ""}

  <!-- Theme color (browser chrome on mobile) -->
  <meta name="theme-color" content="{primary}">"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{page_title}</title>
  {seo_tags}
  <link href="https://fonts.googleapis.com/css2?family={fh_url}:wght@400;600;700;900&family={fb_url}:wght@300;400;600&display=swap" rel="stylesheet">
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
            heading: ['{font_h}', 'serif'],
            body:    ['{font_b}', 'sans-serif'],
          }}
        }}
      }}
    }}
  </script>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{ font-family: '{font_b}', sans-serif; color: {palette["dark"]}; background: {palette["light"]}; }}
    h1, h2, h3, h4, h5, h6 {{ font-family: '{font_h}', serif; }}
    img {{ max-width: 100%; height: auto; }}
    ::-webkit-scrollbar {{ width: 6px; }}
    ::-webkit-scrollbar-track {{ background: {palette["light"]}; }}
    ::-webkit-scrollbar-thumb {{ background: {palette["primary"]}; border-radius: 3px; }}
    .nav-link {{ transition: color 0.2s, background 0.2s; }}
    .nav-link:hover {{ color: {palette["primary"]}; }}
    .nav-link.active {{ color: {palette["primary"]}; font-weight: 700; }}
    /* Scroll reveal */
    [data-reveal] {{
      opacity: 0;
      transform: translateY(2rem);
      transition: opacity 0.75s cubic-bezier(0.16,1,0.3,1), transform 0.75s cubic-bezier(0.16,1,0.3,1);
    }}
    [data-reveal].visible {{
      opacity: 1;
      transform: translateY(0);
    }}
    /* Accordion */
    .accordion-body {{ max-height: 0; overflow: hidden; transition: max-height 0.35s ease; }}
    .accordion-body.open {{ max-height: 500px; }}
    .accordion-chevron {{ transition: transform 0.3s ease; }}
    .accordion-chevron.open {{ transform: rotate(180deg); }}
  </style>
</head>"""

INLINE_SCRIPTS = """
<script>
  // ── Scroll Reveal ──────────────────────────────────────────────────────────
  const revealObs = new IntersectionObserver((entries) => {
    entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('visible'); } });
  }, { threshold: 0.08, rootMargin: '0px 0px -60px 0px' });
  document.querySelectorAll('[data-reveal]').forEach(el => revealObs.observe(el));

  // ── Staggered children ────────────────────────────────────────────────────
  document.querySelectorAll('[data-stagger]').forEach(parent => {
    Array.from(parent.children).forEach((child, i) => {
      child.style.transitionDelay = `${i * 80}ms`;
      child.setAttribute('data-reveal', '');
      revealObs.observe(child);
    });
  });

  // ── Sticky nav shadow ────────────────────────────────────────────────────
  const nav = document.querySelector('nav');
  if (nav) {
    window.addEventListener('scroll', () => {
      nav.classList.toggle('shadow-xl', window.scrollY > 20);
    }, { passive: true });
  }

  // ── Accordion ────────────────────────────────────────────────────────────
  document.querySelectorAll('.accordion-trigger').forEach(btn => {
    btn.addEventListener('click', () => {
      const body    = btn.nextElementSibling;
      const chevron = btn.querySelector('.accordion-chevron');
      const isOpen  = body.classList.contains('open');
      // close all
      document.querySelectorAll('.accordion-body').forEach(b => b.classList.remove('open'));
      document.querySelectorAll('.accordion-chevron').forEach(c => c.classList.remove('open'));
      // open clicked if it was closed
      if (!isOpen) { body.classList.add('open'); chevron?.classList.add('open'); }
    });
  });

  // ── Pricing toggle ───────────────────────────────────────────────────────
  const pricingToggle = document.getElementById('pricing-toggle');
  if (pricingToggle) {
    pricingToggle.addEventListener('change', () => {
      document.querySelectorAll('[data-monthly]').forEach(el => {
        el.textContent = pricingToggle.checked ? el.dataset.annual : el.dataset.monthly;
      });
    });
  }

  // ── Contact form ─────────────────────────────────────────────────────────
  const contactForm = document.getElementById('contact-form');
  if (contactForm) {
    contactForm.addEventListener('submit', (e) => {
      e.preventDefault();
      contactForm.innerHTML = `
        <div class="text-center py-12">
          <div class="text-5xl mb-4">✅</div>
          <h3 class="text-2xl font-heading font-bold mb-2">Message Sent!</h3>
          <p class="text-gray-600">Thank you for reaching out. We'll be in touch within 24 hours.</p>
        </div>`;
    });
  }

  // ── Gallery lightbox ─────────────────────────────────────────────────────
  const galleryImgs = document.querySelectorAll('[data-lightbox]');
  if (galleryImgs.length > 0) {
    const lb = document.createElement('div');
    lb.id = 'lightbox';
    lb.className = 'fixed inset-0 bg-black/90 z-50 hidden flex items-center justify-center p-4';
    lb.innerHTML = `<img id="lb-img" class="max-w-full max-h-full rounded-lg shadow-2xl" src="">
      <button onclick="document.getElementById('lightbox').classList.add('hidden')"
        class="absolute top-4 right-4 text-white text-4xl leading-none">&times;</button>`;
    document.body.appendChild(lb);
    galleryImgs.forEach(img => {
      img.style.cursor = 'zoom-in';
      img.addEventListener('click', () => {
        document.getElementById('lb-img').src = img.src;
        lb.classList.remove('hidden');
      });
    });
    lb.addEventListener('click', (e) => { if (e.target === lb) lb.classList.add('hidden'); });
  }
</script>"""

# ─────────────────────────────────────────────────────────────────────────────
# EDIT MODE — Overlay JS injected into every assembled page
# When edit mode is active the user sees a teal highlight + ✏️ button on hover.
# Clicking sends postMessage to the parent Gradio frame with the section ID.
# ─────────────────────────────────────────────────────────────────────────────
EDIT_OVERLAY_JS = """
<script id="edit-mode-overlay">
(function() {
  var EDIT_ACTIVE = false;
  var _highlighted = null;

  // ── Edit mode CSS ─────────────────────────────────────────────────────────
  var styleEl = document.createElement('style');
  styleEl.textContent = `
    .edit-hover-outline {
      outline: 3px dashed #0ea5e9 !important;
      outline-offset: 3px !important;
      cursor: pointer !important;
      position: relative !important;
    }
    .edit-btn-overlay {
      position: absolute !important;
      top: 10px !important;
      right: 10px !important;
      z-index: 9999 !important;
      background: #0ea5e9 !important;
      color: white !important;
      border: none !important;
      border-radius: 6px !important;
      padding: 6px 14px !important;
      font-size: 13px !important;
      font-weight: 700 !important;
      cursor: pointer !important;
      box-shadow: 0 2px 8px rgba(0,0,0,0.25) !important;
      display: flex !important;
      align-items: center !important;
      gap: 6px !important;
      font-family: system-ui, sans-serif !important;
      pointer-events: auto !important;
      transition: background 0.15s !important;
    }
    .edit-btn-overlay:hover { background: #0284c7 !important; }
    .edit-mode-active-banner {
      position: fixed !important;
      top: 0 !important; left: 0 !important; right: 0 !important;
      background: #0ea5e9 !important;
      color: white !important;
      text-align: center !important;
      padding: 8px !important;
      font-size: 13px !important;
      font-weight: 700 !important;
      z-index: 99999 !important;
      font-family: system-ui, sans-serif !important;
    }
    .edit-regen-flash {
      animation: editFlash 0.6s ease !important;
    }
    @keyframes editFlash {
      0%   { opacity: 0; transform: scale(0.97); }
      100% { opacity: 1; transform: scale(1); }
    }
  `;
  document.head.appendChild(styleEl);

  var banner = null;

  function enableEditMode() {
    EDIT_ACTIVE = true;
    banner = document.createElement('div');
    banner.className = 'edit-mode-active-banner';
    banner.textContent = '✏️  Edit Mode ON — hover over any section and click ✏️ Edit to modify it';
    document.body.prepend(banner);

    document.querySelectorAll('section[data-section-id]').forEach(function(sec) {
      sec.style.position = 'relative';
      sec.addEventListener('mouseenter', _onEnter);
      sec.addEventListener('mouseleave', _onLeave);
    });
  }

  function disableEditMode() {
    EDIT_ACTIVE = false;
    if (banner) { banner.remove(); banner = null; }
    document.querySelectorAll('.edit-hover-outline').forEach(function(el) {
      el.classList.remove('edit-hover-outline');
    });
    document.querySelectorAll('.edit-btn-overlay').forEach(function(el) {
      el.remove();
    });
    document.querySelectorAll('section[data-section-id]').forEach(function(sec) {
      sec.removeEventListener('mouseenter', _onEnter);
      sec.removeEventListener('mouseleave', _onLeave);
    });
  }

  function _onEnter(e) {
    var sec = e.currentTarget;
    if (_highlighted === sec) return;
    if (_highlighted) _onLeave({currentTarget: _highlighted});
    _highlighted = sec;
    sec.classList.add('edit-hover-outline');

    var btn = document.createElement('button');
    btn.className = 'edit-btn-overlay';
    btn.innerHTML = '✏️ Edit';
    btn.setAttribute('data-for', sec.getAttribute('data-section-id'));
    btn.addEventListener('click', function(ev) {
      ev.stopPropagation();
      var sectionId  = sec.getAttribute('data-section-id');
      var sectionHtml = sec.outerHTML;
      var pageFile   = document.body.getAttribute('data-page-file') || 'index.html';
      window.parent.postMessage({
        type:        'section-edit-click',
        sectionId:   sectionId,
        sectionHtml: sectionHtml,
        pageFile:    pageFile,
      }, '*');
    });
    sec.appendChild(btn);
  }

  function _onLeave(e) {
    var sec = e.currentTarget;
    sec.classList.remove('edit-hover-outline');
    sec.querySelectorAll('.edit-btn-overlay').forEach(function(b) { b.remove(); });
    if (_highlighted === sec) _highlighted = null;
  }

  // Listen for toggle commands from parent
  window.addEventListener('message', function(e) {
    if (!e.data) return;
    if (e.data.type === 'enable-edit-mode')  enableEditMode();
    if (e.data.type === 'disable-edit-mode') disableEditMode();
    if (e.data.type === 'flash-section') {
      var sec = document.querySelector('[data-section-id="' + e.data.sectionId + '"]');
      if (sec) {
        sec.classList.add('edit-regen-flash');
        sec.scrollIntoView({behavior: 'smooth', block: 'center'});
        setTimeout(function() { sec.classList.remove('edit-regen-flash'); }, 700);
      }
    }
  });
})();
</script>"""

# PostMessage bridge — sits in the Gradio outer page.
# Listens for section-edit-click messages from any iframe and writes
# the JSON payload into the hidden edit_trigger textbox, firing .change().
POSTMESSAGE_BRIDGE_JS = """
<script>
(function() {
  window.addEventListener('message', function(e) {
    if (!e.data || e.data.type !== 'section-edit-click') return;
    var payload = JSON.stringify({
      sectionId:   e.data.sectionId,
      pageFile:    e.data.pageFile,
      sectionHtml: (e.data.sectionHtml || '').substring(0, 200),
    });
    // Write into the hidden Gradio textbox and trigger change
    var boxes = document.querySelectorAll('#edit-trigger-box textarea, #edit-trigger-box input');
    if (boxes.length > 0) {
      var box = boxes[0];
      var nativeSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value')
                      || Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value');
      if (nativeSetter && nativeSetter.set) {
        nativeSetter.set.call(box, payload);
      } else {
        box.value = payload;
      }
      box.dispatchEvent(new Event('input',  {bubbles: true}));
      box.dispatchEvent(new Event('change', {bubbles: true}));
    }
  });
})();
</script>
"""


def _tag_sections(sections_html: list[str], section_plan: list[dict]) -> list[str]:
    """
    Inject data-section-id="<id>" into each <section> opening tag so the
    edit mode JS can identify and the backend can splice-replace them.
    """
    tagged = []
    for i, html in enumerate(sections_html):
        sec_id = section_plan[i]["id"] if i < len(section_plan) else f"section-{i}"
        # Insert data-section-id into the opening <section tag
        html = re.sub(
            r"<section(\s)",
            f'<section data-section-id="{sec_id}"\\1',
            html, count=1
        )
        # Handle <section> with no attributes
        html = re.sub(
            r"<section>",
            f'<section data-section-id="{sec_id}">',
            html, count=1
        )
        tagged.append(html)
    return tagged


def assemble_page(page: dict, manifest: dict, nav_html: str, footer_html: str,
                  sections_html: list[str], section_plan: list[dict] = None,
                  site_url: str = "") -> str:
    head = build_page_head(manifest, page, site_url=site_url)
    if section_plan:
        sections_html = _tag_sections(sections_html, section_plan)
    main = "\n\n".join(sections_html)
    return f"""{head}
<!-- data-page-file used by edit mode JS to identify which page is being edited -->
<body class="bg-light text-dark antialiased" data-page-file="{page['file']}">

{nav_html}

<main>
{main}
</main>

{footer_html}

{INLINE_SCRIPTS}
{EDIT_OVERLAY_JS}
</body>
</html>"""


def build_sitemap(pages: list[dict], site_url: str) -> str:
    """Generate sitemap.xml for all pages."""
    base = site_url.rstrip("/")
    urls = ""
    for page in pages:
        priority = "1.0" if page["file"] == "index.html" else "0.8"
        urls += f"""  <url>
    <loc>{base}/{page['file']}</loc>
    <changefreq>monthly</changefreq>
    <priority>{priority}</priority>
  </url>\n"""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
{urls}</urlset>"""


def build_robots(site_url: str) -> str:
    """Generate robots.txt."""
    base = site_url.rstrip("/")
    return f"""User-agent: *
Allow: /

Sitemap: {base}/sitemap.xml
"""


def build_zip(files: dict, manifest: dict = None, site_url: str = "") -> str:
    """
    Package all generated files into a ZIP.
    Automatically adds sitemap.xml and robots.txt when site_url is provided.
    """
    all_files = dict(files)

    # Add SEO files if we have a URL
    if site_url and manifest:
        pages = manifest.get("pages", [])
        all_files["sitemap.xml"] = build_sitemap(pages, site_url)
        all_files["robots.txt"]  = build_robots(site_url)

    folder = "generated_site"
    os.makedirs(folder, exist_ok=True)
    for fname, content in all_files.items():
        fpath = os.path.join(folder, fname)
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(content)
    zip_path = "website_package.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in all_files:
            zf.write(os.path.join(folder, fname), fname)
    return zip_path

# ─────────────────────────────────────────────────────────────────────────────
# UNSPLASH IMAGE INJECTION
#
# Replaces gray placeholder <img> tags in generated HTML with real Unsplash
# photos. Uses the free Source API (no auth required):
#   https://source.unsplash.com/WIDTHxHEIGHT/?query
# ─────────────────────────────────────────────────────────────────────────────
_IMAGE_SIZES = {
    "hero": "1600x900", "team": "400x400", "portrait": "400x500",
    "card": "600x400",  "logo": "200x100", "default": "800x500",
}

def _unsplash_url(query: str, size: str = "800x500", seed: int = 0) -> str:
    q = query.strip().replace(" ", ",")
    # Use 'sig' parameter to force unique images for the same query
    return f"https://source.unsplash.com/{size}/?{q}&sig={seed}"


def inject_unsplash_images(html: str, section_spec: dict, seed_offset: int = 0) -> str:
    """Replace placeholder <img> tags with real Unsplash photos."""
    query = section_spec.get("image_query", "").strip()
    if not query:
        query = f"{section_spec.get('heading', '')} {section_spec.get('type', 'business')}".strip()
    if not query:
        query = "business professional"

    seed = seed_offset
    placeholder_patterns = ["placeholder", "picsum", "via.placeholder",
                             "dummyimage", "placehold", "lorempixel"]

    def is_placeholder_src(src):
        if not src or src in ("#", "", "about:blank"): return True
        return any(p in src.lower() for p in placeholder_patterns)

    def replace_img(m):
        nonlocal seed
        tag = m.group(0)
        src_m = re.search(r'src=["\']([^"\']*)["\']', tag)
        src   = src_m.group(1) if src_m else ""
        if not is_placeholder_src(src): return tag

        cls_m = re.search(r'class=["\']([^"\']*)["\']', tag)
        cls   = cls_m.group(1).lower() if cls_m else ""
        q     = query
        if any(x in cls for x in ("avatar", "portrait", "rounded-full")):
            size = _IMAGE_SIZES["portrait"]; q = query + " person"
        elif any(x in cls for x in ("hero", "banner", "cover")):
            size = _IMAGE_SIZES["hero"]
        elif "card" in cls or "thumb" in cls:
            size = _IMAGE_SIZES["card"]
        else:
            size = _IMAGE_SIZES["default"]

        url  = _unsplash_url(q, size, seed); seed += 1
        new  = re.sub(r'src=["\'][^"\']*["\']', f'src="{url}"', tag)
        if 'loading=' not in new: new = new.rstrip("/>").rstrip(">") + ' loading="lazy">'
        if 'alt=' not in new or 'alt=""' in new:
            new = re.sub(r'alt=["\'][^"\']*["\']', '', new)
            new = new.rstrip("/>").rstrip(">") + f' alt="{query}">'
        return new

    html = re.sub(r'<img\b[^>]*>', replace_img, html)
    return html


# ─────────────────────────────────────────────────────────────────────────────
# NETLIFY DEPLOY
#
# POST the ZIP to Netlify's public Sites API — returns a live *.netlify.app URL.
# User provides NETLIFY_TOKEN as a Space secret or pastes it in the UI.
# ─────────────────────────────────────────────────────────────────────────────

def netlify_deploy(zip_path: str, netlify_token: str) -> tuple[bool, str]:
    """Deploy ZIP to Netlify. Returns (success, url_or_error)."""
    import urllib.request, urllib.error

    if not netlify_token.strip():
        return False, "❌ Netlify token not provided. Get one at app.netlify.com/user/applications."
    if not os.path.exists(zip_path):
        return False, "❌ ZIP not found — build the site first."
    try:
        with open(zip_path, "rb") as f:
            zip_data = f.read()
        req = urllib.request.Request(
            "https://api.netlify.com/api/v1/sites",
            data=zip_data,
            headers={"Content-Type": "application/zip",
                     "Authorization": f"Bearer {netlify_token.strip()}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode())
        url = result.get("ssl_url") or result.get("url", "")
        return (True, url) if url else (False, f"❌ No URL returned: {result}")
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        return False, f"❌ Netlify error {e.code}: {body[:300]}"
    except Exception as e:
        return False, f"❌ Deploy failed: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# ORCHESTRATION
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# STREAMING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def make_iframe(html: str, height: int = 780) -> str:
    """
    Wrap HTML in a srcdoc iframe with a device-preview toolbar.
    The toolbar has Desktop / Tablet / Mobile buttons that resize the iframe
    purely via client-side JS — no Python round-trip required.
    The active mode is stored in window.__previewMode so it survives between
    streaming updates (the JS re-applies the last known mode on each render).
    """
    if not html:
        return ""
    safe = html.replace("&", "&amp;").replace('"', "&quot;")
    return f"""
<div style="font-family:system-ui,sans-serif;">

  <!-- ── Device toolbar ─────────────────────────────────────────────────── -->
  <div id="preview-toolbar" style="
    display:flex; align-items:center; gap:8px;
    background:#f1f5f9; border:1px solid #e2e8f0;
    border-radius:10px 10px 0 0; padding:8px 14px;
    border-bottom:none;
  ">
    <span style="font-size:0.72rem;font-weight:700;color:#94a3b8;
                 text-transform:uppercase;letter-spacing:1px;margin-right:4px;">
      Preview
    </span>

    <button onclick="setPreviewMode('desktop')" id="btn-desktop"
      style="display:flex;align-items:center;gap:5px;padding:5px 12px;
             border-radius:6px;border:1px solid #cbd5e1;background:white;
             font-size:0.8rem;font-weight:600;cursor:pointer;color:#334155;
             transition:all 0.15s;">
      🖥️ Desktop
    </button>
    <button onclick="setPreviewMode('tablet')" id="btn-tablet"
      style="display:flex;align-items:center;gap:5px;padding:5px 12px;
             border-radius:6px;border:1px solid #cbd5e1;background:white;
             font-size:0.8rem;font-weight:600;cursor:pointer;color:#334155;
             transition:all 0.15s;">
      📱 Tablet
    </button>
    <button onclick="setPreviewMode('mobile')" id="btn-mobile"
      style="display:flex;align-items:center;gap:5px;padding:5px 12px;
             border-radius:6px;border:1px solid #cbd5e1;background:white;
             font-size:0.8rem;font-weight:600;cursor:pointer;color:#334155;
             transition:all 0.15s;">
      📲 Mobile
    </button>

    <!-- Spacer -->
    <div style="flex:1;"></div>

    <!-- Dimension readout — updated by JS -->
    <span id="preview-dims" style="font-size:0.72rem;color:#94a3b8;font-weight:600;
                                    font-variant-numeric:tabular-nums;">
      Full width
    </span>
  </div>

  <!-- ── Viewport wrapper (width changes here) ──────────────────────────── -->
  <div id="preview-viewport" style="
    width:100%; transition:width 0.3s cubic-bezier(0.4,0,0.2,1);
    margin:0 auto; overflow:hidden;
    border:1px solid #e2e8f0; border-top:none;
    border-radius:0 0 10px 10px;
    box-shadow:0 4px 24px rgba(0,0,0,0.08);
  ">
    <iframe
      id="site-preview-iframe"
      srcdoc="{safe}"
      style="width:100%;height:{height}px;border:none;background:#fff;display:block;"
      sandbox="allow-scripts allow-same-origin"
    ></iframe>
  </div>

</div>

<script>
(function() {{
  // Breakpoint definitions
  var MODES = {{
    desktop: {{ width: '100%',  label: 'Full width',   dims: '' }},
    tablet:  {{ width: '768px', label: '768px — iPad',  dims: '768px' }},
    mobile:  {{ width: '390px', label: '390px — iPhone', dims: '390px' }},
  }};
  var ACTIVE_STYLE = 'background:#2563eb;color:white;border-color:#2563eb;';
  var IDLE_STYLE   = 'background:white;color:#334155;border-color:#cbd5e1;';

  function setPreviewMode(mode) {{
    window.__previewMode = mode;
    var vp   = document.getElementById('preview-viewport');
    var dims = document.getElementById('preview-dims');
    if (!vp || !MODES[mode]) return;

    vp.style.width = MODES[mode].width;
    if (dims) dims.textContent = MODES[mode].label;

    // Update button highlight
    ['desktop','tablet','mobile'].forEach(function(m) {{
      var btn = document.getElementById('btn-' + m);
      if (!btn) return;
      btn.style.cssText += (m === mode) ? ACTIVE_STYLE : IDLE_STYLE;
    }});
  }}

  // Re-apply last known mode so streaming updates don't reset it
  var savedMode = (typeof window.__previewMode !== 'undefined')
    ? window.__previewMode : 'desktop';
  setPreviewMode(savedMode);

  // Expose globally so toggle_edit_mode postMessage script can call it
  window.setPreviewMode = setPreviewMode;
}})();
</script>
"""

def make_skeleton_preview(manifest: dict, page: dict, sections_done: list[str],
                           sections_pending: list[str], nav_html: str,
                           sections_html: list[str]) -> str:
    """
    Render a live 'building' preview: completed sections are real HTML,
    pending sections are animated skeleton placeholder cards.
    """
    palette = manifest["color_palette"]
    font_h  = manifest.get("font_heading", "Playfair Display")
    font_b  = manifest.get("font_body", "Source Sans Pro")

    skeleton_css = f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family={font_h.replace("","+")}:wght@700&family={font_b.replace(" ","+")}:wght@400&display=swap');
      body {{ margin:0; font-family:'{font_b}',sans-serif; background:{palette['light']}; }}
      h1,h2,h3,h4,h5 {{ font-family:'{font_h}',serif; }}
      .skeleton-wrap {{ padding: 40px 60px; }}
      .skeleton-label {{ font-size:0.75rem; font-weight:700; letter-spacing:2px;
                         text-transform:uppercase; color:{palette['primary']};
                         margin-bottom:12px; display:flex; align-items:center; gap:8px; }}
      .skeleton-pulse {{ background: linear-gradient(90deg,#e5e7eb 25%,#f3f4f6 50%,#e5e7eb 75%);
                         background-size:200% 100%;
                         animation: shimmer 1.4s infinite; border-radius:8px; }}
      @keyframes shimmer {{ 0%{{background-position:200% 0}} 100%{{background-position:-200% 0}} }}
      .sk-h1  {{ height:60px; width:65%; margin-bottom:16px; }}
      .sk-h2  {{ height:36px; width:45%; margin-bottom:12px; }}
      .sk-p   {{ height:16px; width:90%; margin-bottom:8px; }}
      .sk-p2  {{ height:16px; width:75%; margin-bottom:8px; }}
      .sk-btn {{ height:44px; width:140px; margin-top:16px; display:inline-block; }}
      .sk-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:20px; margin-top:8px; }}
      .sk-card {{ height:180px; }}
      .sk-banner {{ height:100px; width:100%; margin-bottom:8px; }}
      .sk-section {{ margin-bottom:40px; padding:32px; background:white; border-radius:12px;
                     box-shadow:0 1px 6px rgba(0,0,0,0.06); }}
      .done-badge {{ display:inline-flex; align-items:center; gap:6px; font-size:0.7rem;
                     background:{palette['primary']}15; color:{palette['primary']};
                     padding:3px 10px; border-radius:20px; margin-bottom:12px; font-weight:600; }}
      .pending-badge {{ display:inline-flex; align-items:center; gap:6px; font-size:0.7rem;
                        background:#f3f4f6; color:#6b7280;
                        padding:3px 10px; border-radius:20px; margin-bottom:12px; font-weight:600; }}
    </style>"""

    pending_skeletons = "".join(f"""
    <div class="sk-section">
      <div class="pending-badge">⏳ Generating: {name}</div>
      <div class="skeleton-pulse sk-h2"></div>
      <div class="skeleton-pulse sk-p"></div>
      <div class="skeleton-pulse sk-p2"></div>
      <div class="sk-grid">
        <div class="skeleton-pulse sk-card"></div>
        <div class="skeleton-pulse sk-card"></div>
        <div class="skeleton-pulse sk-card"></div>
      </div>
    </div>""" for name in sections_pending)

    real_sections = "\n".join(sections_html)

    return f"""<!DOCTYPE html>
<html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Building {page['title']}…</title>
{skeleton_css}
</head>
<body>
{nav_html}
<main>
{real_sections}
<div class="skeleton-wrap">
  {pending_skeletons}
</div>
</main>
</body></html>"""


def make_loading_screen(step_label: str, color: str = "#2563eb") -> str:
    """Full-screen loading animation shown before any sections arrive."""
    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                height:500px;background:linear-gradient(135deg,{color}08,{color}18);
                border-radius:12px;font-family:system-ui,sans-serif;">
      <div style="font-size:3rem;margin-bottom:16px;animation:spin 2s linear infinite;">⚙️</div>
      <div style="font-size:1.2rem;font-weight:700;color:{color};margin-bottom:8px;">Building your website…</div>
      <div style="font-size:0.95rem;color:#6b7280;margin-bottom:24px;">{step_label}</div>
      <div style="width:280px;height:6px;background:#e5e7eb;border-radius:3px;overflow:hidden;">
        <div style="height:100%;background:{color};border-radius:3px;
                    animation:progress 1.8s ease-in-out infinite;width:60%;"></div>
      </div>
    </div>
    <style>
      @keyframes spin {{ to {{ transform:rotate(360deg); }} }}
      @keyframes progress {{
        0%   {{ transform:translateX(-100%); }}
        100% {{ transform:translateX(500%); }}
      }}
    </style>"""


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4b — CRITIC / REFINEMENT PASS
#
# After all sections of a page are generated in parallel, every section is
# critiqued simultaneously. Failing sections are immediately regenerated with
# a targeted fix prompt. This runs in parallel too — so it adds minimal time.
# ─────────────────────────────────────────────────────────────────────────────

# Placeholder phrases that indicate the LLM didn't generate real content
_PLACEHOLDER_PHRASES = [
    "lorem ipsum", "coming soon", "placeholder text", "insert text here",
    "todo", "[your ", "your text here", "sample text", "dummy text",
    "content goes here", "edit this", "replace this", "add your",
    "amet consectetur", "dolor sit amet",
]

# Heuristic: count open vs close tags — a ratio outside this range = truncation
_MIN_SECTION_CHARS  = 300   # fewer chars = definitely thin / truncated
_MIN_HEADING_COUNT  = 1     # must have at least one <h1>–<h6>



def clean_section_html(html: str) -> str:
    """
    Clean up LLM-generated HTML:
    - Remove markdown code fences
    - Remove DOCTYPE/html/body tags if present (we need a section)
    - Trim whitespace
    """
    if not html:
        return ""
    # Remove markdown code blocks
    html = re.sub(r'```html\s*', '', html)
    html = re.sub(r'```\s*', '', html)
    
    # Remove full document structure if present
    html = re.sub(r'<!DOCTYPE html>', '', html, flags=re.IGNORECASE)
    html = re.sub(r'<html[^>]*>', '', html, flags=re.IGNORECASE)
    html = re.sub(r'</html>', '', html, flags=re.IGNORECASE)
    html = re.sub(r'<head>.*?</head>', '', html, flags=re.IGNORECASE | re.DOTALL)
    html = re.sub(r'<body[^>]*>', '', html, flags=re.IGNORECASE)
    html = re.sub(r'</body>', '', html, flags=re.IGNORECASE)
    
    return html.strip()


def fix_links(html: str, valid_files: list[str]) -> str:
    """
    Ensure internal links point to valid .html files.
    """
    if not html:
        return ""
    
    def repl(m):
        # m.group(1) is the quote (" or '), m.group(2) is the url
        quote = m.group(1)
        url = m.group(2).strip()
        
        # If it's already a valid file, keep it
        if url in valid_files:
            return f'href={quote}{url}{quote}'
            
        # If it's a page name without extension (e.g. "about"), check for "about.html"
        candidate = f"{url}.html"
        if candidate in valid_files:
            return f'href={quote}{candidate}{quote}'
            
        # Otherwise return as is
        return m.group(0)
        
    # Regex to find href attributes: href="url" or href='url'
    # strict enough to avoid messing up other attributes
    return re.sub(r'href=(["\'])([^"\']+)\1', repl, html)


def _critic_check(section_html: str, section_spec: dict) -> tuple[bool, list[str]]:
    """
    Run all critic rules against a single section's HTML.
    Returns (passed: bool, issues: list[str]).
    Issues list is empty when passed=True.
    """
    issues = []
    lower  = section_html.lower()

    # Rule 1 — No placeholder phrases
    for phrase in _PLACEHOLDER_PHRASES:
        if phrase in lower:
            issues.append(f"Contains placeholder text: '{phrase}'")
            break   # one is enough — all will be fixed together

    # Rule 2 — Must be a <section> element
    if not lower.strip().startswith("<section"):
        issues.append("Output is not a <section> element (may be truncated or wrapped incorrectly)")

    # Rule 3 — Minimum content length
    text_only = re.sub(r"<[^>]+>", "", section_html).strip()
    if len(text_only) < _MIN_SECTION_CHARS:
        issues.append(
            f"Content too thin: only {len(text_only)} visible chars "
            f"(minimum {_MIN_SECTION_CHARS}). Section appears incomplete."
        )

    # Rule 4 — Must contain a heading
    if not re.search(r"<h[1-6]\b", lower):
        issues.append("No heading tag found (h1–h6). Section is missing structure.")

    # Rule 5 — Structural integrity heuristic (unclosed tags)
    open_divs  = lower.count("<div")
    close_divs = lower.count("</div")
    if abs(open_divs - close_divs) > 4:
        issues.append(
            f"Possible truncation: {open_divs} <div> opens vs {close_divs} closes "
            f"(delta={abs(open_divs - close_divs)}). HTML may be cut off."
        )

    # Rule 6 — Must close its own <section>
    open_secs  = lower.count("<section")
    close_secs = lower.count("</section")
    if close_secs < open_secs:
        issues.append("Missing </section> close tag — section is likely truncated.")

    return len(issues) == 0, issues


def _critic_fix_worker(args) -> tuple[int, str, list[str], bool]:
    """
    Worker: critique one section; if it fails, regenerate it with fix instructions.
    Returns (idx, final_html, issues, was_regenerated).
    """
    idx, section_html, section_spec, page, manifest, general_brief, valid_files = args

    passed, issues = _critic_check(section_html, section_spec)

    if passed:
        return idx, section_html, [], False

    # Build a fix-focused section spec that calls out every issue
    fix_spec = dict(section_spec)
    fix_spec["content_brief"] = (
        f"{section_spec.get('content_brief', '')}\n\n"
        f"CRITIC FOUND THESE ISSUES — FIX ALL OF THEM:\n"
        + "\n".join(f"  • {issue}" for issue in issues)
        + "\n\nREQUIREMENTS:\n"
        "  • Output a COMPLETE <section> from <section to </section> — do NOT truncate\n"
        "  • Every word must be real content — no Lorem ipsum, no placeholders\n"
        "  • Include at least one heading (h1–h6)\n"
        "  • Minimum 400 characters of visible text\n"
        "  • Close every tag you open — especially </div> and </section>"
    )

    new_html = generate_section(fix_spec, page, manifest, general_brief, valid_files)
    new_html = clean_section_html(new_html)
    new_html = fix_links(new_html, valid_files)

    # If the fix still has some issues, return it anyway — it's likely better than the original
    return idx, new_html, issues, True


def run_critic_pass(
    sections_html: list[str],
    section_plan:  list[dict],
    page:          dict,
    manifest:      dict,
    general_brief: str,
    valid_files:   list[str],
    log,
    max_workers:   int = 8,
) -> tuple[list[str], int]:
    """
    Critique all sections in parallel. Failing ones are regenerated in the same pass.
    Returns (final_sections_html, n_fixed).
    """
    critic_args = [
        (idx, sections_html[idx], section_plan[idx], page, manifest, general_brief, valid_files)
        for idx in range(len(sections_html))
    ]

    final = list(sections_html)   # copy — we'll overwrite failing indices
    n_fixed = 0

    with ThreadPoolExecutor(max_workers=min(max_workers, len(critic_args))) as pool:
        futures = {pool.submit(_critic_fix_worker, a): a[0] for a in critic_args}
        for fut in as_completed(futures):
            idx, html, issues, was_regen = fut.result()
            final[idx] = html
            sid = section_plan[idx]["id"]
            if was_regen:
                n_fixed += 1
                for issue in issues:
                    log(f"       ⚠️  critic: {sid} — {issue}")
                log(f"       🔧 critic: {sid} regenerated and fixed")
            else:
                log(f"       ✅ critic: {sid} passed all checks")

    return final, n_fixed


# ─────────────────────────────────────────────────────────────────────────────
# ORCHESTRATION — parallel streaming generator with critic pass  (v7)
# ─────────────────────────────────────────────────────────────────────────────

# Thread-safe log so parallel workers can write without racing
class _ThreadSafeLog:
    def __init__(self):
        self._lines = []
        self._lock  = threading.Lock()
    def __call__(self, msg):
        with self._lock:
            self._lines.append(msg)
    def get(self):
        with self._lock:
            return "\n".join(self._lines)


def _gen_nav_footer(args):
    """Worker: generate nav+footer for one page. Returns (file, nav_html, footer_html)."""
    manifest, page_file, valid_files = args
    try:
        raw = llm(NAV_FOOTER_SYSTEM, build_nav_footer_prompt(manifest, page_file), max_tokens=2500)
        nav_html, footer_html = extract_nav_footer(raw)
        nav_html    = fix_links(nav_html,    valid_files)
        footer_html = fix_links(footer_html, valid_files)
        return page_file, nav_html, footer_html
    except Exception as e:
        # Minimal fallback nav/footer so page assembly still works
        site = manifest.get("site_name", "Site")
        pages = manifest.get("pages", [])
        links = " ".join(f'<a href="{p["file"]}" class="nav-link px-3 py-2">{p["title"]}</a>' for p in pages)
        nav_fb   = f'<nav class="bg-white shadow sticky top-0 z-50 px-6 py-4 flex items-center gap-4"><span class="font-bold">{site}</span>{links}</nav>'
        foot_fb  = f'<footer class="bg-gray-900 text-white py-8 text-center"><p>© {site}</p></footer>'
        return page_file, nav_fb, foot_fb


def _plan_page_sections(args):
    """Worker: plan sections for one page. Returns (file, section_plan)."""
    page, manifest, general_brief, page_brief = args
    try:
        plan = plan_sections(page, manifest, general_brief, page_brief)
        return page["file"], plan
    except Exception:
        # Minimal 3-section fallback plan
        fallback_plan = [
            {"id": "hero",     "type": "hero",     "heading": page["title"], "content_brief": page_brief, "layout_hint": "centered", "has_image": False, "image_query": ""},
            {"id": "content",  "type": "grid",     "heading": "Overview",    "content_brief": page_brief, "layout_hint": "grid",    "has_image": False, "image_query": ""},
            {"id": "cta",      "type": "cta_banner","heading":"Get Started", "content_brief": page_brief, "layout_hint": "centered", "has_image": False, "image_query": ""},
        ]
        return page["file"], fallback_plan


def _gen_section_worker(args):
    """
    Worker: generate one section. Returns (index, clean_html).
    On API failure after all retries, returns a clearly-marked fallback section.
    """
    idx, section, page, manifest, general_brief, valid_files = args
    try:
        raw   = generate_section(section, page, manifest, general_brief, valid_files)
        clean = clean_section_html(raw)
        clean = fix_links(clean, valid_files)
        # Inject real Unsplash images if the section spec has image_query
        if section.get("has_image") or section.get("image_query"):
            clean = inject_unsplash_images(clean, section, seed_offset=idx * 3)
        return idx, clean
    except Exception as e:
        err_msg = str(e)[:150].replace('"', "'")
        fallback = (
            f'<section data-section-id="{section["id"]}" data-reveal>'
            f'<div class="py-20 text-center bg-red-50">'
            f'<h2 class="text-2xl font-bold text-red-600 mb-3">⚠️ Section generation failed</h2>'
            f'<p class="text-gray-600">API error — critic will attempt a fix.</p>'
            f'<p class="text-xs text-gray-400 mt-2">{err_msg}</p>'
            f'</div></section>'
        )
        return idx, fallback


def run_pipeline(name, category, inspiration, general_brief, pages_raw, color,
                 page_briefs_json, site_url="", progress=gr.Progress()):

    if not name.strip():
        yield (
            "❌ Please enter a project name.",
            make_loading_screen("Waiting for input…", color),
            "", None, {}, [],
        )
        return

    log = _ThreadSafeLog()

    def emit(preview_html="", source="", zip_path=None, state=None, page_choices=None):
        """Yield current state. page_choices=[] means no dropdown update; non-empty updates it."""
        return log.get(), preview_html, source, zip_path, state or {}, page_choices or []

    try:
        page_briefs = json.loads(page_briefs_json) if page_briefs_json.strip() else {}
    except Exception:
        page_briefs = {}

    brand    = color or "#2563eb"
    site_url = site_url.strip()
    # Must match _GROQ_SEMAPHORE value
    MAX_WORKERS = 4

    # ── Phase 1: Manifest ─────────────────────────────────────────────────
    progress(0.03, desc="🗺️  Planning site structure…")
    log("🗺️  Phase 1 — Site Manifest")
    yield emit(make_loading_screen("Planning site structure & pages…", brand))

    try:
        manifest = generate_manifest(name, category, inspiration, color, pages_raw, general_brief)
    except Exception as e:
        err_msg = str(e)
        log(f"❌ {err_msg}")
        yield (
            log.get(),
            make_loading_screen(f"❌ {err_msg[:120]}", brand),
            "", None, {}, [],
        )
        return

    manifest["industry"] = category
    manifest["style"]    = inspiration
    valid_files = [p["file"] for p in manifest["pages"]]

    log(f"✅ {len(valid_files)} pages: {', '.join(valid_files)}")
    log(f"   Fonts  : {manifest.get('font_heading')} + {manifest.get('font_body')}")
    log(f"   Colors : {json.dumps(manifest['color_palette'])}")
    log("─" * 60)

    # ── Phase 2: Nav + Footer — ALL pages in parallel ─────────────────────
    progress(0.08, desc="🧭  Building nav & footer (parallel)…")
    log("🧭  Phase 2 — Nav & Footer  [parallel across all pages]")
    yield emit(make_loading_screen("Generating nav & footer for all pages in parallel…", brand))

    nav_footer_cache = {}
    nav_args = [(manifest, p["file"], valid_files) for p in manifest["pages"]]

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(nav_args))) as pool:
        futures = {pool.submit(_gen_nav_footer, a): a[1] for a in nav_args}
        for fut in as_completed(futures):
            pf, nav_h, foot_h = fut.result()
            nav_footer_cache[pf] = (nav_h, foot_h)
            log(f"   ✅ Nav/Footer: {pf}")
            yield emit(make_loading_screen(
                f"Nav/footer done for {len(nav_footer_cache)}/{len(nav_args)} pages…", brand))

    log("─" * 60)

    # ── Phase 3: Section planning — ALL pages in parallel ─────────────────
    progress(0.14, desc="📋  Planning all page sections (parallel)…")
    log("📋  Phase 3 — Section Planning  [parallel across all pages]")
    yield emit(make_loading_screen("Planning sections for all pages simultaneously…", brand))

    section_plans = {}
    plan_args = [
        (page, manifest, general_brief,
         page_briefs.get(page["file"], page.get("description", "")))
        for page in manifest["pages"]
    ]

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(plan_args))) as pool:
        futures = {pool.submit(_plan_page_sections, a): a[0]["file"] for a in plan_args}
        for fut in as_completed(futures):
            pf, plan = fut.result()
            section_plans[pf] = plan
            ids = ", ".join(s["id"] for s in plan)
            log(f"   ✅ {pf}: {len(plan)} sections → {ids}")

    log("─" * 60)

    # ── Phase 4 + 5: Generate sections (parallel) + Assemble ──────────────
    generated_files = {}
    page_previews   = {}   # {pfile: latest preview HTML} — skeleton until assembled
    available_pages = []   # grows as pages finish — drives the dropdown live
    first_source    = ""
    num_pages       = len(manifest["pages"])

    log("⚡  Phase 4 — Parallel Section Generation  [all-page streaming]")

    for pi, page in enumerate(manifest["pages"]):
        pfile        = page["file"]
        section_plan = section_plans.get(pfile, [])
        nav_html_cur, footer_html_cur = nav_footer_cache.get(pfile, ("", ""))
        n_sec        = len(section_plan)

        page_start_pct = 0.18 + (pi / num_pages) * 0.76
        page_end_pct   = 0.18 + ((pi + 1) / num_pages) * 0.76

        progress(page_start_pct, desc=f"⚡  {pfile}: firing {n_sec} parallel workers…")
        log(f"\n📄  Page {pi+1}/{num_pages}: {pfile} — {page['title']}")
        log(f"    Launching {n_sec} section workers simultaneously…")

        # Show all-skeleton state for this page the moment we start it,
        # and tell the dropdown to switch to it so the user sees progress
        all_pending_skeleton = make_skeleton_preview(
            manifest, page,
            sections_done=[],
            sections_pending=[s["id"] for s in section_plan],
            nav_html=nav_html_cur,
            sections_html=[],
        )
        page_previews[pfile] = all_pending_skeleton
        # Signal dropdown: switch to this page now (value= drives the active selection)
        yield emit(
            make_iframe(all_pending_skeleton, height=780),
            first_source,
            page_choices=[pfile],   # on_build interprets single-item list as "switch to this"
        )

        results      = {}
        results_lock = threading.Lock()
        sec_args     = [
            (idx, sec, page, manifest, general_brief, valid_files)
            for idx, sec in enumerate(section_plan)
        ]

        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, n_sec)) as pool:
            futures = {pool.submit(_gen_section_worker, a): a[0] for a in sec_args}

            for fut in as_completed(futures):
                idx, clean = fut.result()
                with results_lock:
                    results[idx] = clean
                n_done  = len(results)
                sec_pct = page_start_pct + (n_done / n_sec) * (page_end_pct - page_start_pct)
                progress(sec_pct, desc=f"⚡  {pfile}: {n_done}/{n_sec} sections done…")
                sid = section_plan[idx]["id"]
                log(f"       ✅ [{n_done}/{n_sec}] {sid} ({len(clean):,} chars)")

                # ── Per-page skeleton: real HTML for done, shimmer for pending ──
                ordered_done = [results[i] for i in range(n_sec) if i in results]
                done_ids     = [section_plan[i]["id"] for i in range(n_sec) if i     in results]
                pending_ids  = [section_plan[i]["id"] for i in range(n_sec) if i not in results]

                skeleton_html = make_skeleton_preview(
                    manifest, page,
                    sections_done=done_ids,
                    sections_pending=pending_ids,
                    nav_html=nav_html_cur,
                    sections_html=ordered_done,
                )
                page_previews[pfile] = skeleton_html
                yield emit(
                    make_iframe(skeleton_html, height=780),
                    first_source,
                    page_choices=[pfile],
                )

        # Reassemble in original order
        sections_html = [results[i] for i in range(n_sec)]
        total_chars   = sum(len(s) for s in sections_html)
        log(f"    ✅ All {n_sec} sections generated ({total_chars:,} chars)")

        # ── Phase 4b: Critic pass ─────────────────────────────────────────
        critic_pct = page_start_pct + 0.95 * (page_end_pct - page_start_pct)
        progress(critic_pct, desc=f"🔍  Critiquing {pfile} sections…")
        log(f"    🔍 Phase 4b — Critic pass ({n_sec} sections in parallel)…")
        yield emit(
            make_iframe(page_previews[pfile], height=780),
            first_source,
            page_choices=[pfile],
        )

        sections_html, n_fixed = run_critic_pass(
            sections_html, section_plan, page, manifest,
            general_brief, valid_files, log, MAX_WORKERS
        )
        if n_fixed:
            log(f"    🔧 Critic fixed {n_fixed}/{n_sec} sections")
        else:
            log(f"    ✅ All sections passed critic — no fixes needed")

        # Phase 5: Assemble complete page
        log(f"    Assembling {pfile}…")
        full_html = assemble_page(page, manifest, nav_html_cur, footer_html_cur,
                                  sections_html, section_plan, site_url=site_url)
        generated_files[pfile]  = full_html
        page_previews[pfile]    = full_html
        available_pages.append(pfile)

        if pi == 0:
            first_source = full_html

        log(f"    ✅ {pfile} complete — now in dropdown")
        yield emit(
            make_iframe(full_html, height=780),
            first_source,
            page_choices=list(available_pages),
        )

    log("\n" + "─" * 60)

    # ── Phase 6: ZIP (includes sitemap.xml + robots.txt) ──────────────────
    progress(0.97, desc="📦  Packaging ZIP…")
    log("📦  Phase 6 — Packaging")
    zip_path = build_zip(generated_files, manifest=manifest, site_url=site_url)
    log(f"✅ ZIP: {len(generated_files)} files" + (" + sitemap.xml + robots.txt" if site_url else ""))
    for f in generated_files:
        log(f"   📄 {f}")
    if site_url:
        log(f"   🗺️  sitemap.xml")
        log(f"   🤖 robots.txt")
    log("─" * 60)
    log("🎉  Done! ✏️ Enable Edit Mode to refine. 🚀 Deploy tab to go live.")
    if site_url:
        log(f"🌐 Site URL set: {site_url}")

    site_state_val = {
        "manifest":         manifest,
        "generated_files":  generated_files,
        "section_plans":    section_plans,
        "nav_footer_cache": nav_footer_cache,
        "valid_files":      valid_files,
        "general_brief":    general_brief,
        "current_page":     valid_files[0] if valid_files else "index.html",
        "site_url":         site_url,
    }

    progress(1.0, desc="✅ Complete!")
    first_html = generated_files.get(valid_files[0], "") if valid_files else ""
    yield (
        log.get(),
        make_iframe(first_html, height=780),
        first_source,
        zip_path,
        site_state_val,
        available_pages,   # full list for final dropdown state
    )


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
# EDIT MODE BACKEND
# ─────────────────────────────────────────────────────────────────────────────

def replace_section_in_html(page_html: str, section_id: str, new_section_html: str) -> str:
    """
    Splice new_section_html into page_html, replacing the section whose
    data-section-id matches. Uses a depth-counting approach to find the
    exact </section> that closes the target, even with nested elements.
    """
    pattern = re.compile(
        r'<section\b([^>]*\bdata-section-id="' + re.escape(section_id) + r'"[^>]*)>',
        re.IGNORECASE
    )
    m = pattern.search(page_html)
    if not m:
        return page_html  # section not found — return unchanged

    start = m.start()
    pos   = m.end()
    depth = 1

    # Walk forward counting <section> opens and </section> closes
    while pos < len(page_html) and depth > 0:
        open_m  = re.search(r'<section\b', page_html[pos:], re.IGNORECASE)
        close_m = re.search(r'</section\s*>', page_html[pos:], re.IGNORECASE)

        if close_m is None:
            break   # malformed HTML — bail out

        if open_m and open_m.start() < close_m.start():
            depth += 1
            pos   += open_m.end()
        else:
            depth -= 1
            pos   += close_m.end()

    end = pos
    return page_html[:start] + new_section_html + page_html[end:]


def regenerate_section(section_id, page_file, edit_prompt, site_state):
    """
    Streaming generator — regenerates one section and yields updated UI state.
    Outputs: (edit_log, preview_html, source_code, zip_path, site_state)
    """
    if not site_state or not site_state.get("manifest"):
        yield "❌ No site built yet. Build the site first.", gr.update(), gr.update(), gr.update(), site_state
        return

    manifest        = site_state["manifest"]
    generated_files = dict(site_state.get("generated_files", {}))
    section_plans   = site_state.get("section_plans", {})
    nav_footer_cache= site_state.get("nav_footer_cache", {})
    valid_files     = site_state.get("valid_files", [])
    general_brief   = site_state.get("general_brief", "")

    page_file = page_file.strip()
    if page_file not in generated_files:
        yield f"❌ Page '{page_file}' not found in generated files.", gr.update(), gr.update(), gr.update(), site_state
        return

    # Find the section spec from the plan
    plan       = section_plans.get(page_file, [])
    sec_spec   = next((s for s in plan if s["id"] == section_id), None)
    if sec_spec is None:
        # Synthesise a minimal spec so we can still regenerate
        sec_spec = {
            "id": section_id,
            "type": "grid",
            "heading": section_id.replace("_", " ").title(),
            "content_brief": edit_prompt,
            "layout_hint": "responsive",
            "has_image": False,
            "image_query": "",
        }

    # Merge the edit prompt into the content brief
    enhanced_spec = dict(sec_spec)
    enhanced_spec["content_brief"] = (
        f"{sec_spec.get('content_brief','')}\n\n"
        f"EDIT INSTRUCTION (apply this change): {edit_prompt}"
    )

    # Find the page object
    page_obj = next((p for p in manifest["pages"] if p["file"] == page_file),
                    {"file": page_file, "title": page_file, "description": ""})

    yield (
        f"⚙️  Regenerating '{section_id}' on {page_file}…",
        gr.update(), gr.update(), gr.update(), site_state
    )

    # Generate the new section
    raw = generate_section(enhanced_spec, page_obj, manifest, general_brief, valid_files)
    new_section = clean_section_html(raw)
    new_section = fix_links(new_section, valid_files)

    # Tag it with the same section ID
    new_section = re.sub(r"<section(\s)", f'<section data-section-id="{section_id}"\\1', new_section, count=1)
    new_section = re.sub(r"<section>",    f'<section data-section-id="{section_id}">',  new_section, count=1)

    # Splice into the page
    old_html = generated_files[page_file]
    new_html = replace_section_in_html(old_html, section_id, new_section)
    generated_files[page_file] = new_html

    # Rebuild ZIP
    zip_path = build_zip(generated_files)

    # Update section plan brief so future regenerations have context
    for s in plan:
        if s["id"] == section_id:
            s["content_brief"] = enhanced_spec["content_brief"]

    new_state = dict(site_state)
    new_state["generated_files"] = generated_files
    new_state["section_plans"]   = section_plans

    preview_page = site_state.get("current_page", page_file)
    preview_html = make_iframe(generated_files.get(preview_page, new_html), height=780)
    source_html  = generated_files.get("index.html", new_html)

    yield (
        f"✅ '{section_id}' on {page_file} regenerated successfully.\n"
        f"   {len(new_section):,} chars. ZIP updated.",
        preview_html, source_html, zip_path, new_state
    )


# ─────────────────────────────────────────────────────────────────────────────
# URL SCRAPER — Step 3 feature
# Fetches an existing website and extracts structured business data to
# auto-populate every form field, eliminating manual data entry.
# ─────────────────────────────────────────────────────────────────────────────

class _TextExtractor(HTMLParser):
    """
    Minimal HTML → clean text extractor using stdlib only.
    Skips: <script>, <style>, <nav>, <footer>, <head>, <noscript>, <svg>, <iframe>
    Preserves meaningful text from <p>, <h1-6>, <li>, <td>, <th>, <a>, <span>, <div>
    """
    SKIP_TAGS = {"script","style","nav","footer","head","noscript","svg",
                 "iframe","img","input","button","form","select","option",
                 "meta","link","aside","header"}
    BLOCK_TAGS = {"p","h1","h2","h3","h4","h5","h6","li","td","th","blockquote",
                  "section","article","main","div"}

    def __init__(self):
        super().__init__()
        self._skip  = 0
        self._parts = []
        self._links = []   # href values found in <a> tags
        self._depth = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        self._depth.append(t)
        if t in self.SKIP_TAGS:
            self._skip += 1
        if t == "a":
            href = dict(attrs).get("href", "")
            if href and not href.startswith(("mailto:", "tel:", "javascript", "#")):
                self._links.append(href)
        if t in self.BLOCK_TAGS and self._skip == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if self._depth and self._depth[-1] == t:
            self._depth.pop()
        if t in self.SKIP_TAGS and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data):
        if self._skip == 0:
            text = data.strip()
            if len(text) > 1:
                self._parts.append(text)

    def get_text(self) -> str:
        raw = " ".join(self._parts)
        # Collapse whitespace / repeated newlines
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        raw = re.sub(r"[ \t]{2,}", " ", raw)
        return raw.strip()

    def get_links(self) -> list:
        return self._links


def _detect_brand_colors(html_source: str) -> list[str]:
    """
    Scan raw HTML/CSS source for hex color codes.
    Returns up to 6 candidates, most-frequent first, skipping near-black/near-white.
    """
    raw_hex = re.findall(r"#([0-9a-fA-F]{6})\b", html_source)
    # Filter out near-black (#000–#333) and near-white (#ccc–#fff)
    candidates = []
    seen = set()
    for h in raw_hex:
        h_lower = h.lower()
        if h_lower in seen:
            continue
        seen.add(h_lower)
        r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
        brightness = (r + g + b) / 3
        saturation = max(r,g,b) - min(r,g,b)
        if brightness < 40 or brightness > 215:   # skip near-black / near-white
            continue
        if saturation < 25:                        # skip grays
            continue
        candidates.append(f"#{h.upper()}")
    # Also look for CSS custom property color definitions
    css_vars = re.findall(r"--[\w-]*color[\w-]*\s*:\s*(#[0-9a-fA-F]{6})", html_source, re.I)
    for c in css_vars:
        if c.upper() not in candidates:
            candidates.insert(0, c.upper())
    return candidates[:6]


def _detect_nav_pages(links: list[str], base_url: str) -> list[str]:
    """
    From a list of href values, find ones that look like internal HTML pages.
    Returns clean filenames like ['index.html', 'about.html', 'services.html'].
    """
    parsed_base = urllib.parse.urlparse(base_url)
    base_domain = parsed_base.netloc

    seen  = set()
    pages = []
    for href in links:
        parsed = urllib.parse.urlparse(href)
        # Keep same-domain or relative links only
        if parsed.netloc and parsed.netloc != base_domain:
            continue
        path = parsed.path.rstrip("/")
        if not path or path == "/":
            fname = "index.html"
        else:
            last = path.split("/")[-1]
            if "." not in last:
                fname = last + ".html"
            elif last.endswith(".html") or last.endswith(".htm"):
                fname = last if last.endswith(".html") else last[:-4] + ".html"
            else:
                continue   # skip .php, .pdf, etc.
        fname = re.sub(r"[^a-z0-9\-.]", "", fname.lower())
        if fname and fname not in seen:
            seen.add(fname)
            pages.append(fname)
    # Always ensure index.html is first
    if "index.html" not in pages:
        pages.insert(0, "index.html")
    return pages[:8]  # cap at 8 pages


def scrape_url(url: str) -> dict:
    """
    Fetch a URL and return:
      text        — cleaned visible body text (truncated to 6000 chars for LLM)
      links       — all href values found
      colors      — candidate brand hex colors
      raw_title   — <title> tag value
      final_url   — URL after any redirects
      error       — None or error message string
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,*/*;q=0.9",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        req  = urllib.request.Request(url, headers=headers)
        resp = urllib.request.urlopen(req, timeout=12)
        final_url = resp.geturl()
        raw_bytes = resp.read(400_000)   # cap at 400KB
        # Detect encoding
        charset = "utf-8"
        ct = resp.headers.get("Content-Type", "")
        m  = re.search(r"charset=([^\s;]+)", ct)
        if m:
            charset = m.group(1).strip()
        try:
            raw_html = raw_bytes.decode(charset, errors="replace")
        except (LookupError, UnicodeDecodeError):
            raw_html = raw_bytes.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.reason}", "text": "", "links": [],
                "colors": [], "raw_title": "", "final_url": url}
    except urllib.error.URLError as e:
        return {"error": f"Could not reach site: {e.reason}", "text": "", "links": [],
                "colors": [], "raw_title": "", "final_url": url}
    except Exception as e:
        return {"error": str(e), "text": "", "links": [],
                "colors": [], "raw_title": "", "final_url": url}

    # Extract title
    title_m   = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE | re.DOTALL)
    raw_title = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else ""

    # Extract text + links
    parser = _TextExtractor()
    parser.feed(raw_html)
    text  = parser.get_text()[:6000]   # truncate for LLM context
    links = parser.get_links()

    # Detect brand colors
    colors = _detect_brand_colors(raw_html)

    return {
        "error":     None,
        "text":      text,
        "links":     links,
        "colors":    colors,
        "raw_title": raw_title,
        "final_url": final_url,
    }


# ── LLM extraction ────────────────────────────────────────────────────────────
SCRAPER_EXTRACT_SYSTEM = """You are a business analyst. Extract structured data from website text.
Respond ONLY with valid JSON. No markdown. No explanation."""

def extract_business_data(scraped: dict, url: str, pages_raw: str) -> dict:
    """
    Send scraped text to LLM and extract every form field we need.
    Returns a dict with keys matching all UI inputs.
    """
    detected_pages = _detect_nav_pages(scraped["links"], scraped["final_url"])
    color_hint = scraped["colors"][0] if scraped["colors"] else "#2563eb"

    prompt = f"""
Analyze this website content and extract business information.

URL: {url}
Page title: {scraped['raw_title']}
Detected nav pages: {detected_pages}
Detected brand colors (from CSS): {scraped['colors']}

WEBSITE TEXT (first 6000 chars):
{scraped['text']}

Return ONLY this JSON (no other text, no markdown):
{{
  "business_name": "The actual business name",
  "industry": "Industry category (e.g. Law Firm, Restaurant, SaaS, E-commerce, Healthcare)",
  "visual_style": "Describe the site's aesthetic in 4 words (e.g. Luxury Minimalist, Bold Corporate)",
  "tagline": "Their actual tagline or best 8-word description of what they do",
  "brand_color": "{color_hint}",
  "pages": ["index.html", "about.html"],
  "general_notes": "A rich paragraph (150+ words) covering: what the business does, key services/products, founding story if mentioned, team members mentioned by name, contact info found, locations, pricing if mentioned, unique selling points, certifications or awards, client types. This will be used as the content brief for the entire website — be specific.",
  "page_briefs": {{
    "index.html": "What the homepage should contain based on the site's actual content",
    "about.html": "What the about page should contain based on actual info found"
  }}
}}

For "pages": use the detected nav pages {detected_pages} but map them to clean .html filenames.
Always include index.html. Include 3-5 pages that make sense for this business type.
For "page_briefs": include an entry for every page in the "pages" array.
For "brand_color": pick the most prominent non-gray, non-black hex from {scraped['colors']} or infer from brand description.
"""
    raw = llm(SCRAPER_EXTRACT_SYSTEM, prompt, max_tokens=2000, temperature=0.1)
    raw = re.sub(r"```json\s*", "", raw).replace("```", "").strip()
    m   = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        raw = m.group(0)
    try:
        data = json.loads(raw)
        # Ensure pages is a list of strings
        if not isinstance(data.get("pages"), list):
            data["pages"] = detected_pages or ["index.html","about.html","services.html","contact.html"]
        # Ensure page_briefs is a dict
        if not isinstance(data.get("page_briefs"), dict):
            data["page_briefs"] = {p: DEFAULT_HINTS.get(p, "") for p in data["pages"]}
        return data
    except Exception:
        # Hard fallback — still populate what we can
        return {
            "business_name": scraped["raw_title"].split("|")[0].strip() or "My Business",
            "industry": "Business",
            "visual_style": "Professional Modern",
            "tagline": "Excellence in every detail",
            "brand_color": color_hint,
            "pages": detected_pages or ["index.html","about.html","services.html","contact.html"],
            "general_notes": scraped["text"][:800],
            "page_briefs": {p: DEFAULT_HINTS.get(p,"") for p in detected_pages},
        }


def scrape_and_fill(url: str, pages_raw_current: str):
    """
    Main scraper entry point called by the UI button.
    Returns (status_msg, name, category, inspiration, color, pages_raw, general_brief, page_briefs_json)
    """
    if not url.strip():
        return ("⚠️ Please enter a URL first.",) + (gr.update(),) * 7

    status = f"🔍 Fetching {url}…"
    yield (status,) + (gr.update(),) * 7

    # 1. Fetch + parse
    scraped = scrape_url(url.strip())
    if scraped["error"]:
        yield (f"❌ Scrape failed: {scraped['error']}",) + (gr.update(),) * 7
        return

    char_count = len(scraped["text"])
    status = f"✅ Fetched {char_count:,} chars of text. Extracting business data…"
    yield (status,) + (gr.update(),) * 7

    # 2. LLM extraction
    data = extract_business_data(scraped, url, pages_raw_current)

    # 3. Build page briefs JSON
    pages_list  = data.get("pages", ["index.html","about.html","services.html","contact.html"])
    page_briefs = data.get("page_briefs", {})
    # Fill any missing pages with defaults
    for p in pages_list:
        if p not in page_briefs:
            page_briefs[p] = DEFAULT_HINTS.get(p, f"A complete page for {p}.")

    pages_csv      = ", ".join(pages_list)
    briefs_json    = json.dumps(page_briefs, indent=2)
    brand_color    = data.get("brand_color", "#2563eb")
    # Ensure valid hex
    if not re.match(r"^#[0-9a-fA-F]{6}$", brand_color):
        brand_color = "#2563eb"

    color_preview = f"🎨 Brand color detected: {brand_color}"
    pages_preview = f"📄 Pages detected: {pages_csv}"
    status = (
        f"✅ Scraped successfully!\n"
        f"{color_preview}\n"
        f"{pages_preview}\n"
        f"📝 {len(data.get('general_notes',''))} chars of business context extracted.\n"
        f"All fields have been auto-filled. Review and adjust before building."
    )

    yield (
        status,
        gr.update(value=data.get("business_name", "")),
        gr.update(value=data.get("industry", "")),
        gr.update(value=data.get("visual_style", "")),
        gr.update(value=brand_color),
        gr.update(value=pages_csv),
        gr.update(value=data.get("general_notes", "")),
        gr.update(value=briefs_json),
    )


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT LIBRARY  (v9)
#
# Pre-built section blueprints. Each entry defines:
#   id         — unique slug used as the new section's data-section-id
#   name       — display label on the card
#   icon       — emoji shown on the card
#   category   — grouping label
#   brief      — the content_brief injected into generate_section()
#   layout     — layout_hint passed to the generator
# ─────────────────────────────────────────────────────────────────────────────

COMPONENT_LIBRARY = [
    # ── Heroes ────────────────────────────────────────────────────────────
    {"id":"hero-fullbleed","name":"Full-Bleed Hero","icon":"🌅","category":"Heroes",
     "layout":"full-bleed",
     "brief":"Full-viewport hero with a bold headline (H1), a one-sentence subheading, two CTA buttons (primary filled, secondary outlined). Dark gradient overlay on a high-contrast background color. Centered text. Scroll-down arrow at bottom."},
    {"id":"hero-split","name":"Split Hero","icon":"⬛","category":"Heroes",
     "layout":"split",
     "brief":"50/50 split layout: left side has headline (H1), subheading, bullet list of 3 benefits, primary CTA button. Right side has a placeholder image (gray rounded rectangle, aspect-ratio 4/3). Responsive: stacks on mobile."},
    {"id":"hero-minimal","name":"Minimal Hero","icon":"✦","category":"Heroes",
     "layout":"centered",
     "brief":"Clean minimal hero: large centered H1, short subheading, single CTA. Lots of white space. No background image. Subtle animated underline on the heading. Monochrome palette."},

    # ── Features ──────────────────────────────────────────────────────────
    {"id":"features-grid","name":"Features Grid","icon":"⚡","category":"Features",
     "layout":"grid",
     "brief":"6-feature grid (3×2 on desktop, 1-col on mobile). Each feature: icon (emoji or SVG), bold title, 2-sentence description. Section has a centered heading and subheading above the grid."},
    {"id":"features-alternating","name":"Alternating Features","icon":"🔄","category":"Features",
     "layout":"alternating",
     "brief":"3 alternating image-text rows. Each row: image placeholder (left then right alternating), headline, paragraph, bullet list of 3 points. Subtle background color change between rows."},
    {"id":"features-icons","name":"Icon Feature List","icon":"📋","category":"Features",
     "layout":"list",
     "brief":"Vertical list of 5 features, each with a colored icon circle, bold title, and 1-sentence description. Divider line between items. Clean, readable, no grid."},
    {"id":"comparison-table","name":"Comparison Table","icon":"📊","category":"Features",
     "layout":"table",
     "brief":"HTML comparison table: rows are features, columns are 3 tiers (Basic/Pro/Enterprise). Checkmarks (✅) and crosses (❌) in cells. Highlighted 'recommended' column. Fully responsive with horizontal scroll on mobile."},

    # ── Social Proof ──────────────────────────────────────────────────────
    {"id":"testimonials","name":"Testimonials","icon":"💬","category":"Social Proof",
     "layout":"grid",
     "brief":"3 testimonial cards in a grid. Each card: star rating (5 stars ★★★★★), blockquote text (2–3 sentences of real praise), author photo placeholder (circular avatar), author name and job title/company. Section heading: 'What Our Clients Say'."},
    {"id":"stats-bar","name":"Stats Bar","icon":"📈","category":"Social Proof",
     "layout":"centered",
     "brief":"Horizontal stats bar with 4 impressive metrics (e.g. '500+ clients', '19 years', '98% satisfaction', '$2M saved'). Each stat: large bold number, short label below. Contrasting dark background. No images."},
    {"id":"logo-wall","name":"Client Logo Wall","icon":"🏢","category":"Social Proof",
     "layout":"grid",
     "brief":"'Trusted By' logo wall: section heading, then a 6-column grid of company logo placeholders (gray rounded rectangles, 120×40px each). Subtle background. Labels beneath each placeholder: 'Company Name'."},
    {"id":"case-study","name":"Case Study","icon":"🏆","category":"Social Proof",
     "layout":"split",
     "brief":"Featured case study: left column has client name, challenge paragraph, solution paragraph, results list (3 bullet points with metrics). Right column has a large result stat (e.g. '312% ROI') in a colored box. CTA: 'Read Full Case Study'."},

    # ── Content ───────────────────────────────────────────────────────────
    {"id":"about-story","name":"About / Origin Story","icon":"📖","category":"Content",
     "layout":"split",
     "brief":"Brand story section: left has H2 heading, 3-paragraph narrative (founding year, mission, what makes us different). Right has a portrait placeholder image. Timeline of 4 milestones below the split."},
    {"id":"team-grid","name":"Team Grid","icon":"👥","category":"Content",
     "layout":"grid",
     "brief":"Team member cards: 4 cards in a 2×2 grid (or 4-col on desktop). Each card: circular photo placeholder, name (bold), role/title, 2-sentence bio, LinkedIn and Twitter icon links. Section heading: 'Meet the Team'."},
    {"id":"faq-accordion","name":"FAQ Accordion","icon":"❓","category":"Content",
     "layout":"list",
     "brief":"FAQ section with 6 questions grouped under 2 categories. Pure JS accordion: clicking a question expands/collapses the answer with smooth height transition. Chevron rotates on open. No dependencies. Section heading and subheading at top."},
    {"id":"timeline","name":"Timeline","icon":"📅","category":"Content",
     "layout":"list",
     "brief":"Vertical timeline of 5 milestones: left side shows year, right side shows event title and 1-sentence description. Connected by a vertical line with dot markers. Alternating left/right on desktop."},

    # ── Conversion ────────────────────────────────────────────────────────
    {"id":"pricing-table","name":"Pricing Table","icon":"💳","category":"Conversion",
     "layout":"grid",
     "brief":"3-tier pricing: Starter / Pro (highlighted as 'Most Popular' with badge) / Enterprise. Each tier: plan name, price, billing period, feature list (5 items, ✅ or greyed out), CTA button. Fully styled with brand colors."},
    {"id":"cta-banner","name":"CTA Banner","icon":"🎯","category":"Conversion",
     "layout":"centered",
     "brief":"Bold CTA section: large H2 heading, 1-sentence description, two buttons (primary 'Get Started', secondary 'Learn More'). High-contrast background (brand color or dark). Optional: email input field + subscribe button variant."},
    {"id":"newsletter","name":"Newsletter Signup","icon":"📧","category":"Conversion",
     "layout":"centered",
     "brief":"Email capture section: H2 heading ('Stay in the Loop'), short description, email input + 'Subscribe' button inline. Privacy note below ('No spam. Unsubscribe anytime.'). Light background, centered, compact."},
    {"id":"contact-form","name":"Contact Form","icon":"📬","category":"Conversion",
     "layout":"split",
     "brief":"Contact section: left has contact info (address, phone, email, hours) as icon+text list. Right has a styled form: Full Name, Email, Phone, Subject dropdown, Message textarea, Submit button. All fields labeled. No backend required (form just has action='#')."},

    # ── Media ─────────────────────────────────────────────────────────────
    {"id":"gallery","name":"Image Gallery","icon":"🖼️","category":"Media",
     "layout":"masonry",
     "brief":"12-image masonry gallery with filter buttons (All / Category A / Category B / Category C). Clicking an image opens a JS lightbox: full-screen overlay, prev/next arrows, close button (Escape key). No external libraries — pure JS."},
    {"id":"portfolio-grid","name":"Portfolio Grid","icon":"💼","category":"Media",
     "layout":"grid",
     "brief":"8 project cards: image placeholder, project name, category badge, 1-sentence description, 'View Project' button. Filter buttons by category above the grid. Hover reveals overlay with project name. Responsive 4→2→1 columns."},
    {"id":"video-section","name":"Video Section","icon":"▶️","category":"Media",
     "layout":"centered",
     "brief":"Video embed section: centered H2 heading, short description, then a 16:9 video placeholder (dark gray box with white play button SVG). Below: 3 feature callout pills. The placeholder div has class 'video-placeholder'."},
]

# Group by category for rendering
_COMP_CATEGORIES = {}
for _c in COMPONENT_LIBRARY:
    _COMP_CATEGORIES.setdefault(_c["category"], []).append(_c)


def _render_component_library_html() -> str:
    """Render the component library as a clickable HTML grid."""
    cat_colors = {
        "Heroes":       "#6366f1",
        "Features":     "#0ea5e9",
        "Social Proof": "#10b981",
        "Content":      "#f59e0b",
        "Conversion":   "#ef4444",
        "Media":        "#8b5cf6",
    }
    cards_html = ""
    for cat, comps in _COMP_CATEGORIES.items():
        color = cat_colors.get(cat, "#64748b")
        cards_html += f"""
        <div style="margin-bottom:8px;">
          <div style="font-size:0.7rem;font-weight:800;text-transform:uppercase;
                      letter-spacing:1.5px;color:{color};margin-bottom:6px;
                      padding:0 2px;">{cat}</div>
          <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:6px;">
        """
        for comp in comps:
            cards_html += f"""
            <button
              onclick="selectComponent({repr(comp['id'])},{repr(comp['name'])},{repr(comp['brief'])},{repr(comp['layout'])})"
              style="display:flex;flex-direction:column;align-items:flex-start;
                     padding:10px 12px;border:1.5px solid #e2e8f0;border-radius:8px;
                     background:white;cursor:pointer;text-align:left;
                     transition:all 0.15s;gap:4px;width:100%;"
              onmouseover="this.style.borderColor='{color}';this.style.background='#f8fafc';"
              onmouseout="this.style.borderColor='#e2e8f0';this.style.background='white';"
            >
              <span style="font-size:1.3rem;">{comp['icon']}</span>
              <span style="font-size:0.75rem;font-weight:700;color:#1e293b;
                           line-height:1.2;">{comp['name']}</span>
            </button>
            """
        cards_html += "</div></div>"

    return f"""
<div id="comp-library" style="font-family:system-ui,sans-serif;padding:4px 0;">

  <div id="comp-selected-banner" style="
    display:none;margin-bottom:10px;padding:10px 14px;
    background:#f0fdf4;border:1.5px solid #86efac;border-radius:8px;
    font-size:0.82rem;color:#166534;font-weight:600;">
    ✅ <span id="comp-selected-name"></span> selected — fill in the fields below and click Inject.
  </div>

  {cards_html}
</div>

<script>
function selectComponent(id, name, brief, layout) {{
  // Show confirmation banner
  document.getElementById('comp-selected-banner').style.display = 'block';
  document.getElementById('comp-selected-name').textContent = name;

  // Write to hidden bridge textbox so Gradio picks it up
  var box = document.getElementById('comp-trigger-box');
  if (!box) {{
    // Find by label fallback
    var inputs = document.querySelectorAll('textarea, input[type=text]');
    for (var i=0; i<inputs.length; i++) {{
      if (inputs[i].id && inputs[i].id.includes('comp-trigger')) {{
        box = inputs[i]; break;
      }}
    }}
  }}
  if (box) {{
    var nativeInputValueSetter = Object.getOwnPropertyDescriptor(
      window.HTMLTextAreaElement.prototype, 'value'
    ) || Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value');
    if (nativeInputValueSetter && nativeInputValueSetter.set) {{
      nativeInputValueSetter.set.call(box, JSON.stringify({{id:id,name:name,brief:brief,layout:layout}}));
    }} else {{
      box.value = JSON.stringify({{id:id,name:name,brief:brief,layout:layout}});
    }}
    box.dispatchEvent(new Event('input', {{bubbles:true}}));
    box.dispatchEvent(new Event('change', {{bubbles:true}}));
  }}
}}
</script>
"""


def inject_section(comp_json: str, target_page: str, after_section: str,
                   inject_prompt_extra: str, site_state: dict):
    """
    Generate a new section from a component blueprint and splice it into a page.
    Yields (status, preview_html, source_html, zip_path, new_state).
    """
    if not site_state or "generated_files" not in site_state:
        yield "⚠️ Build a site first before injecting components.", gr.update(), gr.update(), gr.update(), site_state
        return
    if not comp_json.strip():
        yield "⚠️ Select a component from the library first.", gr.update(), gr.update(), gr.update(), site_state
        return

    try:
        comp = json.loads(comp_json)
    except Exception:
        yield "⚠️ Invalid component selection.", gr.update(), gr.update(), gr.update(), site_state
        return

    manifest        = site_state.get("manifest", {})
    generated_files = dict(site_state.get("generated_files", {}))
    section_plans   = site_state.get("section_plans", {})
    nav_footer_cache= site_state.get("nav_footer_cache", {})
    valid_files     = site_state.get("valid_files", [target_page])
    general_brief   = site_state.get("general_brief", "")

    if target_page not in generated_files:
        yield f"⚠️ Page '{target_page}' not found.", gr.update(), gr.update(), gr.update(), site_state
        return

    # Build section spec from component blueprint
    full_brief = comp["brief"]
    if inject_prompt_extra.strip():
        full_brief += f"\n\nAdditional instructions: {inject_prompt_extra.strip()}"

    section_spec = {
        "id":            comp["id"],
        "type":          comp["id"],
        "heading":       comp["name"],
        "content_brief": full_brief,
        "layout_hint":   comp.get("layout", "centered"),
        "has_image":     False,
        "image_query":   "",
    }

    # Find page object from manifest
    page_obj = next(
        (p for p in manifest.get("pages", []) if p["file"] == target_page),
        {"file": target_page, "title": target_page, "description": ""},
    )

    yield f"⚙️ Generating '{comp['name']}' for {target_page}…", gr.update(), gr.update(), gr.update(), site_state

    try:
        raw         = generate_section(section_spec, page_obj, manifest, general_brief, valid_files)
        new_section = clean_section_html(raw)
        new_section = fix_links(new_section, valid_files)
        # Tag with component id
        new_section = re.sub(r"<section(\s)", f'<section data-section-id="{comp["id"]}"\\1', new_section, count=1)
        new_section = re.sub(r"<section>",    f'<section data-section-id="{comp["id"]}">',  new_section, count=1)
    except Exception as e:
        yield f"❌ Generation failed: {e}", gr.update(), gr.update(), gr.update(), site_state
        return

    # Splice into page: insert after `after_section` if specified, else append before </body>
    old_html = generated_files[target_page]
    if after_section.strip():
        spliced = _insert_after_section(old_html, after_section.strip(), new_section)
    else:
        # Append just before </body>
        if "</body>" in old_html:
            spliced = old_html.replace("</body>", new_section + "\n</body>", 1)
        else:
            spliced = old_html + new_section

    generated_files[target_page] = spliced

    # Update section plan so the component is known for future edits
    plan = section_plans.get(target_page, [])
    plan.append(section_spec)
    section_plans[target_page] = plan

    zip_path = build_zip(generated_files)

    new_state = dict(site_state)
    new_state["generated_files"] = generated_files
    new_state["section_plans"]   = section_plans

    preview_html = make_iframe(spliced, height=780)
    source_html  = generated_files.get("index.html", spliced)

    yield (
        f"✅ '{comp['name']}' injected into {target_page}. ZIP updated.",
        preview_html, source_html, zip_path, new_state,
    )


def _insert_after_section(html: str, after_id: str, new_section: str) -> str:
    """Find the section with data-section-id=after_id and insert new_section immediately after it."""
    target = f'data-section-id="{after_id}"'
    start  = html.find(target)
    if start == -1:
        # Section ID not found — append before </body>
        return html.replace("</body>", new_section + "\n</body>", 1) if "</body>" in html else html + new_section

    # Walk backward from the attribute to find the opening <section tag
    sec_start = html.rfind("<section", 0, start)
    if sec_start == -1:
        sec_start = start

    # Now walk forward with depth counter to find the matching </section>
    pos   = sec_start
    depth = 0
    found_open = False
    while pos < len(html):
        if html[pos:pos+8].lower() == "<section":
            depth += 1
            found_open = True
        elif html[pos:pos+10].lower() == "</section>":
            depth -= 1
            if found_open and depth == 0:
                end = pos + 10
                return html[:end] + "\n" + new_section + html[end:]
        pos += 1

    # Couldn't find close tag — append before </body>
    return html.replace("</body>", new_section + "\n</body>", 1) if "</body>" in html else html + new_section
CUSTOM_CSS = """
.gradio-container { max-width: 1560px !important; }
#build-btn {
    background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
    border: none !important; font-size: 1.05rem !important;
    font-weight: 700 !important; padding: 14px 28px !important;
}
#build-btn:hover { opacity: 0.92 !important; transform: translateY(-1px); }
#scrape-btn {
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%) !important;
    border: none !important; font-weight: 700 !important;
}
#edit-mode-btn {
    background: linear-gradient(135deg, #0ea5e9, #0284c7) !important;
    border: none !important; font-weight: 700 !important;
}
#regen-btn {
    background: linear-gradient(135deg, #f59e0b, #d97706) !important;
    border: none !important; font-weight: 700 !important; color: white !important;
}
#inject-btn {
    background: linear-gradient(135deg, #8b5cf6, #6d28d9) !important;
    border: none !important; font-weight: 700 !important; color: white !important;
}
#netlify-btn {
    background: linear-gradient(135deg, #00ad9f, #00c7b7) !important;
    border: none !important; font-weight: 700 !important; color: white !important;
}
.edit-panel { border: 2px solid #0ea5e9 !important; border-radius: 10px !important; }
/* Smooth viewport transition when toggling device widths */
#preview-viewport { transition: width 0.3s cubic-bezier(0.4,0,0.2,1) !important; }
footer.svelte-1ax1toq { display: none !important; }
"""

import warnings as _warnings
_warnings.filterwarnings("ignore", category=UserWarning, module=r"gradio.*")

APP_THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")

with gr.Blocks(title="AI Website Builder Pro") as demo:

    # ── Site state (holds manifest + all generated HTML for edit mode) ──────
    site_state = gr.State({})

    gr.Markdown("""
    # 🏗️ AI Website Builder Pro  `v10 — Real Images · SEO · Netlify Deploy`
    **Unsplash photos · Open Graph meta · sitemap.xml · one-click Netlify deploy.**  
    Parallel generation · Auto critic · Mobile preview · All-page streaming · Click-to-edit · 22 components.
    """)

    with gr.Row():

        # ── LEFT PANEL ─────────────────────────────────────────────────────
        with gr.Column(scale=1, min_width=400):

            with gr.Group():
                gr.Markdown("### 🔍 Auto-Fill from Existing Website")
                gr.Markdown("<small>Paste any URL to auto-fill all fields from your existing site.</small>")
                with gr.Row():
                    scrape_url_input = gr.Textbox(
                        label="Website URL", placeholder="https://yoursite.com",
                        scale=4,
                    )
                    scrape_btn = gr.Button("🔍 Scrape", variant="primary",
                                           elem_id="scrape-btn", scale=1)
                scrape_status = gr.Textbox(label="Scraper Status", interactive=False,
                                           lines=2, placeholder="Status appears here…")

            with gr.Group():
                gr.Markdown("### 🏢 Business Details")
                name = gr.Textbox(label="Business / Project Name *",
                                  placeholder="e.g. Atlas Law Group")
                with gr.Row():
                    category    = gr.Textbox(label="Industry *",
                                             placeholder="e.g. Law Firm, SaaS, Restaurant")
                    color       = gr.ColorPicker(label="Brand Color", value="#2563eb")
                inspiration = gr.Textbox(label="Visual Style",
                                         placeholder="e.g. Luxury Minimalist, Bold Tech")

            with gr.Group():
                gr.Markdown("### 📄 Pages")
                pages_raw = gr.Textbox(
                    label="Pages (comma-separated .html filenames)",
                    value="index.html, about.html, services.html, contact.html", lines=2,
                )
                load_btn = gr.Button("🔄 Load Default Content Briefs", size="sm")

            with gr.Group():
                gr.Markdown("### ✍️ Content Briefs")
                general_brief = gr.TextArea(
                    label="General Notes (every page)",
                    placeholder="Auto-filled after scraping, or enter manually…",
                    lines=4,
                )
                page_briefs_box = gr.TextArea(
                    label="Per-Page Briefs (JSON)",
                    lines=12,
                    placeholder='Click "Load Default Content Briefs" or scrape a URL.',
                )

            build_btn = gr.Button("🚀  Build Professional Website",
                                  variant="primary", elem_id="build-btn")

            with gr.Group():
                gr.Markdown("### 🌐 Site URL  <small>(optional — enables SEO + sitemap)</small>")
                site_url_input = gr.Textbox(
                    label="Your domain or Netlify URL",
                    placeholder="https://yoursite.netlify.app  or  https://yoursite.com",
                    info="Used for canonical URLs, Open Graph tags, and sitemap.xml. Leave blank to skip.",
                )

        # ── RIGHT PANEL ─────────────────────────────────────────────────────
        with gr.Column(scale=2):
            with gr.Tabs():

                with gr.TabItem("🖥️ Preview + Edit  ✨"):
                    # Edit mode controls row
                    with gr.Row():
                        edit_mode_btn = gr.Button(
                            "✏️  Enable Edit Mode", variant="secondary",
                            elem_id="edit-mode-btn", scale=1,
                        )
                        preview_page_dd = gr.Dropdown(
                            label="Viewing page", choices=["index.html"], value="index.html",
                            scale=2, interactive=True, allow_custom_value=True,
                        )
                    gr.Markdown(
                        "<small>Use the **🖥️ Desktop · 📱 Tablet · 📲 Mobile** buttons in the preview "
                        "toolbar to check your site at any screen size. Enable Edit Mode to click any "
                        "section and refine it.</small>"
                    )

                    # PostMessage bridge — JS lives in the Gradio page, not in the iframe
                    gr.HTML(POSTMESSAGE_BRIDGE_JS)

                    # Hidden textbox receives click data from postMessage bridge
                    edit_trigger = gr.Textbox(
                        visible=False, elem_id="edit-trigger-box",
                        label="edit_trigger",
                    )

                    # Live preview iframe
                    preview = gr.HTML(label="Live Preview")

                    # ── Edit panel (shown after clicking a section) ──────────
                    with gr.Group(elem_classes=["edit-panel"]) as edit_panel:
                        gr.Markdown("### ✏️ Edit Section")
                        gr.Markdown(
                            "<small>Enable Edit Mode → hover over a section in the preview → "
                            "click **✏️ Edit** → describe your change below → click Regenerate.</small>"
                        )
                        with gr.Row():
                            edit_section_id   = gr.Textbox(
                                label="Section ID (auto-filled on click)",
                                placeholder="Click a section above…",
                                scale=1, interactive=True,
                            )
                            edit_page_file    = gr.Textbox(
                                label="Page file",
                                placeholder="index.html",
                                scale=1, interactive=True,
                            )
                        edit_prompt = gr.TextArea(
                            label="What should change? Describe the edit.",
                            placeholder=(
                                "Examples:\n"
                                "• 'Make the hero darker with a full-bleed background image'\n"
                                "• 'Replace the 3-col grid with a 2-col layout and add prices'\n"
                                "• 'Rewrite the testimonials with 5 reviews and 5-star ratings'\n"
                                "• 'Add an animated number counter to the stats section'"
                            ),
                            lines=4,
                        )
                        regen_btn  = gr.Button("⚡  Regenerate This Section",
                                               variant="primary", elem_id="regen-btn")
                        edit_log   = gr.Textbox(label="Edit Status", interactive=False,
                                                lines=2, placeholder="Status appears after regeneration…")

                with gr.TabItem("📊 Build Log"):
                    log_out = gr.Code(label="Generation Progress",
                                      language="markdown", lines=22, interactive=False)

                with gr.TabItem("📄 Source Code"):
                    code_out = gr.Code(label="index.html source",
                                       language="html", lines=30, interactive=False)

                with gr.TabItem("📦 Download & Deploy"):
                    gr.Markdown("""
                    ### Your website package:
                    **✅ Edit Mode** — click any section, type a change, regenerate in seconds  
                    **✅ Real photos** — Unsplash images replace placeholders automatically  
                    **✅ SEO ready** — title, meta description, Open Graph, Twitter Card, canonical URL  
                    **✅ sitemap.xml + robots.txt** — included when you set a Site URL  
                    **✅ Self-contained HTML** — Tailwind, fonts, styles, JS all embedded inline
                    """)
                    download = gr.File(label="⬇️  Download Website ZIP")

                    gr.Markdown("---\n### 🚀 One-Click Netlify Deploy")
                    gr.Markdown(
                        "<small>Get your free token at "
                        "[app.netlify.com/user/applications](https://app.netlify.com/user/applications) "
                        "→ **New access token**. Or add `NETLIFY_TOKEN` as a Space secret to pre-fill it.</small>"
                    )
                    with gr.Row():
                        netlify_token_input = gr.Textbox(
                            label="Netlify Personal Access Token",
                            placeholder="nfp_xxxx…  (or set NETLIFY_TOKEN secret)",
                            value=os.environ.get("NETLIFY_TOKEN", ""),
                            type="password", scale=3,
                        )
                        netlify_btn = gr.Button(
                            "🚀 Deploy to Netlify",
                            variant="primary", elem_id="netlify-btn", scale=1,
                        )
                    netlify_status = gr.Textbox(
                        label="Deploy Status", interactive=False, lines=2,
                        placeholder="Click Deploy after building your site…",
                    )

                with gr.TabItem("🧩 Components"):
                    gr.Markdown(
                        "### 🧩 Component Library\n"
                        "Click any component to select it, choose a target page and insert position, then click **Inject**.\n"
                        "The new section is generated fresh using your site's brand colors and content."
                    )

                    # Rendered component grid (pure HTML + JS)
                    gr.HTML(_render_component_library_html())

                    # Hidden bridge textbox — JS writes JSON here on card click
                    comp_trigger = gr.Textbox(
                        visible=False, elem_id="comp-trigger-box", label="comp_trigger",
                    )
                    # Stores the selected component JSON for the inject handler
                    comp_selected_json = gr.State("")

                    with gr.Row():
                        comp_target_page = gr.Dropdown(
                            label="Inject into page",
                            choices=["index.html"], value="index.html",
                            interactive=True, allow_custom_value=True, scale=2,
                        )
                        comp_after_section = gr.Textbox(
                            label="Insert after section ID (leave blank = append at end)",
                            placeholder="e.g. hero, features, testimonials…",
                            scale=2,
                        )

                    comp_extra_prompt = gr.TextArea(
                        label="Additional instructions (optional)",
                        placeholder=(
                            "Customize the component further, e.g.:\n"
                            "• 'Use 4 columns instead of 3'\n"
                            "• 'Make the background dark navy'\n"
                            "• 'Include real pricing: $29/mo, $79/mo, $199/mo'"
                        ),
                        lines=3,
                    )

                    inject_btn = gr.Button(
                        "🧩  Inject Component into Page",
                        variant="primary", elem_id="inject-btn",
                    )
                    inject_log = gr.Textbox(
                        label="Inject Status", interactive=False, lines=2,
                        placeholder="Select a component above then click Inject…",
                    )

    # ── Wiring ──────────────────────────────────────────────────────────────

    scrape_btn.click(
        scrape_and_fill,
        inputs=[scrape_url_input, pages_raw],
        outputs=[scrape_status, name, category, inspiration,
                 color, pages_raw, general_brief, page_briefs_box],
    )

    load_btn.click(load_hints_fn, inputs=[pages_raw], outputs=[page_briefs_box])

    # ── Build — streams preview+log+source+zip+state+page_choices ───────────
    def on_build(name_v, cat_v, insp_v, brief_v, pages_v, color_v, briefs_v,
                 site_url_v, progress=gr.Progress()):
        brand = color_v or "#2563eb"
        pages_list = [p.strip() for p in pages_v.split(",") if p.strip()]
        yield (
            make_loading_screen("Initialising…", brand),
            "🚀 Build started…",
            "", None, {},
            gr.update(choices=pages_list or ["index.html"], value=(pages_list or ["index.html"])[0]),
        )
        for result in run_pipeline(name_v, cat_v, insp_v, brief_v, pages_v,
                                   color_v, briefs_v, site_url=site_url_v,
                                   progress=progress):
            log_v, prev_v, src_v, zip_v, state_v, pg_choices = result
            if pg_choices:
                if len(pg_choices) == 1:
                    dd_update = gr.update(value=pg_choices[0])
                else:
                    dd_update = gr.update(choices=pg_choices, value=pg_choices[-1])
            else:
                dd_update = gr.update()
            yield prev_v, log_v, src_v, zip_v, state_v, dd_update

    build_btn.click(
        on_build,
        inputs=[name, category, inspiration, general_brief, pages_raw, color,
                page_briefs_box, site_url_input],
        outputs=[preview, log_out, code_out, download, site_state, preview_page_dd],
    )

    # ── Edit mode toggle ──────────────────────────────────────────────────
    edit_mode_active = gr.State(False)

    def toggle_edit_mode(is_active, current_preview):
        new_active = not is_active
        btn_label  = "🔴  Disable Edit Mode" if new_active else "✏️  Enable Edit Mode"
        # Inject a postMessage into the iframe via an invisible script tag in gr.HTML
        toggle_type = "enable-edit-mode" if new_active else "disable-edit-mode"
        msg_script  = f"""
        <script>
        (function() {{
          var frames = document.querySelectorAll('iframe');
          frames.forEach(function(f) {{
            try {{ f.contentWindow.postMessage({{type: '{toggle_type}'}}, '*'); }} catch(e) {{}}
          }});
        }})();
        </script>"""
        return new_active, gr.update(value=btn_label), gr.update(value=current_preview + msg_script)

    edit_mode_btn.click(
        toggle_edit_mode,
        inputs=[edit_mode_active, preview],
        outputs=[edit_mode_active, edit_mode_btn, preview],
    )

    # ── Page switcher ─────────────────────────────────────────────────────
    def switch_preview_page(page_file, state):
        if not state or page_file not in state.get("generated_files", {}):
            return gr.update()
        html = state["generated_files"][page_file]
        new_state = dict(state)
        new_state["current_page"] = page_file
        return make_iframe(html, height=780), new_state

    preview_page_dd.change(
        switch_preview_page,
        inputs=[preview_page_dd, site_state],
        outputs=[preview, site_state],
    )

    # ── PostMessage trigger → populate edit panel ─────────────────────────
    def on_edit_trigger(trigger_json):
        """Called when the JS bridge writes a section click into the hidden textbox."""
        if not trigger_json or not trigger_json.strip():
            return gr.update(), gr.update()
        try:
            data = json.loads(trigger_json)
            sec_id    = data.get("sectionId", "")
            page_file = data.get("pageFile", "index.html")
            return gr.update(value=sec_id), gr.update(value=page_file)
        except Exception:
            return gr.update(), gr.update()

    edit_trigger.change(
        on_edit_trigger,
        inputs=[edit_trigger],
        outputs=[edit_section_id, edit_page_file],
    )

    # ── Regenerate section ────────────────────────────────────────────────
    def on_regen(section_id, page_file, edit_prompt_v, state,
                 progress=gr.Progress()):
        if not section_id.strip():
            yield "⚠️ No section selected. Enable Edit Mode and click a section first.", gr.update(), gr.update(), gr.update(), state
            return
        if not edit_prompt_v.strip():
            yield "⚠️ Please describe what you want to change.", gr.update(), gr.update(), gr.update(), state
            return
        progress(0.1, desc=f"⚙️ Regenerating {section_id}…")
        for result in regenerate_section(section_id, page_file, edit_prompt_v, state):
            edit_log_v, prev_v, src_v, zip_v, new_state = result
            progress(0.9, desc="Updating preview…")
            # After successful regen, flash the section in the iframe
            if new_state and "generated_files" in new_state:
                flash_script = f"""
                <script>
                (function() {{
                  var frames = document.querySelectorAll('iframe');
                  frames.forEach(function(f) {{
                    try {{ f.contentWindow.postMessage({{type:'flash-section', sectionId:'{section_id}'}}, '*'); }} catch(e) {{}}
                  }});
                }})();
                </script>"""
                if isinstance(prev_v, str) and prev_v:
                    prev_v = prev_v + flash_script
            yield edit_log_v, prev_v, src_v, zip_v, new_state
        progress(1.0, desc="✅ Done")

    regen_btn.click(
        on_regen,
        inputs=[edit_section_id, edit_page_file, edit_prompt, site_state],
        outputs=[edit_log, preview, code_out, download, site_state],
    )

    # ── Component library — bridge + inject ───────────────────────────────

    def on_comp_trigger(trigger_json):
        """JS clicked a component card — store its JSON and show its name."""
        if not trigger_json or not trigger_json.strip():
            return gr.update(), ""
        try:
            comp = json.loads(trigger_json)
            return gr.update(value=trigger_json), trigger_json
        except Exception:
            return gr.update(), ""

    comp_trigger.change(
        on_comp_trigger,
        inputs=[comp_trigger],
        outputs=[comp_trigger, comp_selected_json],
    )

    def on_inject(comp_json, target_page, after_sec, extra_prompt, state,
                  progress=gr.Progress()):
        progress(0.1, desc="🧩 Generating component…")
        for result in inject_section(comp_json, target_page, after_sec, extra_prompt, state):
            status, prev_v, src_v, zip_v, new_state = result
            progress(0.9, desc="Updating preview…")
            yield status, prev_v, src_v, zip_v, new_state
        progress(1.0, desc="✅ Done")

    inject_btn.click(
        on_inject,
        inputs=[comp_selected_json, comp_target_page, comp_after_section,
                comp_extra_prompt, site_state],
        outputs=[inject_log, preview, code_out, download, site_state],
    )

    # Keep comp_target_page dropdown in sync with available pages
    def sync_comp_page_dd(state):
        pages = list(state.get("generated_files", {}).keys())
        if not pages:
            return gr.update()
        return gr.update(choices=pages, value=pages[0])

    site_state.change(
        sync_comp_page_dd,
        inputs=[site_state],
        outputs=[comp_target_page],
    )

    # ── Netlify one-click deploy ──────────────────────────────────────────
    def on_netlify(token, state):
        zip_path = "website_package.zip"
        # Try to get zip from state-stored site info
        if not os.path.exists(zip_path):
            yield "❌ No ZIP found — build your site first."
            return

        yield "🚀 Deploying to Netlify…"
        success, result = netlify_deploy(zip_path, token)

        if success:
            site_url = state.get("site_url", "")
            hint = ""
            if not site_url:
                hint = f"\n💡 Tip: paste **{result}** into the Site URL field and rebuild to enable SEO + sitemap."
            yield f"✅ Live at: {result}{hint}"
        else:
            yield result

    netlify_btn.click(
        on_netlify,
        inputs=[netlify_token_input, site_state],
        outputs=[netlify_status],
    )

    gr.Markdown("""
    ---
    💡 **Workflow:** Paste URL → Scrape → Set Site URL → Build → 🧩 Components → Edit Mode → 🚀 Deploy
    """)

# queue() must be called at module level for HuggingFace Spaces
# (Spaces imports app.py directly, __main__ block never runs)
demo.queue()

if __name__ == "__main__":
    demo.launch(share=False, theme=APP_THEME, css=CUSTOM_CSS)
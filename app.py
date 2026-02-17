import os
import re
import zipfile
import gradio as gr
from groq import Groq

# 1. Initialize Groq
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def get_llm_response(prompt):
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "system", "content": "You are a world-class web developer. You build complete, modern, multi-page websites using Tailwind CSS and clean JavaScript."},
                      {"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.2, # Lower temperature for more stable code
            max_tokens=8192, # Max tokens for full multi-page output
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

def create_advanced_prompt(name, category, inspiration, design_ideas, pages, colors):
    return f"""
    Generate a COMPLETE, production-ready website for: {name}.
    Category: {category}
    Inspiration: {inspiration}
    Pages to build: {pages}
    Colors: {colors}
    Extra Instructions: {design_ideas}

    ### RULES:
    1. Use Tailwind CSS via CDN: <script src="https://cdn.tailwindcss.com"></script>
    2. Use Lucide Icons or FontAwesome for icons.
    3. Every page must have a consistent Navigation Bar and Footer.
    4. Use high-quality placeholder images from Unsplash.
    5. Write clean, modular JavaScript in script.js for interactions (mobile menu, scroll reveals).

    ### OUTPUT STRUCTURE:
    Provide every file using this exact header format:
    ---FILENAME---
    (Code here)

    I need:
    - index.html (Home)
    - style.css (Custom tweaks)
    - script.js (Interactivity)
    - AND separate HTML files for every other page requested (e.g., about.html, services.html).

    START GENERATING NOW:
    """

def dynamic_zip_files(ai_output):
    folder_name = "generated_site"
    if not os.path.exists(folder_name): os.makedirs(folder_name)
    
    # This regex finds all blocks starting with ---FILENAME---
    # It captures the filename and everything until the next --- or end of string
    pattern = r"---([a-zA-Z0-9_\.]+?)---(.*?)(?=---[a-zA-Z0-9_\.]+?---|$)"
    matches = re.findall(pattern, ai_output, re.DOTALL)
    
    file_paths = []
    for filename, content in matches:
        filename = filename.strip()
        path = os.path.join(folder_name, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content.strip())
        file_paths.append(path)

    zip_path = "full_website_package.zip"
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for file in file_paths:
            zipf.write(file, os.path.basename(file))
    return zip_path

def run_app(name, cat, insp, design, pgs, clr):
    prompt = create_advanced_prompt(name, cat, insp, design, pgs, clr)
    ai_response = get_llm_response(prompt)
    zip_file = dynamic_zip_files(ai_response)
    return ai_response, zip_file

# 3. Enhanced UI
with gr.Blocks(theme=gr.themes.Monochrome()) as demo:
    gr.Markdown("# 🚀 Professional AI Website Builder")
    gr.Markdown("Generating multi-page, Tailwind-powered professional sites.")
    
    with gr.Row():
        with gr.Column(scale=1):
            name = gr.Textbox(label="Project Name", placeholder="e.g. Seminary of Sacred Knowledge")
            cat = gr.Textbox(label="Industry", placeholder="e.g. Education / Religion")
            pgs = gr.Textbox(label="Pages (Comma separated)", value="index.html, about.html, courses.html, contact.html")
            clr = gr.ColorPicker(label="Brand Theme Color")
            insp = gr.Textbox(label="Inspiration", placeholder="e.g. Modern, Minimalist, Academic")
            dsgn = gr.TextArea(label="Specific Content/Ideas", placeholder="Include details like 'Add a registration form'...")
            btn = gr.Button("Build Complete Site", variant="primary")
        
        with gr.Column(scale=2):
            code_preview = gr.Code(label="Full Source Code Output", language="markdown", lines=30)
            download = gr.File(label="Download Full Project (ZIP)")

    btn.click(run_app, [name, cat, insp, dsgn, pgs, clr], [code_preview, download])

demo.launch()
import os
import re
import zipfile
import gradio as gr
from groq import Groq

# 1. Initialize Groq (Hugging Face handles the secret via environment variables)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# 2. Logic Functions
def get_llm_response(prompt):
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.3-70b-versatile",
            temperature=0.5,
            max_tokens=4096,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

def create_website_prompt(name, category, inspiration, design_ideas, pages, colors):
    return f"""
    You are an expert full-stack web developer. Generate a responsive website:
    - Name: {name}
    - Category: {category}
    - Inspiration: {inspiration}
    - Design: {design_ideas}
    - Pages: {pages}
    - Colors: {colors}
    
    Format:
    ---INDEX_HTML---
    ...
    ---STYLE_CSS---
    ...
    ---SCRIPT_JS---
    ...
    """

def save_and_zip_files(ai_output):
    folder_name = "gen_web"
    if not os.path.exists(folder_name): os.makedirs(folder_name)
    
    files_to_create = {
        "index.html": r"---INDEX_HTML---(.*?)---",
        "style.css": r"---STYLE_CSS---(.*?)---",
        "script.js": r"---SCRIPT_JS---(.*)"
    }
    
    file_paths = []
    for filename, pattern in files_to_create.items():
        content = re.findall(pattern, ai_output, re.DOTALL)
        if content:
            path = os.path.join(folder_name, filename)
            with open(path, "w") as f: f.write(content[0].strip())
            file_paths.append(path)

    zip_path = "website.zip"
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for file in file_paths: zipf.write(file, os.path.basename(file))
    return zip_path

def full_process(name, category, inspiration, design, pages, colors):
    prompt = create_website_prompt(name, category, inspiration, design, pages, colors)
    ai_code = get_llm_response(prompt)
    zip_file = save_and_zip_files(ai_code)
    return ai_code, zip_file

# 3. UI Creation
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🌐 AI Web Architect")
    with gr.Row():
        with gr.Column():
            name = gr.Textbox(label="Brand Name")
            cat = gr.Textbox(label="Industry")
            insp = gr.Textbox(label="Style Inspiration")
            pgs = gr.Textbox(label="Pages Needed")
            clr = gr.ColorPicker(label="Main Color")
            dsgn = gr.TextArea(label="Special Instructions")
            btn = gr.Button("Build Website", variant="primary")
        with gr.Column():
            code_out = gr.Code(label="Code Preview", language="html")
            file_out = gr.File(label="Download ZIP")

    btn.click(full_process, [name, cat, insp, dsgn, pgs, clr], [code_out, file_out])

demo.launch()
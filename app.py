import os
import re
import json
import time
import pickle
import chromadb
from sentence_transformers import SentenceTransformer
from huggingface_hub import hf_hub_download
import gradio as gr
from llama_cpp import Llama
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

from rag import query_analyzer, retriever, context_builder, generator

# Configuration
HF_REPO_ID = "GSMS-B/Indian-Legal-Llama-3.2-3B-GGUF"
# The user specified they downloaded the model, let's use a generic filename or assume a default Q4_K_M
MODEL_FILENAME = "llama-3.2-3b-instruct.Q4_K_M.gguf" 
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, MODEL_FILENAME)
CHROMA_DB_DIR = "chroma_db"
BM25_INDEX_PATH = "bm25_index.pkl"
EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5"

# --- OVERRIDE 2: Automated GGUF Download ---
print("Checking for model file...")
if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

if not os.path.exists(MODEL_PATH):
    print(f"Model not found at {MODEL_PATH}. Downloading from Hugging Face Hub ({HF_REPO_ID})...")
    # Using huggingface_hub to download directly
    downloaded_path = hf_hub_download(
        repo_id=HF_REPO_ID, 
        filename=MODEL_FILENAME, 
        local_dir=MODELS_DIR
    )
    MODEL_PATH = downloaded_path
    print(f"Model downloaded to {MODEL_PATH}")
else:
    print(f"Model found at {MODEL_PATH}")

# --- Initialize Resources ---
print("Initializing LLM...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_threads=4,
    verbose=False,
    flash_attn=True,
    kv_cache_type="q8_0"
)

print(f"Initializing embedding model ({EMBEDDING_MODEL})...")
embed_model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)

print("Connecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
try:
    chroma_collection = chroma_client.get_collection(name="legal_chunks")
except Exception as e:
    print(f"Warning: Could not load ChromaDB collection: {e}. Please run indexer.py first.")
    chroma_collection = None

print("Loading BM25 index...")
try:
    with open(BM25_INDEX_PATH, 'rb') as f:
        bm25_data = pickle.load(f)
except Exception as e:
    print(f"Warning: Could not load BM25 index: {e}. Please run indexer.py first.")
    bm25_data = None


# --- Custom UI CSS Injection ---
def get_custom_css():
    try:
        with open("style.css", "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"Warning: Could not read custom CSS: {e}")
    return ""

css = get_custom_css()

# --- Gradio UI Logic ---
def create_step_html(step_num, active_step, is_done, name, detail, time_taken="—"):
    status_class = "idle"
    icon = "○"
    if is_done:
        status_class = "done"
        icon = "✓"
    elif active_step == step_num:
        status_class = "active"
        icon = "⟳"
        
    icon_style = "color:#534AB7" if active_step == step_num else ""
    
    return f"""
    <div class="step {status_class}">
        <span class="step-icon" style="{icon_style}">{icon}</span>
        <div class="step-text">
            <div class="step-name">{name}</div>
            <div class="step-detail">{detail}</div>
        </div>
        <span class="step-time">{time_taken}</span>
    </div>
    """

def get_pipeline_html(active_step, completed_steps, step_details, times):
    step1 = create_step_html(1, active_step, 1 in completed_steps, "Query understanding", step_details.get(1, "Waiting..."), times.get(1, "—"))
    step2 = create_step_html(2, active_step, 2 in completed_steps, "Retrieval routing", step_details.get(2, "Waiting..."), times.get(2, "—"))
    step3 = create_step_html(3, active_step, 3 in completed_steps, "Hybrid search", step_details.get(3, "Waiting..."), times.get(3, "—"))
    step4 = create_step_html(4, active_step, 4 in completed_steps, "Generating answer", step_details.get(4, "Waiting..."), times.get(4, "—"))
    
    return f'<div class="pipeline-steps">{step1}{step2}{step3}{step4}</div>'

def get_route_html(route_name, route_details):
    if not route_details:
        return ""
        
    desc = "Act filter → BM25 + dense → RRF merge"
    
    if route_details["route_letter"] == "A":
        desc = "Exact section match"
    elif route_details["route_letter"] == "C":
        desc = "All chunks → BM25 + dense → RRF merge"
        
    html = f"""
    <div class="route-display" style="background:var(--background-fill-secondary);border-color:var(--border-color-primary)">
      <div class="route-label" style="color:var(--color-accent)">Route {route_details['route_letter']}</div>
      <div class="route-name" style="color:var(--text-primary)">{route_name}</div>
      <div class="route-desc" style="color:var(--text-secondary)">{desc}</div>
    </div>
    <div style="margin-top:8px">
      <div class="divider"></div>
      <div style="display:flex;justify-content:space-between;padding:5px 2px">
        <span style="font-size:11px;color:var(--text-secondary)">Act filter</span>
        <span style="font-size:11px;font-weight:500">{route_details.get('act_filter', 'None')}</span>
      </div>
    """
    
    if route_details["route_letter"] == "A":
        html += f"""
      <div style="display:flex;justify-content:space-between;padding:5px 2px">
        <span style="font-size:11px;color:var(--text-secondary)">Direct hits</span>
        <span style="font-size:11px;font-weight:500;color:var(--color-accent)">{route_details.get('chunks_after_rrf', 0)} chunks found</span>
      </div>
        """
    else:
        html += f"""
      <div style="display:flex;justify-content:space-between;padding:5px 2px">
        <span style="font-size:11px;color:var(--text-secondary)">BM25 hits</span>
        <span style="font-size:11px;font-weight:500">{route_details.get('bm25_candidates', 0)} candidates</span>
      </div>
      <div style="display:flex;justify-content:space-between;padding:5px 2px">
        <span style="font-size:11px;color:var(--text-secondary)">Dense hits</span>
        <span style="font-size:11px;font-weight:500">{route_details.get('dense_candidates', 0)} candidates</span>
      </div>
      <div style="display:flex;justify-content:space-between;padding:5px 2px">
        <span style="font-size:11px;color:var(--text-secondary)">After RRF</span>
        <span style="font-size:11px;font-weight:500;color:var(--color-accent)">{route_details.get('chunks_after_rrf', 0)} chunks passed</span>
      </div>
        """
        
    html += "</div>"
    return html

def get_stats_html(total_indexed, token_speed, total_tokens, model_name):
    return f"""
    <div class="stat-row">
      <div class="stat-card">
        <div class="stat-val">{total_indexed}</div>
        <div class="stat-lbl">Total sections</div>
      </div>
      <div class="stat-card">
        <div class="stat-val">{token_speed}</div>
        <div class="stat-lbl">LLM speed (t/s)</div>
      </div>
      <div class="stat-card">
        <div class="stat-val">{total_tokens}</div>
        <div class="stat-lbl">Tokens generated</div>
      </div>
      <div class="stat-card">
        <div class="stat-val" style="font-size:12px;">{model_name}</div>
        <div class="stat-lbl">Model</div>
      </div>
    </div>
    """

def process_query(question):
    if not question.strip():
        yield (
            gr.update(value="Please enter a question."), 
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
            gr.update()
        )
        return

    # Initialization
    active_step = 1
    completed_steps = []
    step_details = {
        1: "Extracting intent...",
        2: "Waiting...",
        3: "Waiting...",
        4: "Waiting..."
    }
    times = {}
    
    # Check if DB is loaded
    if chroma_collection is None or bm25_data is None:
        yield (
            gr.update(value="Error: Database not initialized. Please run indexer.py first."), 
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value="")
        )
        return

    # Yield initial state
    yield (
        gr.update(value=""), # Answer
        gr.update(value=get_pipeline_html(active_step, completed_steps, step_details, times)), # Pipeline
        gr.update(value=""), # Route
        gr.update(value=""), # Structured Query
        gr.update(value=""), # Sources
        gr.update()          # Stats
    )
    
    # -----------------------------------------------------
    # Phase 1: Query Understanding
    # -----------------------------------------------------
    start_time = time.time()
    structured = query_analyzer.analyze(llm, question)
    elapsed = time.time() - start_time
    
    completed_steps.append(1)
    times[1] = f"{elapsed:.1f}s"
    step_details[1] = "Structured intent extracted"
    
    active_step = 2
    step_details[2] = "Determining route..."
    
    yield (
        gr.update(value=""), 
        gr.update(value=get_pipeline_html(active_step, completed_steps, step_details, times)), 
        gr.update(value=""), 
        gr.update(value=f'<div class="struct-query">{json.dumps(structured, indent=2)}</div>'), 
        gr.update(value=""),
        gr.update()
    )
    
    # -----------------------------------------------------
    # Phase 2 & 3: Retrieval Routing & Search
    # -----------------------------------------------------
    start_time = time.time()
    chunks, route_name, route_details = retriever.retrieve(
        structured, chroma_collection, bm25_data, embed_model, question
    )
    elapsed = time.time() - start_time
    
    completed_steps.append(2)
    completed_steps.append(3)
    times[2] = "<0.1s"
    times[3] = f"{elapsed:.1f}s"
    step_details[2] = f"Route {route_details['route_letter']} selected"
    step_details[3] = f"{len(chunks)} chunks found"
    
    active_step = 4
    step_details[4] = "Building context..."
    
    yield (
        gr.update(value=""), 
        gr.update(value=get_pipeline_html(active_step, completed_steps, step_details, times)), 
        gr.update(value=get_route_html(route_name, route_details)), 
        gr.update(), 
        gr.update(value=""),
        gr.update()
    )
    
    # -----------------------------------------------------
    # Phase 4: Context Building & Answer Generation
    # -----------------------------------------------------
    context_string, source_cards_html = context_builder.build_context(chunks)
    
    step_details[4] = "Streaming tokens..."
    
    # Display sources immediately and prepare to stream answer
    yield (
        gr.update(value=""), 
        gr.update(value=get_pipeline_html(active_step, completed_steps, step_details, times)), 
        gr.update(), 
        gr.update(), 
        gr.update(value=source_cards_html),
        gr.update()
    )
    
    answer_so_far = ""
    token_count = 0
    start_time = time.time()
    
    # Stream from LLM
    for token in generator.stream_generator(llm, context_string, question):
        answer_so_far += token
        token_count += 1
        # Using a div wrapper with answer-area class to style it
        styled_answer = f'<div class="answer-area">{answer_so_far.replace(chr(10), "<br>")}<span class="cursor"></span></div>'
        
        yield (
            gr.update(value=styled_answer), 
            gr.update(), 
            gr.update(), 
            gr.update(), 
            gr.update(),
            gr.update()
        )
        
    elapsed = time.time() - start_time
    tps = f"{token_count / elapsed:.1f}" if elapsed > 0 else "0.0"
    completed_steps.append(4)
    times[4] = f"{elapsed:.1f}s"
    step_details[4] = "Done"
    active_step = 5 # Finished
    
    final_text = re.sub(
        r'\[Source: (.*?)\]', 
        r'<a href="#sources-panel" style="color:var(--color-accent); font-weight:500; text-decoration:none;">[Source: \1]</a>', 
        answer_so_far
    )
    final_styled_answer = f'<div class="answer-area">{final_text.replace(chr(10), "<br>")}</div>'
    
    total_indexed = chroma_collection.count() if chroma_collection else 1232
    stats_html = get_stats_html(total_indexed, tps, token_count, "Llama-3.2-3B")
    
    yield (
        gr.update(value=final_styled_answer), 
        gr.update(value=get_pipeline_html(active_step, completed_steps, step_details, times)), 
        gr.update(), 
        gr.update(), 
        gr.update(),
        gr.update(value=stats_html) 
    )

# --- Define Gradio Layout ---
with gr.Blocks() as demo:
    gr.HTML("""
    <div class="header">
        <h1>⚖️ Indian Legal Assistant</h1>
        <p>Retrieval-augmented question answering over BNS · BNSS · BSA 2023</p>
        <div class="badges">
            <span class="badge badge-bns">BNS 2023</span>
            <span class="badge badge-bnss">BNSS 2023</span>
            <span class="badge badge-bsa">BSA 2023</span>
            <span class="badge badge-rag">Hybrid RAG</span>
        </div>
    </div>
    """)
    
    with gr.Row(elem_classes="main"):
        with gr.Column(scale=2, elem_classes="left"):
            with gr.Column(elem_classes="card"):
                gr.HTML('<div class="card-label">Ask a question</div>')
                question_input = gr.Textbox(
                    show_label=False,
                    placeholder="e.g. What is the punishment for murder under BNS 2023?\ne.g. Section 173 BNSS\ne.g. When can police arrest without a warrant?",
                    lines=3,
                    elem_classes="input-row"
                )
                
                with gr.Row():
                    examples = gr.Examples(
                        examples=[
                            "What is a Zero FIR?",
                            "Punishment for murder under BNS?",
                            "When can police arrest without a warrant?",
                            "Is a dying declaration admissible?",
                            "What is the difference between theft and robbery?",
                            "Section 63 BNS"
                        ],
                        inputs=question_input
                    )
                    submit_btn = gr.Button("Ask →", variant="primary", elem_classes="btn-ask")

            with gr.Column(elem_classes="card"):
                gr.HTML('<div class="card-label">Answer</div>')
                answer_output = gr.HTML('<div class="answer-area">Waiting for query...</div>')

            with gr.Accordion("Source sections retrieved", open=True, elem_classes="card", elem_id="sources-panel"):
                sources_output = gr.HTML('<div class="sources">Sources will appear here.</div>')
                
            gr.HTML("""
            <div class="disclaimer">
                <strong>For informational purposes only.</strong> This tool does not constitute legal advice. Consult a qualified lawyer for legal matters.
            </div>
            """)
            
        with gr.Column(scale=1, elem_classes="right"):
            with gr.Column(elem_classes="card"):
                gr.HTML('<div class="card-label">Pipeline status <span class="tooltip">ⓘ<span class="tooltiptext">Real-time progress of the hybrid RAG pipeline</span></span></div>')
                pipeline_output = gr.HTML('<div class="pipeline-steps">Idle</div>')
                
            with gr.Column(elem_classes="card"):
                gr.HTML('<div class="card-label">Retrieval route <span class="tooltip">ⓘ<span class="tooltiptext" style="width:280px;text-align:left;"><b>How this works:</b><br>• <b>Route A:</b> Exact match → Direct database lookup (Fastest)<br>• <b>Route B:</b> Act filter → BM25 + Dense Search within one Act → RRF merge<br>• <b>Route C:</b> Full Search → BM25 + Dense Search across all Acts → RRF merge</span></span></div>')
                route_output = gr.HTML('<div class="route-display" style="opacity: 0.5;">Awaiting query...</div>')
                
            with gr.Column(elem_classes="card"):
                gr.HTML("""<div class="card-label">Structured query <span class="tooltip">ⓘ<span class="tooltiptext">The AI's semantic extraction of your question</span></span></div>""")
                structured_query_output = gr.HTML('<div class="struct-query">{}</div>')
                
            with gr.Column(elem_classes="card"):
                gr.HTML('<div class="card-label">Session stats</div>')
                stats_output = gr.HTML(get_stats_html(1232, "0.0", 0, "Llama-3.2-3B"))
                
    submit_btn.click(
        fn=process_query,
        inputs=[question_input],
        outputs=[answer_output, pipeline_output, route_output, structured_query_output, sources_output, stats_output]
    )

if __name__ == "__main__":
    demo.queue().launch(css=css, theme=gr.themes.Base())
    
    # Cleanly free the LLM memory to prevent the ctypes __del__ TypeError on shutdown
    if 'llm' in locals():
        del llm

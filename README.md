---
title: bns-bnss-bsa-assistant
emoji: ⚖️
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
---

# ⚖️ Indian Legal Assistant (BNS, BNSS, BSA 2023)

A high-performance Retrieval-Augmented Generation (RAG) system designed to answer natural language questions regarding India's new 2023 criminal justice laws:
- **Bharatiya Nyaya Sanhita (BNS) 2023**
- **Bharatiya Nagarik Suraksha Sanhita (BNSS) 2023**
- **Bharatiya Sakshya Adhiniyam (BSA) 2023**

This project leverages a sophisticated hybrid retrieval pipeline and a fine-tuned LLaMA model to provide accurate, comprehensive, and legally grounded answers based strictly on the statutory text.

## 🛠️ Architecture & Features

This system goes beyond basic vector search by implementing a multi-phase, highly constrained pipeline:

1. **Structured Query Analyzer:** Uses grammar-constrained decoding to intelligently parse user intents, extracting precise keywords, determining query types (definitional, scenario-based, exceptions), and handling exact section references deterministically via regex.
2. **Hybrid RAG Routing:** 
   - **Route A (Direct Lookup):** Bypasses semantic search for exact section matches, returning immediate results.
   - **Route B & C (Hybrid Search):** Combines Sparse (BM25) and Dense (`nomic-embed-text-v1.5`) retrieval. Results are mathematically merged using Reciprocal Rank Fusion (RRF).
3. **Parent-Child Chunk Retrieval:** Ensures no legal context is lost. If a granular sub-clause is retrieved, the system automatically fetches and reconstructs the entire parent section before feeding it to the generator.
4. **Optimized Generation:** Runs `GSMS-B/Indian-Legal-Llama-3.2-3B-GGUF` entirely locally via `llama-cpp-python`, utilizing Flash Attention and Q8 KV cache quantization for rapid, memory-efficient token streaming.
5. **Interactive UI:** Built with Gradio, featuring real-time token streaming, a dynamically hyperlinked source citation panel, and transparent retrieval statistics.

## Tech Stack
- **Vector Database**: ChromaDB (Local, persistent, metadata filtering)
- **Sparse Search**: BM25 (`rank-bm25`)
- **Embedding Model**: `nomic-ai/nomic-embed-text-v1.5`
- **Generative Model**: `llama-cpp-python`
- **UI Framework**: Gradio

## Models & Datasets
- **Source chunks dataset**: [GSMS-B/indian-legal-sections-bns-bnss-bsa-2023](https://huggingface.co/datasets/GSMS-B/indian-legal-sections-bns-bnss-bsa-2023)
- **GGUF Fine-Tuned Model**: [GSMS-B/Indian-Legal-Llama-3.2-3B-GGUF](https://huggingface.co/GSMS-B/Indian-Legal-Llama-3.2-3B-GGUF)

## 📦 Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/bns-bnss-bsa-assistant.git
   cd bns-bnss-bsa-assistant
   ```

2. **Install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Build the Index:**
   Before running the app, you must generate the local ChromaDB and BM25 databases.
   ```bash
   python rag/indexer.py
   ```

4. **Run the Assistant:**
   ```bash
   python app.py
   ```
   The model will automatically download from Hugging Face on the first run.

## Disclaimer
**For informational purposes only.** This tool does not constitute legal advice. Always consult a qualified lawyer for legal matters.

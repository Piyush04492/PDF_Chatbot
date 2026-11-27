# 📚 PDF Intelligence & RAG Chatbot

An end-to-end Retrieval-Augmented Generation (RAG) AI assistant that allows users to upload PDF textbooks or research documents and ask questions about their contents with **exact page-level citations** and **strict hallucination reduction**.

---

## 🌟 Key Capabilities & Example Queries

Upload a 100-page textbook and ask:
- 📖 **Explain Chapter 3:** Retrieves chapter introductory sections, outlines the RAG workflow, and synthesizes key concepts.
- 🔍 **What are the key findings?:** Retrieves statistical outcomes, benchmark results, and quantitative comparisons.
- 🔬 **Summarize the methodology:** Extracts data collection pipelines, chunking delimiters, and vector indexing configurations.
- 💡 **Find the definition of a particular concept:** Isolates core definitions (e.g. *Vector Database*, *Hallucination Reduction*).

---

## 🏗️ System Architecture & Workflow

```mermaid
flowchart TD
    A["📄 PDF Upload\n(pypdf Reader)"] --> B["✂️ Recursive Chunking\n(Page-level Metadata + Overlap)"]
    B --> C["🧮 Embedding Generation\n(SentenceTransformers / TF-IDF / Gemini / OpenAI)"]
    C --> D[("🗄️ Vector Database\n(FAISS / NumPy Cosine Engine)")]
    
    Q["❓ User Query"] --> E["🔍 Query Embedding"]
    E --> F["⚡ Semantic Search\n(Cosine Similarity Ranking)"]
    D --> F
    
    F --> G["📋 Top-K Relevant Chunks\n(with Page Numbers & Scores)"]
    G --> H["🛡️ Grounded Prompt Engine\n(Anti-Hallucination Guardrails)"]
    H --> I["🤖 LLM Synthesis\n(Gemini / OpenAI / Offline Synthesizer)"]
    I --> J["💬 Grounded Answer\n+ Document Citations Drawer"]
```

---

## 🧩 Concepts Demonstrated

| Concept | Implementation in this Project |
| :--- | :--- |
| **LLMs** | Multi-provider support: Google Gemini (`gemini-2.5-flash`), OpenAI (`gpt-4o-mini`), and an Offline Extractive Synthesizer. |
| **Prompt Engineering** | Zero-shot grounding templates instructing the model to rely *only* on context, refuse out-of-domain assumptions, and cite sources. |
| **Embeddings** | Dense vectors (`SentenceTransformers`, `Gemini`, `OpenAI`) and sparse-dense TF-IDF semantic vectorizers with unit L2 normalization. |
| **Vector Databases** | **FAISS** (`IndexFlatIP`) and a fast **NumPy Cosine Vector Store** supporting metadata tracking and threshold filtering. |
| **Semantic Search** | Vectorized inner-product cosine similarity ranking retrieving the top-$K$ most contextually relevant chunks. |
| **RAG Pipeline** | End-to-end orchestration connecting text extraction, chunking, indexing, retrieval, and contextual generation. |
| **Hallucination Reduction** | Negative constraints ("I don't know if not in context"), strict score thresholds, and page/chunk citation verification. |

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Installation

```bash
# Clone or navigate to the project directory
cd PDF_Chatbot

# Install dependencies
pip install -r requirements.txt
```

### 2. (Optional) Configure API Keys

Create a `.env` file from `.env.example`:
```bash
# For Google Gemini
GEMINI_API_KEY=your_gemini_api_key

# For OpenAI
OPENAI_API_KEY=your_openai_api_key
```
*Note: If no API key is provided, the application runs seamlessly in **Offline Mode** using the built-in TF-IDF Vectorizer and Grounded Synthesizer.*

### 3. Generate Sample Textbook & Run Tests

```bash
# Generate sample multi-page textbook
python create_sample_pdf.py

# Run comprehensive automated test suite
python test_pipeline.py
```

### 4. Launch the Streamlit Web Application

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

---

## 📁 Repository Structure

```
PDF_Chatbot/
├── app.py                  # Streamlit Chatbot UI with citation viewer & chunk inspector
├── pdf_loader.py           # PDF extraction and page metadata preservation
├── chunking.py             # Recursive text splitter with overlap & citation tracking
├── embeddings.py           # Pluggable embeddings (SentenceTransformers, TF-IDF, Gemini, OpenAI)
├── vector_store.py         # FAISS & NumPy Cosine Vector Database implementations
├── llm_client.py           # LLM clients (Gemini, OpenAI, Offline Extractive Synthesizer)
├── rag_pipeline.py         # Complete grounded RAG pipeline & prompt engineering
├── create_sample_pdf.py    # ReportLab script generating a sample 7-page AI textbook
├── test_pipeline.py        # Automated test suite covering all problem statement queries
├── sample_textbook.pdf     # Generated sample textbook
├── requirements.txt        # Dependency specification
├── .env.example            # Environment variables template
└── README.md               # Documentation
```

---

## 🛡️ Hallucination Reduction Guardrails

1. **Strict Context Enclosure:** Prompts isolate retrieved text inside delimiters `--- CONTEXT START ---` and `--- CONTEXT END ---`.
2. **Mandatory Citations:** Claims must cite `[Doc: <name>, Page: <page>, Chunk: <chunk>]`.
3. **Explicit Refusal:** If similarity scores fall below the minimum threshold or relevant chunks are absent, the system explicitly states:
   > *"No relevant content found in the uploaded documents for your query. Try rephrasing or uploading relevant PDF files."*

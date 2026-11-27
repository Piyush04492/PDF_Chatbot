"""
Streamlit Web Application: PDF RAG Chatbot
Provides interactive PDF upload, chunking, vector indexing, semantic search,
and grounded LLM question-answering with exact document citations.
"""

import os
import streamlit as st
import numpy as np
from io import BytesIO
from typing import Optional, List, Dict, Any

from pdf_loader import PDFLoader, PDFDocument
from chunking import RecursiveTextChunker, TextChunk
from embeddings import (
    BaseEmbeddings,
    TFIDFEmbeddings,
    SentenceTransformerEmbeddings,
    OpenAIEmbeddings,
    GeminiEmbeddings
)
from vector_store import (
    BaseVectorStore,
    InMemoryVectorStore,
    FAISSVectorStore,
    SearchResult
)
from llm_client import BaseLLM, GeminiLLM, OpenAILLM, OfflineExtractiveLLM
from rag_pipeline import RAGPipeline


# Page configuration
st.set_page_config(
    page_title="PDF Intelligence AI | Grounded RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished interface
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        background: linear-gradient(90deg, #1E88E5, #43A047);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-title {
        color: #666;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 12px 16px;
        border-left: 4px solid #1E88E5;
        margin-bottom: 10px;
    }
    .citation-card {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 10px 14px;
        margin-top: 8px;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }
    .citation-header {
        font-weight: 600;
        color: #0f172a;
        margin-bottom: 4px;
        display: flex;
        justify-content: space-between;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 9999px;
        background-color: #e0f2fe;
        color: #0369a1;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "processed_docs" not in st.session_state:
    st.session_state.processed_docs = {}
if "selected_sample" not in st.session_state:
    st.session_state.selected_sample = None


# Sidebar: Configuration
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/books.png", width=64)
    st.title("Settings & Engine")

    st.subheader("1. LLM Provider")
    llm_option = st.selectbox(
        "Choose Model Backend",
        [
            "Offline Grounded Synthesizer (No API key needed)",
            "Google Gemini",
            "OpenAI"
        ],
        index=0,
        help="Select which AI engine generates answers from retrieved context."
    )

    api_key = ""
    llm_model_name = ""

    if llm_option == "Google Gemini":
        default_gemini_key = os.getenv("GEMINI_API_KEY", "")
        api_key = st.text_input(
            "Gemini API Key",
            value=default_gemini_key,
            type="password",
            help="Enter your Google AI Studio API key (starts with AIza...)"
        )
        llm_model_name = st.selectbox(
            "Gemini Model",
            ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
            index=0
        )
    elif llm_option == "OpenAI":
        default_openai_key = os.getenv("OPENAI_API_KEY", "")
        api_key = st.text_input(
            "OpenAI API Key",
            value=default_openai_key,
            type="password",
            help="Enter your OpenAI API key (starts with sk-...)"
        )
        llm_model_name = st.selectbox(
            "OpenAI Model",
            ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
            index=0
        )
    else:
        st.info("💡 Offline mode uses extractive grounded synthesis directly from matched textbook chunks without any network calls or API costs.")

    temperature = st.slider("Temperature (Hallucination Control)", 0.0, 1.0, 0.2, 0.05,
                           help="Lower temperature produces strictly factual, grounded responses.")

    st.markdown("---")
    st.subheader("2. Embeddings & Vector Store")

    embedding_choices = ["TF-IDF Semantic Vectorizer (Built-in, Fast)"]
    try:
        import sentence_transformers
        embedding_choices.append("Sentence Transformers (all-MiniLM-L6-v2)")
    except ImportError:
        pass
    if llm_option == "Google Gemini" and api_key:
        embedding_choices.append("Google Gemini Embeddings (text-embedding-004)")
    if llm_option == "OpenAI" and api_key:
        embedding_choices.append("OpenAI Embeddings (text-embedding-3-small)")

    embedding_type = st.selectbox("Embedding Model", embedding_choices, index=0)

    # Vector store choices
    vdb_choices = ["NumPy Cosine Vector Store (Built-in)"]
    try:
        import faiss
        vdb_choices.insert(0, "FAISS (IndexFlatIP)")
    except ImportError:
        pass

    vector_db_type = st.selectbox("Vector Database", vdb_choices, index=0)

    st.markdown("---")
    st.subheader("3. Chunking & Retrieval Parameters")
    chunk_size = st.slider("Chunk Size (characters)", 300, 1500, 700, 50)
    chunk_overlap = st.slider("Chunk Overlap (characters)", 50, 300, 120, 10)
    top_k = st.slider("Top-K Chunks to Retrieve", 1, 8, 4)
    min_score = st.slider("Minimum Similarity Threshold", 0.0, 0.8, 0.05, 0.05)

    st.markdown("---")
    if st.button("🗑️ Reset Chat & Data"):
        st.session_state.messages = []
        st.session_state.pipeline = None
        st.session_state.processed_docs = {}
        st.session_state.selected_sample = None
        st.rerun()


# Helper to instantiate LLM
def get_llm_instance(provider: str, key: str, model_name: str) -> BaseLLM:
    if provider == "Google Gemini":
        if not key:
            st.error("Please enter your Gemini API Key in the sidebar.")
            st.stop()
        return GeminiLLM(api_key=key, model=model_name)
    elif provider == "OpenAI":
        if not key:
            st.error("Please enter your OpenAI API Key in the sidebar.")
            st.stop()
        return OpenAILLM(api_key=key, model=model_name)
    else:
        return OfflineExtractiveLLM()


# Helper to instantiate Embeddings
def get_embeddings_instance(choice: str, key: str) -> BaseEmbeddings:
    if "Sentence Transformers" in choice:
        return SentenceTransformerEmbeddings()
    elif "Gemini" in choice:
        return GeminiEmbeddings(api_key=key)
    elif "OpenAI" in choice:
        return OpenAIEmbeddings(api_key=key)
    else:
        return TFIDFEmbeddings()


# Helper to instantiate Vector Store
def get_vector_store_instance(choice: str, dim: int) -> BaseVectorStore:
    if "FAISS" in choice:
        try:
            return FAISSVectorStore(dimension=dim)
        except Exception:
            return InMemoryVectorStore(dimension=dim)
    return InMemoryVectorStore(dimension=dim)


# Main Area
st.markdown('<div class="main-title">📚 PDF Intelligence & RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload multi-page textbooks or reports, generate semantic vector embeddings, and ask grounded questions with exact page-level citations.</div>', unsafe_allow_html=True)


# Tabs for features
tab_chat, tab_inspector, tab_architecture = st.tabs([
    "💬 Interactive Chat & Citations",
    "📑 Document & Chunks Inspector",
    "🧠 RAG Architecture & Concepts"
])


with tab_chat:
    # Document Upload Section
    col_upload, col_sample = st.columns([3, 1])

    with col_upload:
        uploaded_files = st.file_uploader(
            "Upload PDF Documents (Supports 100+ page textbooks)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or multiple PDF documents to index into the vector database."
        )

    with col_sample:
        st.markdown("<br>", unsafe_allow_html=True)
        sample_path = os.path.join(os.path.dirname(__file__), "sample_textbook.pdf")
        if os.path.exists(sample_path):
            if st.button("📘 Load Sample Textbook", use_container_width=True):
                st.session_state.selected_sample = sample_path
                st.rerun()

    # Load and ingest documents
    active_docs: List[PDFDocument] = []

    # 1. Check for sample textbook
    if st.session_state.selected_sample and os.path.exists(st.session_state.selected_sample):
        sample_doc = PDFLoader.load_from_path(st.session_state.selected_sample)
        active_docs.append(sample_doc)

    # 2. Check for uploaded files
    if uploaded_files:
        for uf in uploaded_files:
            bytes_data = uf.read()
            doc = PDFLoader.load_from_stream(bytes_data, source_name=uf.name)
            active_docs.append(doc)

    # Initialize or update pipeline if documents exist
    if active_docs:
        # Check if pipeline needs rebuilding
        doc_names = [d.source_name for d in active_docs]
        current_names = list(st.session_state.processed_docs.keys())

        if doc_names != current_names or st.session_state.pipeline is None:
            with st.spinner("Processing PDF, generating chunks, and computing vector embeddings..."):
                emb = get_embeddings_instance(embedding_type, api_key)
                vstore = get_vector_store_instance(vector_db_type, emb.dimension)
                llm = get_llm_instance(llm_option, api_key, llm_model_name)

                pipeline = RAGPipeline(
                    embeddings=emb,
                    vector_store=vstore,
                    llm=llm,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )

                total_chunks = 0
                for d in active_docs:
                    c_count = pipeline.ingest_document(d)
                    total_chunks += c_count
                    st.session_state.processed_docs[d.source_name] = {
                        "pages": d.total_pages,
                        "chunks": c_count,
                        "chars": d.total_chars
                    }

                st.session_state.pipeline = pipeline
                st.success(f"Successfully indexed {len(active_docs)} document(s) with {total_chunks} total chunks into {pipeline.vector_store.name}!")

        # Document Metrics Dashboard
        pipeline = st.session_state.pipeline
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Documents", len(active_docs))
        with m2:
            st.metric("Total Pages", sum(d.total_pages for d in active_docs))
        with m3:
            st.metric("Vector Chunks", pipeline.vector_store.count() if pipeline else 0)
        with m4:
            st.metric("Vector Dimension", f"{pipeline.embeddings.dimension}-d" if pipeline else "N/A")

    else:
        st.info("👆 Upload a PDF file above or click **'Load Sample Textbook'** to start exploring.")

    st.markdown("---")

    # Quick Prompt Chips
    st.markdown("**Suggested Quick Questions (Click to ask):**")
    q_col1, q_col2, q_col3, q_col4 = st.columns(4)

    prompt_to_send = None

    with q_col1:
        if st.button("📖 Explain Chapter 3", use_container_width=True):
            prompt_to_send = "Explain Chapter 3 and its primary concepts."
    with q_col2:
        if st.button("🔍 Key Findings", use_container_width=True):
            prompt_to_send = "What are the key findings presented in the document?"
    with q_col3:
        if st.button("🔬 Methodology", use_container_width=True):
            prompt_to_send = "Summarize the methodology described in the document."
    with q_col4:
        if st.button("💡 Concept Definition", use_container_width=True):
            prompt_to_send = "Find the definition of a particular concept in the document."

    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander(f"📚 View Citations ({len(msg['sources'])} source chunks referenced)"):
                    for src in msg["sources"]:
                        chunk: TextChunk = src.chunk
                        st.markdown(f"""
                        <div class="citation-card">
                            <div class="citation-header">
                                <span>📄 <b>{chunk.source_name}</b> &mdash; Page {chunk.page_number} (Chunk #{chunk.chunk_index})</span>
                                <span class="badge">Similarity: {src.score:.2f}</span>
                            </div>
                            <div style="color: #334155; margin-top: 4px; font-style: italic;">
                                "{chunk.text}"
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

    # Chat Input Box
    user_query = st.chat_input("Ask a question about your uploaded PDF documents...")
    if prompt_to_send:
        user_query = prompt_to_send

    if user_query:
        if not st.session_state.pipeline:
            st.warning("Please upload a PDF document or load the sample textbook first.")
        else:
            # Display user message
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            # Generate RAG response
            with st.chat_message("assistant"):
                with st.spinner("Searching vector database and generating grounded response..."):
                    pipeline: RAGPipeline = st.session_state.pipeline
                    result = pipeline.answer_query(
                        query=user_query,
                        top_k=top_k,
                        score_threshold=min_score,
                        temperature=temperature
                    )

                    st.markdown(result["answer"])

                    if result["sources"]:
                        with st.expander(f"📚 View Citations ({len(result['sources'])} source chunks referenced)"):
                            for src in result["sources"]:
                                chunk: TextChunk = src.chunk
                                st.markdown(f"""
                                <div class="citation-card">
                                    <div class="citation-header">
                                        <span>📄 <b>{chunk.source_name}</b> &mdash; Page {chunk.page_number} (Chunk #{chunk.chunk_index})</span>
                                        <span class="badge">Similarity: {src.score:.2f}</span>
                                    </div>
                                    <div style="color: #334155; margin-top: 4px; font-style: italic;">
                                        "{chunk.text}"
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"]
                    })


with tab_inspector:
    st.subheader("📑 Document Chunks & Vector Inspector")
    if st.session_state.pipeline and st.session_state.pipeline.all_chunks:
        chunks = st.session_state.pipeline.all_chunks
        st.write(f"Showing **{len(chunks)}** indexed chunks across **{len(st.session_state.processed_docs)}** document(s).")

        filter_term = st.text_input("Filter chunks by keyword:", "")
        filtered = [c for c in chunks if filter_term.lower() in c.text.lower()] if filter_term else chunks

        st.caption(f"Displaying {len(filtered)} matching chunks.")
        for c in filtered[:25]:  # show first 25
            with st.container():
                st.markdown(f"""
                <div class="citation-card">
                    <div class="citation-header">
                        <span>📄 <b>{c.source_name}</b> | <b>Page {c.page_number}</b> | Chunk #{c.chunk_index}</span>
                        <span class="badge">{c.char_count} chars | {c.word_count} words</span>
                    </div>
                    <div style="margin-top: 6px; font-size: 0.95rem;">
                        {c.text}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        if len(filtered) > 25:
            st.info(f"+ {len(filtered) - 25} more chunks omitted for brevity.")
    else:
        st.info("No documents indexed yet. Upload a PDF or load the sample textbook to inspect extracted chunks.")


with tab_architecture:
    st.subheader("🧠 RAG Pipeline Architecture & Key Concepts")
    st.markdown("""
    This application demonstrates the complete end-to-end **Retrieval-Augmented Generation (RAG)** pipeline designed to eliminate hallucinations:

    ### 1. Document Extraction & Recursive Chunking
    - **PDF Ingestion**: Extracts text page-by-page using `pypdf`, preserving `page_number` and source file metadata.
    - **Recursive Chunking**: Hierarchically segments text across paragraph breaks (`\\n\\n`), sentence boundaries (`. `, `? `), and punctuation, with configurable chunk overlap (e.g., 120 characters) to prevent loss of context across boundaries.

    ### 2. Semantic Embedding Generation
    - Text chunks are mapped into high-dimensional vector spaces where semantically similar concepts reside close together.
    - Supported backends: **Sentence-Transformers** (`all-MiniLM-L6-v2`), **Google Gemini** (`text-embedding-004`), **OpenAI** (`text-embedding-3-small`), and **TF-IDF Semantic Vectorizer**.

    ### 3. Vector Database Indexing
    - Vectors are indexed using **FAISS** (`IndexFlatIP`) or a vectorized **NumPy Cosine Engine**.
    - Since vectors are L2-normalized:
      $$\\text{Cosine Similarity}(u, v) = \\frac{u \\cdot v}{\\|u\\| \\|v\\|} = u \\cdot v$$

    ### 4. Semantic Search & Top-K Retrieval
    - At query time, the user's question is embedded into the vector space.
    - The vector database ranks all document chunks by cosine similarity and returns the top-$K$ candidate chunks meeting the minimum relevance threshold.

    ### 5. Hallucination Reduction via Grounded Prompt Engineering
    - Retrieved chunks are assembled into a structured context window alongside strict system directives:
      - **Zero outside knowledge speculation**: If context is missing, the system admits lack of information rather than inventing facts.
      - **Mandatory bracketed citations**: `[Doc: filename, Page: X, Chunk: Y]` links each claim back to source proof.
    """)

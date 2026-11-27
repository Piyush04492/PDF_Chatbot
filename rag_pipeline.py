"""
RAG Pipeline Module
Orchestrates Retrieval-Augmented Generation:
1. Document ingestion and chunking
2. Embedding vector computation and storage
3. Semantic retrieval with cosine similarity scoring
4. Anti-hallucination grounded prompt engineering
5. LLM response generation with page-level citation tracking
"""

from typing import List, Dict, Any, Optional, Tuple
import re
import numpy as np
from chunking import TextChunk, RecursiveTextChunker
from pdf_loader import PDFDocument, PDFLoader
from embeddings import BaseEmbeddings, TFIDFEmbeddings
from vector_store import BaseVectorStore, SearchResult, InMemoryVectorStore
from llm_client import BaseLLM, OfflineExtractiveLLM


# Production Anti-Hallucination Grounding Prompt Template
SYSTEM_PROMPT = """You are an accurate, reliable, and grounded AI Research Assistant specializing in analyzing uploaded PDF documents and textbooks.

Your mission is to answer user queries with absolute fidelity to the provided context.

CRITICAL RULES TO PREVENT HALLUCINATIONS:
1. Grounding: Answer strictly using ONLY the information provided in the "CONTEXT" section below. Do not use outside knowledge or speculate.
2. Citations: Every factual statement, claim, finding, or definition must cite its source in brackets using the format: [Doc: <filename>, Page: <page_number>, Chunk: <chunk_index>].
3. Missing Information: If the context does not contain sufficient information to answer the user's question, explicitly state:
   "I cannot find sufficient information in the provided document context to answer this question."
4. Ambiguity / Contradiction: If documents present conflicting details or partial data, describe the discrepancy explicitly and quote the respective sections with citations.
5. Formatting: Use structured markdown headers, bullet points, and bold text for clarity when explaining chapters, summarizing methodologies, or listing findings.
"""

USER_PROMPT_TEMPLATE = """CONTEXT FROM UPLOADED DOCUMENTS:
--- CONTEXT START ---
{context_str}
--- CONTEXT END ---

QUESTION: {question}

Please provide a clear, comprehensive, and thoroughly cited answer grounded entirely in the context above:"""


class RAGPipeline:
    """Complete RAG Pipeline uniting PDF ingestion, embeddings, vector search, and LLM reasoning."""

    def __init__(
        self,
        embeddings: BaseEmbeddings,
        vector_store: BaseVectorStore,
        llm: BaseLLM,
        chunk_size: int = 800,
        chunk_overlap: int = 150
    ):
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.llm = llm
        self.chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.documents: Dict[str, PDFDocument] = {}
        self.all_chunks: List[TextChunk] = []

    def ingest_document(self, doc: PDFDocument) -> int:
        """Process, chunk, embed, and index a PDF document."""
        self.documents[doc.source_name] = doc
        chunks = self.chunker.chunk_document(doc)

        if not chunks:
            return 0

        # Extract text for embeddings
        texts = [c.text for c in chunks]

        # Generate embeddings
        vectors = self.embeddings.embed_documents(texts)

        # Store in Vector Database
        self.vector_store.add_chunks(chunks, vectors)
        self.all_chunks.extend(chunks)

        return len(chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.05,
        filter_source: Optional[str] = None
    ) -> List[SearchResult]:
        """Convert query to embedding and perform semantic similarity search."""
        if self.vector_store.count() == 0:
            return []

        query_vec = self.embeddings.embed_query(query)
        return self.vector_store.search(
            query_vector=query_vec,
            top_k=top_k,
            score_threshold=score_threshold,
            filter_source=filter_source
        )

    def build_context_string(self, search_results: List[SearchResult]) -> str:
        """Format retrieved chunks into a prompt-ready context string with citation tags."""
        if not search_results:
            return "No relevant document chunks found matching the query."

        context_blocks = []
        for res in search_results:
            c = res.chunk
            header = f"Source [Doc: {c.source_name}, Page: {c.page_number}, Chunk: {c.chunk_index}] (Similarity: {res.score:.2f}):"
            context_blocks.append(f"{header}\n{c.text}")

        return "\n\n".join(context_blocks)

    def answer_query(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.05,
        temperature: float = 0.2,
        filter_source: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute full RAG workflow:
        1. Retrieve top-k relevant chunks
        2. Construct grounded prompt with citations
        3. Query LLM
        4. Return response alongside search results and metadata
        """
        results = self.retrieve(query, top_k=top_k, score_threshold=score_threshold, filter_source=filter_source)

        if not results:
            return {
                "answer": "No relevant content found in the uploaded documents for your query. Try rephrasing or uploading relevant PDF files.",
                "sources": [],
                "context_used": "",
                "total_chunks_searched": self.vector_store.count()
            }

        context_str = self.build_context_string(results)
        prompt = USER_PROMPT_TEMPLATE.format(context_str=context_str, question=query)

        response_text = self.llm.generate_response(
            prompt=prompt,
            system_instruction=SYSTEM_PROMPT,
            temperature=temperature
        )

        return {
            "answer": response_text,
            "sources": results,
            "context_used": context_str,
            "total_chunks_searched": self.vector_store.count()
        }

    def clear(self):
        """Reset documents and vector store."""
        self.vector_store.clear()
        self.documents.clear()
        self.all_chunks.clear()

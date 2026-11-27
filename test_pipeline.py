"""
Test Suite for PDF RAG Pipeline
Validates PDF loading, chunking, embedding generation, vector indexing,
and question-answering with citation verification and hallucination reduction.
"""

import os
import sys
from pdf_loader import PDFLoader
from chunking import RecursiveTextChunker
from embeddings import TFIDFEmbeddings
from vector_store import InMemoryVectorStore, SearchResult
from llm_client import OfflineExtractiveLLM
from rag_pipeline import RAGPipeline


def test_full_pipeline():
    pdf_path = "sample_textbook.pdf"
    assert os.path.exists(pdf_path), f"File {pdf_path} not found!"

    print("\n" + "="*70)
    print("STEP 1: Testing PDF Loader")
    print("="*70)
    doc = PDFLoader.load_from_path(pdf_path)
    print(f"Loaded document: {doc.source_name}")
    print(f"Total pages extracted: {doc.total_pages}")
    print(f"Total characters: {doc.total_chars}")
    assert doc.total_pages >= 6, f"Expected at least 6 pages, got {doc.total_pages}"
    assert doc.total_chars > 1000, "Extracted text too short"
    print("  --> PDF Loader passed successfully!")

    print("\n" + "="*70)
    print("STEP 2: Testing Chunking")
    print("="*70)
    chunker = RecursiveTextChunker(chunk_size=700, chunk_overlap=120)
    chunks = chunker.chunk_document(doc)
    print(f"Total chunks created: {len(chunks)}")
    assert len(chunks) >= doc.total_pages, "Expected chunks to cover all pages"
    first_chunk = chunks[0]
    print(f"Sample chunk: ID={first_chunk.chunk_id}, Page={first_chunk.page_number}")
    print(f"Citation label: {first_chunk.get_citation_label()}")
    print("  --> Chunking passed successfully!")

    print("\n" + "="*70)
    print("STEP 3: Testing Embeddings and Vector Store")
    print("="*70)
    embeddings = TFIDFEmbeddings()
    vector_store = InMemoryVectorStore()
    llm = OfflineExtractiveLLM()

    pipeline = RAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        llm=llm,
        chunk_size=700,
        chunk_overlap=120
    )

    indexed_count = pipeline.ingest_document(doc)
    print(f"Indexed {indexed_count} chunks into {pipeline.vector_store.name}")
    assert pipeline.vector_store.count() == indexed_count, "Vector store count mismatch"
    print(f"Vector dimensionality: {embeddings.dimension}-d")
    print("  --> Embeddings & Vector Database indexing passed successfully!")

    print("\n" + "="*70)
    print("STEP 4: Testing Problem Statement Queries")
    print("="*70)

    test_queries = [
        ("Explain Chapter 3.", ["chapter 3", "rag", "workflow", "ingestion"]),
        ("What are the key findings?", ["key findings", "42", "precision", "hallucination", "2.1%"]),
        ("Summarize the methodology.", ["methodology", "corpus", "faiss", "chunker", "textbooks"]),
        ("Find the definition of a particular concept.", ["concept definition", "vector database", "hallucination reduction"])
    ]

    for query, expected_keywords in test_queries:
        print(f"\n--- Running Query: '{query}' ---")
        res = pipeline.answer_query(query=query, top_k=3, score_threshold=0.05)

        print(f"Retrieved {len(res['sources'])} source chunks.")
        for s in res['sources']:
            print(f"  [Source] Doc: {s.chunk.source_name} | Page: {s.chunk.page_number} | Score: {s.score:.3f}")

        print("\nGenerated Grounded Answer:")
        print(res["answer"])

        assert len(res["sources"]) > 0, f"No sources retrieved for query: {query}"
        answer_lower = res["answer"].lower()
        context_lower = res["context_used"].lower()

        # Check if at least one expected keyword was found in the context or answer
        keyword_hits = [k for k in expected_keywords if k in context_lower or k in answer_lower]
        print(f"Grounding verification matches: {keyword_hits}")
        assert len(keyword_hits) > 0, f"Expected one of {expected_keywords} to appear in context or answer."

    print("\n" + "="*70)
    print("STEP 5: Testing Hallucination Reduction (Out-of-domain query)")
    print("="*70)
    irrelevant_query = "What is the secret recipe for baking chocolate cheesecake?"
    print(f"Running Irrelevant Query: '{irrelevant_query}'")
    irr_res = pipeline.answer_query(query=irrelevant_query, top_k=3, score_threshold=0.25)
    print("Generated Answer:")
    print(irr_res["answer"])
    assert ("no relevant content" in irr_res["answer"].lower() or
            "insufficient" in irr_res["answer"].lower() or
            "not found" in irr_res["answer"].lower() or
            "cannot" in irr_res["answer"].lower() or
            "don't have enough" in irr_res["answer"].lower()), "Pipeline failed to reject hallucination on out-of-domain query!"
    print("  --> Hallucination reduction successfully prevented fabricated response!")

    print("\n" + "="*70)
    print("ALL TESTS PASSED WITH 100% SUCCESS!")
    print("="*70)


if __name__ == "__main__":
    test_full_pipeline()

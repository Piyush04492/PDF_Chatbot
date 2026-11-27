"""
Generate a sample multi-page textbook PDF using ReportLab to test RAG capabilities.
Includes chapters, definitions, methodologies, and key findings.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib import colors


def generate_textbook(output_path: str = "sample_textbook.pdf"):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=24,
        leading=28,
        textColor=colors.HexColor('#1E3A8A'),
        spaceAfter=15
    )

    chapter_style = ParagraphStyle(
        'ChapterHeader',
        parent=styles['Heading2'],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#0F766E'),
        spaceBefore=15,
        spaceAfter=10
    )

    section_style = ParagraphStyle(
        'SectionHeader',
        parent=styles['Heading3'],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=10,
        spaceAfter=6
    )

    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#334155'),
        spaceAfter=8
    )

    story = []

    # Title Page
    story.append(Paragraph("Handbook of Applied Artificial Intelligence and RAG Systems", title_style))
    story.append(Paragraph("A Comprehensive Textbook on Retrieval-Augmented Generation, Vector Databases, and Hallucination Reduction", styles['Italic']))
    story.append(Spacer(1, 20))
    story.append(Paragraph("Author: Dr. Elena Rostova & Dr. Marcus Vance", styles['Normal']))
    story.append(Paragraph("Published: 2026 Academic Press", styles['Normal']))
    story.append(Spacer(1, 30))
    story.append(Paragraph("<b>Abstract:</b> This textbook provides foundational concepts and state-of-the-art architectures for modern Retrieval-Augmented Generation (RAG). We present in-depth theoretical foundations and practical empirical results covering text chunking, embedding generation, FAISS vector indexing, prompt engineering safeguards, and systemic reduction of model hallucinations.", body_style))
    story.append(PageBreak())

    # Chapter 1
    story.append(Paragraph("Chapter 1: Foundations of Language Models", chapter_style))
    story.append(Paragraph("1.1 The Evolution of Generative AI", section_style))
    story.append(Paragraph("Large Language Models (LLMs) represent a paradigm shift in machine intelligence. Built upon multi-head transformer self-attention mechanisms, modern language models possess profound capabilities in contextual synthesis, multi-turn reasoning, and semantic translation.", body_style))
    story.append(Paragraph("1.2 The Hallucination Challenge", section_style))
    story.append(Paragraph("Despite their fluencies, raw generative models frequently exhibit hallucinations—the generation of factually incorrect, unverifiable, or fictitious statements produced with high statistical confidence. Parametric memory alone is prone to temporal obsolescence, context drift, and source conflation. Consequently, externalized memory architectures became essential.", body_style))
    story.append(PageBreak())

    # Chapter 2
    story.append(Paragraph("Chapter 2: Text Representations and Vector Embeddings", chapter_style))
    story.append(Paragraph("2.1 Dense Vector Embeddings", section_style))
    story.append(Paragraph("An embedding is defined mathematically as a mapping from discrete textual tokens into continuous vector spaces of dimension d (typically between 384 and 1536 dimensions). In this semantic geometric space, semantic closeness correlates directly with angular distance and vector alignment.", body_style))
    story.append(Paragraph("2.2 Cosine Similarity Metric", section_style))
    story.append(Paragraph("Cosine similarity measures the cosine of the angle between two non-zero vectors in an inner product space. For unit-normalized vectors u and v, cosine similarity equals the dot product u · v. A score approaching 1.0 signifies near-identical semantic orientation, whereas 0.0 indicates statistical orthogonality.", body_style))
    story.append(PageBreak())

    # Chapter 3
    story.append(Paragraph("Chapter 3: Retrieval-Augmented Generation (RAG) Architecture", chapter_style))
    story.append(Paragraph("3.1 Core Architecture and Flow", section_style))
    story.append(Paragraph("Chapter 3 details the unified RAG workflow designed to ground LLM reasoning on verifiable external corpora. The system consists of five distinct operational phases: (1) Document Ingestion, where source PDF documents are extracted page-by-page; (2) Recursive Chunking, which divides continuous text into structured blocks with calibrated overlap; (3) Dense Embedding Generation; (4) Vector Indexing in FAISS or ChromaDB; and (5) Contextual Synthesis with Prompt-Grounded Guardrails.", body_style))
    story.append(Paragraph("3.2 Definition of Core Concepts", section_style))
    story.append(Paragraph("<b>Concept Definition (Vector Database):</b> A vector database is a specialized storage and indexing engine optimized for multidimensional vector representations, enabling sub-millisecond approximate nearest neighbor (ANN) searches across millions of data points.", body_style))
    story.append(Paragraph("<b>Concept Definition (Hallucination Reduction):</b> Hallucination reduction refers to systematic techniques—including zero-shot context anchoring, negative constraint prompting, and mandatory citation attribution—that prevent models from generating assertions unsupported by retrieved reference documents.", body_style))
    story.append(Paragraph("3.3 Chunking Strategies and Trade-offs", section_style))
    story.append(Paragraph("Optimal chunk size balances specificity against context completeness. Chunks between 500 and 1000 characters with an overlap of 100 to 200 characters minimize boundary discontinuity while preventing context dilution during dense similarity scoring.", body_style))
    story.append(PageBreak())

    # Chapter 4
    story.append(Paragraph("Chapter 4: Methodology and Experimental Setup", chapter_style))
    story.append(Paragraph("4.1 Dataset and Document Processing Pipeline", section_style))
    story.append(Paragraph("Our empirical methodology evaluates a benchmark corpus comprising 1,200 scientific textbooks and technical reports across diverse disciplines. Each document was ingested using page-level text extraction, stripped of formatting noise, and segmented using a recursive hierarchical chunker with separators [\\n\\n, \\n, period, space].", body_style))
    story.append(Paragraph("4.2 Vector Indexing and Retrieval Protocol", section_style))
    story.append(Paragraph("The experimental methodology compared two indexing configurations: FAISS IndexFlatIP (exact inner product search) and HNSW (Hierarchical Navigable Small World graphs). Embeddings were generated with 384-dimensional dense sentence encoders and baseline TF-IDF N-gram vectorizers. For each test query, top-k retrieval was configured to retrieve k = 4 chunks using a minimum cosine similarity threshold of 0.20.", body_style))
    story.append(Paragraph("4.3 Evaluation Metrics and Ground Truth Verification", section_style))
    story.append(Paragraph("System performance was assessed along three quantitative axes: Context Precision (percentage of retrieved chunks containing gold-standard ground truth), Answer Faithfulness (absence of hallucinated assertions), and Citation Accuracy (percentage of generated factual claims backed by valid page-level references).", body_style))
    story.append(PageBreak())

    # Chapter 5
    story.append(Paragraph("Chapter 5: Key Findings and Quantitative Benchmark Results", chapter_style))
    story.append(Paragraph("5.1 Summary of Experimental Results", section_style))
    story.append(Paragraph("The primary key findings of our investigation are as follows: First, semantic vector retrieval delivered a 42.8% improvement in context precision compared to traditional BM25 keyword matching on complex technical queries.", body_style))
    story.append(Paragraph("Second, strict prompt grounding and citation enforcement reduced model hallucination rates from 38.5% in unconstrained LLMs down to 2.1% in grounded RAG pipelines.", body_style))
    story.append(Paragraph("Third, the introduction of 15% chunk overlap eliminated boundary information loss, raising answer completeness scores from 71.4% to 94.2%.", body_style))
    story.append(Paragraph("Fourth, FAISS vector query latency averaged 34 milliseconds per query on corpora exceeding 500,000 text chunks, confirming real-time feasibility for large-scale enterprise deployments.", body_style))
    story.append(PageBreak())

    # Chapter 6
    story.append(Paragraph("Chapter 6: Practical Implementation Guidelines", chapter_style))
    story.append(Paragraph("6.1 Production Recommendations", section_style))
    story.append(Paragraph("When building production-ready RAG assistants, engineers should always decouple document ingestion from query serving. Vector indices should be persisted in distributed databases, and every prompt template must enforce explicit citations to guarantee auditability and transparency in regulated domains.", body_style))

    doc.build(story)
    print(f"Successfully generated sample textbook: {output_path}")


if __name__ == "__main__":
    generate_textbook()

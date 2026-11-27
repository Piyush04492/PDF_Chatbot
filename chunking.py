"""
Chunking Module
Implements Recursive Text Splitting with metadata retention (Page number, Source, Chunk ID).
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import re
from pdf_loader import PDFDocument, PDFPage


@dataclass
class TextChunk:
    """Represents a text chunk with rich metadata for retrieval and citation."""
    chunk_id: str
    source_name: str
    page_number: int
    text: str
    chunk_index: int
    char_count: int = 0
    word_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.char_count = len(self.text)
        self.word_count = len(self.text.split())

    def get_citation_label(self) -> str:
        """Returns a formatted citation string for display."""
        return f"[{self.source_name} | Page {self.page_number} | Chunk #{self.chunk_index}]"


class RecursiveTextChunker:
    """
    Splits text recursively by separators (\n\n, \n, sentence endings, spaces)
    while maintaining overlap to preserve context continuity.
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: Optional[List[str]] = None
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or self.DEFAULT_SEPARATORS

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursive split using hierarchical separators."""
        final_chunks: List[str] = []

        # Find the first separator present in the text
        separator = separators[-1]
        new_separators: List[str] = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = ""
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        # Split text by chosen separator
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        # Merge pieces into chunks up to chunk_size
        good_splits: List[str] = []
        for s in splits:
            if separator and s:
                good_splits.append(s + separator)
            elif s:
                good_splits.append(s)

        merged_chunks: List[str] = []
        current_chunk = ""

        for piece in good_splits:
            if len(piece) > self.chunk_size:
                # If a single piece is too large, recurse with finer separators
                if new_separators:
                    sub_pieces = self._split_text(piece, new_separators)
                    for sub in sub_pieces:
                        if len(current_chunk) + len(sub) <= self.chunk_size:
                            current_chunk += sub
                        else:
                            if current_chunk.strip():
                                merged_chunks.append(current_chunk.strip())
                            current_chunk = sub
                else:
                    # Hard cut if no more separators exist
                    if current_chunk.strip():
                        merged_chunks.append(current_chunk.strip())
                    current_chunk = piece[:self.chunk_size]
            elif len(current_chunk) + len(piece) <= self.chunk_size:
                current_chunk += piece
            else:
                if current_chunk.strip():
                    merged_chunks.append(current_chunk.strip())
                # Add overlap from the end of current_chunk if possible
                overlap_text = current_chunk[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current_chunk = overlap_text + piece

        if current_chunk.strip():
            merged_chunks.append(current_chunk.strip())

        return merged_chunks

    def chunk_page(self, page: PDFPage) -> List[TextChunk]:
        """Chunk a single PDF page into multiple TextChunks, preserving page metadata."""
        clean_text = re.sub(r'[ \t]+', ' ', page.text).strip()
        if not clean_text:
            return []

        raw_chunks = self._split_text(clean_text, self.separators)
        chunks: List[TextChunk] = []

        for idx, chunk_str in enumerate(raw_chunks):
            chunk_str = chunk_str.strip()
            if not chunk_str or len(chunk_str) < 15:  # skip trivial whitespace or single numbers
                continue

            chunk_id = f"{page.source_name}::p{page.page_number}::c{idx+1}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    source_name=page.source_name,
                    page_number=page.page_number,
                    text=chunk_str,
                    chunk_index=idx + 1,
                    metadata=page.metadata
                )
            )

        return chunks

    def chunk_document(self, doc: PDFDocument) -> List[TextChunk]:
        """Chunk an entire PDFDocument across all pages."""
        all_chunks: List[TextChunk] = []
        global_index = 1
        for page in doc.pages:
            page_chunks = self.chunk_page(page)
            for c in page_chunks:
                c.metadata["global_chunk_index"] = global_index
                global_index += 1
                all_chunks.append(c)
        return all_chunks

    def chunk_documents(self, docs: List[PDFDocument]) -> List[TextChunk]:
        """Chunk multiple PDF documents into a combined list of TextChunks."""
        all_chunks: List[TextChunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

"""
PDF Loader Module
Extracts text and page-level metadata from PDF files using pypdf.
"""

from dataclasses import dataclass, field
from io import BytesIO
from typing import List, Dict, Any, Union, BinaryIO
import os
import pypdf


@dataclass
class PDFPage:
    """Represents a single page extracted from a PDF document."""
    page_number: int  # 1-indexed
    source_name: str
    text: str
    char_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.char_count = len(self.text)


@dataclass
class PDFDocument:
    """Represents a loaded PDF document containing multiple pages."""
    source_name: str
    pages: List[PDFPage]
    total_pages: int
    total_chars: int = 0
    pdf_info: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.total_chars = sum(page.char_count for page in self.pages)


class PDFLoader:
    """Extracts text content and metadata page-by-page from PDF files."""

    @staticmethod
    def load_from_path(file_path: str) -> PDFDocument:
        """Load and extract pages from a file path on disk."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        source_name = os.path.basename(file_path)
        with open(file_path, "rb") as f:
            return PDFLoader.load_from_stream(f, source_name)

    @staticmethod
    def load_from_stream(stream: Union[BinaryIO, bytes, BytesIO], source_name: str = "uploaded_doc.pdf") -> PDFDocument:
        """Load and extract pages from an in-memory stream (e.g. Streamlit UploadedFile)."""
        if isinstance(stream, bytes):
            stream = BytesIO(stream)

        reader = pypdf.PdfReader(stream)
        total_pages = len(reader.pages)

        # Extract document metadata if available
        pdf_info = {}
        if reader.metadata:
            for key, val in reader.metadata.items():
                clean_key = key.lstrip("/").lower()
                pdf_info[clean_key] = str(val) if val else ""

        pages: List[PDFPage] = []
        for idx, page in enumerate(reader.pages):
            page_num = idx + 1
            try:
                page_text = page.extract_text() or ""
            except Exception as e:
                page_text = f"[Text extraction warning: {str(e)}]"

            # Clean up null characters or irregular spacing while preserving paragraphs
            clean_text = page_text.replace("\x00", " ").strip()

            pages.append(
                PDFPage(
                    page_number=page_num,
                    source_name=source_name,
                    text=clean_text,
                    metadata={"doc_title": pdf_info.get("title", source_name)}
                )
            )

        return PDFDocument(
            source_name=source_name,
            pages=pages,
            total_pages=total_pages,
            pdf_info=pdf_info
        )

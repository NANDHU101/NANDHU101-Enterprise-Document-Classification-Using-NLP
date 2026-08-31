"""
Multi-Format Enterprise Document Parser
Supports extracting text from:
- PDF (.pdf) via PyMuPDF (fitz)
- Word Documents (.docx) via python-docx
- Plain Text (.txt) via UTF-8 / multi-encoding fallbacks

Includes robust error handling for:
- Corrupted documents
- Empty or zero-byte files
- Unsupported extensions
- Scanned (image-only) PDFs with actionable OCR guidance
- File size guardrails (max 25MB)
"""

import io
import os
import sys
from pathlib import Path
from typing import Union, Tuple, Optional

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import setup_logger

logger = setup_logger("DocumentParser")

# Maximum supported file upload size in bytes (25MB)
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class DocumentParserError(Exception):
    """Custom exception class for document parsing failures."""
    pass


class DocumentParser:
    """
    Production-grade document parser supporting PDF, DOCX, and TXT.
    """

    def __init__(self, max_size_bytes: int = MAX_FILE_SIZE_BYTES):
        self.max_size_bytes = max_size_bytes

    def validate_file(self, file_source: Union[str, Path, io.BytesIO, bytes], filename: str) -> None:
        """Validate file size and extension."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise DocumentParserError(
                f"Unsupported file format '{ext}'. Supported formats: PDF (.pdf), DOCX (.docx), TXT (.txt)."
            )

        # Size check
        size = 0
        if isinstance(file_source, (str, Path)):
            path = Path(file_source)
            if not path.exists():
                raise DocumentParserError(f"File not found: {path}")
            size = path.stat().st_size
        elif isinstance(file_source, io.BytesIO):
            size = file_source.getbuffer().nbytes
        elif isinstance(file_source, bytes):
            size = len(file_source)

        if size == 0:
            raise DocumentParserError("The uploaded document appears to be empty (0 bytes).")

        if size > self.max_size_bytes:
            raise DocumentParserError(
                f"File size ({size / (1024*1024):.1f} MB) exceeds maximum allowed limit ({self.max_size_bytes / (1024*1024):.1f} MB)."
            )

    def extract_from_pdf(self, file_source: Union[str, Path, io.BytesIO, bytes]) -> str:
        """Extract text from PDF using PyMuPDF (pymupdf / fitz)."""
        try:
            import pymupdf as fitz
        except ImportError:
            try:
                import fitz
            except ImportError:
                raise DocumentParserError("PyMuPDF (pymupdf) is not installed. Please install pymupdf.")

        try:
            if isinstance(file_source, (str, Path)):
                doc = fitz.open(str(file_source))
            elif isinstance(file_source, io.BytesIO):
                file_source.seek(0)
                doc = fitz.open(stream=file_source.read(), filetype="pdf")
            elif isinstance(file_source, bytes):
                doc = fitz.open(stream=file_source, filetype="pdf")
            else:
                raise DocumentParserError("Invalid file input type for PDF.")

            extracted_pages = []
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_text = page.get_text("text")
                if page_text:
                    extracted_pages.append(page_text.strip())

            doc.close()
            full_text = "\n\n".join(extracted_pages).strip()

            if not full_text:
                raise DocumentParserError(
                    "Unable to extract readable text from this PDF. "
                    "This document appears to be a scanned image-only PDF. "
                    "In an enterprise production deployment, an OCR engine (such as Tesseract OCR or AWS Textract) "
                    "would be required to extract text from scanned images."
                )

            return full_text

        except DocumentParserError:
            raise
        except Exception as e:
            logger.error(f"Error parsing PDF: {str(e)}")
            raise DocumentParserError(f"Corrupted or unreadable PDF document: {str(e)}")

    def extract_from_docx(self, file_source: Union[str, Path, io.BytesIO, bytes]) -> str:
        """Extract text from Word DOCX using python-docx."""
        try:
            import docx
        except ImportError:
            raise DocumentParserError("python-docx is not installed. Please install python-docx.")

        try:
            if isinstance(file_source, (str, Path)):
                doc = docx.Document(str(file_source))
            elif isinstance(file_source, io.BytesIO):
                file_source.seek(0)
                doc = docx.Document(file_source)
            elif isinstance(file_source, bytes):
                doc = docx.Document(io.BytesIO(file_source))
            else:
                raise DocumentParserError("Invalid file input type for DOCX.")

            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

            # Also extract from tables if any
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        paragraphs.append(row_text)

            full_text = "\n\n".join(paragraphs).strip()
            if not full_text:
                raise DocumentParserError("The uploaded DOCX document contains no readable text.")

            return full_text

        except DocumentParserError:
            raise
        except Exception as e:
            logger.error(f"Error parsing DOCX: {str(e)}")
            raise DocumentParserError(f"Corrupted or invalid DOCX document: {str(e)}")

    def extract_from_txt(self, file_source: Union[str, Path, io.BytesIO, bytes]) -> str:
        """Extract text from TXT with robust multi-encoding fallback."""
        try:
            if isinstance(file_source, (str, Path)):
                raw_bytes = Path(file_source).read_bytes()
            elif isinstance(file_source, io.BytesIO):
                file_source.seek(0)
                raw_bytes = file_source.read()
            elif isinstance(file_source, bytes):
                raw_bytes = file_source
            else:
                raise DocumentParserError("Invalid file input type for TXT.")

            # Try common encodings
            encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "ascii"]
            text = None
            for enc in encodings:
                try:
                    text = raw_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue

            if text is None:
                text = raw_bytes.decode("utf-8", errors="replace")

            full_text = text.strip()
            if not full_text:
                raise DocumentParserError("The uploaded TXT document is empty.")

            return full_text

        except DocumentParserError:
            raise
        except Exception as e:
            logger.error(f"Error parsing TXT: {str(e)}")
            raise DocumentParserError(f"Error reading TXT document: {str(e)}")

    def parse(self, file_source: Union[str, Path, io.BytesIO, bytes], filename: str) -> str:
        """
        Universal entry point to parse any supported document.
        Validates size and format, then extracts text cleanly.
        """
        self.validate_file(file_source, filename)
        ext = Path(filename).suffix.lower()

        if ext == ".pdf":
            return self.extract_from_pdf(file_source)
        elif ext == ".docx":
            return self.extract_from_docx(file_source)
        elif ext == ".txt":
            return self.extract_from_txt(file_source)
        else:
            raise DocumentParserError(f"Unsupported file format: {ext}")


# Singleton parser instance
parser = DocumentParser()


def parse_document(file_source: Union[str, Path, io.BytesIO, bytes], filename: str) -> str:
    """Convenience function to parse a document."""
    return parser.parse(file_source, filename)

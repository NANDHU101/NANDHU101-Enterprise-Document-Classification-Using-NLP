"""
Unit Tests for Multi-Format Document Parser
"""

import io
import unittest
from pathlib import Path
from src.document_parser import DocumentParser, DocumentParserError, parse_document
from src.utils import SAMPLE_DOCS_DIR


class TestDocumentParser(unittest.TestCase):

    def setUp(self):
        self.parser = DocumentParser()

    def test_txt_parsing(self):
        """Test parsing valid TXT document."""
        sample_txt = SAMPLE_DOCS_DIR / "sample_invoice.txt"
        if sample_txt.exists():
            text = parse_document(sample_txt, sample_txt.name)
            self.assertIsInstance(text, str)
            self.assertIn("INVOICE", text)

    def test_pdf_parsing(self):
        """Test parsing valid PDF document."""
        sample_pdf = SAMPLE_DOCS_DIR / "sample_invoice.pdf"
        if sample_pdf.exists():
            text = parse_document(sample_pdf, sample_pdf.name)
            self.assertIsInstance(text, str)
            self.assertIn("INVOICE", text.upper())

    def test_docx_parsing(self):
        """Test parsing valid DOCX document."""
        sample_docx = SAMPLE_DOCS_DIR / "sample_invoice.docx"
        if sample_docx.exists():
            text = parse_document(sample_docx, sample_docx.name)
            self.assertIsInstance(text, str)
            self.assertIn("INVOICE", text.upper())

    def test_unsupported_format_error(self):
        """Test that unsupported file extensions raise DocumentParserError."""
        fake_bytes = b"fake binary content"
        with self.assertRaises(DocumentParserError) as ctx:
            self.parser.parse(fake_bytes, "malicious_script.exe")
        self.assertIn("Unsupported file format", str(ctx.exception))

    def test_empty_file_error(self):
        """Test that zero-byte files raise DocumentParserError."""
        empty_bytes = b""
        with self.assertRaises(DocumentParserError) as ctx:
            self.parser.parse(empty_bytes, "empty_doc.txt")
        self.assertIn("empty", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()

"""
Unit Tests for NLP Preprocessing Pipeline
"""

import unittest
from src.preprocessing import DocumentPreprocessor, preprocess_text


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        self.preprocessor = DocumentPreprocessor()

    def test_null_and_empty_input(self):
        """Ensure empty and None inputs return empty string without error."""
        self.assertEqual(preprocess_text(None), "")
        self.assertEqual(preprocess_text(""), "")
        self.assertEqual(preprocess_text("   \n\t  "), "")

    def test_lowercasing_and_whitespace(self):
        """Test lowercase transformation and whitespace normalization."""
        raw = "   INVOICE    FOR    PAYMENT\n\nDUE   "
        cleaned = self.preprocessor.clean_text(raw)
        self.assertIn("invoice", cleaned)
        self.assertNotIn("INVOICE", cleaned)
        self.assertNotIn("\n", cleaned)

    def test_business_symbol_normalization(self):
        """Test that dollar signs and percentages are translated to normalized words."""
        raw = "Total amount is $500 with 10% tax"
        cleaned = self.preprocessor.clean_text(raw)
        self.assertIn("dollar", cleaned)
        self.assertIn("percent", cleaned)

    def test_stopwords_removal(self):
        """Test that non-informative English stop words are filtered out."""
        raw = "This is a contract between the company and the provider"
        processed = preprocess_text(raw)
        tokens = processed.split()
        self.assertNotIn("is", tokens)
        self.assertNotIn("the", tokens)
        self.assertIn("contract", tokens)
        self.assertIn("company", tokens)
        self.assertIn("provider", tokens)

    def test_full_pipeline_token_retention(self):
        """Test that enterprise keywords are retained in output."""
        raw = "INVOICE NUMBER: INV-2024-9988 Subtotal: $1,250.00 Due Date: November 30"
        processed = preprocess_text(raw)
        self.assertIn("invoice", processed)
        self.assertIn("number", processed)
        self.assertIn("subtotal", processed)


if __name__ == "__main__":
    unittest.main()

"""
Unit Tests for Document Prediction Pipeline
"""

import unittest
from pathlib import Path
from src.predict import DocumentClassifier, predict_document
from src.utils import SAMPLE_DOCS_DIR, BEST_MODEL_PATH


class TestPredictionPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not BEST_MODEL_PATH.exists():
            from src.train import train_and_evaluate_models
            train_and_evaluate_models()
        cls.classifier = DocumentClassifier()

    def test_predict_invoice_sample(self):
        """Test classifying sample invoice."""
        sample_pdf = SAMPLE_DOCS_DIR / "sample_invoice.pdf"
        if sample_pdf.exists():
            res = self.classifier.predict(sample_pdf, sample_pdf.name)
            self.assertEqual(res["predicted_category"], "invoice")
            self.assertGreaterEqual(res["confidence_score"], 0.5)
            self.assertIsInstance(res["top_keywords"], list)
            self.assertGreater(len(res["top_keywords"]), 0)

    def test_predict_resume_text(self):
        """Test classifying raw resume text."""
        resume_text = """
        JOHN DOE - LEAD SOFTWARE ENGINEER
        Email: john@example.com | Phone: 555-0199
        SUMMARY: Senior Python and Machine Learning Developer with 8 years experience in PyTorch and AWS.
        EDUCATION: Master of Science in Computer Science, Stanford University.
        EXPERIENCE: Lead ML Architect designing distributed microservices.
        """
        res = self.classifier.predict(resume_text, "resume.txt")
        self.assertEqual(res["predicted_category"], "resume")
        self.assertGreaterEqual(res["confidence_score"], 0.7)

    def test_predict_contract_text(self):
        """Test classifying contract text."""
        contract_text = """
        MASTER SERVICES AGREEMENT
        This Agreement is entered into between Party A and Party B.
        SECTION 1: SCOPE OF SERVICES.
        SECTION 2: CONFIDENTIALITY AND NON-DISCLOSURE.
        SECTION 3: GOVERNING LAW AND DISPUTE RESOLUTION.
        IN WITNESS WHEREOF, both parties have executed this Agreement.
        """
        res = self.classifier.predict(contract_text, "agreement.txt")
        self.assertEqual(res["predicted_category"], "contract")
        self.assertGreaterEqual(res["confidence_score"], 0.7)


if __name__ == "__main__":
    unittest.main()

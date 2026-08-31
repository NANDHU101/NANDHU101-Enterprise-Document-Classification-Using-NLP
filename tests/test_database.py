"""
Unit Tests for SQLite Prediction History Database Module
"""

import unittest
from pathlib import Path
import tempfile
import os

from src.database import (
    init_db,
    insert_prediction,
    get_prediction_history,
    delete_history,
    get_prediction_stats
)


class TestDatabaseModule(unittest.TestCase):

    def setUp(self):
        # Create temporary database file for testing isolation
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_db_path = Path(self.temp_dir.name) / "test_predictions.db"
        init_db(self.test_db_path)

    def tearDown(self):
        import gc
        gc.collect()
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_insert_and_retrieve_prediction(self):
        """Test inserting a record and retrieving it from history."""
        rec_id = insert_prediction(
            filename="test_contract.pdf",
            predicted_category="Contract",
            confidence=0.965,
            top_keywords="agreement, parties, section, confidentiality",
            db_path=self.test_db_path
        )
        self.assertGreater(rec_id, 0)

        df = get_prediction_history(limit=10, db_path=self.test_db_path)
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertEqual(row["filename"], "test_contract.pdf")
        self.assertEqual(row["predicted_category"], "Contract")
        self.assertAlmostEqual(row["confidence"], 0.965, places=3)

    def test_prediction_statistics(self):
        """Test computing aggregate statistics."""
        insert_prediction("doc1.pdf", "Invoice", 0.90, db_path=self.test_db_path)
        insert_prediction("doc2.pdf", "Invoice", 0.80, db_path=self.test_db_path)
        insert_prediction("doc3.pdf", "Resume", 0.70, db_path=self.test_db_path)

        stats = get_prediction_stats(db_path=self.test_db_path)
        self.assertEqual(stats["total_predictions"], 3)
        self.assertAlmostEqual(stats["average_confidence"], 0.80, places=2)
        self.assertEqual(stats["category_counts"]["Invoice"], 2)
        self.assertEqual(stats["category_counts"]["Resume"], 1)

    def test_delete_history(self):
        """Test clearing database history."""
        insert_prediction("doc1.pdf", "Invoice", 0.90, db_path=self.test_db_path)
        deleted = delete_history(db_path=self.test_db_path)
        self.assertEqual(deleted, 1)

        df = get_prediction_history(limit=10, db_path=self.test_db_path)
        self.assertEqual(len(df), 0)


if __name__ == "__main__":
    unittest.main()

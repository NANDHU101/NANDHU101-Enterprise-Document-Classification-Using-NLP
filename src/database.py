"""
SQLite Database Module for Prediction History & Audit Logging
Database path: database/predictions.db

Schema:
- id: INTEGER PRIMARY KEY AUTOINCREMENT
- filename: TEXT
- predicted_category: TEXT
- confidence: REAL
- top_keywords: TEXT
- timestamp: TEXT
"""

import sys
import sqlite3
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
import pandas as pd

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import DB_PATH, DATABASE_DIR, setup_logger

logger = setup_logger("Database")


def get_db_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Create and return a SQLite database connection with row factory."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize the SQLite predictions table if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                confidence REAL NOT NULL,
                top_keywords TEXT,
                timestamp TEXT NOT NULL
            )
        """)
        conn.commit()
    finally:
        conn.close()
    logger.info(f"Database initialized at: {db_path}")


def insert_prediction(
    filename: str,
    predicted_category: str,
    confidence: float,
    top_keywords: str = "",
    timestamp: Optional[str] = None,
    db_path: Path = DB_PATH
) -> int:
    """
    Insert a newly processed document prediction into the audit log.
    Returns the inserted record ID.
    """
    init_db(db_path)
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO predictions (filename, predicted_category, confidence, top_keywords, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (filename, predicted_category, float(confidence), top_keywords, timestamp))
        conn.commit()
        record_id = cursor.lastrowid
    finally:
        conn.close()

    logger.info(f"Logged prediction [ID: {record_id}] -> {filename} as {predicted_category} ({confidence*100:.1f}%)")
    return record_id


def get_prediction_history(limit: int = 100, db_path: Path = DB_PATH) -> pd.DataFrame:
    """
    Retrieve prediction history as a pandas DataFrame, sorted newest first.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        query = "SELECT id, filename, predicted_category, confidence, top_keywords, timestamp FROM predictions ORDER BY id DESC LIMIT ?"
        df = pd.read_sql_query(query, conn, params=(limit,))
    finally:
        conn.close()
    return df


def delete_history(db_path: Path = DB_PATH) -> int:
    """
    Clear all prediction records from the database.
    Returns the number of deleted rows.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM predictions")
        conn.commit()
        deleted = cursor.rowcount
    finally:
        conn.close()
    logger.info(f"Cleared prediction history ({deleted} records deleted).")
    return deleted


def get_prediction_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Compute aggregate prediction counts and average confidence from database history.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*), AVG(confidence) FROM predictions")
        row = cursor.fetchone()
        total_count = row[0] if row else 0
        avg_conf = row[1] if row and row[1] is not None else 0.0

        cursor.execute("SELECT predicted_category, COUNT(*) as count FROM predictions GROUP BY predicted_category")
        cat_counts = {r["predicted_category"]: r["count"] for r in cursor.fetchall()}
    finally:
        conn.close()

    return {
        "total_predictions": total_count,
        "average_confidence": round(float(avg_conf), 4),
        "category_counts": cat_counts
    }


if __name__ == "__main__":
    init_db()
    insert_prediction("sample_invoice.pdf", "Invoice", 0.985, "invoice, vendor, subtotal, tax")
    df = get_prediction_history()
    print("Database History Sample:")
    print(df)

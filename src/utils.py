"""
Project Configuration, Path Helpers, Constants, and Logging Utilities
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Any

# ==============================================================================
# Cross-Platform Project Paths
# ==============================================================================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASET_CSV_PATH = DATA_DIR / "dataset.csv"

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"

SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_documents"
DATABASE_DIR = PROJECT_ROOT / "database"
DB_PATH = DATABASE_DIR / "predictions.db"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"

DOCS_DIR = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# ==============================================================================
# Enterprise Categories & Display Mappings
# ==============================================================================
CATEGORIES: List[str] = [
    "invoice",
    "purchase_order",
    "contract",
    "resume",
    "financial_report",
    "legal_document",
    "company_policy",
    "business_report",
]

CATEGORY_DISPLAY_NAMES: Dict[str, str] = {
    "invoice": "Invoice",
    "purchase_order": "Purchase Order",
    "contract": "Contract",
    "resume": "Resume / CV",
    "financial_report": "Financial Report",
    "legal_document": "Legal Document",
    "company_policy": "Company Policy",
    "business_report": "Business Report",
}

CATEGORY_COLORS: Dict[str, str] = {
    "invoice": "#3B82F6",         # Blue
    "purchase_order": "#06B6D4",  # Cyan
    "contract": "#8B5CF6",        # Purple
    "resume": "#10B981",          # Emerald
    "financial_report": "#F59E0B",# Amber
    "legal_document": "#EC4899",  # Pink
    "company_policy": "#6366F1",  # Indigo
    "business_report": "#14B8A6", # Teal
}

# ==============================================================================
# Utility Functions
# ==============================================================================
def ensure_directories() -> None:
    """Ensure all required project directories exist."""
    dirs = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        SAMPLE_DOCS_DIR,
        DATABASE_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
        DOCS_DIR,
        NOTEBOOKS_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        
    for cat in CATEGORIES:
        (RAW_DATA_DIR / cat).mkdir(parents=True, exist_ok=True)


def setup_logger(name: str = "EnterpriseDocAI") -> logging.Logger:
    """Configure a standard console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def save_json(data: Any, filepath: Path) -> None:
    """Save dictionary/data to a JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def load_json(filepath: Path) -> Any:
    """Load JSON file if exists, else return None."""
    if not filepath.exists():
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

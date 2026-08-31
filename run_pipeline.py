"""
Enterprise Document Classification — Master Pipeline Runner
Executes the full automated ML lifecycle:
1. Directory Structure Initialization
2. Synthetic Dataset Generation (4,000 documents + test samples)
3. NLP Preprocessing & Normalization
4. Multi-Model Training & Automated Best Model Selection
5. Model Evaluation, Visualizations & Metrics Generation
6. Database Initialization
"""

import sys
import time
from pathlib import Path

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import ensure_directories, setup_logger
from src.generate_dataset import generate_dataset
from src.train import train_and_evaluate_models
from src.evaluate import run_evaluation
from src.database import init_db

logger = setup_logger("MasterPipeline")


def run_full_pipeline(docs_per_category: int = 500) -> None:
    """Execute complete end-to-end enterprise NLP pipeline."""
    start_time = time.time()
    logger.info("================================================================================")
    logger.info("  🚀 STARTING ENTERPRISE DOCUMENT CLASSIFICATION END-TO-END PIPELINE")
    logger.info("================================================================================")

    # 1. Directory Structure
    logger.info("\n[STEP 1/5] Initializing Directory Hierarchy & Database...")
    ensure_directories()
    init_db()

    # 2. Dataset Generation
    logger.info(f"\n[STEP 2/5] Generating Synthetic Corpus ({docs_per_category} docs/cat * 8 classes)...")
    generate_dataset(docs_per_category=docs_per_category, random_seed=42)

    # 3. Model Training & Selection
    logger.info("\n[STEP 3/5] Training Candidate Models (Naive Bayes, Logistic Regression, SVM)...")
    train_metadata = train_and_evaluate_models(random_seed=42)

    # 4. Evaluation & Plotting
    logger.info("\n[STEP 4/5] Evaluating Champion Model & Generating Visual Reports...")
    eval_results = run_evaluation()

    # 5. Summary
    elapsed = time.time() - start_time
    logger.info("\n================================================================================")
    logger.info(f"  ✅ PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f}s")
    logger.info(f"  🏆 Champion Model      : {train_metadata['best_model_name']}")
    logger.info(f"  📊 Test Accuracy       : {eval_results['accuracy'] * 100:.2f}%")
    logger.info(f"  📈 Test Weighted F1    : {eval_results['weighted_f1'] * 100:.2f}%")
    logger.info("================================================================================")
    logger.info("To launch the interactive web application, run:")
    logger.info("   streamlit run app.py")
    logger.info("================================================================================")


if __name__ == "__main__":
    run_full_pipeline()

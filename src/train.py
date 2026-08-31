"""
Model Training & Automatic Model Selection Pipeline
Trains and compares:
1. Multinomial Naive Bayes
2. Logistic Regression (L2 regularized)
3. Support Vector Machine (LinearSVC with CalibratedClassifierCV for true probability output)

Features:
- Stratified 70% Train / 15% Validation / 15% Test split
- TF-IDF Feature Extraction with sublinear TF and unigram + bigram n-grams
- Calculates precision, recall, accuracy, macro-F1, and weighted-F1
- Automatically selects champion model based on validation weighted F1-score
- Serializes best_model.pkl, tfidf_vectorizer.pkl, label_encoder.pkl, and model_metrics.json
"""

import sys
import time
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import joblib

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

from src.utils import (
    DATASET_CSV_PATH,
    MODELS_DIR,
    BEST_MODEL_PATH,
    VECTORIZER_PATH,
    LABEL_ENCODER_PATH,
    METRICS_JSON_PATH,
    PROCESSED_DATA_DIR,
    ensure_directories,
    setup_logger,
    save_json
)
from src.preprocessing import preprocess_text

logger = setup_logger("TrainPipeline")


def load_and_preprocess_data(dataset_path: Path = DATASET_CSV_PATH) -> pd.DataFrame:
    """
    Load dataset CSV and ensure clean preprocessed text is available.
    Caches the preprocessed dataframe into data/processed/ for rapid re-training.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Please run 'python src/generate_dataset.py' first."
        )

    processed_cache = PROCESSED_DATA_DIR / "cleaned_dataset.csv"
    if processed_cache.exists():
        logger.info(f"Loading preprocessed dataset cache from: {processed_cache}")
        df = pd.read_csv(processed_cache)
        # Ensure no nulls
        df["cleaned_text"] = df["cleaned_text"].fillna("")
        return df

    logger.info(f"Loading raw dataset from {dataset_path} and running NLP preprocessing...")
    df = pd.read_csv(dataset_path)
    df["text"] = df["text"].fillna("")

    # Apply preprocessing pipeline
    t0 = time.time()
    df["cleaned_text"] = df["text"].apply(preprocess_text)
    logger.info(f"Preprocessing completed in {time.time() - t0:.2f}s.")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_cache, index=False, encoding="utf-8")
    return df


def build_tfidf_vectorizer(
    max_features: int = 15000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95
) -> TfidfVectorizer:
    """
    Build optimized TF-IDF Vectorizer for enterprise document text.
    Uses sublinear term frequency scaling (1 + log(tf)) to prevent large documents
    from dominating feature weights.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
        norm="l2"
    )


def train_and_evaluate_models(random_seed: int = 42) -> Dict[str, Any]:
    """
    Full training and model selection pipeline.
    """
    ensure_directories()
    df = load_and_preprocess_data()

    logger.info(f"Total dataset size: {len(df)} documents across {df['category'].nunique()} categories.")

    # Encode target labels
    label_encoder = LabelEncoder()
    y_all = np.array(label_encoder.fit_transform(df["category"]))
    X_text = np.array(df["cleaned_text"].tolist(), dtype=object)

    # Stratified Split: 70% Train, 15% Validation, 15% Test
    X_train_text, X_temp_text, y_train, y_temp = train_test_split(
        X_text, y_all,
        test_size=0.30,
        random_state=random_seed,
        stratify=y_all
    )

    X_val_text, X_test_text, y_val, y_test = train_test_split(
        X_temp_text, y_temp,
        test_size=0.50,
        random_state=random_seed,
        stratify=y_temp
    )

    logger.info(f"Stratified split sizes -> Train: {len(X_train_text)} (70%), Val: {len(X_val_text)} (15%), Test: {len(X_test_text)} (15%)")

    # Fit TF-IDF Vectorizer on training set only
    logger.info("Fitting TF-IDF Vectorizer...")
    vectorizer = build_tfidf_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_val_tfidf = vectorizer.transform(X_val_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    logger.info(f"TF-IDF Vocabulary size: {len(vectorizer.vocabulary_)} features.")

    # Define Candidate Models
    candidate_models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(
            C=5.0,
            max_iter=1000,
            solver="lbfgs",
            random_state=random_seed
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, random_state=random_seed),
            cv=3
        )
    }

    results = {}
    best_model_name = None
    best_val_f1 = -1.0
    trained_models = {}

    for name, model in candidate_models.items():
        logger.info(f"Training candidate model: {name}...")
        t_start = time.time()
        model.fit(X_train_tfidf, y_train)
        train_time = time.time() - t_start

        # Validate
        y_val_pred = model.predict(X_val_tfidf)
        val_acc = accuracy_score(y_val, y_val_pred)
        val_prec, val_rec, val_f1, _ = precision_recall_fscore_support(
            y_val, y_val_pred, average="weighted", zero_division=0
        )
        _, _, val_macro_f1, _ = precision_recall_fscore_support(
            y_val, y_val_pred, average="macro", zero_division=0
        )

        # Test
        y_test_pred = model.predict(X_test_tfidf)
        test_acc = accuracy_score(y_test, y_test_pred)
        test_prec, test_rec, test_f1, _ = precision_recall_fscore_support(
            y_test, y_test_pred, average="weighted", zero_division=0
        )

        results[name] = {
            "validation": {
                "accuracy": round(float(val_acc), 4),
                "precision": round(float(val_prec), 4),
                "recall": round(float(val_rec), 4),
                "f1_weighted": round(float(val_f1), 4),
                "f1_macro": round(float(val_macro_f1), 4),
            },
            "test": {
                "accuracy": round(float(test_acc), 4),
                "precision": round(float(test_prec), 4),
                "recall": round(float(test_rec), 4),
                "f1_weighted": round(float(test_f1), 4),
            },
            "training_time_sec": round(train_time, 3),
        }
        trained_models[name] = model

        logger.info(f"[{name}] Val Acc: {val_acc:.4f}, Val Weighted-F1: {val_f1:.4f} (Trained in {train_time:.3f}s)")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_name = name

    logger.info(f"Champion Model Selected: '{best_model_name}' with Validation F1 = {best_val_f1:.4f}")

    champion_model = trained_models[best_model_name]

    # Save artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_model, BEST_MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)

    # Save metadata summary
    metadata = {
        "best_model_name": best_model_name,
        "best_val_f1": round(float(best_val_f1), 4),
        "categories": list(label_encoder.classes_),
        "num_classes": len(label_encoder.classes_),
        "total_documents": len(df),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "split_counts": {
            "train": len(X_train_text),
            "val": len(X_val_text),
            "test": len(X_test_text)
        },
        "model_comparison": results
    }
    save_json(metadata, METRICS_JSON_PATH)

    logger.info(f"Saved best model to: {BEST_MODEL_PATH}")
    logger.info(f"Saved vectorizer to: {VECTORIZER_PATH}")
    logger.info(f"Saved label encoder to: {LABEL_ENCODER_PATH}")
    logger.info(f"Saved model metrics to: {METRICS_JSON_PATH}")

    # Also save test partition for evaluate.py
    test_data = pd.DataFrame({
        "text": X_test_text,
        "category": label_encoder.inverse_transform(y_test)
    })
    test_data.to_csv(PROCESSED_DATA_DIR / "test_split.csv", index=False)

    return metadata


if __name__ == "__main__":
    train_and_evaluate_models()

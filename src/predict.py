"""
End-to-End Inference and Explainability Engine
Performs:
1. Multi-format Document Text Extraction (PDF, DOCX, TXT)
2. NLP Preprocessing and Normalization
3. TF-IDF Transformation
4. Category Prediction using Champion Model
5. Calibrated Confidence Scoring
6. Model Explainability: Extracting Top Contributing Keywords/Features for the Predicted Class
"""

import sys
from pathlib import Path
from typing import Union, Dict, Any, List, Tuple
import numpy as np
import joblib

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    BEST_MODEL_PATH,
    VECTORIZER_PATH,
    LABEL_ENCODER_PATH,
    CATEGORY_DISPLAY_NAMES,
    setup_logger
)
from src.preprocessing import preprocess_text
from src.document_parser import parse_document

logger = setup_logger("PredictEngine")


class DocumentClassifier:
    """
    Inference and Explainability engine for Enterprise Documents.
    """

    def __init__(
        self,
        model_path: Path = BEST_MODEL_PATH,
        vectorizer_path: Path = VECTORIZER_PATH,
        label_encoder_path: Path = LABEL_ENCODER_PATH
    ):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.label_encoder_path = label_encoder_path
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load serialized model, vectorizer, and label encoder from disk."""
        if not self.model_path.exists() or not self.vectorizer_path.exists() or not self.label_encoder_path.exists():
            raise FileNotFoundError(
                f"Missing model files. Ensure {self.model_path} and dependencies exist by running 'python src/train.py'."
            )

        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)
        self.label_encoder = joblib.load(self.label_encoder_path)
        logger.info("Loaded classifier model, TF-IDF vectorizer, and label encoder successfully.")

    def explain_prediction(
        self,
        tfidf_vector,
        predicted_class_idx: int,
        top_k: int = 7
    ) -> List[Tuple[str, float]]:
        """
        Explain the prediction by extracting top influential keywords/features.
        
        Calculates contribution score = (TF-IDF value) * (Model weight for predicted class).
        Supports:
        - CalibratedClassifierCV (inspects base estimators' coef_)
        - LogisticRegression (coef_)
        - MultinomialNB (feature_log_prob_)
        """
        feature_names = self.vectorizer.get_feature_names_out()
        tfidf_array = tfidf_vector.toarray()[0]
        nonzero_indices = np.where(tfidf_array > 0)[0]

        if len(nonzero_indices) == 0:
            return []

        # Determine feature weights from the underlying model
        feature_importance_scores = np.zeros(len(feature_names))

        try:
            # Case 1: CalibratedClassifierCV wrapping LinearSVC / LogisticRegression
            if hasattr(self.model, "calibrated_classifiers_"):
                coef_list = []
                for calibrated_clf in self.model.calibrated_classifiers_:
                    base_est = getattr(calibrated_clf, "estimator", None) or getattr(calibrated_clf, "base_estimator", None)
                    if hasattr(base_est, "coef_"):
                        coef_list.append(base_est.coef_[predicted_class_idx])
                if coef_list:
                    avg_coef = np.mean(coef_list, axis=0)
                    feature_importance_scores = tfidf_array * avg_coef
                else:
                    # Fallback to TF-IDF magnitude
                    feature_importance_scores = tfidf_array

            # Case 2: Logistic Regression / LinearSVC directly
            elif hasattr(self.model, "coef_"):
                coef = self.model.coef_[predicted_class_idx]
                feature_importance_scores = tfidf_array * coef

            # Case 3: Multinomial Naive Bayes
            elif hasattr(self.model, "feature_log_prob_"):
                # Use class log prob relative to mean log prob across all classes
                log_prob = self.model.feature_log_prob_[predicted_class_idx]
                mean_log_prob = np.mean(self.model.feature_log_prob_, axis=0)
                feature_importance_scores = tfidf_array * (log_prob - mean_log_prob)

            else:
                # Fallback to pure TF-IDF weight in document
                feature_importance_scores = tfidf_array

        except Exception as e:
            logger.warning(f"Could not compute precise model coefficients for explainability ({e}). Falling back to TF-IDF weights.")
            feature_importance_scores = tfidf_array

        # Get top K features with highest positive contribution
        top_indices = nonzero_indices[np.argsort(feature_importance_scores[nonzero_indices])[::-1]][:top_k]

        top_features = [
            (str(feature_names[idx]), round(float(feature_importance_scores[idx]), 4))
            for idx in top_indices if feature_importance_scores[idx] > 0
        ]

        # If all scores are non-positive, sort by raw TF-IDF
        if not top_features:
            top_indices = nonzero_indices[np.argsort(tfidf_array[nonzero_indices])[::-1]][:top_k]
            top_features = [
                (str(feature_names[idx]), round(float(tfidf_array[idx]), 4))
                for idx in top_indices
            ]

        return top_features

    def predict(
        self,
        document_input: Union[str, Path, bytes],
        filename: str = "document.txt",
        top_k_keywords: int = 7
    ) -> Dict[str, Any]:
        """
        Run end-to-end classification on a document file or raw text.
        
        Returns:
            Dict containing:
            - filename: str
            - raw_text_preview: str (first 300 chars)
            - cleaned_text: str
            - predicted_category: str (internal slug)
            - display_category: str (human readable)
            - confidence_score: float (0.0 to 1.0)
            - confidence_percent: str (e.g. '95.4%')
            - class_probabilities: Dict[str, float]
            - top_keywords: List[Tuple[str, float]]
        """
        # Step 1: Extract text
        if isinstance(document_input, (str, Path)) and Path(str(document_input)).exists():
            extracted_text = parse_document(document_input, filename)
        elif isinstance(document_input, bytes):
            extracted_text = parse_document(document_input, filename)
        elif isinstance(document_input, str):
            extracted_text = document_input.strip()
        else:
            raise ValueError("Invalid document input provided.")

        if not extracted_text:
            raise ValueError("Extracted document text is empty. Cannot classify empty content.")

        # Step 2: Preprocess text
        cleaned_text = preprocess_text(extracted_text)
        if not cleaned_text:
            cleaned_text = extracted_text.lower()

        # Step 3: TF-IDF vectorization
        tfidf_vec = self.vectorizer.transform([cleaned_text])

        # Step 4: Model Prediction & Probability
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(tfidf_vec)[0]
            predicted_class_idx = int(np.argmax(probs))
            confidence = float(probs[predicted_class_idx])
            all_probs = {
                self.label_encoder.classes_[i]: round(float(probs[i]), 4)
                for i in range(len(self.label_encoder.classes_))
            }
        else:
            predicted_class_idx = int(self.model.predict(tfidf_vec)[0])
            confidence = 1.0
            all_probs = {self.label_encoder.classes_[predicted_class_idx]: 1.0}

        predicted_category = self.label_encoder.classes_[predicted_class_idx]
        display_category = CATEGORY_DISPLAY_NAMES.get(predicted_category, predicted_category.replace('_', ' ').title())

        # Step 5: Extract Model Explainability Keywords
        top_keywords = self.explain_prediction(tfidf_vec, predicted_class_idx, top_k=top_k_keywords)

        return {
            "filename": filename,
            "raw_text_preview": (extracted_text[:400] + "...") if len(extracted_text) > 400 else extracted_text,
            "full_text": extracted_text,
            "cleaned_text": cleaned_text,
            "predicted_category": predicted_category,
            "display_category": display_category,
            "confidence_score": round(confidence, 4),
            "confidence_percent": f"{confidence * 100:.1f}%",
            "class_probabilities": all_probs,
            "top_keywords": top_keywords,
        }


# Singleton classifier helper
_classifier_instance = None


def get_classifier() -> DocumentClassifier:
    """Singleton accessor for DocumentClassifier."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = DocumentClassifier()
    return _classifier_instance


def predict_document(file_source: Union[str, Path, bytes], filename: str) -> Dict[str, Any]:
    """Convenience helper to classify a document."""
    clf = get_classifier()
    return clf.predict(file_source, filename)


if __name__ == "__main__":
    from src.utils import SAMPLE_DOCS_DIR
    sample_pdf = SAMPLE_DOCS_DIR / "sample_invoice.pdf"
    if sample_pdf.exists():
        print(f"Testing prediction on {sample_pdf.name}...")
        result = predict_document(sample_pdf, sample_pdf.name)
        print(f"Predicted Category: {result['display_category']}")
        print(f"Confidence:         {result['confidence_percent']}")
        print(f"Top Keywords:       {[kw for kw, score in result['top_keywords']]}")

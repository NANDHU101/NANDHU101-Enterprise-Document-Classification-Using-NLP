"""
Model Evaluation & Performance Reporting
Generates:
- Comprehensive classification report (precision, recall, f1-score, support per class)
- Confusion Matrix visualization saved to outputs/figures/confusion_matrix.png
- Model performance comparison chart saved to outputs/figures/model_comparison.png
- Class distribution visual saved to outputs/figures/class_distribution.png
- Detailed evaluation report saved to outputs/reports/classification_report.txt and evaluation_results.json
"""

import sys
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')  # Headless backend for reliable server/script rendering
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support
)

from src.utils import (
    BEST_MODEL_PATH,
    VECTORIZER_PATH,
    LABEL_ENCODER_PATH,
    METRICS_JSON_PATH,
    DATASET_CSV_PATH,
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    CATEGORY_DISPLAY_NAMES,
    ensure_directories,
    setup_logger,
    save_json,
    load_json
)
from src.preprocessing import preprocess_text

logger = setup_logger("Evaluator")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    output_path: Path,
    title: str = "Enterprise Document Classification — Confusion Matrix"
) -> None:
    """Plot and save high-resolution confusion matrix heatmap."""
    plt.figure(figsize=(10, 8), dpi=300)
    sns.set_theme(style="white")

    # Format display names
    display_labels = [CATEGORY_DISPLAY_NAMES.get(c, c.replace('_', ' ').title()) for c in class_names]

    ax = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        cbar_kws={'label': 'Number of Documents'},
        linewidths=0.5,
        linecolor="#E5E7EB"
    )

    plt.title(title, fontsize=14, fontweight="bold", pad=16)
    plt.xlabel("Predicted Category", fontsize=11, fontweight="semibold", labelpad=10)
    plt.ylabel("Ground Truth Category", fontsize=11, fontweight="semibold", labelpad=10)
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix chart saved to: {output_path}")


def plot_model_comparison(metrics_data: Dict[str, Any], output_path: Path) -> None:
    """Plot accuracy and F1 score comparison bar chart."""
    models_comp = metrics_data.get("model_comparison", {})
    if not models_comp:
        return

    model_names = list(models_comp.keys())
    accuracies = [models_comp[m]["test"]["accuracy"] * 100 for m in model_names]
    f1_scores = [models_comp[m]["test"]["f1_weighted"] * 100 for m in model_names]

    x = np.arange(len(model_names))
    width = 0.35

    plt.figure(figsize=(9, 5.5), dpi=300)
    sns.set_theme(style="whitegrid")

    plt.bar(x - width/2, accuracies, width, label="Test Accuracy (%)", color="#3B82F6", alpha=0.9)
    plt.bar(x + width/2, f1_scores, width, label="Test Weighted F1 (%)", color="#10B981", alpha=0.9)

    plt.ylabel("Score (%)", fontsize=11, fontweight="semibold")
    plt.title("NLP Model Benchmark Comparison (Test Set)", fontsize=13, fontweight="bold", pad=14)
    plt.xticks(x, model_names, fontsize=11, fontweight="medium")
    plt.ylim([0, 105])
    plt.legend(loc="lower right", frameon=True)

    for i in range(len(model_names)):
        plt.text(x[i] - width/2, accuracies[i] + 1.2, f"{accuracies[i]:.1f}%", ha='center', fontsize=9, fontweight="bold")
        plt.text(x[i] + width/2, f1_scores[i] + 1.2, f"{f1_scores[i]:.1f}%", ha='center', fontsize=9, fontweight="bold")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Model comparison chart saved to: {output_path}")


def plot_class_distribution(dataset_path: Path, output_path: Path) -> None:
    """Plot dataset class distribution bar chart."""
    if not dataset_path.exists():
        return
    df = pd.read_csv(dataset_path)
    counts = df["category"].value_counts()
    display_names = [CATEGORY_DISPLAY_NAMES.get(c, c) for c in counts.index]

    plt.figure(figsize=(10, 5), dpi=300)
    sns.set_theme(style="whitegrid")
    colors = ["#3B82F6", "#06B6D4", "#8B5CF6", "#10B981", "#F59E0B", "#EC4899", "#6366F1", "#14B8A6"]
    
    bars = plt.bar(display_names, counts.values, color=colors[:len(counts)], alpha=0.9, edgecolor="#374151", linewidth=0.5)
    plt.title("Dataset Distribution by Enterprise Document Category", fontsize=13, fontweight="bold", pad=14)
    plt.ylabel("Number of Documents", fontsize=11, fontweight="semibold")
    plt.xticks(rotation=30, ha="right", fontsize=10)
    plt.ylim([0, max(counts.values) * 1.15])

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + (max(counts.values)*0.02), f"{int(yval)}", ha='center', va='bottom', fontsize=9, fontweight="bold")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Class distribution chart saved to: {output_path}")


def run_evaluation() -> Dict[str, Any]:
    """
    Run evaluation on the champion model using the dedicated test split.
    """
    ensure_directories()

    if not BEST_MODEL_PATH.exists() or not VECTORIZER_PATH.exists() or not LABEL_ENCODER_PATH.exists():
        raise FileNotFoundError(
            "Trained model artifacts missing. Please run 'python src/train.py' first."
        )

    logger.info("Loading saved model artifacts for rigorous evaluation...")
    model = joblib.load(BEST_MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)

    # Load test split
    test_split_path = PROCESSED_DATA_DIR / "test_split.csv"
    if not test_split_path.exists():
        raise FileNotFoundError("Test split not found. Please re-run 'python src/train.py'.")

    test_df = pd.read_csv(test_split_path)
    X_test_text = test_df["text"].fillna("").values
    y_test_labels = test_df["category"].values
    y_test = label_encoder.transform(y_test_labels)

    # Vectorize and predict
    X_test_tfidf = vectorizer.transform(X_test_text)
    y_pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)

    class_names = list(label_encoder.classes_)
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    # Print summary to console
    logger.info("================ EVALUATION SUMMARY (TEST SET) ================")
    logger.info(f"Test Accuracy     : {acc*100:.2f}%")
    logger.info(f"Test Precision    : {prec*100:.2f}%")
    logger.info(f"Test Recall       : {rec*100:.2f}%")
    logger.info(f"Test Weighted F1  : {f1*100:.2f}%")
    logger.info(f"Test Macro F1     : {macro_f1*100:.2f}%")
    logger.info("================================================================")
    print("\nDetailed Classification Report:\n")
    print(report_text)

    # Save visual figures
    plot_confusion_matrix(cm, class_names, FIGURES_DIR / "confusion_matrix.png")
    plot_class_distribution(DATASET_CSV_PATH, FIGURES_DIR / "class_distribution.png")

    metrics_meta = load_json(METRICS_JSON_PATH) or {}
    plot_model_comparison(metrics_meta, FIGURES_DIR / "model_comparison.png")

    # Save text report
    report_file = REPORTS_DIR / "classification_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("ENTERPRISE DOCUMENT CLASSIFICATION — TEST EVALUATION REPORT\n")
        f.write("="*70 + "\n\n")
        f.write(f"Overall Test Accuracy: {acc*100:.2f}%\n")
        f.write(f"Overall Weighted F1:   {f1*100:.2f}%\n")
        f.write(f"Overall Macro F1:      {macro_f1*100:.2f}%\n\n")
        f.write("Class-Wise Breakdown:\n")
        f.write(report_text)
    logger.info(f"Classification report saved to: {report_file}")

    # Save structured JSON
    eval_json_data = {
        "accuracy": round(float(acc), 4),
        "weighted_precision": round(float(prec), 4),
        "weighted_recall": round(float(rec), 4),
        "weighted_f1": round(float(f1), 4),
        "macro_f1": round(float(macro_f1), 4),
        "confusion_matrix": cm.tolist(),
        "classes": class_names,
        "classification_report": report_dict
    }
    save_json(eval_json_data, REPORTS_DIR / "evaluation_results.json")
    logger.info(f"Structured evaluation JSON saved to: {REPORTS_DIR / 'evaluation_results.json'}")

    return eval_json_data


if __name__ == "__main__":
    run_evaluation()

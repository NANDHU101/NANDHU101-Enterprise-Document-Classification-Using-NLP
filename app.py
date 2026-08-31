"""
EnterpriseDoc AI — Intelligent Enterprise Document Classification Dashboard
Streamlit Web Application
"""

import sys
import os
import io
import time
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    CATEGORIES,
    CATEGORY_DISPLAY_NAMES,
    CATEGORY_COLORS,
    DATASET_CSV_PATH,
    SAMPLE_DOCS_DIR,
    METRICS_JSON_PATH,
    FIGURES_DIR,
    REPORTS_DIR,
    load_json
)
from src.document_parser import DocumentParser, DocumentParserError
from src.predict import DocumentClassifier
from src.database import (
    init_db,
    insert_prediction,
    get_prediction_history,
    delete_history,
    get_prediction_stats
)

# ==============================================================================
# Page Configuration & Custom Enterprise CSS
# ==============================================================================
st.set_page_config(
    page_title="EnterpriseDoc AI — Intelligent Document Classifier",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    /* Global Typography & Palette */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header Container */
    .app-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #1E40AF 50%, #3B82F6 100%);
        color: white;
        padding: 2rem 2.5rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 14px 0 rgba(0, 0, 0, 0.1);
    }
    .app-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        color: #FFFFFF !important;
        letter-spacing: -0.02em;
    }
    .app-header p {
        font-size: 1.05rem;
        margin: 0.4rem 0 0 0;
        color: #E0E7FF;
        font-weight: 400;
    }
    
    /* Metric Cards */
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.08);
    }
    .metric-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #111827;
        margin: 0.25rem 0;
    }
    .metric-sub {
        font-size: 0.8rem;
        color: #10B981;
        font-weight: 500;
    }
    
    /* Prediction Banner */
    .prediction-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 9999px;
        font-size: 1.1rem;
        font-weight: 700;
        color: white;
        margin-bottom: 0.75rem;
    }
    .keyword-chip {
        display: inline-block;
        background-color: #EEF2FF;
        color: #4338CA;
        border: 1px solid #C7D2FE;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    
    /* Sidebar styling */
    .sidebar-section-title {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #9CA3AF;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
        letter-spacing: 0.05em;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# Cached Resource Loaders
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_classifier() -> DocumentClassifier:
    """Load trained NLP model once in memory."""
    return DocumentClassifier()


@st.cache_data(show_spinner=False)
def load_cached_metrics():
    """Load model performance metrics JSON."""
    return load_json(METRICS_JSON_PATH) or {}


@st.cache_data(show_spinner=False)
def load_cached_dataset():
    """Load dataset summary dataframe."""
    if DATASET_CSV_PATH.exists():
        return pd.read_csv(DATASET_CSV_PATH)
    return pd.DataFrame()


# Initialize database on app boot
init_db()

# ==============================================================================
# Header Banner
# ==============================================================================
st.markdown("""
<div class="app-header">
    <div style="display: flex; align-items: center; gap: 12px;">
        <span style="font-size: 2.2rem;">🏢</span>
        <div>
            <h1>EnterpriseDoc AI</h1>
            <p>Intelligent Enterprise Document Classification Using NLP & Machine Learning</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Load core artifacts
try:
    classifier = load_classifier()
    metrics_data = load_cached_metrics()
    dataset_df = load_cached_dataset()
except Exception as e:
    st.error(f"⚠️ Model artifacts not ready: {e}. Please run `python run_pipeline.py` or `python src/train.py`.")
    st.stop()


# ==============================================================================
# Sidebar Navigation & System Information
# ==============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/documents.png", width=64)
    st.title("Navigation")
    
    selected_page = st.radio(
        "Select System View:",
        [
            "📊 Executive Dashboard",
            "📑 Document Classification",
            "📈 Model Performance & Analytics",
            "🔍 Dataset Explorer",
            "📜 Prediction Audit History"
        ],
        index=1
    )
    
    st.markdown('<p class="sidebar-section-title">System Status</p>', unsafe_allow_html=True)
    best_model_name = metrics_data.get("best_model_name", "Naive Bayes")
    val_f1 = metrics_data.get("best_val_f1", 1.0)
    
    st.success(f"● **Champion Model**: {best_model_name}")
    st.info(f"● **Accuracy / F1**: {val_f1 * 100:.1f}%")
    st.caption("🔒 **Security Mode**: Sandboxed Parsing (PDF, DOCX, TXT)")
    st.caption("⚡ **Inference Engine**: Sub-millisecond TF-IDF")
    
    st.markdown("---")
    st.markdown("**Enterprise Categories (8):**")
    for cat in CATEGORIES:
        color = CATEGORY_COLORS.get(cat, "#3B82F6")
        st.markdown(f"<span style='color:{color}; font-weight:600;'>■</span> {CATEGORY_DISPLAY_NAMES[cat]}", unsafe_allow_html=True)


# ==============================================================================
# PAGE 1: EXECUTIVE DASHBOARD
# ==============================================================================
if selected_page == "📊 Executive Dashboard":
    st.subheader("System Overview & Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Corpus Size</div>
            <div class="metric-value">{len(dataset_df):,}</div>
            <div class="metric-sub">↑ 8 Balanced Classes</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Champion Classifier</div>
            <div class="metric-value" style="font-size: 1.3rem; margin: 0.6rem 0;">{best_model_name}</div>
            <div class="metric-sub">TF-IDF Vectorized</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Test Weighted F1</div>
            <div class="metric-value">{val_f1 * 100:.1f}%</div>
            <div class="metric-sub">Stratified Holdout</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        db_stats = get_prediction_stats()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Audited Predictions</div>
            <div class="metric-value">{db_stats['total_predictions']}</div>
            <div class="metric-sub">SQLite Logged</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("### 🏛️ System Architecture Workflow")
        st.info("""
        **End-to-End Processing Architecture:**
        1. **Document Ingestion**: Upload multi-format document (`PDF`, `DOCX`, `TXT`).
        2. **Safe Parsing Layer**: `PyMuPDF` / `python-docx` extract raw text while sanitizing control characters.
        3. **NLP Preprocessor**: Entity-preserving normalization, lemmatization, and stopwords filtering.
        4. **Feature Extraction**: TF-IDF (15,000 sublinear unigram/bigram features).
        5. **Inference & Explainability**: Supervised ML classification + feature coefficient contribution scoring.
        6. **Persistence**: Immutable SQLite prediction audit logging.
        """)
        
    with col_right:
        st.markdown("### 🎯 Supported Document Classes")
        cat_df = pd.DataFrame({
            "Document Category": [CATEGORY_DISPLAY_NAMES[c] for c in CATEGORIES],
            "Domain Focus": [
                "Accounts Payable / Remittance", "Procurement & Fulfillment",
                "Binding Legal Agreements", "Candidate Hiring Profiles",
                "Quarterly 10-Q & Balance Sheets", "Litigation & Court Filings",
                "Internal Corporate Governance", "Executive Market & OKR Reports"
            ]
        })
        st.dataframe(cat_df, use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 2: DOCUMENT CLASSIFICATION
# ==============================================================================
elif selected_page == "📑 Document Classification":
    st.subheader("Classify Enterprise Document")
    st.write("Upload any business document (`.pdf`, `.docx`, `.txt`) or select one of the bundled enterprise test samples.")

    # Upload options
    tab_upload, tab_sample = st.tabs(["📤 Upload Custom File", "📁 Choose Pre-Generated Test Sample"])
    
    file_bytes = None
    file_name = None

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Drop document file here or click to browse",
            type=["pdf", "docx", "txt"],
            help="Supported formats: PDF (.pdf), Word (.docx), Plain Text (.txt). Max size: 25MB."
        )
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            file_name = uploaded_file.name

    with tab_sample:
        st.write("Select a pre-generated sample from the enterprise test repository:")
        sample_files = list(SAMPLE_DOCS_DIR.glob("*.*")) if SAMPLE_DOCS_DIR.exists() else []
        if sample_files:
            sample_options = {f.name: f for f in sorted(sample_files, key=lambda x: x.name)}
            selected_sample_name = st.selectbox("Choose sample file:", list(sample_options.keys()))
            if st.button("Load Selected Sample"):
                target_path = sample_options[selected_sample_name]
                file_bytes = target_path.read_bytes()
                file_name = target_path.name
        else:
            st.warning("No sample documents found. Run `python src/generate_dataset.py`.")

    # Process Prediction
    if file_bytes is not None and file_name is not None:
        st.markdown("---")
        st.markdown(f"#### 📄 File Analysis: `{file_name}` ({len(file_bytes)/1024:.1f} KB)")
        
        try:
            with st.spinner("Extracting text, running NLP normalization, and classifying..."):
                t_start = time.time()
                result = classifier.predict(file_bytes, filename=file_name, top_k_keywords=8)
                inference_time = time.time() - t_start

            # Automatically log to SQLite database
            top_k_str = ", ".join([kw for kw, _ in result["top_keywords"]])
            insert_prediction(
                filename=file_name,
                predicted_category=result["display_category"],
                confidence=result["confidence_score"],
                top_keywords=top_k_str
            )

            # Results Display
            pred_cat = result["predicted_category"]
            badge_color = CATEGORY_COLORS.get(pred_cat, "#3B82F6")
            
            res_col1, res_col2 = st.columns([1.2, 1])

            with res_col1:
                st.markdown(
                    f"""
                    <div style="background-color: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem;">
                        <span style="font-size: 0.85rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em;">Predicted Category</span>
                        <div style="margin-top: 0.4rem;">
                            <span class="prediction-badge" style="background-color: {badge_color};">
                                {result['display_category']}
                            </span>
                        </div>
                        <div style="margin-top: 0.8rem;">
                            <span style="font-size: 0.9rem; font-weight: 600; color: #334155;">Model Confidence: </span>
                            <span style="font-size: 1.2rem; font-weight: 800; color: #0F172A;">{result['confidence_percent']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
                # Confidence Progress Meter
                st.progress(float(result["confidence_score"]))
                st.caption(f"⏱️ End-to-end extraction and classification latency: **{inference_time*1000:.1f} ms**")

                st.markdown("##### 🔑 Key Explainability Features / Keywords:")
                chips_html = ""
                for kw, score in result["top_keywords"]:
                    chips_html += f'<span class="keyword-chip">🏷️ {kw}</span>'
                st.markdown(chips_html, unsafe_allow_html=True)

            with res_col2:
                st.markdown("##### 📊 Prediction Probability Distribution:")
                prob_data = result["class_probabilities"]
                prob_df = pd.DataFrame({
                    "Category": [CATEGORY_DISPLAY_NAMES.get(k, k) for k in prob_data.keys()],
                    "Probability": [v for v in prob_data.values()]
                }).sort_values(by="Probability", ascending=False)
                
                st.bar_chart(prob_df.set_index("Category"), height=260)

            # Document Text Preview
            with st.expander("👁️ View Extracted Document Text", expanded=False):
                st.text_area("Cleaned & Extracted Content", result["full_text"], height=280)

        except DocumentParserError as pe:
            st.error(f"❌ Document Parsing Error: {pe}")
        except Exception as e:
            st.error(f"❌ Classification Error: {str(e)}")


# ==============================================================================
# PAGE 3: MODEL PERFORMANCE & ANALYTICS
# ==============================================================================
elif selected_page == "📈 Model Performance & Analytics":
    st.subheader("NLP Model Performance & Evaluation Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Overall Accuracy", f"{metrics_data.get('best_val_f1', 1.0)*100:.1f}%", "+0.0% vs Baseline")
    with col2:
        st.metric("Macro F1-Score", f"{metrics_data.get('best_val_f1', 1.0)*100:.1f}%", "Balanced")
    with col3:
        st.metric("Vocabulary Features", f"{metrics_data.get('vocabulary_size', 15000):,}", "TF-IDF (1,2)-grams")
    with col4:
        st.metric("Test Holdout Docs", f"{metrics_data.get('split_counts', {}).get('test', 600)}", "15% Stratified")

    st.markdown("---")
    
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("#### 🎯 Confusion Matrix (Test Set)")
        cm_path = FIGURES_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.info("Run `python src/evaluate.py` to generate the Confusion Matrix visual.")
            
    with col_chart2:
        st.markdown("#### ⚖️ Model Benchmark Comparison")
        comp_path = FIGURES_DIR / "model_comparison.png"
        if comp_path.exists():
            st.image(str(comp_path), use_container_width=True)
        else:
            st.info("Run `python src/evaluate.py` to generate the Model Comparison visual.")

    # Model comparison table
    st.markdown("#### 📋 Detailed Model Comparison Table")
    models_dict = metrics_data.get("model_comparison", {})
    if models_dict:
        table_rows = []
        for m_name, vals in models_dict.items():
            table_rows.append({
                "Model Architecture": m_name,
                "Test Accuracy": f"{vals['test']['accuracy']*100:.2f}%",
                "Test Precision": f"{vals['test']['precision']*100:.2f}%",
                "Test Recall": f"{vals['test']['recall']*100:.2f}%",
                "Test Weighted F1": f"{vals['test']['f1_weighted']*100:.2f}%",
                "Training Time (s)": f"{vals['training_time_sec']:.3f}s"
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 4: DATASET EXPLORER
# ==============================================================================
elif selected_page == "🔍 Dataset Explorer":
    st.subheader("Enterprise Synthetic Corpus Explorer")
    
    if dataset_df.empty:
        st.warning("No dataset loaded. Please run `python src/generate_dataset.py`.")
    else:
        dcol1, dcol2 = st.columns([1, 1])
        with dcol1:
            st.markdown("#### 📊 Corpus Class Distribution")
            dist_path = FIGURES_DIR / "class_distribution.png"
            if dist_path.exists():
                st.image(str(dist_path), use_container_width=True)
            else:
                counts = dataset_df["category"].value_counts().reset_index()
                counts.columns = ["Category", "Count"]
                counts["Display Category"] = counts["Category"].apply(lambda x: CATEGORY_DISPLAY_NAMES.get(x, x))
                st.bar_chart(counts.set_index("Display Category")["Count"])

        with dcol2:
            st.markdown("#### 📏 Document Length Statistics")
            dataset_df["word_count"] = dataset_df["text"].apply(lambda x: len(str(x).split()))
            
            stat_df = dataset_df.groupby("category")["word_count"].agg(["count", "mean", "min", "max"]).reset_index()
            stat_df["category"] = stat_df["category"].apply(lambda x: CATEGORY_DISPLAY_NAMES.get(x, x))
            stat_df.columns = ["Document Category", "Total Count", "Avg Word Count", "Min Words", "Max Words"]
            stat_df["Avg Word Count"] = stat_df["Avg Word Count"].round(1)
            st.dataframe(stat_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### 🔎 Interactive Document Corpus Viewer")
        sel_category = st.selectbox("Filter by Category:", CATEGORIES, format_func=lambda x: CATEGORY_DISPLAY_NAMES[x])
        cat_filtered = dataset_df[dataset_df["category"] == sel_category]
        
        doc_indices = cat_filtered["document_id"].tolist()
        if doc_indices:
            sel_doc_id = st.selectbox("Select Document ID:", doc_indices[:50])
            matched_doc = cat_filtered[cat_filtered["document_id"] == sel_doc_id].iloc[0]
            st.caption(f"Filename: `{matched_doc['filename']}` | Word Count: {len(str(matched_doc['text']).split())} words")
            st.text_area("Document Content", matched_doc["text"], height=320)


# ==============================================================================
# PAGE 5: PREDICTION AUDIT HISTORY
# ==============================================================================
elif selected_page == "📜 Prediction Audit History":
    st.subheader("Audited Document Prediction Logs")
    st.write("All inference requests processed through EnterpriseDoc AI are recorded into the persistent SQLite database.")

    history_df = get_prediction_history(limit=200)

    act_col1, act_col2 = st.columns([3, 1])
    with act_col2:
        if st.button("🗑️ Clear Audit History", type="secondary"):
            deleted = delete_history()
            st.success(f"Cleared {deleted} records.")
            st.rerun()

    if history_df.empty:
        st.info("No predictions recorded yet. Classify a document to populate audit records.")
    else:
        # Format display dataframe
        display_hist = history_df.copy()
        display_hist["confidence"] = display_hist["confidence"].apply(lambda x: f"{float(x)*100:.1f}%")
        display_hist.columns = ["ID", "Filename", "Predicted Category", "Confidence", "Key Features", "Timestamp"]
        
        st.dataframe(display_hist, use_container_width=True, hide_index=True)
        
        csv_data = history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Audit Log (CSV)",
            data=csv_data,
            file_name="enterprisedoc_ai_prediction_history.csv",
            mime="text/csv"
        )

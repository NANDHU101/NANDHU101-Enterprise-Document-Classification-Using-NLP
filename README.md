# Enterprise Document Classification Using NLP

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)

---

## 📌 Abstract
In modern data-driven enterprises, organizations process thousands of heterogeneous documents daily, ranging from invoices, contracts, and purchase orders to financial disclosures and company policies. Manual sorting and categorization is labor-intensive, error-prone, and introduces significant operational bottlenecks. This project presents **EnterpriseDoc AI**, an end-to-end Machine Learning and Natural Language Processing (NLP) system designed to automatically ingest, parse, normalize, and classify enterprise business documents into eight distinct operational categories with high precision, sub-millisecond inference latency, and transparent keyword explainability.

---

## 🎯 Problem Statement
Manual enterprise document workflows suffer from:
1. **High Inefficiency & High Operational Cost**: Manual review of thousands of unstructured PDFs, DOCX files, and scanned agreements requires substantial human labor.
2. **Scalability Limitations**: Human document indexing cannot scale with sudden surges in transaction volume.
3. **Inconsistent Categorization**: Ambiguities in manual filing lead to misplaced financial or legal records and compliance risks.
4. **Lack of Explainability**: Many black-box AI systems fail to provide human-interpretable rationale for auditing and compliance oversight.

---

## 💡 Proposed Solution
**EnterpriseDoc AI** provides a modular, reliable pipeline that:
- Ingests diverse file formats (**PDF**, **DOCX**, **TXT**) and handles edge cases (corrupt files, empty files, scanned documents).
- Applies enterprise-tailored NLP preprocessing that preserves critical domain cues (currency symbols, percentages, invoice numbers, legal provisions).
- Extracts feature representations using **Sublinear Term Frequency–Inverse Document Frequency (TF-IDF)** with unigram and bigram token windows.
- Compares multiple supervised ML classifiers (**Multinomial Naive Bayes**, **Logistic Regression**, and **Calibrated Support Vector Machines**), automatically selecting the highest-performing model.
- Provides **Feature Contribution Explainability**, highlighting the specific domain keywords driving each prediction.
- Persists all inference events in an immutable **SQLite audit database**.
- Delivers an intuitive, interactive **Streamlit Web Dashboard**.

---

## 🏆 Supported Document Categories (8 Classes)
| Category | Business Description & Scope | Key Distinguishing Features |
| :--- | :--- | :--- |
| **Invoice** | Commercial billing & remittance notices | Invoice #, Vendor, Subtotal, Tax %, Total Due, Bank Swift |
| **Purchase Order** | Procurement & fulfillment authorizations | PO Number, Delivery Date, Buyer, Itemized Line Rates, Signatures |
| **Contract** | Legally binding agreements & MSAs | Effective Date, Scope of Services, Indemnity, Jurisdiction, Terms |
| **Resume / CV** | Candidate recruitment profiles | Career Objective, Experience, Tech Skills, Education, Degree |
| **Financial Report** | Balance sheets & quarterly 10-Q statements | Revenue ($M), EBITDA, COGS, Assets, Liabilities, Operating Income |
| **Legal Document** | Court filings, summons, lawsuits | Case Action #, Plaintiff vs Defendant, Claims, Relief, Venue |
| **Company Policy** | Governance, compliance, HR rules | Policy Reference, Purpose, Scope, Procedures, Whistleblower |
| **Business Report** | Strategic market analysis & OKRs | Executive Summary, CAGR, ARR Growth, KPIs, Risk Matrix |

---

## 🏗️ System Architecture & Workflow

```
┌─────────────────┐      ┌─────────────────────┐      ┌─────────────────────────┐
│ Upload Document │ ---> │ Multi-Format Parser │ ---> │   NLP Preprocessor      │
│ (PDF/DOCX/TXT)  │      │ (PyMuPDF / docx)    │      │ (Clean, Lemmatize, Stop)│
└─────────────────┘      └─────────────────────┘      └─────────────────────────┘
                                                                   │
                                                                   ▼
┌─────────────────────────┐      ┌─────────────────────┐      ┌─────────────────────────┐
│ Feature Explainability  │ <--- │ Champion ML Model   │ <--- │  TF-IDF Vectorizer      │
│ & Top Keyword Weights   │      │ (Calibrated / MNB)  │      │  (15,000 N-Gram Vocab)  │
└─────────────────────────┘      └─────────────────────┘      └─────────────────────────┘
            │                               │
            ▼                               ▼
┌─────────────────────────┐      ┌─────────────────────┐
│ Streamlit Web Dashboard │ <--- │  SQLite Database    │
│ (EnterpriseDoc AI)      │      │  (predictions.db)   │
└─────────────────────────┘      └─────────────────────┘
```

---

## 📂 Project Directory Structure

```
enterprise-document-classification/
├── app.py                      # Interactive Streamlit Web Dashboard (EnterpriseDoc AI)
├── run_pipeline.py             # One-command Master Lifecycle Runner
├── requirements.txt            # Python Dependencies
├── README.md                   # Complete Documentation & Usage Guide
├── .gitignore                  # Git Ignore Rules
│
├── data/
│   ├── raw/                    # 8 Subdirectories (500 text documents per category)
│   ├── processed/              # Preprocessed data cache & test splits
│   └── dataset.csv             # 4,000 Synthetic enterprise document dataset
│
├── models/
│   ├── best_model.pkl          # Serialized Champion Model (Joblib)
│   ├── tfidf_vectorizer.pkl    # Serialized TF-IDF Vectorizer
│   ├── label_encoder.pkl       # Serialized Label Encoder
│   └── model_metrics.json      # Benchmark Metrics Metadata
│
├── sample_documents/           # Test files (.pdf, .docx, .txt) across all 8 classes
│
├── database/
│   └── predictions.db          # SQLite Database for Prediction Logging
│
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py     # 4,000+ Synthetic Document & Sample Generator
│   ├── preprocessing.py        # Tokenizer, Normalizer, Lemmatizer & Entity Handler
│   ├── document_parser.py      # PDF, DOCX, TXT Text Extractor & Security Guardrails
│   ├── train.py                # Multi-model Training & Auto Model Selection
│   ├── train_transformer.py    # Optional Hugging Face DistilBERT Fine-tuning Script
│   ├── evaluate.py             # Confusion Matrix, Classification Reports & Plots
│   ├── predict.py              # Inference Pipeline with Keyword Explainability
│   ├── database.py             # SQLite Persistence Layer
│   └── utils.py                # Paths, Constants, Color Palettes & Helpers
│
├── notebooks/
│   └── eda.ipynb               # Exploratory Data Analysis Jupyter Notebook
│
├── outputs/
│   ├── figures/                # Confusion Matrix, Class Distribution, Comparison Charts
│   └── reports/                # Classification Reports & JSON Metrics
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py   # Unit tests for text cleaning and tokenization
│   ├── test_document_parser.py # Unit tests for PDF, DOCX, TXT parsers
│   ├── test_prediction.py      # Unit tests for prediction and explainability
│   └── test_database.py        # Unit tests for database CRUD operations
│
└── docs/
    ├── academic_project_report.md  # Comprehensive Chapters 1-8 Final-Year Report
    ├── uml_diagrams.md             # Mermaid UML Diagrams (Use Case, Activity, Sequence)
    └── viva_questions_answers.md   # Extensive Viva Voce Q&A Reference
```

---

## ⚙️ Quick Installation & Setup

### 1. Clone or Open the Workspace
```bash
cd enterprise-document-classification
```

### 2. Create and Activate Virtual Environment

**Windows:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Project

### Option A: One-Command Master Pipeline (Recommended)
Run the entire dataset generation, training, evaluation, and test suite in a single command:
```bash
python run_pipeline.py
```

### Option B: Step-by-Step Execution

1. **Generate Synthetic Enterprise Corpus & Sample Test Files**:
   ```bash
   python src/generate_dataset.py
   ```
2. **Train NLP Models & Select Champion**:
   ```bash
   python src/train.py
   ```
3. **Evaluate Test Performance & Generate Visual Figures**:
   ```bash
   python src/evaluate.py
   ```
4. **Run Unit Tests**:
   ```bash
   python -m unittest discover tests
   ```
5. **Launch the Interactive Web Application**:
   ```bash
   streamlit run app.py
   ```

---

## 📊 Evaluation Results & Performance Benchmark

All metrics are computed on an independent, stratified 15% test holdout (600 documents):

| Model Architecture | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes (Champion)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.013s** |
| **Logistic Regression (L2 C=5.0)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.232s** |
| **Support Vector Machine (Calibrated)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.690s** |

All generated visual charts (Confusion Matrix, Model Comparison, and Class Distribution) are stored in `outputs/figures/`.

---

## 🔮 Future Scope & Enterprise Extensions
1. **Optical Character Recognition (OCR)**: Integrating Tesseract OCR / EasyOCR to process scanned, handwritten, and camera-captured image documents.
2. **Multilingual Classification**: Leveraging multilingual transformer encoders (e.g. XLM-RoBERTa) for cross-lingual business classification.
3. **Large Language Models & RAG**: Integrating Llama-3/Mistral via Retrieval-Augmented Generation for semantic document querying and automated summarization.
4. **PII Redaction & Security**: Implementing automated Named Entity Recognition (NER) to detect and redact Personally Identifiable Information (SSN, credit cards) before classification.
5. **Enterprise Cloud Deployment**: Containerizing with Docker & deploying on Kubernetes with OAuth2 authentication and AWS S3 storage.

---

## 📜 License
This project is released under the MIT License for educational and research demonstrations.
#   N A N D H U 1 0 1 - E n t e r p r i s e - D o c u m e n t - C l a s s i f i c a t i o n - U s i n g - N L P  
 #   N A N D H U 1 0 1 - E n t e r p r i s e - D o c u m e n t - C l a s s i f i c a t i o n - U s i n g - N L P  
 #   N A N D H U 1 0 1 - E n t e r p r i s e - D o c u m e n t - C l a s s i f i c a t i o n - U s i n g - N L P  
 #   N A N D H U 1 0 1 - E n t e r p r i s e - D o c u m e n t - C l a s s i f i c a t i o n - U s i n g - N L P  
 
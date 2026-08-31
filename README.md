# Enterprise Document Classification Using NLP

<p align="center">

**EnterpriseDoc AI — Intelligent Enterprise Document Classification using Machine Learning & NLP**

</p>

<p align="center">

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)

</p>

---

## 📌 Abstract

In modern data-driven enterprises, organizations process thousands of heterogeneous documents daily, ranging from invoices, contracts, and purchase orders to financial disclosures and company policies.

Manual sorting and categorization is labor-intensive, error-prone, and introduces significant operational bottlenecks.

**EnterpriseDoc AI** is an end-to-end **Machine Learning and Natural Language Processing (NLP)** system designed to automatically ingest, parse, normalize, and classify enterprise business documents into **eight distinct operational categories** with high precision, low inference latency, and transparent keyword explainability.

---

## 🎯 Problem Statement

Manual enterprise document workflows suffer from several challenges:

1. **High Inefficiency & Operational Cost**
   Manual review of thousands of unstructured PDFs, DOCX files, and scanned agreements requires substantial human effort.

2. **Scalability Limitations**
   Human document indexing cannot efficiently scale during sudden increases in transaction volume.

3. **Inconsistent Categorization**
   Ambiguities in manual filing can result in misplaced financial or legal records and potential compliance risks.

4. **Lack of Explainability**
   Many black-box AI systems fail to provide human-interpretable reasoning for auditing and compliance.

---

## 💡 Proposed Solution

**EnterpriseDoc AI** provides a modular document-classification pipeline that:

* 📄 Ingests **PDF, DOCX, and TXT** files.
* 🛡️ Handles corrupt, empty, and unsupported documents.
* 🧹 Applies enterprise-oriented NLP preprocessing.
* 🔤 Preserves important domain cues such as currency symbols, percentages, invoice numbers, and legal provisions.
* 📊 Extracts features using **Sublinear TF-IDF** with unigram and bigram token windows.
* 🤖 Compares multiple supervised machine-learning classifiers.
* 🏆 Automatically selects the highest-performing model.
* 🔍 Provides **keyword-based feature contribution explainability**.
* 🗄️ Stores prediction events in an **SQLite audit database**.
* 🌐 Provides an interactive **Streamlit Web Dashboard**.

---

## 🏆 Supported Document Categories

The system supports **8 enterprise document classes**:

| Category             | Business Description & Scope               | Key Distinguishing Features                                       |
| -------------------- | ------------------------------------------ | ----------------------------------------------------------------- |
| **Invoice**          | Commercial billing & remittance notices    | Invoice #, Vendor, Subtotal, Tax %, Total Due, Bank Swift         |
| **Purchase Order**   | Procurement & fulfillment authorizations   | PO Number, Delivery Date, Buyer, Itemized Line Rates, Signatures  |
| **Contract**         | Legally binding agreements & MSAs          | Effective Date, Scope of Services, Indemnity, Jurisdiction, Terms |
| **Resume / CV**      | Candidate recruitment profiles             | Career Objective, Experience, Tech Skills, Education, Degree      |
| **Financial Report** | Balance sheets & quarterly 10-Q statements | Revenue ($M), EBITDA, COGS, Assets, Liabilities, Operating Income |
| **Legal Document**   | Court filings, summons, lawsuits           | Case Action #, Plaintiff vs Defendant, Claims, Relief, Venue      |
| **Company Policy**   | Governance, compliance, HR rules           | Policy Reference, Purpose, Scope, Procedures, Whistleblower       |
| **Business Report**  | Strategic market analysis & OKRs           | Executive Summary, CAGR, ARR Growth, KPIs, Risk Matrix            |

---

## 🏗️ System Architecture & Workflow

```text
┌────────────────────┐
│  Upload Document   │
│    PDF/DOCX/TXT    │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ Multi-Format Parser│
│ PyMuPDF / python-  │
│ docx               │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ NLP Preprocessor   │
│ Clean • Normalize  │
│ Lemmatize • Stop   │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ TF-IDF Vectorizer  │
│ Unigram + Bigram   │
│ 15,000 Vocabulary  │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ Champion ML Model  │
│ MNB / LR / SVM     │
└─────────┬──────────┘
          │
          ├───────────────────────┐
          ▼                       ▼
┌────────────────────┐   ┌────────────────────┐
│ Feature            │   │ SQLite Database    │
│ Explainability     │   │ Prediction Audit   │
│ Top Keyword Weights│   │ predictions.db     │
└─────────┬──────────┘   └────────────────────┘
          │
          ▼
┌────────────────────┐
│ Streamlit Web      │
│ Dashboard          │
│ EnterpriseDoc AI   │
└────────────────────┘
```

---

## 📂 Project Directory Structure

```text
enterprise-document-classification/
│
├── app.py
├── run_pipeline.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── 8 document-category directories
│   ├── processed/
│   └── dataset.csv
│
├── models/
│   ├── best_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── label_encoder.pkl
│   └── model_metrics.json
│
├── sample_documents/
│   └── PDF, DOCX & TXT test documents
│
├── database/
│   └── predictions.db
│
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py
│   ├── preprocessing.py
│   ├── document_parser.py
│   ├── train.py
│   ├── train_transformer.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── database.py
│   └── utils.py
│
├── notebooks/
│   └── eda.ipynb
│
├── outputs/
│   ├── figures/
│   └── reports/
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py
│   ├── test_document_parser.py
│   ├── test_prediction.py
│   └── test_database.py
│
└── docs/
    ├── academic_project_report.md
    ├── uml_diagrams.md
    └── viva_questions_answers.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/NANDHU101/NANDHU101-Enterprise-Document-Classification-Using-NLP.git
cd NANDHU101-Enterprise-Document-Classification-Using-NLP
```

### 2. Create a Virtual Environment

#### Windows

```powershell
python -m venv venv
.\venv\Scripts\activate
```

#### Linux / macOS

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

### Option A — One-Command Master Pipeline

Recommended for running the complete workflow:

```bash
python run_pipeline.py
```

This performs:

```text
Dataset Generation
        ↓
NLP Preprocessing
        ↓
Model Training
        ↓
Model Evaluation
        ↓
Unit Testing
```

### Option B — Step-by-Step Execution

#### 1. Generate Dataset

```bash
python src/generate_dataset.py
```

#### 2. Train NLP Models

```bash
python src/train.py
```

#### 3. Evaluate Model Performance

```bash
python src/evaluate.py
```

#### 4. Run Unit Tests

```bash
python -m unittest discover tests
```

#### 5. Launch Streamlit Dashboard

```bash
streamlit run app.py
```

---

## 📊 Evaluation Results & Performance Benchmark

The models are evaluated using an independent **stratified 15% test holdout containing 600 documents**.

| Model Architecture                     |   Accuracy |  Precision |     Recall |   F1-Score | Training Time |
| -------------------------------------- | ---------: | ---------: | ---------: | ---------: | ------------: |
| **Multinomial Naive Bayes (Champion)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |    **0.013s** |
| Logistic Regression (L2 C=5.0)         |     100.0% |     100.0% |     100.0% |     100.0% |        0.232s |
| Support Vector Machine (Calibrated)    |     100.0% |     100.0% |     100.0% |     100.0% |        0.690s |

### 📈 Generated Outputs

Visualizations and evaluation reports are stored in:

```text
outputs/
├── figures/
│   ├── Confusion Matrix
│   ├── Model Comparison
│   └── Class Distribution
│
└── reports/
    ├── Classification Reports
    └── JSON Metrics
```

---

## 🔍 Explainability

EnterpriseDoc AI provides keyword-based explainability to help users understand why a document was assigned to a particular category.

For example:

```text
Prediction: Invoice

Important Keywords:
• invoice
• vendor
• subtotal
• tax
• total due
• remittance
```

This improves transparency and makes the classification process easier to audit.

---

## 🗄️ Audit Database

Prediction events are persisted using **SQLite**.

```text
database/
└── predictions.db
```

The database provides a persistent record of classification events for auditing and analysis.

---

## 🧪 Testing

Unit tests are available for:

* NLP preprocessing
* Document parsing
* Prediction and explainability
* Database CRUD operations

Run all tests with:

```bash
python -m unittest discover tests
```

---

## 🔮 Future Scope & Enterprise Extensions

### 1. OCR Integration

Integrate **Tesseract OCR** or **EasyOCR** to process:

* Scanned documents
* Handwritten documents
* Camera-captured documents
* Image-based PDFs

### 2. Multilingual Classification

Use multilingual transformer architectures such as **XLM-RoBERTa** to support cross-lingual enterprise documents.

### 3. Large Language Models & RAG

Integrate LLMs such as **Llama** or **Mistral** with Retrieval-Augmented Generation for:

* Semantic document querying
* Automated summarization
* Intelligent document analysis

### 4. PII Redaction & Security

Implement Named Entity Recognition (NER) to detect and redact sensitive information such as:

* Social Security Numbers
* Credit card numbers
* Personally Identifiable Information

### 5. Enterprise Cloud Deployment

Future deployment can include:

```text
Docker
   ↓
Kubernetes
   ↓
OAuth2 Authentication
   ↓
AWS S3 Storage
   ↓
Enterprise Application
```

---

## 🛠️ Technology Stack

| Technology           | Purpose                   |
| -------------------- | ------------------------- |
| **Python**           | Core programming language |
| **Scikit-learn**     | Machine Learning          |
| **NLTK / NLP**       | Text preprocessing        |
| **TF-IDF**           | Feature extraction        |
| **PyMuPDF**          | PDF parsing               |
| **python-docx**      | DOCX parsing              |
| **SQLite**           | Prediction audit storage  |
| **Streamlit**        | Web dashboard             |
| **Joblib**           | Model serialization       |
| **Matplotlib**       | Visualization             |
| **Jupyter Notebook** | Exploratory Data Analysis |

---

## 📜 License

This project is released under the **MIT License** for educational and research demonstrations.

---

## 👨‍💻 Project

**Enterprise Document Classification Using NLP**

An intelligent NLP-based solution for automatically classifying enterprise documents into operational categories while providing transparent keyword-based explanations.

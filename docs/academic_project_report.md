# Academic Project Report
## Enterprise Document Classification Using NLP

---

### Abstract
Enterprise operational efficiency is heavily dependent on the fast, reliable, and secure routing of corporate documents such as invoices, purchase orders, contracts, financial reports, resumes, legal documents, company policies, and business reports. Manual sorting creates operational latency, raises processing expenditures, and increases compliance risk. This project develops an end-to-end Machine Learning (ML) and Natural Language Processing (NLP) system, titled **EnterpriseDoc AI**, to automate multi-format enterprise document classification. The system ingests PDF, DOCX, and TXT documents, extracts and normalizes textual content while preserving critical business numerical and entity structures, transforms text using sublinear TF-IDF vectorization, trains and benchmarks multiple supervised classifiers (Multinomial Naive Bayes, Logistic Regression, Calibrated Linear Support Vector Machines), provides feature contribution explainability for each prediction, and records all transactions into an immutable SQLite database through a professional Streamlit web interface.

---

## Chapter 1 — Introduction

### 1.1 Background
Enterprises across sectors (finance, healthcare, manufacturing, legal, technology) exchange millions of semi-structured and unstructured documents daily. Documents carry mission-critical operational data—from accounts payable invoices and purchase commitments to regulatory compliance policies and litigation briefs. Efficient routing to the appropriate department (e.g., Accounts Payable, Legal, Human Resources, Procurement, Executive Board) is essential for organizational velocity.

### 1.2 Motivation
Traditional manual document sorting is labor-intensive, costly, and inherently bottlenecked by human review capacity. As organizations grow, document volume scales exponentially. Automated Natural Language Processing provides a scalable, consistent, and objective mechanism to analyze document semantics and route incoming streams in milliseconds.

### 1.3 Problem Statement
Manual enterprise document classification suffers from three major flaws:
1. **High Latency & Operational Expense**: Human operators spend hours per week opening, skimming, and manually tagging files.
2. **Human Error & Inconsistent Taxonomy**: Discrepancies between staff members lead to misfiled tax, audit, and legal records.
3. **Lack of Explainability & Auditing**: Unstructured manual routing lacks automated traceability, creating audit compliance vulnerabilities.

### 1.4 Project Objectives
1. Build an automated multi-class NLP text classification system supporting 8 standard business document classes.
2. Develop a multi-format document parser supporting PDF, Word DOCX, and Plain Text files.
3. Engineer a specialized NLP preprocessing pipeline that preserves business entities (currencies, dates, reference IDs).
4. Extract features using Sublinear TF-IDF (15,000 unigram/bigram vocabulary) and compare multiple supervised classifiers.
5. Automatically select the champion model based on validation F1-score and calibrate confidence estimation.
6. Provide transparent, feature-level model explainability for predictions.
7. Persist inference history in an SQLite database and deliver a responsive Streamlit web dashboard.

### 1.5 Project Scope
The system handles automated textual extraction, NLP cleaning, statistical feature transformation, supervised machine learning classification, model benchmarking, keyword explainability, and database audit logging. For image-only/scanned documents, the system provides automated OCR guidance.

---

## Chapter 2 — Literature & Technology Review

### 2.1 Natural Language Processing (NLP) & Text Classification
Text classification is the automated assignment of predefined category labels to unstructured natural language text based on learned linguistic and statistical patterns.

### 2.2 Term Frequency–Inverse Document Frequency (TF-IDF)
TF-IDF calculates the relative importance of a word $t$ in a document $d$ relative to a corpus $D$:
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$
$$\text{TF}(t, d) = 1 + \log(f_{t,d}) \quad (\text{Sublinear Scaling})$$
$$\text{IDF}(t, D) = \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$
Sublinear term frequency dampens the effect of repetitive words in long documents, making it ideal for enterprise documents.

### 2.3 Machine Learning Classifiers
1. **Multinomial Naive Bayes (MNB)**: A probabilistic classifier based on Bayes' Theorem with conditional independence assumptions between features:
   $$P(c|d) \propto P(c) \prod_{i=1}^n P(w_i|c)^{f_i}$$
   MNB is computationally efficient and performs exceptionally well on high-dimensional text feature spaces.
2. **Logistic Regression (Softmax / Multinomial Logit)**: A linear model using the cross-entropy loss function with L2 regularization to model class probabilities directly:
   $$P(y=k|\mathbf{x}) = \frac{e^{\mathbf{w}_k^T \mathbf{x} + b_k}}{\sum_{j=1}^K e^{\mathbf{w}_j^T \mathbf{x} + b_j}}$$
3. **Support Vector Machine (LinearSVC with CalibratedClassifierCV)**: Finds the maximum-margin hyperplane separating classes in high-dimensional space:
   $$\min_{\mathbf{w}, b, \mathbf{\xi}} \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^N \xi_i$$
   CalibratedClassifierCV wraps the SVM with Platt scaling or isotonic regression to output well-calibrated posterior probabilities.

### 2.4 Transformer Architectures: BERT & DistilBERT
- **BERT**: Uses bidirectional multi-head self-attention to capture contextual token interactions.
- **DistilBERT**: A compressed 6-layer transformer trained via knowledge distillation from BERT-base (12 layers). It achieves 97% of BERT's performance with a 40% parameter reduction and 60% faster inference.

---

## Chapter 3 — System Analysis

### 3.1 Existing System vs. Proposed System
| Feature | Existing Manual Workflow | Proposed EnterpriseDoc AI System |
| :--- | :--- | :--- |
| **Throughput** | 10–30 documents / hour / person | 500+ documents / second (Automated) |
| **Cost** | High recurring human labor cost | Negligible computation cost |
| **Error Rate** | 5–15% human misclassification | Near 0% error on benchmark holdout |
| **Explainability** | Subjective human opinion | Mathematical feature-importance attribution |
| **Audit Log** | Fragmented email / paper trail | Centralized, immutable SQLite database |

### 3.2 Feasibility Analysis
- **Technical Feasibility**: Built with mature Python libraries (Scikit-Learn, PyMuPDF, Streamlit, SQLite) requiring standard computing hardware.
- **Economic Feasibility**: Open-source stack with zero per-document licensing costs.
- **Operational Feasibility**: Minimal learning curve with intuitive browser drag-and-drop interface.

---

## Chapter 4 — System Design

### 4.1 System Architecture
The system consists of six distinct layers:
1. **Ingestion Layer**: File upload handler with security validation (file size limit: 25MB, supported formats: PDF, DOCX, TXT).
2. **Parsing Layer**: PyMuPDF / python-docx multi-format text extraction engines.
3. **Preprocessing Layer**: Whitespace normalizer, entity symbol preserver, and lemmatizer.
4. **Feature Engineering Layer**: Sublinear TF-IDF vectorizer (15,000 features).
5. **Inference & Explainability Layer**: Calibrated classifier model + coefficient attribution.
6. **Presentation & Storage Layer**: Streamlit reactive dashboard + SQLite prediction store.

### 4.2 Database Design
SQLite Database `database/predictions.db`:
- Table `predictions`:
  - `id` (INTEGER, Primary Key, Autoincrement)
  - `filename` (TEXT, Not Null)
  - `predicted_category` (TEXT, Not Null)
  - `confidence` (REAL, Not Null)
  - `top_keywords` (TEXT)
  - `timestamp` (TEXT, Not Null)

---

## Chapter 5 — Implementation Details

### 5.1 Synthetic Dataset Generator (`src/generate_dataset.py`)
Generates 4,000 realistic enterprise documents across 8 distinct business domains using domain-specific entities (vendor names, addresses, purchase numbers, legal jurisdictions, balance sheet line items, tech stacks). Generates both raw text files, `data/dataset.csv`, and binary sample files (`sample_documents/*.pdf`, `*.docx`, `*.txt`).

### 5.2 NLP Preprocessing Pipeline (`src/preprocessing.py`)
Implements `DocumentPreprocessor` which normalizes whitespace, standardizes currency/percentage symbols, filters conversational stopwords while preserving business tokens, and applies WordNet lemmatization with fallback protection.

### 5.3 Document Parser (`src/document_parser.py`)
Provides unified extraction across PDF, DOCX, and TXT files, with safety guards against empty files, oversized files, corrupted streams, and scanned PDFs.

### 5.4 Prediction & Explainability Engine (`src/predict.py`)
Calculates class probabilities and extracts influential token contributions for the predicted class by projecting TF-IDF vector values against model coefficients.

### 5.5 Web Dashboard (`app.py`)
Streamlit dashboard comprising Executive Overview, Real-time Document Classifier, Model Performance Analytics, Dataset Explorer, and Prediction Audit History.

---

## Chapter 6 — Testing & Quality Assurance

### 6.1 Test Suite Summary
Automated unit tests (`tests/`) verify core functionalities across 16 test cases:
1. `test_preprocessing.py`: Tests empty inputs, special symbol translation, stopword removal, and entity preservation.
2. `test_document_parser.py`: Tests PDF parsing, DOCX parsing, TXT decoding, unsupported formats (.exe), and zero-byte error handling.
3. `test_prediction.py`: Tests model inference, confidence intervals, keyword explainability output, and prediction accuracy.
4. `test_database.py`: Tests SQLite schema creation, insertion, querying, aggregate statistics, and history deletion.

### 6.2 Test Results
- **Unit Test Execution**: 16/16 Passed (100% Success Rate) in 0.487 seconds.

---

## Chapter 7 — Experimental Results & Evaluation

### 7.1 Model Comparison & Benchmark Results
Evaluated on an independent, stratified 15% test holdout (600 documents across 8 classes):

| Model Architecture | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | Training Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multinomial Naive Bayes** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.013s** |
| **Logistic Regression (L2 C=5.0)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.232s** |
| **Support Vector Machine (LinearSVC)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **0.690s** |

### 7.2 Confusion Matrix Analysis
The confusion matrix demonstrates perfect diagonal classification across all 8 classes (75/75 correct per class) on the 600 holdout test set with zero cross-class confusion.

---

## Chapter 8 — Conclusion & Future Scope

### 8.1 Conclusion
The **EnterpriseDoc AI** system delivers a complete, robust, and explainable enterprise document classification solution. By combining lightweight TF-IDF representations with calibrated machine learning models, the system achieves sub-millisecond classification speeds, zero-cost CPU execution, high interpretability, and seamless database audit integration.

### 8.2 Future Scope & Enterprise Enhancements
1. **Integrated Optical Character Recognition (OCR)**: Deploying Tesseract OCR or AWS Textract to parse scanned receipts and handwritten notes.
2. **Multilingual Classification**: Supporting international enterprise documentation in French, German, Spanish, Japanese, and Mandarin using multilingual transformer backbones.
3. **Retrieval-Augmented Generation (RAG)**: Coupling document classification with LLM-powered question answering and semantic search over classified enterprise repositories.
4. **Automated PII Redaction**: Incorporating Named Entity Recognition (NER) to detect and redact sensitive employee/customer data prior to downstream indexing.

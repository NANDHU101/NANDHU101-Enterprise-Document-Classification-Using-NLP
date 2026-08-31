# Enterprise Document Classification Using NLP
## Comprehensive Viva Voce Questions & Answers Guide

This reference guide prepares students for academic project defense, viva voce examinations, and technical presentations.

---

### Q1: What is the primary objective of this project?
**Answer:** The objective is to develop an automated, end-to-end NLP system that automatically ingests heterogeneous enterprise documents (PDF, DOCX, TXT), preprocesses text, extracts statistical semantic features using TF-IDF, classifies them into 8 standard business categories (Invoice, Purchase Order, Contract, Resume, Financial Report, Legal Document, Company Policy, Business Report) with calibrated confidence scores and keyword explainability, and logs all transactions into an SQLite audit database.

---

### Q2: Why did you use synthetic data instead of public datasets?
**Answer:** Real enterprise documents frequently contain confidential proprietary information, sensitive financial records, or Personally Identifiable Information (PII) protected by privacy laws (GDPR, CCPA). Public benchmarks (like 20 Newsgroups or Reuters) do not reflect modern enterprise document templates (such as structured commercial invoices with routing numbers, purchase orders with itemized tables, or audited 10-Q balance sheets). The synthetic generator produces 4,000 highly varied, realistic, and reproducible enterprise documents across 8 balanced classes without legal or privacy constraints.

---

### Q3: Explain your NLP Preprocessing pipeline. Why don't you blindly strip all numbers and punctuation?
**Answer:** Standard NLP pipelines often remove all numbers and punctuation indiscriminately. However, in enterprise document classification:
1. **Numbers and Currency Symbols:** Words like `$`, `USD`, `M` (millions), `Q1`, `FY2024`, and alphanumeric codes (like `INV-2024-9988`) provide decisive discriminative signals that distinguish Financial Reports and Invoices from Resumes or Legal Filings.
2. **Business Symbol Normalization:** We translate `$` to `dollar`, `%` to `percent`, and `&` to `and` rather than dropping them.
3. **Controlled Cleaning:** We remove arbitrary noise characters while retaining numbers and domain-critical legal/financial terminology.
4. **Lemmatization:** We apply morphological normalization so words like `invoicing`, `invoices`, and `invoiced` map to their root lemma `invoice`.

---

### Q4: How does TF-IDF work, and why is it well-suited for this problem?
**Answer:** TF-IDF (Term Frequency–Inverse Document Frequency) measures how important a term is to a document relative to the entire corpus.
- $\text{TF}(t, d) = 1 + \log(f_{t,d})$ (Sublinear scaling) dampens the impact of repetitive occurrences in long contracts.
- $\text{IDF}(t, D) = \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$ penalizes common ubiquitous terms while assigning high weight to rare, category-defining terms like `subtotal`, `indemnification`, `ebitda`, or `plaintiff`.
TF-IDF is fast, memory-efficient, CPU-friendly, and enables direct linear mathematical explainability.

---

### Q5: What machine learning algorithms did you train, and how did you select the champion model?
**Answer:** We trained and compared three classical supervised text classifiers:
1. **Multinomial Naive Bayes (MNB):** Probabilistic generative classifier based on Bayes' rule with Laplace smoothing ($\alpha=0.1$). Extremely fast and effective for high-dimensional sparse text vectors.
2. **Logistic Regression:** Linear discriminative classifier with L2 regularization and multinomial softmax loss.
3. **Support Vector Machine (LinearSVC):** Maximum-margin linear hyperplane classifier wrapped in `CalibratedClassifierCV` using 3-fold cross-validation to provide true calibrated class probabilities.

The pipeline automatically selects the champion model based on the highest weighted F1-score evaluated on the stratified validation split (15%), ensuring zero bias toward majority classes.

---

### Q6: How do you extract prediction explainability and top keywords?
**Answer:** For linear and probabilistic models, explainability is derived mathematically by calculating the element-wise product between the document's TF-IDF feature vector and the model's learned feature coefficients (weights) for the predicted class:
$$\text{Contribution}(w) = \text{TF-IDF}(w) \times \text{Weight}_{c}(w)$$
The terms with the highest positive contribution scores are extracted and displayed in the UI as key badges, explaining *why* the model made that specific classification.

---

### Q7: How does your system handle different document formats and edge cases?
**Answer:** 
- **PDF Extraction:** Handled via PyMuPDF (`fitz`), which extracts text streams page-by-page.
- **DOCX Extraction:** Handled via `python-docx`, parsing both body paragraphs and structured table cells.
- **TXT Extraction:** Handled via multi-encoding fallback (`utf-8`, `latin-1`, `cp1252`).
- **Edge Cases:** 
  - Zero-byte / empty files trigger a polite `DocumentParserError`.
  - Unsupported file types (e.g. `.exe`, `.jpg`) are rejected before processing.
  - Files exceeding the 25MB safety limit are blocked.
  - Image-only scanned PDFs are detected when extracted text length is zero, and the system displays actionable guidance regarding OCR integration (Tesseract OCR).

---

### Q8: What is DistilBERT, and how does it compare to TF-IDF?
**Answer:**
- **DistilBERT** is a lightweight transformer model trained via knowledge distillation from BERT. It has 40% fewer parameters (66M vs 110M), runs 60% faster, and retains 97% of BERT's language comprehension capability.
- **Comparison:**
  - *TF-IDF + Classical ML:* Extremely lightweight (<50MB RAM), sub-millisecond CPU inference, easily explainable, zero GPU requirement.
  - *DistilBERT / Transformers:* Captures bidirectional contextual semantics and complex grammatical dependencies, but requires higher memory, longer training time, and GPU acceleration for low latency.
Our architecture provides the TF-IDF classical pipeline by default for local laptop deployment, with an optional modular DistilBERT training script (`src/train_transformer.py`).

---

### Q9: Why did you use SQLite for database persistence?
**Answer:** SQLite is an embedded, serverless, zero-configuration relational database engine that stores all audit records in a single local file (`database/predictions.db`). It provides full ACID compliance, requires zero external database server setup, and allows instant querying, CSV exporting, and historical auditing.

---

### Q10: What are the key enterprise-level extensions for production deployment?
**Answer:** In an enterprise production deployment, the system can be expanded with:
1. **OCR Pipeline:** Integrating Tesseract OCR / AWS Textract for scanned and handwritten documents.
2. **PII Detection & Anonymization:** Using Named Entity Recognition (NER) to redact Social Security Numbers, banking details, and personal names.
3. **Retrieval-Augmented Generation (RAG):** Indexing classified documents in a vector database (ChromaDB / Pinecone) for natural language semantic search and conversational question answering.
4. **Security & Cloud Infrastructure:** Containerizing with Docker, deploying on Kubernetes/AWS ECS with OAuth2/SAML single sign-on, role-based access control (RBAC), and SSL/TLS encryption.

# EnterpriseDoc AI — UML & System Architecture Diagrams

This document contains Mermaid-compatible UML diagrams for the **Enterprise Document Classification Using NLP** project.

---

## 1. Use Case Diagram

```mermaid
graph TD
    actorUser([👤 Business User])
    actorAdmin([👨‍💼 System / Admin])

    subgraph EnterpriseDoc_AI_System [EnterpriseDoc AI System Boundary]
        UC1(Upload Document PDF/DOCX/TXT)
        UC2(Extract Document Text)
        UC3(Classify Document Category)
        UC4(View Prediction & Confidence)
        UC5(View Key Features / Explainability)
        UC6(View Model Benchmark Performance)
        UC7(Explore Dataset & Corpus Statistics)
        UC8(View Prediction Audit History)
        UC9(Clear / Export Audit Logs)
        UC10(Retrain / Fine-tune Models)
    end

    actorUser --> UC1
    actorUser --> UC4
    actorUser --> UC5
    actorUser --> UC6
    actorUser --> UC7
    actorUser --> UC8

    UC1 -.->|includes| UC2
    UC2 -.->|includes| UC3
    UC3 -.->|includes| UC4
    UC3 -.->|includes| UC5

    actorAdmin --> UC6
    actorAdmin --> UC8
    actorAdmin --> UC9
    actorAdmin --> UC10
```

---

## 2. Activity Diagram (Document Classification Workflow)

```mermaid
stateDiagram-v2
    [*] --> IngestDocument : User Uploads File (PDF / DOCX / TXT)
    
    state ValidateFile <<choice>>
    IngestDocument --> ValidateFile
    
    ValidateFile --> InvalidFormat : Extension not supported or Size > 25MB
    InvalidFormat --> DisplayError : Show User-Friendly Error
    DisplayError --> [*]
    
    ValidateFile --> ExtractText : Extension & Size Valid
    
    state CheckExtractedText <<choice>>
    ExtractText --> CheckExtractedText
    
    CheckExtractedText --> ScannedOrEmpty : Text is empty
    ScannedOrEmpty --> DisplayOCRError : Show OCR / Scanned Warning
    DisplayOCRError --> [*]
    
    CheckExtractedText --> PreprocessText : Readable Text Present
    
    PreprocessText --> TFIDF_Transformation : Lowercase, Clean, Lemmatize
    TFIDF_Transformation --> ModelInference : Apply 15,000 Vocab TF-IDF Vectorizer
    ModelInference --> ComputeConfidence : Predict Category with Champion Model
    ComputeConfidence --> ExtractTopKeywords : Compute Feature Contribution Scores
    ExtractTopKeywords --> LogToSQLite : Persist in database/predictions.db
    LogToSQLite --> RenderResultsInUI : Render Category Badge, Meter & Keywords
    RenderResultsInUI --> [*]
```

---

## 3. Sequence Diagram (End-to-End Classification Flow)

```mermaid
sequenceDiagram
    autonumber
    actor User as 👤 User
    participant Streamlit as 💻 Streamlit UI (app.py)
    participant Parser as 📑 Document Parser (document_parser.py)
    participant Preprocessor as 🧹 Preprocessor (preprocessing.py)
    participant Model as 🧠 Predict Engine (predict.py)
    participant DB as 🗄️ SQLite DB (database.py)

    User ->> Streamlit: Uploads document file (e.g. invoice.pdf)
    activate Streamlit
    Streamlit ->> Parser: parse_document(file_bytes, filename)
    activate Parser
    Parser ->> Parser: Validate file format & size
    Parser ->> Parser: Extract text using PyMuPDF / python-docx
    Parser -->> Streamlit: Clean extracted raw text
    deactivate Parser

    Streamlit ->> Model: predict_document(extracted_text, filename)
    activate Model
    Model ->> Preprocessor: preprocess_text(extracted_text)
    activate Preprocessor
    Preprocessor -->> Model: Normalized, lemmatized clean tokens
    deactivate Preprocessor

    Model ->> Model: Transform text via TF-IDF Vectorizer
    Model ->> Model: Predict category & calculate calibrated probabilities
    Model ->> Model: Extract top influential keyword features
    Model -->> Streamlit: Prediction Result (Category, Confidence, Keywords)
    deactivate Model

    Streamlit ->> DB: insert_prediction(filename, category, confidence, keywords)
    activate DB
    DB -->> Streamlit: Record ID (Audit confirmed)
    deactivate DB

    Streamlit -->> User: Display Predicted Category, Confidence Meter & Keywords
    deactivate Streamlit
```

---

## 4. System Architecture Diagram

```mermaid
graph TB
    subgraph Presentation_Layer [Presentation Layer]
        UI1[📊 Executive Dashboard]
        UI2[📑 Document Classifier]
        UI3[📈 Model Analytics & Metrics]
        UI4[🔍 Dataset Corpus Explorer]
        UI5[📜 Prediction Audit History]
    end

    subgraph Ingestion_and_Parsing [Ingestion & Extraction Layer]
        P1[PyMuPDF PDF Engine]
        P2[python-docx Word Engine]
        P3[Multi-encoding TXT Reader]
        VAL[Security & Size Validator]
    end

    subgraph NLP_Pipeline [NLP & Feature Engineering Layer]
        PRE[Whitespace & Business Symbol Normalizer]
        LEM[WordNet / Fallback Lemmatizer]
        STOP[Domain-Preserving Stopword Filter]
        TFIDF[Sublinear TF-IDF Vectorizer (15,000 Features)]
    end

    subgraph Machine_Learning_Core [Machine Learning & Explainability Core]
        M1[Multinomial Naive Bayes]
        M2[Logistic Regression L2]
        M3[Linear Support Vector Machine]
        CAL[CalibratedClassifierCV]
        EXP[Feature Coefficient Attribution Engine]
    end

    subgraph Storage_and_Audit [Persistence & Storage Layer]
        ART[models/ Serialized Artifacts (.pkl, .json)]
        DB[(database/predictions.db - SQLite)]
        DATA[(data/dataset.csv - 4,000 Records)]
    end

    Presentation_Layer --> Ingestion_and_Parsing
    Ingestion_and_Parsing --> NLP_Pipeline
    NLP_Pipeline --> Machine_Learning_Core
    Machine_Learning_Core --> Storage_and_Audit
    Storage_and_Audit --> Presentation_Layer
```

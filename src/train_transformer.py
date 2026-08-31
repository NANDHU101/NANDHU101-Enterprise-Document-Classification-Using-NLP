"""
Advanced NLP Model: DistilBERT Fine-Tuning Pipeline (Optional)

================================================================================
Academic & Technical Theoretical Context:
================================================================================
1. What is BERT?
   BERT (Bidirectional Encoder Representations from Transformers) is a pretrained 
   language model introduced by Devlin et al. (Google AI, 2018). Unlike traditional 
   directional models (which read text left-to-right or right-to-left), BERT reads 
   the entire sequence simultaneously using multi-head self-attention, capturing 
   deep bidirectional contextual representations of words based on surrounding context.

2. What is DistilBERT?
   DistilBERT (Sanh et al., Hugging Face, 2019) is a distilled version of BERT. 
   Using knowledge distillation (where a compact 'student' network learns to reproduce 
   the probability distribution of a large 'teacher' BERT network), DistilBERT retains 
   97% of BERT's language understanding capabilities while having 40% fewer parameters 
   (66M vs 110M) and running 60% faster.

3. Why are Transformers Useful for Enterprise Documents?
   - Context Sensitivity: Traditional n-grams treat words as isolated tokens, missing 
     subtle contextual cues (e.g. "order of goods" vs "order of the court").
   - Long-range dependencies: Transformers model relationships between distant clauses 
     in legal agreements and policies.
   - Transfer Learning: Pretrained on massive corpora (BookCorpus, Wikipedia), allowing 
     high performance even with limited domain-specific data.

4. TF-IDF vs. Transformers:
   - TF-IDF + Classical ML: Extremely fast, lightweight, runs in milliseconds on any CPU, 
     requires minimal memory, and excels at keyword-heavy enterprise classification.
   - Transformers: Captures nuanced semantics and syntax, but requires significantly 
     more compute (GPU recommended), larger memory footprint, and higher latency.

5. Computational Requirements:
   - Training: Recommended GPU (NVIDIA RTX / CUDA with >= 8GB VRAM) or Apple Silicon MPS. 
     On CPU, training 4,000 documents takes ~25-45 minutes.
   - Inference: ~15-50ms on GPU, ~100-300ms on modern CPU.
================================================================================
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    DATASET_CSV_PATH,
    MODELS_DIR,
    setup_logger
)

logger = setup_logger("TransformerPipeline")


def train_distilbert(
    dataset_path: Path = DATASET_CSV_PATH,
    output_dir: Path = MODELS_DIR / "distilbert_model",
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 256
) -> None:
    """
    Fine-tune DistilBERT on enterprise document text.
    Handles environment check and imports gracefully.
    """
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            DistilBertTokenizerFast,
            DistilBertForSequenceClassification,
            Trainer,
            TrainingArguments,
            EarlyStoppingCallback
        )
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder
    except ImportError as e:
        logger.warning(
            f"Transformer dependencies missing ({e}).\n"
            "To train DistilBERT, install optional packages:\n"
            "  pip install torch transformers datasets accelerate\n"
            "The standard TF-IDF + Classical ML pipeline is fully operational."
        )
        return

    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}. Please run 'python src/generate_dataset.py' first.")
        return

    logger.info("Loading dataset for DistilBERT fine-tuning...")
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=["text", "category"])

    label_encoder = LabelEncoder()
    df["label"] = label_encoder.fit_transform(df["category"])
    num_labels = len(label_encoder.classes_)

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    logger.info(f"Split data into {len(train_df)} train and {len(val_df)} validation samples.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using compute device: {device.upper()}")

    model_name = "distilbert-base-uncased"
    logger.info(f"Loading pretrained tokenizer: {model_name}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)

    class EnterpriseDocDataset(Dataset):
        def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int):
            self.texts = list(texts)
            self.labels = list(labels)
            self.tokenizer = tokenizer
            self.max_len = max_len

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, item):
            text = str(self.texts[item])
            inputs = self.tokenizer(
                text,
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            item_dict = {key: val.squeeze(0) for key, val in inputs.items()}
            item_dict["labels"] = torch.tensor(self.labels[item], dtype=torch.long)
            return item_dict

    train_dataset = EnterpriseDocDataset(train_df["text"].values, train_df["label"].values, tokenizer, max_length)
    val_dataset = EnterpriseDocDataset(val_df["text"].values, val_df["label"].values, tokenizer, max_length)

    logger.info(f"Initializing {model_name} for sequence classification with {num_labels} classes...")
    model = DistilBertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={i: c for i, c in enumerate(label_encoder.classes_)},
        label2id={c: i for i, c in enumerate(label_encoder.classes_)}
    )

    def compute_metrics(eval_pred):
        from sklearn.metrics import accuracy_score, f1_score
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="weighted")
        return {"accuracy": acc, "f1_weighted": f1}

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        logging_steps=50,
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    logger.info("Starting DistilBERT fine-tuning...")
    trainer.train()

    # Save fine-tuned model and tokenizer
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info(f"DistilBERT fine-tuned model successfully saved to: {output_dir}")


if __name__ == "__main__":
    train_distilbert()

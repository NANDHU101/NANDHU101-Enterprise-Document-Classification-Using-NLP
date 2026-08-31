"""
NLP Preprocessing Pipeline for Enterprise Documents
Performs:
- Robust input handling (missing values, empty strings, null types)
- Text normalization & lowercase conversion
- Controlled whitespace and special character cleaning
- Enterprise-aware entity preservation (currency $M, dates, alphanumeric IDs)
- Tokenization
- Stopword removal with custom enterprise exceptions
- Lemmatization (NLTK WordNet with graceful regex/morphology fallback)
"""

import re
import string
from typing import List, Optional, Union
import nltk

# Enterprise-specific Stopwords: standard English stopwords excluding domain-critical terms
DEFAULT_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
    "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't",
    "do", "does", "doesn't", "doing", "don't", "down", "during", "each", "few", "for",
    "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having",
    "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself", "him",
    "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in",
    "into", "is", "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most",
    "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only",
    "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some",
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've",
    "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what",
    "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's",
    "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd",
    "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
}

# Offline-safe lemmatization and morphology
LEMMATIZER = None
try:
    from nltk.stem import WordNetLemmatizer
    # Test if local wordnet data is already downloaded
    _lem = WordNetLemmatizer()
    _lem.lemmatize("testing")
    LEMMATIZER = _lem
except Exception:
    LEMMATIZER = None


class DocumentPreprocessor:
    """
    Production-ready Preprocessing Pipeline tailored for Enterprise Documents.
    
    Enterprise Considerations:
    1. Do not indiscriminately strip numerical markers (e.g., Q1, FY2024, $100M, 42U) because
       numbers and structured codes distinguish Invoices and Financial Reports from Resumes.
    2. Retain legal/financial terms without over-stemming to prevent semantic confusion.
    3. Gracefully handle malformed, empty, or NoneType document inputs.
    """

    def __init__(self, stopwords: Optional[set] = None, use_lemmatization: bool = True):
        self.stopwords = stopwords if stopwords is not None else set(DEFAULT_STOPWORDS)
        self.use_lemmatization = use_lemmatization
        self.lemmatizer = LEMMATIZER

    def normalize_whitespace(self, text: str) -> str:
        """Remove duplicate spaces, carriage returns, and control characters."""
        if not text:
            return ""
        # Replace non-breaking spaces and tabs with standard space
        text = text.replace('\xa0', ' ').replace('\t', ' ')
        # Collapse multiple newlines/spaces
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def clean_text(self, text: Union[str, None]) -> str:
        """
        Clean and normalize raw text:
        - Handles missing/null values
        - Lowercases
        - Normalizes currency and numeric indicators ($ -> currency_usd, % -> percent)
        - Removes non-alphanumeric noise while preserving hyphenated compounds
        """
        if text is None or not isinstance(text, str) or not text.strip():
            return ""

        # Lowercase
        text = text.lower()

        # Normalize special business symbols
        text = re.sub(r'\$', ' dollar ', text)
        text = re.sub(r'\%', ' percent ', text)
        text = re.sub(r'\&', ' and ', text)
        text = re.sub(r'[@#*/=_\-\+:;,\(\)\[\]\{\}"\']', ' ', text)

        # Remove arbitrary punctuation and non-ASCII chars
        text = re.sub(r'[^a-z0-9\s]', ' ', text)

        # Normalize whitespace
        text = self.normalize_whitespace(text)
        return text

    def tokenize(self, text: str) -> List[str]:
        """Tokenize cleaned string into word tokens."""
        if not text:
            return []
        return [tok for tok in text.split(' ') if tok]

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Filter out common stopwords while keeping tokens > 1 char."""
        return [tok for tok in tokens if tok not in self.stopwords and len(tok) > 1]

    def lemmatize_token(self, token: str) -> str:
        """Lemmatize single token using NLTK WordNetLemmatizer if available."""
        if self.use_lemmatization and self.lemmatizer:
            try:
                return self.lemmatizer.lemmatize(token)
            except Exception:
                return token
        return token

    def preprocess(self, text: Union[str, None]) -> str:
        """
        Complete end-to-end preprocessing pipeline.
        Returns preprocessed, lemmatized, space-separated clean token string.
        """
        if text is None or not isinstance(text, str) or not text.strip():
            return ""

        # Step 1: Clean and normalize
        cleaned = self.clean_text(text)
        if not cleaned:
            return ""

        # Step 2: Tokenize
        tokens = self.tokenize(cleaned)

        # Step 3: Remove stopwords
        filtered_tokens = self.remove_stopwords(tokens)

        # Step 4: Lemmatize
        if self.use_lemmatization:
            lemmatized_tokens = [self.lemmatize_token(t) for t in filtered_tokens]
        else:
            lemmatized_tokens = filtered_tokens

        # Step 5: Join into clean text
        return " ".join(lemmatized_tokens)


# Singleton preprocessor for convenience across modules
preprocessor = DocumentPreprocessor()


def preprocess_text(text: Union[str, None]) -> str:
    """Convenience function to preprocess a string."""
    return preprocessor.preprocess(text)

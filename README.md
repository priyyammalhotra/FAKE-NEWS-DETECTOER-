# TruthLens AI — Fake News Detection with Linguistic Analysis

A fake news classifier that combines NLP-based linguistic features with classical ML models, and a Watson Assistant layer that explains why a headline was flagged.

## Problem

Fake news detection is not a simple keyword-matching task. Many models overfit to dataset-specific artifacts (e.g., publication source, capitalization) instead of real linguistic signals. This project focuses on genuine textual cues — sentiment extremity, entity consistency, sensational language patterns — rather than shortcuts.

## Dataset

- **Source:** [ISOT Fake News Dataset (GonzaloA/fake_news)](https://huggingface.co/datasets/GonzaloA/fake_news) on HuggingFace.
- **Size:** ~40,000+ total articles (prototype trained on a balanced 2,000 article stratified sample for rapid execution).
- **Class balance:** 50% Fake, 50% Real (Perfectly balanced in our training sample).

## Pipeline

```
raw text → preprocessing (NLTK) → feature extraction (NER, sentiment, POS)
→ TF-IDF vectorization → model training → Watson explanation layer
```

## Technologies Used

| Technology | Category | Purpose |
|---|---|---|
| **Python** | Language | Core programming language for data processing and modeling. |
| **Scikit-Learn** | Machine Learning | Model training (Random Forest, Logistic Regression, KNN), TF-IDF vectorization, and evaluation. |
| **NLTK** | NLP | Tokenization, POS tagging, Named Entity Recognition, Sentiment Analysis (VADER). |
| **Pandas** | Data Handling | DataFrame manipulation, data cleaning, and dataset merging. |
| **HuggingFace Datasets** | Data Source | Downloading and parsing the ISOT fake news dataset. |
| **IBM Watson Assistant** | Interface / Explanation | Conversational AI backend logic for explaining model predictions to end-users. |

## Methodology

1. **Preprocessing** — tokenization, stopword removal, POS tagging (NLTK), and leakage prevention (removing strings like `(Reuters)`).
2. **Feature engineering** — named-entity density, sentiment scores (Negative, Positive, Compound using VADER), and sensational-language markers (adjective/adverb density).
3. **Classification** — comparing Logistic Regression, Random Forest, and K-Nearest Neighbors on fused dense features and TF-IDF sparse matrix.
4. **Evaluation** — precision, recall, F1, ROC-AUC (accuracy alone is misleading).
5. **Explanation layer** — Watson Assistant (or offline Watson-style backend) answers "why was this flagged?" using top contributing features (e.g., Sensationalism Marker, Verifiable Facts Marker).

## Results

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Logistic Regression** | 0.9175 | 0.9175 | 0.9175 | 0.9655 |
| **Random Forest** | 0.9326 | 0.9325 | 0.9325 | 0.9674 |
| **K-Nearest Neighbors** | 0.8266 | 0.8250 | 0.8248 | 0.8954 |

**Best model:** **Random Forest** 
It achieves the highest overall performance across all key metrics (F1-Score: 0.9325, ROC-AUC: 0.9674). Random Forest also handles the combination of dense numeric vectors (our linguistic features) and highly sparse TF-IDF text features effectively, resisting overfitting and managing non-linear feature relationships better than Logistic Regression or KNN. 

## Key Decisions

- **Why Random Forest was selected:** Besides outperforming other models, ensemble methods like Random Forest are robust against the noise often present in textual data and reduce variance, which helps limit false positives (flagging real news as fake), a critical cost in content moderation.
- **Known limitation:** Dataset source bias (e.g., specific political topics may dominate the ISOT dataset, leading to topic-overfitting). While we scrubbed explicit publisher leakages (like `(Reuters)`), some nuanced stylistic elements might remain. Furthermore, calculating NLTK NER features at runtime is slightly computationally heavy.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the data pipeline and model training:**
   ```bash
   python run_pipeline.py
   python classification.py
   ```
3. **Chat with the bot interactively:**
   ```bash
   python watson.py
   ```

## Screenshots

*(Insert your training run output, confusion matrix, and Watson explanation demo here!)*

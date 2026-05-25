# Week 2 — Designing & Implementing Text Classification Strategies

## Overview
Comparative study of two classical NLP classification pipelines — Naive Bayes and SVM — evaluated across multiple feature extraction methods (Bag of Words, TF-IDF, Bigram TF-IDF). SVM with Bigram TF-IDF achieved the best accuracy of **91%**.

## Dataset
- **Twitter Airline Sentiment** (Kaggle) — multi-class tweet sentiment
- **IMDb Movie Reviews** — binary positive/negative sentiment
- Both datasets are publicly available and well-labelled

## Results

| Model | Feature Method | Accuracy | Precision | F1-Score |
|-------|---------------|----------|-----------|----------|
| Naive Bayes | Bag of Words | 78% | — | — |
| Naive Bayes | TF-IDF | 82% | 80% | 79% |
| SVM | Bag of Words | 84% | — | — |
| SVM | TF-IDF | 89% | 88% | 88% |
| **SVM** | **Bigram TF-IDF** | **91%** | — | — |

**Best model: SVM + Bigram TF-IDF → 91% accuracy**

## Classification Pipeline
1. **Problem definition** — multi-class and binary sentiment classification
2. **Dataset selection** — Twitter Airline + IMDb reviews
3. **Preprocessing** — lowercase, URL removal, tokenization, stopword removal, lemmatization
4. **Feature extraction** — BoW baseline, TF-IDF, Bigram TF-IDF
5. **Model training** — Naive Bayes (baseline) and SVM on 80/20 train-test split
6. **Evaluation** — accuracy, precision, recall, F1, cross-validation, confusion matrix
7. **Improvement plan** — LSTM / BERT fine-tuning, hyperparameter tuning

## Challenges & Solutions
| Challenge | Solution |
|-----------|----------|
| Noisy & imbalanced data | SMOTE resampling + improved preprocessing |
| Overfitting risk | Regularization + 5-fold cross-validation |

## Project Structure
```
week2/
├── Text_Classification.ipynb    # Main notebook
├── requirements.txt
└── README.md
```

## Setup & Run
```bash
pip install -r requirements.txt
jupyter notebook Week2_Text_Classification.ipynb
```

## Skills Demonstrated
`scikit-learn` · `TF-IDF` · `SVM` · `Naive Bayes` · `cross-validation` · `confusion matrix` · `SMOTE`

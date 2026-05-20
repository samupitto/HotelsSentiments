# Hotel Reviews — Multi-Task Sentiment & Score Prediction

Deep Learning exam project by **Samuele Pittore** (19/06/2025).

A multi-input, multi-output neural network that jointly predicts the **sentiment** (good/bad) and the **numerical score** of hotel reviews, trained on a real-world hotel reviews dataset.

---

## Problem

Given a hotel review, predict simultaneously:
- **Sentiment** (binary classification — Good / Bad review)
- **Score** (regression — numerical rating)

---

## Architecture

The model is a hybrid architecture combining sequential and tabular inputs:

| Input | Preprocessing | Branch |
|---|---|---|
| Review Text | Word2Vec CBOW embeddings + padding | Bidirectional LSTM stack |
| Hotel Name | One-hot encoding (custom encoder) | Dense layer |
| Review Year | Min-max scaling to [0, 1] | Dense layer |

The three branches are concatenated and fed into two output heads:
- **Sentiment head** — Dense(1, sigmoid) → Binary Cross-Entropy
- **Score head** — Dense(1, sigmoid or tanh) → MSE

A simple **baseline model** (logistic + linear regression on flattened review text only) is trained alongside the main model for comparison.

---

## Evaluation

**Stratified K-Fold Cross Validation** (k=5) is used to assess generalisation. The dataset is partitioned into 5 non-overlapping folds preserving the class distribution, so every sample appears in the test set exactly once. Results are reported as **mean ± standard deviation** across folds for both accuracy (sentiment) and MSE (score).

---

## Key Implementation Details

- **Word2Vec** trained fold-by-fold on the training corpus only (no data leakage)
- Custom `One_hot_encoder` and `Date_standardizer` with `fit` / `transform` / `fit_transform` interface to avoid leakage across folds
- Preprocessing pipeline (`Preprocess_Pipeline`) re-initialised at each fold
- Baseline model uses a separate Keras `Input` tensor per fold to avoid shared computation graph nodes
- Hyperparameters (LSTM units, dropout, learning rate, etc.) are centralised in the `hparams` dictionary

---

## Dataset

Downloaded automatically from the course server (`frasca.di.unimi.it`). Contains hotel reviews with fields: `Hotel_Name`, `Review`, `Review_Date`, `Review_Score`, `Review_Type`.

---

## Requirements

```
tensorflow
pandas
numpy
scikit-learn
word2vec
```

Install with:
```bash
pip install tensorflow pandas numpy scikit-learn word2vec
```

---

## Usage

Open `HotelsSentiments.ipynb` in Jupyter or Google Colab and run all cells sequentially. Hyperparameters can be tuned via the `hparams` dictionary and the `k_folds` / `epochs` variables in the last cell.

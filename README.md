# Sentinel — Deep Learning Toxic Chat Moderator

An LSTM-based NLP model that automatically moderates in-game text chat, classifying messages into six toxicity categories: **Toxic, Severe Toxic, Obscene, Threat, Insult,** and **Identity Hate**.

Traditional word-filters (regex matching) fail because players bypass them with misspellings or context-dependent sarcasm. Sentinel reads the *sequence* and *context* of words instead of flagging isolated bad words — so it can tell the difference between "that was a sick play!" and "you make me sick."

> **Academic context:** This project was built as a coursework assignment for a **Neural Networks** course. It is intended as a learning exercise demonstrating a full deep-learning NLP pipeline, not as a production-ready moderation system.

---

## Project Overview

The pipeline runs end-to-end in a Jupyter notebook, from raw data to a trained model with full evaluation:

1. **Data acquisition** — Kaggle Toxic Comment Classification Challenge dataset
2. **NLP preprocessing** — text cleaning, tokenization, padding to a fixed length
3. **Model architecture** — an LSTM network built in PyTorch
4. **Training** — with an 80/20 train/test split to measure real generalization
5. **Live inference** — a function to judge any custom message
6. **Exploratory data analysis** — Seaborn visualizations of attribute relationships
7. **Training curves** — train-vs-test loss and accuracy over epochs
8. **Evaluation** — per-category confusion matrices and a classification report

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10 |
| Data processing | Pandas, NumPy, Collections |
| Deep learning | PyTorch |
| Visualization | Seaborn, Matplotlib |
| Evaluation | scikit-learn |
| Hardware acceleration | Apple Silicon Metal Performance Shaders (MPS) |

The model is explicitly coded to train on the Mac's GPU via MPS, falling back to CPU if MPS is unavailable.

---

## Model Architecture

```
Embedding (vocab=10,000 → 64 dims)
        │
      LSTM (hidden=128)
        │
   Linear (128 → 6)
        │
     Sigmoid  →  6 independent probabilities
```

An LSTM was chosen over a CNN or dense network because its memory cells retain earlier words while reading a sentence left to right, allowing it to capture context and sentiment. The final layer maps to six outputs, each squashed to a 0–1 probability by a sigmoid (multi-label classification — a comment can belong to several categories at once).

---

## How to Run

1. Download `train.csv` from the [Kaggle Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data) and place it in the project folder.
2. Install dependencies:
   ```bash
   pip install torch pandas numpy seaborn matplotlib scikit-learn
   ```
3. Open the notebook and run the cells **top to bottom** — each phase depends on names defined in earlier ones.
4. Once training finishes, test the model live:
   ```python
   judge_my_message("you are absolute trash, uninstall the game idiot")
   ```

### Example output

```
Message: "you are absolute trash, uninstall the game idiot"
Sentinel's Verdict:
- Toxic:         87.3% (!)
- Severe Toxic:   4.1%
- Obscene:       71.8% (!)
- Threat:         1.2%
- Insult:        82.5% (!)
- Identity Hate:  2.0%
```

The `(!)` flag marks any category above 50%.

---

## Results & Findings

The model handles the **common** toxicity categories well and the **rare** ones poorly — a direct consequence of class imbalance in the dataset.

| Category | Recall (test set) | Notes |
|----------|------------------|-------|
| toxic | ~75% | Solid |
| obscene | ~78% | Solid |
| insult | ~65% | Acceptable |
| severe_toxic | ~25% | Weak — few training examples |
| identity_hate | ~27% | Weak — few training examples |
| threat | ~27% | Weak — fewer than 500 examples |

### Key insights from the analysis

- **Attribute correlation:** `obscene`–`insult` (0.74), `toxic`–`obscene` (0.68) and `toxic`–`insult` (0.65) form a tightly linked cluster, while `threat` behaves almost independently of the others.
- **Obscene implies toxic:** ~94% of obscene comments are also toxic, but not the reverse.
- **Overfitting:** train-vs-test curves show the model starts memorizing the training data after roughly **epoch 3** — test loss begins rising while train loss keeps falling.

---

## What I Would Improve

This was a learning project, and reviewing it surfaced several things I would do differently next time:

- **Add early stopping.** The training curves clearly show overfitting after ~3 epochs. The model should stop training when test loss stops improving, rather than running a fixed 10 epochs.
- **Handle class imbalance.** Rare categories (`threat`, `severe_toxic`, `identity_hate`) are badly under-predicted because they have so few examples. A weighted loss function (`pos_weight` in `BCEWithLogitsLoss`) or oversampling the minority classes would likely improve their recall.
- **Add a validation set.** The project uses a simple train/test split. A proper three-way split (train/validation/test) — or k-fold cross-validation — would give more reliable tuning and a less optimistic final estimate.
- **Tune the decision threshold per category.** A fixed 0.5 cutoff is used for every category. Lowering the threshold for rare classes would trade some precision for much-needed recall.
- **Use pre-trained embeddings.** The embedding layer is trained from scratch. Starting from GloVe or word2vec vectors, or moving to a Transformer model like BERT, would almost certainly outperform a from-scratch LSTM.
- **Increase the vocabulary and sequence length.** Capping at 10,000 words and 50 tokens discards a lot of information; longer comments get truncated. Larger limits (or subword tokenization) would lose less.
- **Report F1 instead of raw accuracy.** Per-label accuracy looks misleadingly high (>95%) because most comments are non-toxic. F1 and recall per category are the honest metrics for imbalanced multi-label data.
- **Save and version the model and vocabulary.** Persisting the trained weights (`.pth`) and the `vocab` dictionary together would make the model reusable without retraining and avoid mismatches.

---

## Repository Structure

```
.
├── toxic_moderator.ipynb     # main notebook (all phases)
├── train.csv                 # dataset (download from Kaggle — not included)
├── sentinel_model.pth        # saved model weights (optional)
└── README.md
```

> **Note:** `train.csv` is not included in this repository due to its size and licensing. Download it from the Kaggle link above.

---

## Dataset

[Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) — thousands of real-world internet comments, each labeled with binary flags across the six toxicity categories.

# Political Tweet Sentiment Classifier

Logistic regression classifier distinguishing between two tweet categories using bag-of-words features, with hyperparameter tuning via grid search cross-validation.

## Approach

- Vectorized tweet text with `CountVectorizer` (bag of words, ~9,000 vocabulary terms).
- Trained a baseline `LogisticRegression` classifier.
- Tuned `penalty` (L1/L2) and regularization strength `C` via `GridSearchCV` with 10-fold cross-validation.

## A note on the results

Cross-validation score on the tuned model reached **~98.7%**, but held-out test accuracy came in far lower (**~29%**) — a textbook case of the training/keyword-tweet distributions not matching the general-tweet distribution, and a good reminder that CV score alone isn't sufficient evidence a model will generalize. Worth digging into: comparing the vocabulary overlap between the general-tweets and keyword-tweets sets, and considering more robust text features (TF-IDF, n-grams, or embeddings) that generalize better across differing tweet distributions.

## Files

| File | Description |
|---|---|
| `LogisticRegression.ipynb` | Full notebook — vectorization, baseline model, grid search tuning, evaluation |
| `general-tweets.txt` | Training set (tab-separated: label, tweet text) |

## Run it

```bash
pip install pandas scikit-learn
jupyter notebook LogisticRegression.ipynb
```

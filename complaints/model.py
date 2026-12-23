"""Complaint classifiers that can say "not sure".

TfidfModel      matches words
EmbeddingModel  matches meaning
BlendModel      averages the two
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from complaints.embeddings import Embedder

NOT_SURE = "Not sure (send to a person)"


def make_classifier(strength: float) -> LogisticRegression:
    """Logistic regression. scikit-learn 1.10 renamed C to alpha (alpha = 1/C)."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1 / strength, max_iter=300)
    return LogisticRegression(C=strength, max_iter=300)


class BaseModel:
    """What every model shares: predicting, abstaining and finding similar cases."""

    threshold = 0.0

    def predict(self, texts):
        """Return the best label and its confidence for each text."""
        scores = self.probabilities(texts)
        return self.classes_[scores.argmax(axis=1)], scores.max(axis=1)

    def top(self, texts, k: int = 3):
        """Return the k best labels for each text, best first."""
        order = np.argsort(-self.probabilities(texts), axis=1)[:, :k]
        return self.classes_[order]

    def choose_threshold(self, frame, target_accuracy: float = 0.90) -> bool:
        """Answer as often as possible while staying at the target accuracy.

        Uses validation data only. Returns False if the target is out of reach.
        """
        labels, confidence = self.predict(frame["text"])
        order = np.argsort(-confidence)
        correct = (labels == frame["issue"].to_numpy())[order]
        accuracy = np.cumsum(correct) / np.arange(1, len(correct) + 1)
        enough = np.arange(1, len(correct) + 1) >= min(50, len(correct))
        good = np.flatnonzero((accuracy >= target_accuracy) & enough)
        self.threshold = float(confidence[order][good[-1]]) if len(good) else 1.01
        return bool(len(good))

    def similar(self, text: str, k: int = 3):
        """Most similar past complaints, so a person can check the answer."""
        scores = self.similarity(text)
        best = np.argsort(-scores)[:k]
        best = best[scores[best] > 0]
        return self.library.iloc[best].assign(similarity=scores[best])


class SingleModel(BaseModel):
    """One way of turning text into numbers, plus logistic regression."""

    strength = 5.0

    def __init__(self, min_label_count: int = 20):
        self.min_label_count = min_label_count

    def fit(self, frame):
        # Issues too rare to learn are left out of training, but stay in the
        # test set, where they count as mistakes unless the model abstains.
        counts = frame["issue"].value_counts()
        frame = frame[frame["issue"].isin(counts[counts >= self.min_label_count].index)]
        if frame["issue"].nunique() < 2:
            raise ValueError("need at least two issues with enough examples")
        self.library = frame[["id", "date", "company", "issue", "text"]].reset_index(drop=True)
        self.matrix = self.fit_features(frame["text"])
        self.classifier = make_classifier(self.strength).fit(self.matrix, frame["issue"])
        self.classes_ = self.classifier.classes_
        return self

    def probabilities(self, texts):
        return self.classifier.predict_proba(self.features(texts))


class TfidfModel(SingleModel):
    # Texts with fewer known words and phrases than this always go to a person.
    # Without it, two common words can look like strong evidence.
    min_terms = 0

    def __init__(self, min_label_count: int = 20, max_features: int = 50_000, min_df: int = 2):
        super().__init__(min_label_count)
        self.max_features, self.min_df = max_features, min_df

    def predict(self, texts):
        texts = list(texts)
        labels, confidence = super().predict(texts)
        known = (self.features(texts) != 0).sum(axis=1)
        return labels, np.where(np.asarray(known).ravel() < self.min_terms, 0.0, confidence)

    def shrink(self):
        """Drop the stored complaints so the file is small and safe to publish."""
        self.library = self.matrix = None
        self.classifier.coef_ = self.classifier.coef_.astype(np.float32)
        return self

    def fit_features(self, texts):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=self.min_df, max_features=self.max_features,
            sublinear_tf=True, stop_words="english",
        )
        return self.vectorizer.fit_transform(texts)

    def features(self, texts):
        return self.vectorizer.transform(texts)

    def similarity(self, text):
        return (self.matrix @ self.features([text]).T).toarray().ravel()


class EmbeddingModel(SingleModel):
    strength = 10.0

    def __init__(self, min_label_count: int = 20, embedder=None):
        super().__init__(min_label_count)
        self.embedder = embedder or Embedder()

    def fit_features(self, texts):
        return self.embedder(texts)

    def features(self, texts):
        return self.embedder(texts)

    def similarity(self, text):
        return self.matrix @ self.features([text])[0]


class BlendModel(BaseModel):
    """Average two fitted models that were trained on the same data."""

    def __init__(self, first: SingleModel, second: SingleModel):
        if list(first.classes_) != list(second.classes_):
            raise ValueError("models must be trained on the same issues")
        self.first, self.second = first, second
        self.classes_, self.library = first.classes_, first.library

    def probabilities(self, texts):
        return (self.first.probabilities(texts) + self.second.probabilities(texts)) / 2

    def similarity(self, text):
        return (self.first.similarity(text) + self.second.similarity(text)) / 2

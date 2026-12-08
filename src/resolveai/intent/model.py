"""Intent model wrapper (kept in its own module so saved models load anywhere)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from resolveai import config


class EmbeddingClassifier:
    """Sentence-transformer encoder + logistic regression head."""

    def __init__(self, model_name: str = config.INTENT_EMBED_MODEL, C: float = 10.0):
        self.model_name = model_name
        self.C = C
        self._encoder = None
        self.clf = LogisticRegression(C=C, max_iter=3000)

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def encode(self, texts) -> np.ndarray:
        return self.encoder.encode(list(texts), batch_size=128, normalize_embeddings=True,
                                   show_progress_bar=False)

    def fit_embeddings(self, X: np.ndarray, y) -> EmbeddingClassifier:
        self.clf.fit(X, y)
        return self

    def predict_proba_embeddings(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self.encode(texts))

    @property
    def classes_(self):
        return self.clf.classes_

    def __getstate__(self):  # don't pickle the encoder weights
        state = self.__dict__.copy()
        state["_encoder"] = None
        return state

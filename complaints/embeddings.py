"""Turn text into meaning vectors with a small model that runs on your computer."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, cache_dir: Path = Path("data/embeddings"), name: str = MODEL_NAME):
        self.cache_dir = Path(cache_dir)
        self.name = name
        self._model = None

    def __getstate__(self):
        # Save the settings, not the large neural network, with our model file.
        return {**self.__dict__, "_model": None}

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.name)
        return self._model.encode(
            texts, batch_size=64, normalize_embeddings=True,
            show_progress_bar=len(texts) > 500,
        )

    def __call__(self, texts) -> np.ndarray:
        texts = list(texts)
        if len(texts) < 100:
            return np.asarray(self._encode(texts), dtype=np.float32)
        # Large batches are slow, so keep them on disk for the next run.
        key = hashlib.sha256("\0".join([self.name, *texts]).encode()).hexdigest()[:16]
        path = self.cache_dir / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = np.asarray(self._encode(texts), dtype=np.float32)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np


class Embedder:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.model = None
        self.error: str | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.model is not None

    def load(self) -> bool:
        if self.model is not None:
            return True
        with self._lock:
            if self.model is not None:
                return True
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(str(self.model_path), device="cpu")
                self.error = None
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            return self.model is not None

    def encode(self, texts: list[str]) -> np.ndarray | None:
        if not self.load():
            return None
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

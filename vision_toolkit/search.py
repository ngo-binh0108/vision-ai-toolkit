"""Semantic image search over a local folder using CLIP embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

from .utils import ImageLike, list_images, load_image


class ImageIndex:
    """In-memory vector index of a folder of images. Query with text or with another image."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.paths: list[Path] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def build(self, folder: Union[str, Path], batch_size: int = 16) -> int:
        """Embed every readable image under `folder`. Returns the number indexed."""
        paths, images = [], []
        for path in list_images(folder):
            try:
                images.append(load_image(path))
                paths.append(path)
            except Exception:  # unreadable or corrupt file: skip it
                continue
        self.paths = paths
        self.embeddings = (
            self.encoder.embed_images(images, batch_size=batch_size) if images else np.zeros((0, 0), np.float32)
        )
        return len(self.paths)

    def search_text(self, query: str, k: int = 5) -> list[tuple[Path, float]]:
        return self._top_k(self.encoder.embed_texts([query])[0], k)

    def search_image(self, image: ImageLike, k: int = 5) -> list[tuple[Path, float]]:
        return self._top_k(self.encoder.embed_images([image])[0], k)

    def _top_k(self, vector: np.ndarray, k: int) -> list[tuple[Path, float]]:
        if not self.paths:
            return []
        scores = self.embeddings @ vector
        order = np.argsort(-scores)[: max(k, 0)]
        return [(self.paths[i], float(scores[i])) for i in order]

    def save(self, file: Union[str, Path]) -> None:
        np.savez(file, paths=np.array([str(p) for p in self.paths]), embeddings=self.embeddings)

    def load(self, file: Union[str, Path]) -> int:
        data = np.load(file, allow_pickle=False)
        self.paths = [Path(p) for p in data["paths"]]
        self.embeddings = data["embeddings"]
        return len(self.paths)

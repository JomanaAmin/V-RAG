#!/usr/bin/env python3
"""Medical retrieval over the existing BGE-M3 index.

Reads exactly the assets that `Serving/app.py` reads and scores the same way
(cosine similarity as `vectors @ normalized_query_vector`):
  chunks.jsonl        one JSON object per line, keyed by `chunk_id`
  chunk_ids.json      list of chunk IDs, row-aligned with embeddings.npy
  embeddings.npy      2-D float array, opened with mmap_mode="r"

Paths default to the layout under $RAG_PIPELINE_DIR (the `Data Pipeline` folder; default: the current
directory). The embedding model is loaded on first use, so code that never asks a medical question
never pays for it. Call `load_embedder()` to load it up front.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

PIPELINE_DIR = Path(os.getenv("RAG_PIPELINE_DIR", "."))
DEFAULT_CHUNKS_PATH = PIPELINE_DIR / "Chunking" / "rag_dataset" / "chunks.jsonl"
DEFAULT_EMBEDDINGS_DIR = PIPELINE_DIR / "Evaluation" / "Retrieval" / "embeddings" / "BAAI__bge-m3"
DEFAULT_EMBEDDINGS_PATH = DEFAULT_EMBEDDINGS_DIR / "embeddings.npy"
DEFAULT_CHUNK_IDS_PATH = DEFAULT_EMBEDDINGS_DIR / "chunk_ids.json"
DEFAULT_MODEL_NAME = os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-m3")
DEFAULT_DEVICE = os.getenv("RAG_EMBEDDING_DEVICE", "cpu")


class MedicalRetriever:
    def __init__(self,
                 chunks_path: Path | str = DEFAULT_CHUNKS_PATH,
                 embeddings_path: Path | str = DEFAULT_EMBEDDINGS_PATH,
                 chunk_ids_path: Path | str = DEFAULT_CHUNK_IDS_PATH,
                 model_name: str = DEFAULT_MODEL_NAME,
                 device: str = DEFAULT_DEVICE,
                 embedder: Any | None = None) -> None:
        """`embedder` is any object with `encode(...)` and `get_sentence_embedding_dimension()`;
        pass one to reuse a loaded model (or a stub in tests)."""
        chunks_path, embeddings_path, chunk_ids_path = Path(chunks_path), Path(embeddings_path), Path(chunk_ids_path)
        for path in (chunks_path, embeddings_path, chunk_ids_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required RAG asset not found: {path}")

        with chunks_path.open(encoding="utf-8") as f:
            self.chunks: dict[str, dict[str, Any]] = {
                row["chunk_id"]: row for row in (json.loads(line) for line in f if line.strip())}
        self.chunk_ids: list[str] = json.loads(chunk_ids_path.read_text(encoding="utf-8"))
        self.vectors = np.load(embeddings_path, mmap_mode="r")

        if self.vectors.ndim != 2:
            raise ValueError("Saved embeddings must be a two-dimensional array")
        if len(self.chunk_ids) != len(self.vectors):
            raise ValueError("Embedding rows do not match the saved chunk ID list")
        if any(chunk_id not in self.chunks for chunk_id in self.chunk_ids):
            raise ValueError("Embedding index contains chunk IDs missing from chunks.jsonl")

        self.model_name, self.device = model_name, device
        self._embedder = None
        if embedder is not None:
            self._set_embedder(embedder)

    def _set_embedder(self, embedder: Any) -> None:
        dim_fn = getattr(embedder, "get_sentence_embedding_dimension", None) or embedder.get_embedding_dimension
        if dim_fn() != self.vectors.shape[1]:
            raise ValueError("Query embedding dimension does not match the saved vectors")
        self._embedder = embedder

    def load_embedder(self) -> Any:
        """Load the sentence-transformers model once (no-op if already loaded) and check its dimension."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as err:
                raise ImportError("sentence-transformers is required: pip install sentence-transformers") from err
            self._set_embedder(SentenceTransformer(self.model_name, device=self.device))
        return self._embedder

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            raise ValueError("query must not be blank")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        query_vector = self.load_embedder().encode(
            [query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.vectors @ query_vector
        k = min(top_k, len(scores))
        if k == 0:
            return []
        best = np.argpartition(scores, -k)[-k:]
        top_indices = best[np.argsort(scores[best])[::-1]]  # best first

        results = []
        for index in top_indices:
            chunk_id = self.chunk_ids[int(index)]
            chunk = self.chunks[chunk_id]
            results.append({
                "chunk_id": chunk_id,
                "source_id": chunk.get("source_id"),
                "title": chunk.get("title"),
                "url": chunk.get("url"),
                "score": float(scores[index]),
                "text": chunk.get("contextualized_text") or chunk.get("text", ""),
            })
        return results

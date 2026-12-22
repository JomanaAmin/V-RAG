import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Literal, Optional

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

# --- Defaults (anchored to __file__ so imports work from any directory) ---
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_QDRANT_PATH = BASE_DIR / "stores" / "qdrant_medical"
DEFAULT_COLLECTION = "medical_corpus"
EMBED_MODEL = "BAAI/bge-m3"

# Optional: if your medical Qdrant uses named vectors ("dense" / "sparse")
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Arabic/English normalization for sparse BM25 query encoding
_ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")
_TOKEN_RE = re.compile(r"[\u0621-\u064Aa-z0-9]+")


def normalize_text(text: str) -> str:
    text = text.lower()
    text = _ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(normalize_text(text))


def encode_bm25_query(query_text: str, vocab: Dict[str, int]) -> models.SparseVector:
    counts = Counter(tokenize(query_text))
    indices: List[int] = []
    values: List[float] = []
    for tok, tf in counts.items():
        if tok in vocab:
            indices.append(vocab[tok])
            values.append(float(tf))
    return models.SparseVector(indices=indices, values=values)


class MedicalRetriever:
    """Retrieves Alzheimer's/dementia medical chunks from Qdrant.

    Supports:
      - mode="dense"  : semantic vector search (BAAI/bge-m3)
      - mode="hybrid" : dense + sparse (BM25) fused with RRF
      - mode="sparse" : sparse BM25-only (useful for ablation)
      - mode="auto"   : hybrid if sparse vectors & vocab exist, else dense
    """

    def __init__(
        self,
        qdrant_path: Path = DEFAULT_QDRANT_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        embed_model_name: str = EMBED_MODEL,
        embed_model: Optional[SentenceTransformer] = None,
        client: Optional[QdrantClient] = None,
        bm25_vocab_path: Optional[Path] = None,
    ) -> None:
        self.qdrant_path = Path(qdrant_path)
        self.collection_name = collection_name

        # Allow passing an already-loaded SentenceTransformer to share VRAM/RAM
        # with the personal Tier 2 retriever.
        self.model = embed_model or SentenceTransformer(embed_model_name)
        self.client = client or QdrantClient(path=str(self.qdrant_path))
        self._owns_client = client is None

        # Inspect collection schema once so both unnamed and named dense vectors work
        info = self.client.get_collection(self.collection_name)
        vectors_cfg = info.config.params.vectors
        self.has_named_dense = isinstance(vectors_cfg, dict) and DENSE_VECTOR_NAME in vectors_cfg
        sparse_cfg = info.config.params.sparse_vectors
        self.has_sparse = isinstance(sparse_cfg, dict) and SPARSE_VECTOR_NAME in sparse_cfg

        vocab_file = bm25_vocab_path or (self.qdrant_path / "bm25_vocab.json")
        self.vocab: Optional[Dict[str, int]] = None
        if vocab_file.is_file():
            self.vocab = json.loads(vocab_file.read_text(encoding="utf-8"))

    def embed_query(self, query: str) -> List[float]:
        return self.model.encode(query, normalize_embeddings=True).tolist()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["auto", "dense", "hybrid", "sparse"] = "auto",
        prefetch_limit: int = 20,
        score_threshold: Optional[float] = None,
    ) -> List[dict]:
        """Return ranked medical chunks as clean dicts for the RAG orchestrator & evaluator."""
        if mode == "auto":
            active_mode = "hybrid" if (self.has_sparse and self.vocab) else "dense"
        else:
            active_mode = mode

        if active_mode in {"hybrid", "sparse"} and not (self.has_sparse and self.vocab):
            raise ValueError(
                f"mode='{active_mode}' requires a sparse vector named '{SPARSE_VECTOR_NAME}' "
                f"and a bm25_vocab.json file in {self.qdrant_path}."
            )

        using_dense = DENSE_VECTOR_NAME if self.has_named_dense else None

        if active_mode == "dense":
            q_dense = self.embed_query(query)
            points = self.client.query_points(
                collection_name=self.collection_name,
                query=q_dense,
                using=using_dense,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
            ).points

        elif active_mode == "sparse":
            q_sparse = encode_bm25_query(query, self.vocab)  # type: ignore[arg-type]
            if not q_sparse.indices:
                return []
            points = self.client.query_points(
                collection_name=self.collection_name,
                query=q_sparse,
                using=SPARSE_VECTOR_NAME,
                limit=top_k,
                with_payload=True,
            ).points

        else:  # hybrid (Dense + BM25 fused with RRF)
            q_dense = self.embed_query(query)
            q_sparse = encode_bm25_query(query, self.vocab)  # type: ignore[arg-type]
            if q_sparse.indices:
                points = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        models.Prefetch(
                            query=q_dense,
                            using=using_dense,
                            limit=max(prefetch_limit, top_k * 3),
                        ),
                        models.Prefetch(
                            query=q_sparse,
                            using=SPARSE_VECTOR_NAME,
                            limit=max(prefetch_limit, top_k * 3),
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=top_k,
                    with_payload=True,
                ).points
            else:
                points = self.client.query_points(
                    collection_name=self.collection_name,
                    query=q_dense,
                    using=using_dense,
                    limit=top_k,
                    score_threshold=score_threshold,
                    with_payload=True,
                ).points

        results: List[dict] = []
        for rank, pt in enumerate(points, start=1):
            payload = pt.payload or {}
            results.append(
                {
                    "rank": rank,
                    "point_id": str(pt.id),
                    "chunk_id": payload.get("chunk_id") or payload.get("id") or str(pt.id),
                    "score": round(float(pt.score), 4),
                    "text": payload.get("text") or payload.get("content") or "",
                    "source": payload.get("source") or payload.get("doc_title") or payload.get("filename") or "",
                    "mode": active_mode,
                    "metadata": payload,
                }
            )
        return results

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test MedicalRetriever (dense / sparse / hybrid).")
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--mode", choices=["auto", "dense", "hybrid", "sparse"], default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    retriever = MedicalRetriever(qdrant_path=args.qdrant_path, collection_name=args.collection)
    hits = retriever.retrieve(args.query, top_k=args.top_k, mode=args.mode)
    retriever.close()

    print(f"\n[MedicalRetriever] mode={args.mode} | hits={len(hits)} | collection={args.collection}")
    for h in hits:
        preview = h["text"].replace("\n", " ")[:180]
        print(f"  #{h['rank']} score={h['score']:.4f} id={h['chunk_id']} src={h['source']}")
        print(f"     {preview}...")


if __name__ == "__main__":
    main()
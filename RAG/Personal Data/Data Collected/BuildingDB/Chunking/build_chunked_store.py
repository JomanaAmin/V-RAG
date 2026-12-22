import argparse
import json
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

# --- Defaults ---
DEFAULT_CHUNKS_PATH = Path("personal_all_chunked.jsonl")
DEFAULT_QDRANT_PATH = Path("stores/qdrant_all_chunked")
DEFAULT_EVAL_PATH = Path("eval_remora_personal.jsonl")
COLLECTION_NAME = "personal_all_chunked"
EMBED_MODEL = "BAAI/bge-m3"

# BM25 document term-frequency parameters (Qdrant computes IDF via Modifier.IDF)
BM25_K1 = 1.2
BM25_B = 0.75

# Arabic normalization regexes
_ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")
_TOKEN_RE = re.compile(r"[\u0621-\u064Aa-z0-9]+")


def normalize_arabic(text: str) -> str:
    """Normalize Arabic variants & diacritics while preserving Latin drug names and numbers."""
    text = text.lower()
    text = _ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(normalize_arabic(text))


def build_bm25_sparse_vectors(texts: List[str]) -> tuple[List[models.SparseVector], Dict[str, int]]:
    tokenized_docs = [tokenize(t) for t in texts]
    avgdl = sum(len(d) for d in tokenized_docs) / max(len(tokenized_docs), 1)

    vocab: Dict[str, int] = {}
    sparse_vectors: List[models.SparseVector] = []

    for tokens in tokenized_docs:
        dl = len(tokens)
        counts = Counter(tokens)
        indices: List[int] = []
        values: List[float] = []

        for tok, tf in counts.items():
            if tok not in vocab:
                vocab[tok] = len(vocab)
            bm25_tf = (tf * (BM25_K1 + 1.0)) / (
                tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl))
            )
            indices.append(vocab[tok])
            values.append(float(bm25_tf))

        sparse_vectors.append(models.SparseVector(indices=indices, values=values))

    return sparse_vectors, vocab


def encode_bm25_query(query_text: str, vocab: Dict[str, int]) -> models.SparseVector:
    counts = Counter(tokenize(query_text))
    indices: List[int] = []
    values: List[float] = []
    for tok, tf in counts.items():
        if tok in vocab:
            indices.append(vocab[tok])
            values.append(float(tf))
    return models.SparseVector(indices=indices, values=values)


def validate_benchmark(eval_path: Path, indexed_ids: Set[str]) -> None:
    if not eval_path.exists():
        print(f"[Validate] Skipped: {eval_path} not found.")
        return

    missing = []
    total = 0
    for line_no, line in enumerate(eval_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        total += 1
        for gid in row["gold_record_ids"]:
            if gid not in indexed_ids:
                missing.append((line_no, row["query_id"], gid))

    if missing:
        print(f"[Validate] FAILED — {len(missing)} missing gold_record_ids:")
        for item in missing[:20]:
            print("  ", item)
    else:
        print(f"[Validate] PASSED — All {total} queries match indexed chunk IDs 100%.")


def run_smoke_test(
    client: QdrantClient,
    model: SentenceTransformer,
    vocab: Dict[str, int],
) -> None:
    sample_query = "إيه هي الحباية اللي باخدها عشان ضغطي وباخدها إمتى؟"
    q_dense = model.encode(sample_query, normalize_embeddings=True).tolist()
    q_sparse = encode_bm25_query(sample_query, vocab)
    pid_filter = models.Filter(
        must=[models.FieldCondition(key="patient_id", match=models.MatchValue(value="P001"))]
    )

    dense_hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_dense,
        using="dense",
        query_filter=pid_filter,
        limit=3,
    ).points

    hybrid_hits = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=q_dense, using="dense", filter=pid_filter, limit=15),
            models.Prefetch(query=q_sparse, using="sparse", filter=pid_filter, limit=15),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=3,
    ).points

    print("\n[Smoke Test — P001]")
    print("  Dense top-3 :", [p.payload["record_id"] for p in dense_hits])
    print("  Hybrid top-3:", [p.payload["record_id"] for p in hybrid_hits])


def main() -> None:
    parser = argparse.ArgumentParser(description="Index chunked personal JSONL into Qdrant (Dense + BM25).")
    parser.add_argument("--chunks-path", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    args = parser.parse_args()

    if not args.chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {args.chunks_path.resolve()}")

    chunks = [
        json.loads(line)
        for line in args.chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = [c["text"] for c in chunks]
    print(f"[Chunks] Loaded {len(chunks)} chunks from {args.chunks_path}.")

    print(f"[Dense] Loading {EMBED_MODEL} and encoding {len(texts)} chunks...")
    model = SentenceTransformer(EMBED_MODEL)
    dense_vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    print("[Sparse] Building Arabic-normalized BM25 sparse vectors...")
    sparse_vectors, vocab = build_bm25_sparse_vectors(texts)

    args.qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(args.qdrant_path))

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=int(dense_vectors.shape[1]),
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )

    points: List[models.PointStruct] = []
    indexed_ids: Set[str] = set()

    for chunk, d_vec, s_vec in zip(chunks, dense_vectors, sparse_vectors):
        rid = chunk["record_id"]
        indexed_ids.add(rid)

        payload = {
            "chunk_id": chunk["chunk_id"],
            "record_id": rid,
            "patient_id": chunk["patient_id"],
            "source_file": chunk["source_file"],
            "section": chunk["section"],
            "text": chunk["text"],
            "metadata": chunk.get("metadata", {}),
        }

        points.append(
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, rid)),
                vector={"dense": d_vec.tolist(), "sparse": s_vec},
                payload=payload,
            )
        )

    client.upsert(collection_name=COLLECTION_NAME, points=points)

    vocab_path = args.qdrant_path / "bm25_vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Qdrant] Built {args.qdrant_path} ({COLLECTION_NAME}) "
        f"with {len(points)} points and {len(vocab)} BM25 vocab terms."
    )

    validate_benchmark(args.eval_path, indexed_ids)
    run_smoke_test(client, model, vocab)
    client.close()


if __name__ == "__main__":
    main()
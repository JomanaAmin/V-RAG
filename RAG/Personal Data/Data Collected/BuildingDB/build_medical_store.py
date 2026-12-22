import argparse
import json
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

# --- Defaults ---
DEFAULT_CHUNKS_PATH = Path("chunks.jsonl")
DEFAULT_QDRANT_PATH = Path("stores/qdrant_medical")
DEFAULT_COLLECTION = "medical_corpus"
EMBED_MODEL = "BAAI/bge-m3"

# BM25 document term-frequency parameters (Qdrant computes IDF via Modifier.IDF)
BM25_K1 = 1.2
BM25_B = 0.75

# Arabic normalization regexes (keeps English clinical terms & numbers intact)
_ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")
_TOKEN_RE = re.compile(r"[\u0621-\u064Aa-z0-9]+")


def normalize_arabic(text: str) -> str:
    text = text.lower()
    text = _ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(normalize_arabic(text))


def build_bm25_sparse_vectors(
    texts: List[str],
) -> Tuple[List[models.SparseVector], Dict[str, int]]:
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


def detect_field(sample: dict, candidates: List[str], label: str) -> str:
    for key in candidates:
        if key in sample and sample[key] is not None:
            return key
    raise KeyError(
        f"Could not detect {label} field. Checked {candidates}; found keys: {list(sample.keys())}"
    )


def run_smoke_test(
    client: QdrantClient,
    collection_name: str,
    model: SentenceTransformer,
    vocab: Dict[str, int],
    query: str,
) -> None:
    q_dense = model.encode(query, normalize_embeddings=True).tolist()
    q_sparse = encode_bm25_query(query, vocab)

    dense_hits = client.query_points(
        collection_name=collection_name,
        query=q_dense,
        using="dense",
        limit=3,
    ).points

    if q_sparse.indices:
        hybrid_hits = client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(query=q_dense, using="dense", limit=15),
                models.Prefetch(query=q_sparse, using="sparse", limit=15),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=3,
        ).points
    else:
        hybrid_hits = dense_hits

    print(f"\n[Smoke Test] Query: {query}")
    print("  Dense top-3 :", [(p.payload.get("chunk_id"), round(p.score, 4)) for p in dense_hits])
    print("  Hybrid top-3:", [(p.payload.get("chunk_id"), round(p.score, 4)) for p in hybrid_hits])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index medical corpus chunks JSONL into local Qdrant (Dense + BM25)."
    )
    parser.add_argument("--chunks-path", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--text-key", type=str, default=None, help="JSONL key for chunk text.")
    parser.add_argument("--id-key", type=str, default=None, help="JSONL key for unique chunk ID.")
    parser.add_argument("--encode-batch-size", type=int, default=32)
    parser.add_argument("--upsert-batch-size", type=int, default=128)
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection if it already exists.",
    )
    args = parser.parse_args()

    if not args.chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {args.chunks_path.resolve()}")

    chunks = [
        json.loads(line)
        for line in args.chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not chunks:
        raise ValueError(f"No valid JSONL records found in {args.chunks_path}.")

    text_key = args.text_key or detect_field(chunks[0], ["text", "content", "chunk_text", "body"], "text")
    id_key = args.id_key or detect_field(chunks[0], ["chunk_id", "id", "record_id", "doc_id"], "ID")
    print(f"[Chunks] Loaded {len(chunks)} chunks from {args.chunks_path} (id_key='{id_key}', text_key='{text_key}').")

    texts = [str(c[text_key]) for c in chunks]

    print(f"[Dense] Loading {EMBED_MODEL} and encoding {len(texts)} chunks...")
    model = SentenceTransformer(EMBED_MODEL)
    dense_vectors = model.encode(
        texts,
        batch_size=args.encode_batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print("[Sparse] Building Arabic-normalized BM25 sparse vectors...")
    sparse_vectors, vocab = build_bm25_sparse_vectors(texts)

    args.qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(args.qdrant_path))

    if client.collection_exists(args.collection):
        if args.recreate:
            client.delete_collection(args.collection)
            print(f"[Qdrant] Deleted existing collection '{args.collection}'.")
        else:
            print(f"[Qdrant] Collection '{args.collection}' already exists; upserting into it.")

    if not client.collection_exists(args.collection):
        client.create_collection(
            collection_name=args.collection,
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
    for idx, (chunk, d_vec, s_vec) in enumerate(zip(chunks, dense_vectors, sparse_vectors)):
        raw_id = str(chunk.get(id_key) or f"med_chunk_{idx}")
        point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"medical:{raw_id}"))

        # Keep all original fields in payload, plus standardized chunk_id & text keys
        payload = dict(chunk)
        payload["chunk_id"] = raw_id
        payload["text"] = str(chunk[text_key])

        points.append(
            models.PointStruct(
                id=point_uuid,
                vector={"dense": d_vec.tolist(), "sparse": s_vec},
                payload=payload,
            )
        )

    for start in range(0, len(points), args.upsert_batch_size):
        batch = points[start : start + args.upsert_batch_size]
        client.upsert(collection_name=args.collection, points=batch)

    vocab_path = args.qdrant_path / "bm25_vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Qdrant] Built {args.qdrant_path} ({args.collection}) "
        f"with {len(points)} points and {len(vocab)} BM25 vocab terms."
    )

    run_smoke_test(
        client,
        args.collection,
        model,
        vocab,
        query="What are the common side effects of donepezil in Alzheimer's disease?",
    )
    client.close()


if __name__ == "__main__":
    main()
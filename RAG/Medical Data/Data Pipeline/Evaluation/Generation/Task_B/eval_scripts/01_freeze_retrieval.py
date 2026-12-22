import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


SCRIPT_DIR     = Path(__file__).resolve().parent
TASK_B_DIR     = SCRIPT_DIR.parent
GENERATION_DIR = TASK_B_DIR.parent
EVAL_ROOT      = GENERATION_DIR.parent
PIPELINE_DIR   = EVAL_ROOT.parent

WORK_DIR = TASK_B_DIR / "eval_pilot"

EVAL_IN  = WORK_DIR / "pilot_50_clinical.jsonl"
OUT_PATH = WORK_DIR / "pilot_50_with_context.jsonl"

CHUNKS_PATH    = PIPELINE_DIR / "Chunking" / "rag_dataset" / "chunks.jsonl"
EMB_DIR        = PIPELINE_DIR / "Embedding" / "embeddings" / "BAAI__bge-m3"
EMB_PATH       = EMB_DIR / "embeddings.npy"
CHUNK_IDS_PATH = EMB_DIR / "chunk_ids.json"

# Verify paths
for name, path in {
    "EVAL_IN": EVAL_IN,
    "CHUNKS_PATH": CHUNKS_PATH,
    "EMB_PATH": EMB_PATH,
    "CHUNK_IDS_PATH": CHUNK_IDS_PATH,
}.items():
    print(f"{name}: {path} | Exists: {path.exists()}")

print("Output:", OUT_PATH)
TOP_K          = 5

# 1. Load chunks keyed by chunk_id, plus aligned chunk_ids & embeddings
with open(CHUNKS_PATH, encoding="utf-8") as f:
    chunks_by_id = {row["chunk_id"]: row for line in f if line.strip() for row in [json.loads(line)]}

chunk_ids = json.loads(CHUNK_IDS_PATH.read_text(encoding="utf-8"))
chunk_embs = np.load(EMB_PATH).astype(np.float32)
chunk_embs /= np.linalg.norm(chunk_embs, axis=1, keepdims=True) + 1e-12

assert len(chunk_ids) == len(chunk_embs), "chunk_ids.json length does not match embeddings.npy rows!"

# 2. Embed the 50 pilot questions with BGE-M3
with open(EVAL_IN, encoding="utf-8") as f:
    eval_rows = [json.loads(line) for line in f if line.strip()]

model = SentenceTransformer("BAAI/bge-m3")
q_embs = model.encode(
    [r["question"] for r in eval_rows],
    normalize_embeddings=True,
    batch_size=16,
    show_progress_bar=True,
)

# 3. Top-K cosine retrieval
scores = q_embs @ chunk_embs.T
with open(OUT_PATH, "w", encoding="utf-8") as out:
    for row, row_scores in zip(eval_rows, scores):
        top_idx = np.argsort(row_scores)[::-1][:TOP_K]
        row["retrieved_contexts"] = []
        for i in top_idx:
            cid = chunk_ids[int(i)]
            c = chunks_by_id[cid]
            row["retrieved_contexts"].append({
                "chunk_id": cid,
                "source_id": c.get("source_id"),
                "title": c.get("title"),
                "score": float(row_scores[i]),
                "text": c.get("contextualized_text") or c.get("text", ""),
            })
        out.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"Saved {len(eval_rows)} frozen-context rows -> {OUT_PATH}")
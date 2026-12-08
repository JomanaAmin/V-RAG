"""Shared helpers + model registry for the 3-step RAG retrieval evaluation."""
import json
import re
from pathlib import Path

# prefixes follow each model's documented usage
MODELS = {
    "BAAI/bge-base-en-v1.5": dict(query_prefix="Represent this sentence for searching relevant passages: ",
                                  doc_prefix="", max_seq_length=512),
    "BAAI/bge-large-en-v1.5": dict(query_prefix="Represent this sentence for searching relevant passages: ",
                                   doc_prefix="", max_seq_length=512),
    "BAAI/bge-m3": dict(query_prefix="", doc_prefix="", max_seq_length=1024),  # supports up to 8192
    "intfloat/multilingual-e5-large": dict(query_prefix="query: ", doc_prefix="passage: ", max_seq_length=512),
}
DEFAULT_MODELS = ["BAAI/bge-base-en-v1.5", "BAAI/bge-m3"]


def model_cfg(name):
    return MODELS.get(name, dict(query_prefix="", doc_prefix="", max_seq_length=512))


def slug(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "__", name)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def chunk_text(c, field):
    return c.get(field) or c["text"]

#!/usr/bin/env python3
"""
STEP 2 - Embed all chunks with each candidate model and save to disk (no queries involved).

  pip install sentence-transformers numpy
  python 02_embed_chunks.py --chunks rag_dataset/chunks.jsonl --models BAAI/bge-base-en-v1.5 BAAI/bge-m3

Output per model:  embeddings/<model>/embeddings.npy  (L2-normalised float32, row i == chunk_ids[i])
                                         chunk_ids.json, meta.json (time, dim, truncation count, text field)
Search is exact brute-force cosine in step 3 (1.6k chunks => instant, and no ANN approximation
muddying the comparison). Existing embeddings are reused unless --force.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from common import load_jsonl, chunk_text, model_cfg, slug, DEFAULT_MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="rag_dataset/chunks.jsonl")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--text-field", default="contextualized_text", choices=["contextualized_text", "text"],
                    help="same field your Chroma script embedded")
    ap.add_argument("--out-dir", default="embeddings")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    chunks = load_jsonl(a.chunks)
    ids = [c["chunk_id"] for c in chunks]
    assert len(set(ids)) == len(ids), "duplicate chunk_ids"
    print(f"{len(chunks)} chunks, text field = {a.text_field}")

    for name in a.models:
        out = Path(a.out_dir) / slug(name)
        if (out / "embeddings.npy").exists() and not a.force:
            print(f"[skip] {name}: already embedded ({out}); use --force to redo")
            continue
        cfg = model_cfg(name)
        print(f"\n=== {name} (max_seq_length={cfg['max_seq_length']}) ===")
        model = SentenceTransformer(name)
        model.max_seq_length = cfg["max_seq_length"]
        texts = [cfg["doc_prefix"] + chunk_text(c, a.text_field) for c in chunks]
        n_tok = [len(x) for x in model.tokenizer(texts, add_special_tokens=True)["input_ids"]]
        trunc = sum(t > cfg["max_seq_length"] for t in n_tok)
        print(f"tokens: median {int(np.median(n_tok))}, max {max(n_tok)}; "
              f"{trunc} chunks ({100*trunc/len(texts):.1f}%) exceed {cfg['max_seq_length']} and will be truncated")
        t0 = time.perf_counter()
        emb = model.encode(texts, batch_size=a.batch_size, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True).astype("float32")
        secs = time.perf_counter() - t0
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "embeddings.npy", emb)
        (out / "chunk_ids.json").write_text(json.dumps(ids))
        (out / "meta.json").write_text(json.dumps(dict(
            model=name, dim=int(emb.shape[1]), n=len(ids), text_field=a.text_field,
            max_seq_length=cfg["max_seq_length"], truncated_chunks=int(trunc),
            embed_seconds=round(secs, 1)), indent=2))
        print(f"saved {emb.shape} in {secs:.1f}s -> {out}")


if __name__ == "__main__":
    main()

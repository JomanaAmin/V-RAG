#!/usr/bin/env python3
"""
STEP 3 - Evaluate retrieval for every embedded model against eval_queries.jsonl (LLM-judged grounding).

  python 03_evaluate_retrieval.py --queries eval_data/eval_queries.jsonl \
      --models BAAI/bge-base-en-v1.5 BAAI/bge-m3

Gold per query: expected_chunk_ids = PRIMARY grounding chunks (may be several), secondary_chunk_ids = acceptable chunks.
Reports, per model and per query type (k in --ks):
  R@k         hit rate: at least one PRIMARY chunk in top-k          (strict; same definition as before)
  PrimRec@k   fraction of the query's primary chunks found in top-k (matters now that a query can have several)
  R+sec@k     lenient hit: any primary OR secondary chunk in top-k
  nDCG@k      graded: primary gain 2, secondary gain 1
  MRR         1/rank of the first primary chunk
  Source-level R@k / MRR (any chunk from a primary chunk's source counts)
plus query latency and out-of-scope top-1 score stats.
Writes eval_results/summary.csv and eval_results/per_query.csv (top-5 per query, to inspect misses).
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from common import load_jsonl, model_cfg, slug, DEFAULT_MODELS


def dcg(gains):
    return sum(g / np.log2(i + 2) for i, g in enumerate(gains))


def query_stats(top_ids, prim, sec, top_n):
    """top_ids: ranked chunk_ids (len top_n). Returns 1-based ranks of primary / secondary-only hits."""
    rp = [i for i, c in enumerate(top_ids[:top_n], 1) if c in prim]
    rs = [i for i, c in enumerate(top_ids[:top_n], 1) if c in sec and c not in prim]
    return rp, rs


def chunk_metrics(rows, ks, top_n):
    """rows: dicts with ranks_p, ranks_s, n_p, n_s."""
    if not rows:
        return None
    m = {}
    for k in ks:
        m[f"R@{k}"] = float(np.mean([any(r <= k for r in x["ranks_p"]) for x in rows]))
        m[f"PrimRec@{k}"] = float(np.mean([sum(r <= k for r in x["ranks_p"]) / x["n_p"] for x in rows]))
        m[f"R+sec@{k}"] = float(np.mean([any(r <= k for r in x["ranks_p"] + x["ranks_s"]) for x in rows]))
        nd = []
        for x in rows:
            gains = [0.0] * k
            for r in x["ranks_p"]:
                if r <= k: gains[r - 1] = 2.0
            for r in x["ranks_s"]:
                if r <= k: gains[r - 1] = 1.0
            ideal = sorted([2.0] * x["n_p"] + [1.0] * x["n_s"], reverse=True)[:k]
            nd.append(dcg(gains) / dcg(ideal))
        m[f"nDCG@{k}"] = float(np.mean(nd))
    m[f"MRR@{top_n}"] = float(np.mean([1 / min(x["ranks_p"]) if x["ranks_p"] else 0.0 for x in rows]))
    m["n"] = len(rows)
    return m


def source_metrics(ranks, ks, top_n):
    if not ranks:
        return None
    m = {f"R@{k}": float(np.mean([r is not None and r <= k for r in ranks])) for k in ks}
    m[f"MRR@{top_n}"] = float(np.mean([1 / r if r else 0.0 for r in ranks]))
    m["n"] = len(ranks)
    return m


def first_rank(top_idx, hit_fn):
    for i, idx in enumerate(top_idx, 1):
        if hit_fn(idx):
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="rag_dataset/chunks.jsonl")
    ap.add_argument("--queries", default="eval_data/eval_queries.jsonl")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--out-dir", default="eval_results")
    ap.add_argument("--ks", nargs="+", type=int, default=[3, 5, 10])
    a = ap.parse_args()
    ks, top_n = sorted(a.ks), max(a.ks)

    from sentence_transformers import SentenceTransformer
    chunks = {c["chunk_id"]: c for c in load_jsonl(a.chunks)}
    queries = load_jsonl(a.queries)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    summary_rows, per_query_rows = [], []

    for name in a.models:
        d = Path(a.emb_dir) / slug(name)
        if not (d / "embeddings.npy").exists():
            print(f"[skip] {name}: no embeddings in {d} - run step 2 first"); continue
        C = np.load(d / "embeddings.npy")
        ids = json.loads((d / "chunk_ids.json").read_text())
        meta = json.loads((d / "meta.json").read_text())
        src_of = [chunks[i]["source_id"] for i in ids]
        cfg = model_cfg(name)
        model = SentenceTransformer(name)
        model.max_seq_length = cfg["max_seq_length"]
        model.encode(["warm up"], normalize_embeddings=True)  # exclude load/warm-up from latency
        print(f"\n=== {name}  (dim {C.shape[1]}, chunks {C.shape[0]}) ===")

        res, lat, oos_top1, inscope_top1 = [], [], [], []
        for q in queries:
            t0 = time.perf_counter()
            qe = model.encode([cfg["query_prefix"] + q["query"]], normalize_embeddings=True,
                              convert_to_numpy=True)[0]
            scores = C @ qe
            top = np.argsort(-scores)[:top_n]
            lat.append((time.perf_counter() - t0) * 1000)

            prim = set(q.get("expected_chunk_ids") or [])
            sec = set(q.get("secondary_chunk_ids") or []) - prim
            sids = set(q.get("expected_source_ids") or [])
            row = dict(model=name, qid=q["qid"], type=q["type"], query=q["query"],
                       top1_score=round(float(scores[top[0]]), 4),
                       top5="; ".join(f"{ids[i]}({scores[i]:.3f})" for i in top[:5]))
            if not (prim or sids):          # out-of-scope
                oos_top1.append(float(scores[top[0]]))
                row.update(n_primary="", primary_ranks="", chunk_rank="", source_rank="", secondary_in_top5="")
                per_query_rows.append(row); continue
            inscope_top1.append(float(scores[top[0]]))
            top_ids = [ids[i] for i in top]
            rp, rs = query_stats(top_ids, prim, sec, top_n)
            sr = first_rank(top, lambda i: src_of[i] in sids) if sids else None
            res.append(dict(type=q["type"], ranks_p=rp, ranks_s=rs, n_p=len(prim), n_s=len(sec), sr=sr,
                            has_chunk=bool(prim)))
            row.update(n_primary=len(prim), primary_ranks=",".join(map(str, rp)),
                       chunk_rank=min(rp) if rp else "", source_rank=sr or "",
                       secondary_in_top5=sum(r <= 5 for r in rs))
            per_query_rows.append(row)

        def block(label, subset):
            cm = chunk_metrics([r for r in subset if r["has_chunk"]], ks, top_n)
            sm = source_metrics([r["sr"] for r in subset], ks, top_n)
            if cm is None and sm is None: return
            fmt = lambda m: "  ".join(f"{k}={v:.3f}" if k != "n" else f"n={v}" for k, v in m.items())
            print(f"{label:11s} chunk: {fmt(cm) if cm else '-'}\n{'':11s} source: {fmt(sm) if sm else '-'}")
            summary_rows.append(dict(model=name, subset=label, **{f"chunk_{k}": v for k, v in (cm or {}).items()},
                                     **{f"source_{k}": v for k, v in (sm or {}).items()}))
        block("ALL", res)
        for t in sorted({r["type"] for r in res}):
            block(t, [r for r in res if r["type"] == t])
        print(f"latency (encode+search): median {np.median(lat):.1f} ms, p95 {np.percentile(lat,95):.1f} ms  "
              f"| corpus embedding time {meta['embed_seconds']}s, truncated chunks {meta['truncated_chunks']}")
        if oos_top1:
            print(f"top-1 cosine  in-scope: mean {np.mean(inscope_top1):.3f} min {np.min(inscope_top1):.3f}   "
                  f"out-of-scope: mean {np.mean(oos_top1):.3f} max {np.max(oos_top1):.3f}")
        summary_rows.append(dict(model=name, subset="latency_ms_median", chunk_n=round(float(np.median(lat)), 1)))
        misses = [r for r in per_query_rows if r["model"] == name and r["type"] != "oos" and
                  r["chunk_rank"] == "" and r["source_rank"] == ""]
        for r in misses:
            print(f"  MISS (top-{top_n}) [{r['qid']}/{r['type']}] {r['query'][:70]!r} -> {r['top5'].split(';')[0]}")

    keys = sorted({k for r in summary_rows for k in r}, key=lambda k: (k not in ("model", "subset"), k))
    for fn, rows in (("summary.csv", summary_rows), ("per_query.csv", per_query_rows)):
        if not rows: continue
        ks_ = keys if fn == "summary.csv" else list(rows[0].keys())
        with open(Path(a.out_dir) / fn, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=ks_); w.writeheader(); w.writerows(rows)
    print(f"\nWrote {a.out_dir}/summary.csv and per_query.csv")


if __name__ == "__main__":
    main()

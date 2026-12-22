#!/usr/bin/env python3
"""Split the 120 REMORA queries into a 24-query contrast slice + 96 remaining,
and export pre-retrieved contexts for fast, store-free execution in Google Colab.
"""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from build_chunked_store import EMBED_MODEL
from eval_retrieval import (
    DATA_DIR,
    EVAL_PATH,
    QDRANT_CHUNKED_PATH,
    QDRANT_TIER2_PATH,
    RESULTS_DIR,
    SQLITE_PATH,
    load_raw_json_cache,
    retrieve_chunked,
    retrieve_routed_json,
    retrieve_two_tier,
)
from query_router import RuleBasedQueryRouter

SYSTEMS = ["1a_chunked_dense", "1b_chunked_hybrid", "2_two_tier", "3_routed_json"]
DEFAULT_SLICE_QUOTAS = {
    "exact_identifier": 8,
    "temporal_adherence": 8,
    "person_anchored": 4,
    "abstention_unsupported": 4,
}


def load_per_query_metrics(csv_path: Path) -> Dict[str, Dict[str, dict]]:
    by_qid: Dict[str, Dict[str, dict]] = defaultdict(dict)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            by_qid[row["query_id"]][row["system"]] = {
                "recall": float(row["recall"]),
                "full_recall": float(row["full_recall"]),
                "precision": float(row["precision"]),
                "num_retrieved": int(row["num_retrieved"]),
                "context_chars": int(row["context_chars"]),
            }
    return by_qid


def select_contrast_slice(
    eval_rows: List[dict],
    metrics_by_qid: Dict[str, Dict[str, dict]],
    quotas: Dict[str, int],
) -> List[dict]:
    """Select queries maximizing retrieval contrast across 1a, 1b, 2, and 3."""
    by_cat: Dict[str, List[dict]] = defaultdict(list)
    for r in eval_rows:
        by_cat[r["category"]].append(r)

    selected: List[dict] = []
    for cat, k in quotas.items():
        candidates = by_cat.get(cat, [])

        def contrast_score(row: dict) -> tuple:
            m = metrics_by_qid.get(row["query_id"], {})
            m1a = m.get("1a_chunked_dense", {})
            m1b = m.get("1b_chunked_hybrid", {})
            m2 = m.get("2_two_tier", {})
            m3 = m.get("3_routed_json", {})

            if cat == "abstention_unsupported":
                # Prefer queries where 2_two_tier returned 0 (or minimal) distractors vs 5 for 1a/1b
                return (
                    -m2.get("num_retrieved", 99),
                    m1a.get("num_retrieved", 0) + m1b.get("num_retrieved", 0),
                    m3.get("context_chars", 0),
                )
            # Answerable: prefer 1a/1b misses + 2_two_tier success + large 3_routed_json noise gap
            chunked_miss = (1.0 - m1a.get("full_recall", 1.0)) + (1.0 - m1b.get("full_recall", 1.0))
            t2_ok = m2.get("full_recall", 0.0)
            noise_gap = m3.get("context_chars", 0) - m2.get("context_chars", 0)
            return (t2_ok, chunked_miss, noise_gap)

        ranked = sorted(candidates, key=contrast_score, reverse=True)
        selected.extend(ranked[:k])

    return selected


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def export_context_record(row: dict, system: str, ret_ids: List[str], ctx: str) -> dict:
    return {
        "query_id": row["query_id"],
        "patient_id": row["patient_id"],
        "category": row["category"],
        "system": system,
        "should_abstain": row["should_abstain"],
        "reference_datetime": row["reference_datetime"],
        "query": row["query"],
        "gold_record_ids": row.get("gold_record_ids", []),
        "gold_answer": row.get("gold_answer", ""),
        "expected_policy": row.get("expected_policy", ""),
        "retrieved_ids": ret_ids,
        "num_retrieved": len(ret_ids),
        "context_chars": len(ctx),
        "context": ctx,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create 24-query contrast slice and Colab context caches.")
    parser.add_argument("--eval-path", type=Path, default=EVAL_PATH)
    parser.add_argument("--per-query-csv", type=Path, default=RESULTS_DIR / "retrieval_per_query.csv")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "colab_inputs")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tier2-top-k", type=int, default=2)
    args = parser.parse_args()

    eval_rows = [
        json.loads(line)
        for line in args.eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metrics_by_qid = load_per_query_metrics(args.per_query_csv)

    contrast_rows = select_contrast_slice(eval_rows, metrics_by_qid, DEFAULT_SLICE_QUOTAS)
    contrast_qids: Set[str] = {r["query_id"] for r in contrast_rows}
    remaining_rows = [r for r in eval_rows if r["query_id"] not in contrast_qids]

    print(f"[Split] Contrast slice: {len(contrast_rows)} | Remaining: {len(remaining_rows)}")
    write_jsonl(args.out_dir / "eval_contrast_24.jsonl", contrast_rows)
    write_jsonl(args.out_dir / "eval_remaining_96.jsonl", remaining_rows)

    # Load stores once to export exact context strings for Colab
    print(f"[Init] Loading {EMBED_MODEL} and local stores...")
    model = SentenceTransformer(EMBED_MODEL)
    chunked_client = QdrantClient(path=str(QDRANT_CHUNKED_PATH))
    bm25_vocab = json.loads((QDRANT_CHUNKED_PATH / "bm25_vocab.json").read_text(encoding="utf-8"))
    tier2_client = QdrantClient(path=str(QDRANT_TIER2_PATH))
    sqlite_conn = sqlite3.connect(SQLITE_PATH)
    sqlite_conn.row_factory = sqlite3.Row
    raw_cache = load_raw_json_cache(DATA_DIR)
    router = RuleBasedQueryRouter(SQLITE_PATH)

    # 1. Contrast 24 x 4 systems = 96 records
    contrast_contexts: List[dict] = []
    for row in contrast_rows:
        plan = router.route(row["patient_id"], row["query"], row["reference_datetime"])
        for sys_name in SYSTEMS:
            if sys_name == "1a_chunked_dense":
                ids, ctx = retrieve_chunked(
                    chunked_client, model, bm25_vocab, row["patient_id"], row["query"],
                    top_k=args.top_k, use_hybrid=False,
                )
            elif sys_name == "1b_chunked_hybrid":
                ids, ctx = retrieve_chunked(
                    chunked_client, model, bm25_vocab, row["patient_id"], row["query"],
                    top_k=args.top_k, use_hybrid=True,
                )
            elif sys_name == "2_two_tier":
                ids, ctx = retrieve_two_tier(
                    sqlite_conn, tier2_client, model, plan, tier2_top_k=args.tier2_top_k,
                )
            else:
                ids, ctx = retrieve_routed_json(raw_cache, plan)
            contrast_contexts.append(export_context_record(row, sys_name, ids, ctx))

    # 2. Remaining 96 x 1 winning system (2_two_tier) = 96 records
    remaining_contexts: List[dict] = []
    for row in remaining_rows:
        plan = router.route(row["patient_id"], row["query"], row["reference_datetime"])
        ids, ctx = retrieve_two_tier(
            sqlite_conn, tier2_client, model, plan, tier2_top_k=args.tier2_top_k,
        )
        remaining_contexts.append(export_context_record(row, "2_two_tier", ids, ctx))

    chunked_client.close()
    tier2_client.close()
    sqlite_conn.close()

    c_path = args.out_dir / "contexts_contrast_24x4.jsonl"
    r_path = args.out_dir / "contexts_two_tier_remaining_96.jsonl"
    write_jsonl(c_path, contrast_contexts)
    write_jsonl(r_path, remaining_contexts)

    print(f"[Saved] {c_path} ({len(contrast_contexts)} records)")
    print(f"[Saved] {r_path} ({len(remaining_contexts)} records)")
    print("\nUpload these two JSONL files to Google Drive for Colab.")


if __name__ == "__main__":
    main()
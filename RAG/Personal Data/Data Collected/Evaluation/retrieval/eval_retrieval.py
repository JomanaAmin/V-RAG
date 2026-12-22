import argparse
import csv
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from build_chunked_store import COLLECTION_NAME as CHUNKED_COLLECTION
from build_chunked_store import EMBED_MODEL, encode_bm25_query
from query_router import RetrievalPlan, RuleBasedQueryRouter, normalize_arabic

# --- Paths ---
EVAL_PATH = Path("eval_remora_personal.jsonl")
DATA_DIR = Path("data/patients")
SQLITE_PATH = Path("stores/personal_tier1.db")
QDRANT_TIER2_PATH = Path("stores/qdrant_tier2")
QDRANT_TIER2_COLLECTION = "personal_tier2_memories"
QDRANT_CHUNKED_PATH = Path("stores/qdrant_all_chunked")
RESULTS_DIR = Path("results")


# ---------------------------------------------------------------------------
# Architecture 1: All-Chunked Qdrant (1a Dense & 1b Hybrid RRF)
# ---------------------------------------------------------------------------

def retrieve_chunked(
    client: QdrantClient,
    model: SentenceTransformer,
    vocab: Dict[str, int],
    patient_id: str,
    query: str,
    top_k: int = 5,
    use_hybrid: bool = False,
) -> Tuple[List[str], str]:
    q_dense = model.encode(query, normalize_embeddings=True).tolist()
    pid_filter = models.Filter(
        must=[models.FieldCondition(key="patient_id", match=models.MatchValue(value=patient_id))]
    )

    if use_hybrid:
        q_sparse = encode_bm25_query(query, vocab)
        if q_sparse.indices:
            hits = client.query_points(
                collection_name=CHUNKED_COLLECTION,
                prefetch=[
                    models.Prefetch(query=q_dense, using="dense", filter=pid_filter, limit=max(15, top_k * 3)),
                    models.Prefetch(query=q_sparse, using="sparse", filter=pid_filter, limit=max(15, top_k * 3)),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
            ).points
        else:
            hits = client.query_points(
                collection_name=CHUNKED_COLLECTION,
                query=q_dense,
                using="dense",
                query_filter=pid_filter,
                limit=top_k,
            ).points
    else:
        hits = client.query_points(
            collection_name=CHUNKED_COLLECTION,
            query=q_dense,
            using="dense",
            query_filter=pid_filter,
            limit=top_k,
        ).points

    ids: List[str] = []
    texts: List[str] = []
    for pt in hits:
        rid = pt.payload["record_id"]
        if rid not in ids:
            ids.append(rid)
            texts.append(pt.payload["text"])
    return ids, "\n".join(texts)


# ---------------------------------------------------------------------------
# Architecture 2: Hybrid Two-Tier (SQLite Tier 1 + Qdrant Tier 2)
# ---------------------------------------------------------------------------

def _med_keyword_matches(row_text: str, keywords: List[str]) -> bool:
    generic = {"دواء", "ادويه", "جرعه", "حبايه", "كبسوله", "قرص"}
    specific = [k for k in keywords if k not in generic]
    if not specific:
        return False
    # Map colloquial stems like "ضغطي" -> "ضغط"
    for kw in specific:
        stem = kw[:-1] if kw.endswith("ي") and len(kw) > 3 else kw
        if kw in row_text or stem in row_text:
            return True
    return False


def retrieve_two_tier(
    conn: sqlite3.Connection,
    tier2_client: QdrantClient,
    model: SentenceTransformer,
    plan: RetrievalPlan,
    tier2_top_k: int = 2,
) -> Tuple[List[str], str]:
    cur = conn.cursor()
    pid = plan.patient_id
    ids: List[str] = []
    contexts: List[str] = []

    def add_record(rid: str, payload: dict) -> None:
        if rid not in ids:
            ids.append(rid)
            contexts.append(json.dumps(payload, ensure_ascii=False))

    # Tier 2: Episodic memories in Qdrant
    if plan.use_tier2 and plan.tier2_query:
        q_vec = model.encode(plan.tier2_query, normalize_embeddings=True).tolist()
        pid_filter = models.Filter(
            must=[models.FieldCondition(key="patient_id", match=models.MatchValue(value=pid))]
        )
        hits = tier2_client.query_points(
            collection_name=QDRANT_TIER2_COLLECTION,
            query=q_vec,
            query_filter=pid_filter,
            limit=tier2_top_k,
        ).points
        for pt in hits:
            add_record(pt.payload["memory_id"], pt.payload)

    # Tier 1: Profile blocks (medical_baseline, care_safety, preferences)
    for btype in ("medical_baseline", "care_safety", "preferences"):
        if btype in plan.targets:
            row = cur.execute(
                "SELECT record_id, content_json FROM profile_blocks WHERE patient_id = ? AND block_type = ?",
                (pid, btype),
            ).fetchone()
            if row:
                add_record(row["record_id"], json.loads(row["content_json"]))

    # Tier 1: People
    if "people" in plan.targets:
        if plan.person_ids:
            placeholders = ",".join("?" for _ in plan.person_ids)
            rows = cur.execute(
                f"SELECT * FROM people WHERE patient_id = ? AND person_id IN ({placeholders})",
                [pid, *plan.person_ids],
            ).fetchall()
        else:
            rows = cur.execute("SELECT * FROM people WHERE patient_id = ?", (pid,)).fetchall()
        for r in rows:
            add_record(r["person_id"], dict(r))

    # Tier 1: Item locations
    if "item_locations" in plan.targets:
        if plan.item_ids:
            placeholders = ",".join("?" for _ in plan.item_ids)
            rows = cur.execute(
                f"SELECT * FROM item_locations WHERE patient_id = ? AND item_id IN ({placeholders})",
                [pid, *plan.item_ids],
            ).fetchall()
        else:
            rows = cur.execute("SELECT * FROM item_locations WHERE patient_id = ?", (pid,)).fetchall()
        for r in rows:
            add_record(r["item_id"], dict(r))

    # Tier 1: Medications
    if "medications" in plan.targets:
        all_meds = [
            dict(r)
            for r in cur.execute("SELECT * FROM medications WHERE patient_id = ?", (pid,)).fetchall()
        ]
        matched = [
            m for m in all_meds
            if _med_keyword_matches(normalize_arabic(f"{m['name']} {m['purpose']}"), plan.med_keywords)
        ]
        if matched and plan.med_period:
            narrowed = [m for m in matched if m["period"] == plan.med_period]
            selected = narrowed if narrowed else matched
        elif matched:
            selected = matched
        elif plan.med_period:
            selected = [m for m in all_meds if m["period"] == plan.med_period] or all_meds
        else:
            selected = all_meds
        for m in selected:
            add_record(m["med_id"], m)

    # Tier 1: Daily logs
    if "daily_logs" in plan.targets:
        sql = "SELECT * FROM daily_logs WHERE patient_id = ?"
        params: List[str] = [pid]
        if plan.log_date:
            sql += " AND date = ?"
            params.append(plan.log_date)

        day_rows = [dict(r) for r in cur.execute(sql, params).fetchall()]
        selected = day_rows

        if plan.log_category:
            by_cat = [r for r in selected if r["category"] == plan.log_category]
            if by_cat:
                selected = by_cat

        if plan.log_period:
            by_per = [r for r in selected if r["period"] == plan.log_period]
            if by_per:
                selected = by_per

        # If a specific person was mentioned, prefer logs mentioning that person
        if plan.person_ids and selected:
            placeholders = ",".join("?" for _ in plan.person_ids)
            p_rows = cur.execute(
                f"SELECT name FROM people WHERE person_id IN ({placeholders})",
                plan.person_ids,
            ).fetchall()
            first_tokens = [
                normalize_arabic(pr["name"]).split()[0] for pr in p_rows if pr["name"]
            ]
            by_person = [
                r for r in selected
                if any(tok in normalize_arabic(f"{r['event_name']} {r['description']} {r['entities_json']}") for tok in first_tokens)
            ]
            if by_person:
                selected = by_person

        for r in selected:
            add_record(r["event_id"], r)

    return ids, "\n".join(contexts)


# ---------------------------------------------------------------------------
# Architecture 3: Routed JSON (Top-Level Block Dump via Shared Router)
# ---------------------------------------------------------------------------

def load_raw_json_cache(data_dir: Path) -> Dict[str, dict]:
    cache: Dict[str, dict] = {}
    for pdir in sorted(p for p in data_dir.iterdir() if p.is_dir() and p.name.startswith("P")):
        profile = json.loads((pdir / "profile_v6.json").read_text(encoding="utf-8"))
        logs = json.loads((pdir / "daily_logs_v6.json").read_text(encoding="utf-8"))
        memories = json.loads((pdir / "tier2_memories_v6.json").read_text(encoding="utf-8"))
        cache[profile["patient_id"]] = {
            "profile": profile,
            "logs": logs,
            "memories": memories,
        }
    return cache


def retrieve_routed_json(
    raw_cache: Dict[str, dict],
    plan: RetrievalPlan,
) -> Tuple[List[str], str]:
    pid = plan.patient_id
    bundle = raw_cache[pid]
    profile = bundle["profile"]
    ids: List[str] = []
    blocks: List[str] = []

    def add_id(rid: str) -> None:
        if rid not in ids:
            ids.append(rid)

    for target in plan.targets:
        if target == "medical_baseline":
            mp = {k: v for k, v in profile["medical_profile"].items() if k != "medications"}
            add_id(f"{pid}_MEDICAL_BASELINE")
            blocks.append(json.dumps(mp, ensure_ascii=False))
        elif target == "care_safety":
            add_id(f"{pid}_CARE_SAFETY")
            blocks.append(json.dumps(profile["care_and_safety"], ensure_ascii=False))
        elif target == "preferences":
            add_id(f"{pid}_PREFERENCES")
            blocks.append(json.dumps(profile["life_history_and_preferences"], ensure_ascii=False))
        elif target == "medications":
            meds = profile["medical_profile"]["medications"]
            for m in meds:
                add_id(m["med_id"])
            blocks.append(json.dumps(meds, ensure_ascii=False))
        elif target == "people":
            people = profile["people"]
            for p in people:
                add_id(p["person_id"])
            blocks.append(json.dumps(people, ensure_ascii=False))
        elif target == "item_locations":
            items = profile["item_locations"]
            for it in items:
                add_id(it["item_id"])
            blocks.append(json.dumps(items, ensure_ascii=False))
        elif target == "daily_logs":
            events = bundle["logs"]["daily_logs_and_events"]
            for ev in events:
                add_id(ev["event_id"])
            blocks.append(json.dumps(events, ensure_ascii=False))
        elif target == "tier2_memories":
            mems = bundle["memories"]
            for m in mems:
                add_id(m["memory_id"])
            blocks.append(json.dumps(mems, ensure_ascii=False))

    return ids, "\n".join(blocks)


# ---------------------------------------------------------------------------
# Metrics Computation
# ---------------------------------------------------------------------------

def score_query(retrieved_ids: List[str], gold_ids: List[str]) -> Dict[str, float]:
    gold_set: Set[str] = set(gold_ids)
    ret_set: Set[str] = set(retrieved_ids)

    if not gold_set:
        return {"recall": 0.0, "full_recall": 0.0, "precision": 0.0, "f1": 0.0, "mrr": 0.0}

    hits = len(gold_set & ret_set)
    recall = hits / len(gold_set)
    full_recall = 1.0 if hits == len(gold_set) else 0.0
    precision = hits / len(retrieved_ids) if retrieved_ids else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    mrr = 0.0
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_set:
            mrr = 1.0 / rank
            break

    return {
        "recall": recall,
        "full_recall": full_recall,
        "precision": precision,
        "f1": f1,
        "mrr": mrr,
    }


def write_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval across all 3 personal RAG architectures.")
    parser.add_argument("--eval-path", type=Path, default=EVAL_PATH)
    parser.add_argument("--top-k", type=int, default=5, help="Top-k for Architecture 1 (All-Chunked).")
    parser.add_argument("--tier2-top-k", type=int, default=2, help="Top-k for Architecture 2 Tier 2 Qdrant.")
    args = parser.parse_args()

    eval_rows = [
        json.loads(line)
        for line in args.eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"[Eval] Loaded {len(eval_rows)} queries from {args.eval_path}.")

    # Load shared models & stores
    print(f"[Init] Loading {EMBED_MODEL} and storage backends...")
    model = SentenceTransformer(EMBED_MODEL)
    chunked_client = QdrantClient(path=str(QDRANT_CHUNKED_PATH))
    bm25_vocab = json.loads((QDRANT_CHUNKED_PATH / "bm25_vocab.json").read_text(encoding="utf-8"))
    tier2_client = QdrantClient(path=str(QDRANT_TIER2_PATH))
    sqlite_conn = sqlite3.connect(SQLITE_PATH)
    sqlite_conn.row_factory = sqlite3.Row
    raw_cache = load_raw_json_cache(DATA_DIR)
    router = RuleBasedQueryRouter(SQLITE_PATH)

    systems = ["1a_chunked_dense", "1b_chunked_hybrid", "2_two_tier", "3_routed_json"]
    per_query_records: List[dict] = []
    agg = {s: defaultdict(list) for s in systems}
    agg_cat = {(s, c): defaultdict(list) for s in systems for c in set(r["category"] for r in eval_rows)}

    for row in eval_rows:
        qid = row["query_id"]
        pid = row["patient_id"]
        cat = row["category"]
        query = row["query"]
        ref_dt = row["reference_datetime"]
        gold_ids = row["gold_record_ids"]
        should_abstain = row["should_abstain"]

        # Route once for Arch 2 & Arch 3
        t_r0 = time.perf_counter()
        plan = router.route(pid, query, ref_dt)
        route_ms = (time.perf_counter() - t_r0) * 1000.0

        for sys_name in systems:
            t0 = time.perf_counter()
            if sys_name == "1a_chunked_dense":
                ret_ids, ctx = retrieve_chunked(
                    chunked_client, model, bm25_vocab, pid, query, top_k=args.top_k, use_hybrid=False
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
            elif sys_name == "1b_chunked_hybrid":
                ret_ids, ctx = retrieve_chunked(
                    chunked_client, model, bm25_vocab, pid, query, top_k=args.top_k, use_hybrid=True
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
            elif sys_name == "2_two_tier":
                ret_ids, ctx = retrieve_two_tier(
                    sqlite_conn, tier2_client, model, plan, tier2_top_k=args.tier2_top_k
                )
                latency_ms = route_ms + (time.perf_counter() - t0) * 1000.0
            else:  # 3_routed_json
                ret_ids, ctx = retrieve_routed_json(raw_cache, plan)
                latency_ms = route_ms + (time.perf_counter() - t0) * 1000.0

            scores = score_query(ret_ids, gold_ids)
            n_ret = len(ret_ids)
            ctx_chars = len(ctx)

            per_query_records.append(
                {
                    "system": sys_name,
                    "query_id": qid,
                    "patient_id": pid,
                    "category": cat,
                    "should_abstain": should_abstain,
                    "gold_ids": "|".join(gold_ids),
                    "retrieved_ids": "|".join(ret_ids),
                    "num_retrieved": n_ret,
                    "context_chars": ctx_chars,
                    "recall": round(scores["recall"], 4),
                    "full_recall": round(scores["full_recall"], 4),
                    "precision": round(scores["precision"], 4),
                    "f1": round(scores["f1"], 4),
                    "mrr": round(scores["mrr"], 4),
                    "latency_ms": round(latency_ms, 2),
                }
            )

            bucket = agg[sys_name]
            cat_bucket = agg_cat[(sys_name, cat)]
            bucket["latency_ms"].append(latency_ms)

            if should_abstain:
                bucket["abstain_zero_ret"].append(1.0 if n_ret == 0 else 0.0)
                bucket["abstain_distractors"].append(n_ret)
                bucket["abstain_chars"].append(ctx_chars)
            else:
                for k in ("recall", "full_recall", "precision", "f1", "mrr"):
                    bucket[k].append(scores[k])
                    cat_bucket[k].append(scores[k])
                bucket["num_retrieved"].append(n_ret)
                bucket["context_chars"].append(ctx_chars)
                cat_bucket["num_retrieved"].append(n_ret)
                cat_bucket["context_chars"].append(ctx_chars)

    chunked_client.close()
    tier2_client.close()
    sqlite_conn.close()

    def mean(vals: List[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    # Build summary table
    summary_rows = []
    print("\n=== OVERALL RETRIEVAL SUMMARY (Answerable Queries) ===")
    header = (
        f"{'System':<20} | {'Recall':>7} | {'FullRec':>7} | {'Prec':>7} | {'F1':>7} | "
        f"{'MRR':>7} | {'AvgRecs':>7} | {'AvgChars':>8} | {'AbstZero':>8} | {'Lat(ms)':>7}"
    )
    print(header)
    print("-" * len(header))

    for s in systems:
        b = agg[s]
        row = {
            "system": s,
            "recall": round(mean(b["recall"]), 4),
            "full_recall": round(mean(b["full_recall"]), 4),
            "precision": round(mean(b["precision"]), 4),
            "f1": round(mean(b["f1"]), 4),
            "mrr": round(mean(b["mrr"]), 4),
            "avg_retrieved_records": round(mean(b["num_retrieved"]), 2),
            "avg_context_chars": round(mean(b["context_chars"]), 1),
            "abstain_zero_retrieval_rate": round(mean(b["abstain_zero_ret"]), 4),
            "abstain_avg_distractors": round(mean(b["abstain_distractors"]), 2),
            "avg_latency_ms": round(mean(b["latency_ms"]), 2),
        }
        summary_rows.append(row)
        print(
            f"{s:<20} | {row['recall']:>7.3f} | {row['full_recall']:>7.3f} | {row['precision']:>7.3f} | "
            f"{row['f1']:>7.3f} | {row['mrr']:>7.3f} | {row['avg_retrieved_records']:>7.2f} | "
            f"{row['avg_context_chars']:>8.1f} | {row['abstain_zero_retrieval_rate']:>8.3f} | {row['avg_latency_ms']:>7.1f}"
        )

    # Category breakdown
    cat_rows = []
    categories = sorted(c for c in set(r["category"] for r in eval_rows) if c != "abstention_unsupported")
    for cat in categories:
        for s in systems:
            cb = agg_cat[(s, cat)]
            cat_rows.append(
                {
                    "category": cat,
                    "system": s,
                    "recall": round(mean(cb["recall"]), 4),
                    "full_recall": round(mean(cb["full_recall"]), 4),
                    "precision": round(mean(cb["precision"]), 4),
                    "f1": round(mean(cb["f1"]), 4),
                    "mrr": round(mean(cb["mrr"]), 4),
                    "avg_retrieved_records": round(mean(cb["num_retrieved"]), 2),
                    "avg_context_chars": round(mean(cb["context_chars"]), 1),
                }
            )

    write_csv(RESULTS_DIR / "retrieval_summary.csv", list(summary_rows[0].keys()), summary_rows)
    write_csv(RESULTS_DIR / "retrieval_by_category.csv", list(cat_rows[0].keys()), cat_rows)
    write_csv(RESULTS_DIR / "retrieval_per_query.csv", list(per_query_records[0].keys()), per_query_records)
    print(f"\n[Saved] Excel-inspectable CSVs written to {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
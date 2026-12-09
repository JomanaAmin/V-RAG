#!/usr/bin/env python3
"""
Build eval_queries.jsonl from grounding_assessment.xlsx (LLM-judged grounding), replacing the old
query_template.csv -> `01_build_eval_queries.py build` step.

  python 01b_build_eval_queries_from_assessment.py \
      --assessment grounding_assessment.xlsx --chunks rag_dataset/chunks.jsonl \
      --out eval_data/eval_queries.jsonl

Reads sheet `per_query`. Gold labels come ONLY from the judge:
  primary_grounding_chunk_ids    -> expected_chunk_ids   (strict gold; ';'-separated in the sheet)
  secondary_relevant_chunk_ids   -> secondary_chunk_ids  (graded / lenient credit)
The old `expected_chunk_ids` column is NOT used for gold; it is kept as original_expected_chunk_ids for reference.
expected_source_ids is derived from the primary chunks.

Output schema is a superset of the old one, so 03_evaluate_retrieval.py keeps working.
"""
import argparse, json, sys
from collections import Counter
import pandas as pd
from common import load_jsonl, write_jsonl

VALID_TYPES = {"direct", "caregiver", "paraphrase", "ar", "oos", "colloquial"}


def ids(v):
    """'A; B;C' / NaN -> ['A','B','C'] (order kept, de-duplicated)."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return []
    return list(dict.fromkeys(x.strip() for x in str(v).split(";") if x.strip()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assessment", default="grounding_assessment.xlsx")
    ap.add_argument("--sheet", default="per_query")
    ap.add_argument("--chunks", default="rag_dataset/chunks.jsonl")
    ap.add_argument("--out", default="eval_data/eval_queries.jsonl")
    a = ap.parse_args()

    chunks = {c["chunk_id"]: c for c in load_jsonl(a.chunks)}
    df = pd.read_excel(a.assessment, sheet_name=a.sheet, dtype=str)
    rows, errors, warnings, seen = [], [], [], set()

    for n, r in df.iterrows():
        qid = (r.get("qid") or "").strip()
        typ = (r.get("type") or "").strip().lower()
        q = (r.get("query") or "").strip() if isinstance(r.get("query"), str) else ""
        prim, sec = ids(r.get("primary_grounding_chunk_ids")), ids(r.get("secondary_relevant_chunk_ids"))
        orig = ids(r.get("expected_chunk_ids"))
        where = f"row {n + 2} ({qid})"

        if not qid or qid in seen: errors.append(f"{where}: missing/duplicate qid")
        seen.add(qid)
        if not q: errors.append(f"{where}: empty query"); continue
        if typ not in VALID_TYPES: errors.append(f"{where}: unknown type '{typ}'")
        for cid in prim + sec:
            if cid not in chunks: errors.append(f"{where}: unknown chunk_id '{cid}'")

        sec = [c for c in sec if c not in prim]          # primary wins if a chunk appears in both
        if typ == "oos":
            if prim:
                warnings.append(f"{where}: out-of-scope query but judge found grounding {prim}; kept as oos (gold ignored)")
            prim, sec = [], []
        elif not prim:
            warnings.append(f"{where}: in-scope query with NO primary chunk -> excluded from eval")
            continue

        src = list(dict.fromkeys(chunks[c]["source_id"] for c in prim if c in chunks and chunks[c].get("source_id")))
        rows.append(dict(qid=qid, type=typ, query=q,
                         expected_chunk_ids=prim, secondary_chunk_ids=sec, expected_source_ids=src,
                         original_expected_chunk_ids=orig,
                         notes="LLM-judged grounding (primary/secondary)"))  # judge reasoning cites shuffled labels (P1, P2..), so it is left out

    if errors:
        print("Fix these before building:\n  " + "\n  ".join(errors)); sys.exit(1)
    for w in warnings: print("warning:", w)
    write_jsonl(a.out, rows)
    n_prim = [len(r["expected_chunk_ids"]) for r in rows if r["type"] != "oos"]
    print(f"Wrote {len(rows)} queries -> {a.out}   by type: {dict(Counter(r['type'] for r in rows))}")
    print(f"primary chunks per in-scope query: mean {sum(n_prim)/len(n_prim):.2f}, min {min(n_prim)}, max {max(n_prim)}; "
          f"with secondary: {sum(bool(r['secondary_chunk_ids']) for r in rows)}")


if __name__ == "__main__":
    main()

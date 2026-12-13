#!/usr/bin/env python3
"""
STEP 1 - Build eval_queries.jsonl (no embedding model needed).

  python 01_build_eval_queries.py template                   # ~60-row template + chunk_previews.md
  python 01_build_eval_queries.py find "ARIA" "amyloid"      # keyword search to look up chunk_ids
  python 01_build_eval_queries.py build                      # validated eval_queries.jsonl

Workflow
  1. `template`: samples diverse chunks from chunks.jsonl across categories/sources. Writes
     query_template.csv (~60 rows default: 15 direct, 15 caregiver, 10 paraphrase, 15 ar, 5 oos)
     with initial expected_chunk_ids & expected_source_ids pre-filled for in-scope rows, plus
     chunk_previews.md and llm_prompt.txt.
  2. Fill/edit `query` and add/adjust `;`-separated IDs in `expected_chunk_ids` /
     `expected_source_ids` (use `find` to locate additional chunks/sources). Leave IDs empty for `oos`.
  3. `build` validates every id against the full chunks.jsonl and writes eval_queries.jsonl.

CSV columns: qid, type, query, expected_chunk_ids, expected_source_ids, notes   (ids separated by ';')
Edit the CSV in Excel/Sheets; it is read/written as UTF-8 (with BOM) so Arabic is preserved.
"""
import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from common import load_jsonl, write_jsonl

COLS = ["qid", "type", "query", "expected_chunk_ids", "expected_source_ids", "notes"]
VALID_TYPES = {"direct", "caregiver", "paraphrase", "ar", "oos", "colloquial"}

TYPE_PREFIX = {
    "direct": "d",
    "caregiver": "cg",
    "paraphrase": "p",
    "ar": "ar",
    "oos": "o",
    "colloquial": "c",
}


def primary_cat(c):
    kb = c.get("kb_categories") or ""
    m = re.match(r"\s*(C\d+[^;]*)", kb)
    return m.group(1).strip() if m else "uncategorised"


def sample_diverse_chunks(chunks, target_n, seed, min_tokens, min_chars, max_per_source):
    rng = random.Random(seed)
    pool = [
        c for c in chunks
        if c.get("token_count", 999) >= min_tokens and len(c.get("text", "")) > min_chars
    ]
    if not pool:
        pool = list(chunks)

    by_cat = defaultdict(list)
    for c in pool:
        by_cat[primary_cat(c)].append(c)
    cats = sorted(by_cat)
    for k in cats:
        rng.shuffle(by_cat[k])

    picked, used_src = [], defaultdict(int)
    # Pass 1: round-robin across categories, preferring unseen sources
    while len(picked) < target_n and any(by_cat.values()):
        progressed = False
        for k in cats:
            cand = by_cat[k]
            while cand and used_src[cand[-1].get("source_id", "")] >= max_per_source:
                cand.pop()
            if cand and len(picked) < target_n:
                c = cand.pop()
                picked.append(c)
                used_src[c.get("source_id", "")] += 1
                progressed = True
        if not progressed:
            break

    # Pass 2: if still short, fill from remaining candidates regardless of source cap
    if len(picked) < target_n:
        leftovers = [c for k in cats for c in by_cat[k] if c not in picked]
        rng.shuffle(leftovers)
        for c in leftovers:
            if len(picked) >= target_n:
                break
            picked.append(c)
            used_src[c.get("source_id", "")] += 1

    return picked, used_src


def cmd_template(a):
    chunks = load_jsonl(a.chunks)
    in_scope_counts = [
        ("direct", a.n_direct),
        ("caregiver", a.n_caregiver),
        ("paraphrase", a.n_paraphrase),
        ("ar", a.n_ar),
    ]
    total_in_scope = sum(n for _, n in in_scope_counts)
    picked, used_src = sample_diverse_chunks(
        chunks,
        target_n=total_in_scope,
        seed=a.seed,
        min_tokens=a.min_tokens,
        min_chars=a.min_chars,
        max_per_source=a.max_per_source,
    )

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    idx = 0
    for typ, count in in_scope_counts:
        pref = TYPE_PREFIX[typ]
        for i in range(1, count + 1):
            c = picked[idx % len(picked)]
            idx += 1
            cat = primary_cat(c)
            rows.append(dict(
                qid=f"{pref}{i:02d}",
                type=typ,
                query="",
                expected_chunk_ids=c["chunk_id"],
                expected_source_ids=c["source_id"],
                notes=f"{cat} | review/add ';' ids if needed",
            ))

    for i in range(1, a.n_oos + 1):
        rows.append(dict(
            qid=f"{TYPE_PREFIX['oos']}{i:02d}",
            type="oos",
            query="",
            expected_chunk_ids="",
            expected_source_ids="",
            notes="out-of-scope: leave expected_* empty",
        ))

    with open(out / "query_template.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    with open(out / "chunk_previews.md", "w", encoding="utf-8") as f:
        f.write(
            "# Sampled Corpus Chunks for Question Drafting\n\n"
            "Use these chunks to draft grounded questions in `query_template.csv` and verify/expand "
            "`expected_chunk_ids` and `expected_source_ids` (separated by `;`).\n\n"
        )
        for i, c in enumerate(picked, 1):
            txt = re.sub(r"\n{2,}", "\n", c.get("text", "")).strip()
            f.write(
                f"## s{i:02d} · `{c['chunk_id']}` · `{c.get('source_id', '')}` · {primary_cat(c)}\n"
                f"*{c.get('title', '')[:110]}* · audience: {c.get('audience')}\n\n"
                f"{txt[:a.preview_chars]}{'...' if len(txt) > a.preview_chars else ''}\n\n---\n\n"
            )

    with open(out / "llm_prompt.txt", "w", encoding="utf-8") as f:
        f.write(
            "Below are passages from an ADRD (Alzheimer's disease and related dementias) knowledge base. "
            "Draft grounded questions strictly answerable from the provided passages without inventing facts.\n"
            "Rules:\n"
            "- Match the requested query style (direct medical, natural caregiver situation, everyday paraphrase, "
            "or genuine Egyptian colloquial Arabic).\n"
            "- Do NOT copy distinctive phrases verbatim; vary question length, specificity, and wording.\n"
            "- Avoid duplicate or superficial paraphrases.\n"
            "- For Egyptian Arabic (`ar`), write natural Egyptian dialect (e.g., ازاي، ليه، ممكن، في البيت), not English.\n\n"
            "Paste chunk_previews.md below this line.\n"
        )

    print(
        f"Wrote {out}/query_template.csv ({len(rows)} total rows: "
        f"{a.n_direct} direct, {a.n_caregiver} caregiver, {a.n_paraphrase} paraphrase, "
        f"{a.n_ar} ar, {a.n_oos} oos)"
    )
    print(f"      {out}/chunk_previews.md   (grounded on {len(picked)} sampled corpus chunks)")
    print(
        f"Categories covered: {len({primary_cat(c) for c in picked})}, "
        f"sources covered: {len(used_src)}"
    )


def cmd_find(a):
    chunks = load_jsonl(a.chunks)
    pats = [re.compile(re.escape(k), re.I) for k in a.keywords]
    hits = []
    for c in chunks:
        t = c.get("text", "")
        score = sum(len(p.findall(t)) for p in pats)
        if score and all(p.search(t) for p in pats):
            hits.append((score, c))
    hits.sort(key=lambda x: -x[0])
    print(f"{len(hits)} chunks contain all of {a.keywords}; showing top {a.top}\n")
    for score, c in hits[: a.top]:
        m = pats[0].search(c.get("text", ""))
        s = max(0, m.start() - 110) if m else 0
        snip = " ".join(c.get("text", "")[s : s + 300].split())
        print(
            f"{c['chunk_id']}  (source: {c.get('source_id', '')})  hits={score}  "
            f"[{primary_cat(c)}]  {c.get('title', '')[:60]}\n    ...{snip}...\n"
        )


def cmd_build(a):
    chunks = {c["chunk_id"]: c for c in load_jsonl(a.chunks)}
    sources = {c["source_id"] for c in chunks.values() if c.get("source_id")}
    rows, errors, seen = [], [], set()

    with open(a.template, newline="", encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), start=2):
            q = (r.get("query") or "").strip()
            if not q:
                continue
            qid = (r.get("qid") or "").strip()
            typ = (r.get("type") or "").strip().lower()
            cids = [x.strip() for x in (r.get("expected_chunk_ids") or "").split(";") if x.strip()]
            sids = [x.strip() for x in (r.get("expected_source_ids") or "").split(";") if x.strip()]
            where = f"row {n} ({qid})"

            if not qid:
                errors.append(f"{where}: missing qid")
            elif qid in seen:
                errors.append(f"{where}: duplicate qid '{qid}'")
            seen.add(qid)

            if typ not in VALID_TYPES:
                errors.append(f"{where}: type '{typ}' not in {sorted(VALID_TYPES)}")
            for cid in cids:
                if cid not in chunks:
                    errors.append(f"{where}: unknown chunk_id '{cid}'")
            for sid in sids:
                if sid not in sources:
                    errors.append(f"{where}: unknown source_id '{sid}'")

            if typ == "oos" and (cids or sids):
                errors.append(f"{where}: oos rows must have no expected_chunk_ids or expected_source_ids")
            if typ != "oos" and not (cids or sids):
                errors.append(f"{where}: non-oos rows require expected_chunk_ids or expected_source_ids")

            if cids and not sids:
                sids = sorted({chunks[cid]["source_id"] for cid in cids if cid in chunks and chunks[cid].get("source_id")})

            rows.append(dict(
                qid=qid,
                type=typ,
                query=q,
                expected_chunk_ids=cids,
                expected_source_ids=sids,
                notes=(r.get("notes") or "").strip(),
            ))

    if errors:
        print("Fix these before building:\n  " + "\n  ".join(errors))
        sys.exit(1)

    write_jsonl(a.out, rows)
    print(f"Wrote {len(rows)} queries -> {a.out}   by type: {dict(Counter(r['type'] for r in rows))}")
    if not 45 <= len(rows) <= 65:
        print("note: target distribution is ~50-60 queries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", default="rag_dataset/chunks.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template")
    t.add_argument("--n-direct", type=int, default=15)
    t.add_argument("--n-caregiver", type=int, default=15)
    t.add_argument("--n-paraphrase", type=int, default=10)
    t.add_argument("--n-ar", type=int, default=15)
    t.add_argument("--n-oos", type=int, default=5)
    t.add_argument("--max-per-source", type=int, default=2)
    t.add_argument("--min-tokens", type=int, default=150)
    t.add_argument("--min-chars", type=int, default=400)
    t.add_argument("--preview-chars", type=int, default=900)
    t.add_argument("--seed", type=int, default=7)
    t.add_argument("--out-dir", default="eval_data")
    t.set_defaults(fn=cmd_template)

    f_ = sub.add_parser("find")
    f_.add_argument("keywords", nargs="+", help="all keywords must appear in the chunk")
    f_.add_argument("--top", type=int, default=8)
    f_.set_defaults(fn=cmd_find)

    b = sub.add_parser("build")
    b.add_argument("--template", default="eval_data/query_template.csv")
    b.add_argument("--out", default="eval_data/eval_queries.jsonl")
    b.set_defaults(fn=cmd_build)

    args = ap.parse_args()
    args.fn(args)
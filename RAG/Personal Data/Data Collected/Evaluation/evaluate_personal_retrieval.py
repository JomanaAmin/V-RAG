#!/usr/bin/env python3
"""Benchmark the full personal-retrieval stage (LLM router + deterministic executor).

Example:
  python evaluate_personal_retrieval.py --benchmark personal_retrieval_benchmark.json \
      --patients-dir data/patients --save-report results/personal_retrieval_report.json

Metrics (per query, then averaged overall and per query_type):
  Block Routing Accuracy  set(plan.personal_blocks) == set(expected_blocks)
  Record Recall           |retrieved & expected| / |expected|          answerable queries only
  Record Precision        |retrieved & expected| / |retrieved|         answerable queries only
  Exact Match (EM)        set(retrieved_ids) == set(expected_record_ids)   all queries
  Unanswerable Zero-Hit   retrieved_ids == []                          unanswerable queries only

Edge cases: if nothing is expected, retrieving nothing scores recall = precision = 1. If something is
expected and nothing is retrieved, precision = 0. A query whose router call or patient file fails counts
as wrong on every metric (it is never credited as a zero-hit) and is reported as an error.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from openai import APIConnectionError, AuthenticationError, NotFoundError, PermissionDeniedError

from personal_retriever import (QueryRouter, RetrievalPlan, add_llm_args, execute_personal_retrieval,
                                load_patient)

QUERY_TYPES = ["static_exact", "person_whereabouts", "temporal_filtering", "status_missed", "unanswerable"]
REQUIRED_KEYS = ["query_id", "patient_id", "ask_time", "query_ar", "query_type", "expected_blocks",
                 "expected_record_ids"]
METRICS = [("block_acc", "BlockAcc"), ("recall", "Recall"), ("precision", "Precision"),
           ("em", "EM"), ("zero_hit", "ZeroHit")]
FATAL = (AuthenticationError, PermissionDeniedError, NotFoundError, APIConnectionError)


def load_benchmark(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        sys.exit(f"{path}: expected a JSON list of entries")
    for i, entry in enumerate(data):
        missing = [k for k in REQUIRED_KEYS if k not in entry]
        if missing:
            sys.exit(f"{path}: entry {i} ({entry.get('query_id', '?')}) lacks {missing}")
    return data


def score(entry: dict[str, Any], plan: RetrievalPlan | None, retrieved: list[str],
          error: str | None) -> dict[str, Any]:
    expected = set(entry["expected_record_ids"])
    got = set(retrieved)
    answerable = entry["query_type"] != "unanswerable"
    hit = len(expected & got)
    result: dict[str, Any] = {
        "query_id": entry["query_id"], "patient_id": entry["patient_id"], "query_type": entry["query_type"],
        "query_ar": entry["query_ar"], "error": error,
        "plan": plan.model_dump() if plan else None,
        "expected_blocks": entry["expected_blocks"], "expected_filters": entry.get("expected_filters"),
        "expected_ids": sorted(expected), "retrieved_ids": retrieved,
        "missing_ids": sorted(expected - got), "extra_ids": sorted(got - expected),
        "block_acc": plan is not None and set(plan.personal_blocks) == set(entry["expected_blocks"]),
        "em": error is None and got == expected,
        "recall": None, "precision": None, "zero_hit": None,
    }
    if answerable:
        result["recall"] = hit / len(expected) if expected else float(not got)
        result["precision"] = hit / len(got) if got else float(not expected)
        if error:
            result["recall"] = result["precision"] = 0.0
    else:
        result["zero_hit"] = error is None and not retrieved
    return result


def run_one(entry: dict[str, Any], router: QueryRouter, patients: dict[str, Any]) -> dict[str, Any]:
    patient = patients[entry["patient_id"]]
    if isinstance(patient, Exception):
        return score(entry, None, [], f"patient file: {patient}")
    try:
        plan = router.plan(entry["query_ar"], entry["ask_time"])
    except FATAL:
        raise
    except Exception as err:  # one bad query must not sink the benchmark
        return score(entry, None, [], f"router: {err}")
    _, retrieved = execute_personal_retrieval(patient, plan)
    return score(entry, plan, retrieved, None)


def aggregate(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    groups = {"overall": results}
    for qtype in QUERY_TYPES:
        subset = [r for r in results if r["query_type"] == qtype]
        if subset:
            groups[qtype] = subset
    for qtype in sorted({r["query_type"] for r in results} - set(QUERY_TYPES)):
        groups[qtype] = [r for r in results if r["query_type"] == qtype]
    summary = {}
    for name, rows in groups.items():
        summary[name] = {"n": len(rows), "errors": sum(1 for r in rows if r["error"])}
        for key, _ in METRICS:
            values = [float(r[key]) for r in rows if r[key] is not None]
            summary[name][key] = sum(values) / len(values) if values else None
    return summary


def print_summary(summary: dict[str, dict[str, Any]]) -> None:
    header = f"{'Group':<22}{'N':>4}{'Err':>5}" + "".join(f"{label:>11}" for _, label in METRICS)
    print(header + "\n" + "-" * len(header))
    for name, row in summary.items():
        cells = "".join(f"{'-' if row[k] is None else f'{row[k] * 100:.1f}%':>11}" for k, _ in METRICS)
        print(f"{name:<22}{row['n']:>4}{row['errors']:>5}{cells}")
        if name == "overall":
            print("-" * len(header))
    print("\nRecall/Precision cover answerable queries; ZeroHit covers unanswerable ones; EM covers all.")


def print_failures(results: list[dict[str, Any]], top: int) -> None:
    failed = [r for r in results if r["error"] or not r["em"] or not r["block_acc"]]
    if not failed:
        print("\nNo failed queries.")
        return
    failed.sort(key=lambda r: (r["em"], (r["recall"] or 0) + (r["precision"] or 0)))
    print(f"\n=== {min(top, len(failed))} worst of {len(failed)} failed queries ===")
    for r in failed[:top]:
        print(f"\n[{r['query_id']}] ({r['query_type']}, {r['patient_id']})  {r['query_ar']}")
        if r["error"]:
            print(f"  ERROR: {r['error']}")
        print(f"  expected: blocks={r['expected_blocks']} filters={json.dumps(r['expected_filters'], ensure_ascii=False)}")
        print(f"  predicted plan: {json.dumps(r['plan'], ensure_ascii=False)}")
        print(f"  expected ids : {r['expected_ids']}")
        print(f"  retrieved ids: {r['retrieved_ids']}")
        print(f"  missing: {r['missing_ids']}   extra: {r['extra_ids']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate personal retrieval (router + executor).")
    p.add_argument("--benchmark", type=Path, default=Path("personal_retrieval_benchmark.json"))
    p.add_argument("--patients-dir", type=Path, default=Path("../data/patients"))
    p.add_argument("--limit", type=int, help="only the first N queries")
    p.add_argument("--save-report", type=Path, default=None,
                   help="e.g. results/personal_retrieval_report.json")
    p.add_argument("--workers", type=int, default=4, help="parallel router calls (default 4)")
    p.add_argument("--top-failures", type=int, default=10)
    add_llm_args(p)
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be at least 1")
    if args.workers < 1:
        p.error("--workers must be at least 1")
    if not args.benchmark.is_file():
        sys.exit(f"Benchmark not found: {args.benchmark}")

    entries = load_benchmark(args.benchmark)[: args.limit]
    patients: dict[str, Any] = {}
    for pid in {e["patient_id"] for e in entries}:
        try:
            patients[pid] = load_patient(args.patients_dir, pid)
        except (ValueError, OSError) as err:
            patients[pid] = err
    bad = sorted(pid for pid, v in patients.items() if isinstance(v, Exception))
    if bad:
        print(f"Warning: cannot load patients {bad}; their queries count as errors.", file=sys.stderr)

    router = QueryRouter(args.model, args.base_url, args.response_mode, args.temperature)
    print(f"Evaluating {len(entries)} queries with {args.model} ...", file=sys.stderr)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = []
            for i, result in enumerate(pool.map(lambda e: run_one(e, router, patients), entries), 1):
                results.append(result)
                if i % 10 == 0:
                    print(f"  {i}/{len(entries)}", file=sys.stderr)
    except NotFoundError as err:
        sys.exit(f"Model or endpoint not found ({err.message}). Check --model and --base-url.")
    except (AuthenticationError, PermissionDeniedError) as err:
        sys.exit(f"API rejected the credentials: {err.message}")
    except APIConnectionError as err:
        sys.exit(f"Cannot reach the model server: {err}")

    summary = aggregate(results)
    print()
    print_summary(summary)
    print_failures(results, args.top_failures)

    if args.save_report:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        report = {"config": {"model": args.model, "base_url": args.base_url, "response_mode": args.response_mode,
                             "temperature": args.temperature, "benchmark": str(args.benchmark),
                             "queries": len(entries)},
                  "summary": summary, "results": results}
        args.save_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nReport saved to {args.save_report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Compare LLMs on the medical QA benchmark using the same BGE-M3 retrieval index.

Uses the project's MedicalRetriever (consistent chunking) and evaluates each LLM
on the 78-item True/False clinical knowledge benchmark (ADKS + DKAS + UJA).

Each LLM is tested in two modes:
  base  – the LLM answers from its own knowledge (no retrieval)
  rag   – the LLM answers with top-5 BGE-M3 chunks as context

Outputs a comparison report with accuracy per scale, per domain, and per mode.

Examples:
  # Compare local Qwen vs Gemini on the first 10 items:
  $env:OPENAI_API_KEY = "YOUR_GEMINI_KEY"
  python compare_llms.py --limit 10 --llms v-rag-qwen gemini-4-hydrogen ^
      --base-urls http://127.0.0.1:1234/v1 https://generativelanguage.googleapis.com/v1beta/openai/

  # Full benchmark, local Qwen only (auto-saves Models_performance.txt):
  python compare_llms.py --llms v-rag-qwen

  # Base mode only, skip auto-save:
  python compare_llms.py --llms v-rag-qwen --modes base --skip-retriever --no-auto-save

  # Save to a custom path:
  python compare_llms.py --llms v-rag-qwen --save-report results/my_report.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import APIConnectionError, NotFoundError, OpenAI
from pydantic import BaseModel, ConfigDict

# Load .env from the Serving directory (supports both API_KEY and OPENAI_API_KEY)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass  # python-dotenv not installed; env vars must be set manually

# ---------------------------------------------------------------------------
# Paths — set RAG_PIPELINE_DIR early so MedicalRetriever finds its assets
# ---------------------------------------------------------------------------
SERVING_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = Path(os.getenv("RAG_PIPELINE_DIR", SERVING_DIR.parent))
os.environ.setdefault("RAG_PIPELINE_DIR", str(PIPELINE_DIR))

BENCHMARK_PATH = PIPELINE_DIR / "Evaluation" / "Generation" / "medical_qa_benchmark.json"
CHUNKS_PATH = PIPELINE_DIR / "Chunking" / "rag_dataset" / "chunks.jsonl"
EMBEDDINGS_PATH = PIPELINE_DIR / "Evaluation" / "Retrieval" / "embeddings" / "BAAI__bge-m3" / "embeddings.npy"
CHUNK_IDS_PATH = PIPELINE_DIR / "Evaluation" / "Retrieval" / "embeddings" / "BAAI__bge-m3" / "chunk_ids.json"

# ---------------------------------------------------------------------------
# Structured output contract
# ---------------------------------------------------------------------------
class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: str  # "true", "false", or "unknown"
    explanation: str
    cited_chunk_ids: list[str] = []


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
SYSTEM_BASE = """You are a clinical knowledge evaluator. You will be given a statement about
Alzheimer's disease or dementia. Answer ONLY with a JSON object:
{"verdict": "true"|"false"|"unknown", "explanation": "one sentence in English", "cited_chunk_ids": []}

Rules:
- "true" means the statement is factually correct according to current medical consensus.
- "false" means it is incorrect or misleading.
- "unknown" only if the evidence is genuinely mixed or insufficient.
- The explanation must be one sentence in English.
- cited_chunk_ids must always be an empty list []."""

SYSTEM_RAG = """You are a clinical knowledge evaluator. You will be given a statement about
Alzheimer's disease or dementia, along with source excerpts from medical references.
Answer ONLY with a JSON object:
{"verdict": "true"|"false"|"unknown", "explanation": "one sentence in English", "cited_chunk_ids": ["chunk_id", ...]}

Rules:
- Base your verdict ONLY on the supplied source excerpts.
- "true" means the excerpts support the statement.
- "false" means the excerpts contradict it or the statement is not supported.
- "unknown" if the excerpts are insufficient to decide.
- The explanation must be one sentence in English.
- cited_chunk_ids: list the chunk_ids you relied on (empty if none)."""


def _format_chunks(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{c['chunk_id']}] {c.get('title') or ''}\nSource: {c.get('url') or c.get('source_id') or 'unknown'}\n{c['text']}"
        for c in chunks
    )


# ---------------------------------------------------------------------------
# Core evaluation logic
# ---------------------------------------------------------------------------
def evaluate_one(client: OpenAI, model: str, item: dict[str, Any],
                 retriever: Any | None, mode: str) -> dict[str, Any]:
    """Evaluate one benchmark item. Returns a result dict."""
    statement = item["statement_en"]
    expected = item["expected_answer"]  # bool

    if mode == "rag" and retriever is not None:
        chunks = retriever.retrieve(statement, top_k=5)
        context = _format_chunks(chunks)
        system = SYSTEM_RAG
        user = f"Statement:\n{statement}\n\nSource excerpts:\n{context}"
    else:
        chunks = []
        system = SYSTEM_BASE
        user = f"Statement:\n{statement}"

    # Build messages with JSON-schema note for servers that lack structured outputs
    schema_note = {
        "role": "system",
        "content": "Reply with one JSON object matching this JSON Schema:\n"
        + json.dumps(Verdict.model_json_schema()),
    }
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        schema_note,
    ]

    last_error = ""
    for attempt in range(3):
        try:
            # Try structured-output parse first (OpenAI, Gemini via AI Studio)
            try:
                completion = client.chat.completions.parse(
                    model=model,
                    messages=messages[:2],
                    response_format=Verdict,
                    temperature=0.0,
                )
                parsed = completion.choices[0].message.parsed
                if parsed is not None:
                    predicted = parsed.verdict
                    explanation = parsed.explanation
                    cited = parsed.cited_chunk_ids
                    break
            except Exception:
                pass  # fall through to JSON mode

            # JSON mode fallback (LM Studio, Ollama, vLLM) — plain chat, no response_format
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
            )
            content = (completion.choices[0].message.content or "").strip()
            # Extract JSON from markdown code fences if present
            if content.startswith("```"):
                parts = content.split("```")
                content = parts[1] if len(parts) > 1 else content
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()
            data = json.loads(content)
            parsed = Verdict(**data)
            predicted = parsed.verdict
            explanation = parsed.explanation
            cited = parsed.cited_chunk_ids
            break

        except (APIConnectionError, NotFoundError) as exc:
            last_error = f"Connection: {exc}"
        except Exception as exc:
            last_error = str(exc)

        if attempt < 2:
            time.sleep(2 ** attempt)

    else:
        # All retries exhausted without a break
        return {
            "item_id": item["id"], "mode": mode,
            "error": last_error or "All retries exhausted", "correct": False,
        }

    expected_str = "true" if expected else "false"
    correct = predicted == expected_str

    return {
        "item_id": item["id"],
        "scale": item["scale"],
        "domain": item.get("domain", ""),
        "statement": statement,
        "expected": expected_str,
        "predicted": predicted,
        "correct": correct,
        "explanation": explanation,
        "cited_chunk_ids": cited if mode == "rag" else [],
        "mode": mode,
    }


def run_benchmark(client: OpenAI, model: str, items: list[dict[str, Any]],
                  retriever: Any | None, mode: str, workers: int) -> list[dict[str, Any]]:
    """Run all items for one (model, mode) combination."""
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(evaluate_one, client, model, item, retriever, mode): item["id"]
            for item in items
        }
        for future in as_completed(futures):
            item_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                status = "OK" if result.get("correct") else "XX"
                if "error" in result:
                    status = "!!"
                print(f"  {status} {item_id} [{mode}]")
            except Exception as exc:
                results.append({"item_id": item_id, "mode": mode, "error": str(exc), "correct": False})
                print(f"  !! {item_id} [{mode}] ERROR: {exc}")
    return results


def compute_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute accuracy stats from results."""
    total = len([r for r in results if "error" not in r])
    correct = len([r for r in results if r.get("correct")])
    errors = len([r for r in results if "error" in r])

    by_scale: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})
    by_domain: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})

    for r in results:
        if "error" in r:
            continue
        scale = r.get("scale", "unknown")
        domain = r.get("domain", "unknown")
        by_scale[scale]["total"] += 1
        by_domain[domain]["total"] += 1
        if r.get("correct"):
            by_scale[scale]["correct"] += 1
            by_domain[domain]["correct"] += 1

    return {
        "total_items": total + errors,
        "evaluated": total,
        "errors": errors,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0,
        "by_scale": {
            s: {"total": v["total"], "correct": v["correct"],
                "accuracy": round(v["correct"] / v["total"], 4) if v["total"] else 0}
            for s, v in sorted(by_scale.items())
        },
        "by_domain": {
            d: {"total": v["total"], "correct": v["correct"],
                "accuracy": round(v["correct"] / v["total"], 4) if v["total"] else 0}
            for d, v in sorted(by_domain.items())
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Compare LLMs on the medical QA benchmark (same BGE-M3 chunks).")
    p.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH,
                   help="Path to medical_qa_benchmark.json")
    p.add_argument("--llms", nargs="+", default=["v-rag-qwen"],
                   help="LLM model IDs to compare (e.g. v-rag-qwen gemini-4-hydrogen)")
    p.add_argument("--base-urls", nargs="*", default=[],
                   help="Base URLs for each LLM (same order as --llms). "
                        "Default: http://127.0.0.1:1234/v1 for all.")
    p.add_argument("--modes", nargs="+", choices=["base", "rag", "both"], default=["both"],
                   help="Which modes to evaluate (default: both)")
    p.add_argument("--limit", type=int, default=0,
                   help="Limit to first N items (0 = all)")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel workers (default: 1)")
    p.add_argument("--save-report", type=Path, default=None,
                   help="Save JSON report to this path (auto-saves Models_performance.txt by default)")
    p.add_argument("--no-auto-save", action="store_true",
                   help="Skip auto-saving Models_performance.txt")
    p.add_argument("--skip-retriever", action="store_true",
                   help="Skip loading the medical retriever (base mode only)")
    args = p.parse_args(argv)

    # Load benchmark
    if not args.benchmark.is_file():
        sys.exit(f"Benchmark not found: {args.benchmark}")
    items = json.loads(args.benchmark.read_text(encoding="utf-8"))
    if args.limit:
        items = items[:args.limit]
    print(f"Loaded {len(items)} benchmark items from {args.benchmark.name}")

    # Resolve modes
    modes = args.modes
    if "both" in modes:
        modes = ["base", "rag"]

    # Load retriever once (consistent chunking for all LLMs)
    retriever = None
    if "rag" in modes and not args.skip_retriever:
        from medical_retriever import MedicalRetriever
        try:
            retriever = MedicalRetriever()
            print(f"Loaded BGE-M3 retriever ({len(retriever.chunk_ids)} chunks)")
        except FileNotFoundError as exc:
            print(f"WARNING: Cannot load retriever: {exc}")
            print("  RAG mode will be skipped. Set RAG_PIPELINE_DIR or run from Serving/")
            modes = [m for m in modes if m != "rag"]
            if not modes:
                sys.exit("No modes left to evaluate.")

    # Resolve base URLs
    base_urls = args.base_urls
    while len(base_urls) < len(args.llms):
        base_urls.append("http://127.0.0.1:1234/v1")

    # Run evaluation
    all_results: dict[str, dict[str, Any]] = {}
    start_time = datetime.now()

    for llm, base_url in zip(args.llms, base_urls):
        api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or "not-needed"
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=180, max_retries=2)
        print(f"\n{'='*60}")
        print(f"LLM: {llm}  |  Base URL: {base_url}")
        print(f"{'='*60}")

        llm_results: dict[str, Any] = {"model": llm, "base_url": base_url, "modes": {}}

        for mode in modes:
            print(f"\n--- {mode.upper()} mode ---")
            results = run_benchmark(client, llm, items, retriever, mode, args.workers)
            stats = compute_stats(results)
            llm_results["modes"][mode] = {
                "stats": stats,
                "results": results,
            }
            print(f"  Accuracy: {stats['accuracy']:.1%} ({stats['correct']}/{stats['evaluated']})")

        all_results[llm] = llm_results

    # Summary table
    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    header = f"{'Model':<30} {'Mode':<8} {'Accuracy':<10} {'Correct/Total'}"
    print(header)
    print("-" * len(header))
    for llm, data in all_results.items():
        for mode, mode_data in data["modes"].items():
            s = mode_data["stats"]
            print(f"{llm:<30} {mode:<8} {s['accuracy']:.1%}       {s['correct']}/{s['evaluated']}")

    # By-scale breakdown
    print(f"\n--- By Scale ---")
    for llm, data in all_results.items():
        for mode, mode_data in data["modes"].items():
            s = mode_data["stats"]
            print(f"\n{llm} [{mode}]:")
            for scale, ss in s["by_scale"].items():
                print(f"  {scale:<20} {ss['accuracy']:.1%} ({ss['correct']}/{ss['total']})")

    print(f"\nCompleted in {elapsed:.0f}s")

    # ---- Auto-save Models_performance.txt ----
    if not args.no_auto_save:
        report_path = args.save_report or (SERVING_DIR / "Models_performance.txt")
        _write_performance_report(report_path, all_results, items, start_time, elapsed)
        print(f"\nPerformance report saved to {report_path}")

    # Also save full JSON if explicitly requested with .json extension
    if args.save_report and args.save_report.suffix == ".json":
        report = {
            "benchmark": str(args.benchmark),
            "timestamp": start_time.isoformat(),
            "elapsed_seconds": elapsed,
            "num_items": len(items),
            "models": all_results,
        }
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON report saved to {args.save_report}")

    return 0


def _write_performance_report(path: Path, all_results: dict, items: list,
                               start_time: datetime, elapsed: float) -> None:
    """Write a human-readable Models_performance.txt with date, model info, and results."""
    lines = []
    lines.append("=" * 70)
    lines.append("V-RAG LLM Comparison Report")
    lines.append("=" * 70)
    lines.append(f"Date:       {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Benchmark:  medical_qa_benchmark.json ({len(items)} items)")
    lines.append(f"Duration:   {elapsed:.0f}s")
    lines.append("")

    for llm, data in all_results.items():
        lines.append("-" * 70)
        lines.append(f"Model:      {llm}")
        lines.append(f"Base URL:   {data['base_url']}")
        lines.append("")

        # Header
        lines.append(f"  {'Mode':<8} {'Accuracy':<10} {'Correct':<8} {'Evaluated':<10} {'Errors':<8}")
        lines.append(f"  {'-'*8} {'-'*10} {'-'*8} {'-'*10} {'-'*8}")

        for mode, mode_data in data["modes"].items():
            s = mode_data["stats"]
            lines.append(f"  {mode:<8} {s['accuracy']:.1%}       {s['correct']:<8} "
                         f"{s['evaluated']:<10} {s['errors']:<8}")

        # By scale
        lines.append("")
        lines.append("  By Scale:")
        for mode, mode_data in data["modes"].items():
            s = mode_data["stats"]
            lines.append(f"    [{mode}]")
            for scale, ss in s["by_scale"].items():
                lines.append(f"      {scale:<25} {ss['accuracy']:.1%} ({ss['correct']}/{ss['total']})")

        # By domain
        lines.append("")
        lines.append("  By Domain:")
        for mode, mode_data in data["modes"].items():
            s = mode_data["stats"]
            lines.append(f"    [{mode}]")
            for domain, ds in s["by_domain"].items():
                lines.append(f"      {domain:<30} {ds['accuracy']:.1%} ({ds['correct']}/{ds['total']})")

        # Per-item details
        lines.append("")
        lines.append("  Per-Item Results:")
        for mode, mode_data in data["modes"].items():
            lines.append(f"    [{mode}]")
            for r in mode_data["results"]:
                if "error" in r:
                    lines.append(f"      {r['item_id']:<12} ERROR: {r['error'][:80]}")
                else:
                    mark = "OK" if r["correct"] else "XX"
                    lines.append(f"      {mark} {r['item_id']:<12} expected={r['expected']:<6} "
                                 f"predicted={r['predicted']:<8}  {r['explanation'][:80]}")

        lines.append("")

    lines.append("=" * 70)
    lines.append("End of Report")
    lines.append("=" * 70)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

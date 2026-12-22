#!/usr/bin/env python3
"""Merge multiple JSONL / concatenated-JSON files into a single clean JSONL file."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_json_stream(path: Path) -> List[Dict[str, Any]]:
    """Parse single-line JSONL, multi-line concatenated JSON objects, or a JSON array."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array in {path}")
        return data

    decoder = json.JSONDecoder()
    records: List[Dict[str, Any]] = []
    idx = 0
    length = len(text)

    while idx < length:
        while idx < length and text[idx].isspace():
            idx += 1
        if idx >= length:
            break
        obj, end_idx = decoder.raw_decode(text, idx)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in {path} at char {idx}, got {type(obj).__name__}")
        records.append(obj)
        idx = end_idx

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge JSONL files into one output JSONL file.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=[Path(f"file{i}.jsonl") for i in range(1, 6)],
        help="Input JSONL files in order (default: file1.jsonl ... file5.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval_remo_personal.jsonl"),
        help="Output JSONL path (default: eval_remo_personal.jsonl).",
    )
    args = parser.parse_args()

    all_records: List[Dict[str, Any]] = []
    seen_ids = set()

    for path in args.inputs:
        records = load_json_stream(path)
        print(f"Loaded {len(records)} records from {path}")

        for rec in records:
            qid = rec.get("query_id")
            if qid is not None:
                if qid in seen_ids:
                    print(f"  [WARN] Duplicate query_id '{qid}' found in {path}")
                seen_ids.add(qid)
            all_records.append(rec)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nMerged {len(all_records)} total records into {args.output}")


if __name__ == "__main__":
    main()
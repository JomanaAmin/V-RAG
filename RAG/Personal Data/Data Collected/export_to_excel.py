#!/usr/bin/env python3
"""Export a JSONL / concatenated-JSON file to a formatted Excel sheet (.xlsx)."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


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
            raise ValueError(
                f"Expected JSON object in {path} at char {idx}, got {type(obj).__name__}"
            )
        records.append(obj)
        idx = end_idx

    return records


def export_to_excel(records: List[Dict[str, Any]], output_path: Path) -> None:
    """Write records to a styled .xlsx workbook."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Queries"

    columns = [
        ("query_id", 14, False),
        ("patient_id", 12, False),
        ("category", 24, False),
        ("remora_signal", 22, False),
        ("query", 46, True),
        ("reference_datetime", 22, False),
        ("expected_tier", 16, False),
        ("gold_record_ids", 34, False),
        ("should_abstain", 15, False),
        ("expected_certainty", 24, False),
        ("gold_answer", 60, True),
    ]

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    zebra_fill = PatternFill(start_color="F5F7FA", end_color="F5F7FA", fill_type="solid")
    thin_side = Side(border_style="thin", color="D0D7DE")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    # Header row
    ws.append([col[0] for col in columns])
    ws.row_dimensions[1].height = 24
    for col_idx, (_, width, _) in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = cell_border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    # Data rows
    for row_idx, rec in enumerate(records, start=2):
        gold_ids = rec.get("gold_record_ids")
        gold_ids_str = (
            ", ".join(str(x) for x in gold_ids)
            if isinstance(gold_ids, list)
            else str(gold_ids or "")
        )

        row_values = [
            rec.get("query_id", ""),
            rec.get("patient_id", ""),
            rec.get("category", ""),
            rec.get("remora_signal", ""),
            rec.get("query", ""),
            rec.get("reference_datetime", ""),
            rec.get("expected_tier", ""),
            gold_ids_str,
            rec.get("should_abstain", False),
            rec.get("expected_certainty", ""),
            rec.get("gold_answer", ""),
        ]
        ws.append(row_values)

        is_even = row_idx % 2 == 0
        for col_idx, (_, _, is_arabic) in enumerate(columns, start=1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.border = cell_border
            if is_even:
                cell.fill = zebra_fill
            cell.alignment = Alignment(
                horizontal="right" if is_arabic else "left",
                vertical="top",
                wrap_text=True,
                readingOrder=2 if is_arabic else 1,  # 2 = RTL, 1 = LTR
            )

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{len(records) + 1}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a JSONL file to Excel (.xlsx).")
    parser.add_argument("input_file", type=Path, help="Input .json or .jsonl file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .xlsx path (default: same name as input with .xlsx extension).",
    )
    args = parser.parse_args()

    output_path = args.output or args.input_file.with_suffix(".xlsx")
    records = load_json_stream(args.input_file)
    export_to_excel(records, output_path)
    print(f"Exported {len(records)} rows to {output_path}")


if __name__ == "__main__":
    main()
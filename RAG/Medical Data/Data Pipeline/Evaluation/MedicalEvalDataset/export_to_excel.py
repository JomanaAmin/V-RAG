import glob
import json
import re
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OUTPUT_DIR = Path(r"Y:\Grad\MedicalEvalDataset\output")
EXCEL_PATH = OUTPUT_DIR / "adrd_candidates_review.xlsx"

# Keywords that often trigger non-ADRD matches (e.g., pediatric "caregiver")
GENERIC_ONLY_KEYWORDS = {
    "caregiv", "caregiver", "caregivers", "caregiving",
    "geriatric", "nursing home", "assisted living", "delirium",
}

ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
MAX_CELL_LEN = 32000


def clean_cell(val) -> str:
    if val is None:
        return ""
    s = ILLEGAL_XML_RE.sub("", str(val))
    # Prevent Excel from treating text starting with '=' as a formula
    if s.startswith("="):
        s = "'" + s
    if len(s) > MAX_CELL_LEN:
        s = s[:MAX_CELL_LEN] + "\n... [truncated]"
    return s


def extract_ideal_answer(meta: dict) -> str:
    ideal = meta.get("ideal_completions_data")
    if isinstance(ideal, dict):
        return clean_cell(ideal.get("ideal_completion", ""))
    return ""


def load_candidates(jsonl_path: Path) -> pd.DataFrame:
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            meta = rec.get("raw_metadata") or {}
            kws = meta.get("matched_keywords") or []
            kw_set = {k.lower() for k in kws}
            generic_only = bool(kw_set) and kw_set.issubset(GENERIC_ONLY_KEYWORDS)

            rows.append({
                "id": clean_cell(rec.get("id")),
                "track": clean_cell(rec.get("track")),
                "matched_keywords": clean_cell(", ".join(kws)),
                "generic_only_match": "YES" if generic_only else "NO",
                "question": clean_cell(rec.get("question")),
                "reference_answer": clean_cell(rec.get("reference_answer")),
                "healthbench_ideal_answer": extract_ideal_answer(meta),
                "answer_origin": clean_cell(rec.get("answer_origin")),
                "split": clean_cell(meta.get("split")),
                "manual_keep": "",   # fill in YES / NO while reviewing
                "notes": "",
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        # Sort core ADRD matches (NO) to the top, generic-only (YES) to the bottom
        df = df.sort_values(by=["generic_only_match", "id"]).reset_index(drop=True)
    return df


def style_workbook(path: Path) -> None:
    wb = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")
    generic_fill = PatternFill("solid", fgColor="FFF2CC")

    col_widths = {
        "id": 18,
        "track": 20,
        "matched_keywords": 28,
        "generic_only_match": 18,
        "question": 55,
        "reference_answer": 65,
        "healthbench_ideal_answer": 55,
        "answer_origin": 18,
        "split": 16,
        "manual_keep": 14,
        "notes": 25,
    }

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

        headers = [cell.value for cell in ws[1]]
        for col_idx, cell in enumerate(ws[1], 1):
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            col_name = headers[col_idx - 1]
            ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 22)

        generic_col = headers.index("generic_only_match") + 1 if "generic_only_match" in headers else None

        for row in ws.iter_rows(min_row=2):
            is_generic = generic_col and row[generic_col - 1].value == "YES"
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                if is_generic:
                    cell.fill = generic_fill

    wb.save(path)


def main():
    files = sorted(Path(p) for p in glob.glob(str(OUTPUT_DIR / "candidates_*.jsonl")))
    if not files:
        print(f"No candidates_*.jsonl files found in {OUTPUT_DIR}")
        return

    summary_rows = []
    sheet_dfs = {}

    for f in files:
        name = f.stem.replace("candidates_", "")[:31]
        df = load_candidates(f)
        # Drop the HealthBench-only column from other datasets to keep sheets clean
        if name != "healthbench" and "healthbench_ideal_answer" in df.columns:
            df = df.drop(columns=["healthbench_ideal_answer"])

        total = len(df)
        generic_n = int((df["generic_only_match"] == "YES").sum()) if total else 0
        core_n = total - generic_n

        summary_rows.append({
            "dataset": name,
            "total_candidates": total,
            "core_adrd_hits": core_n,
            "generic_only_hits (highlighted yellow)": generic_n,
        })
        sheet_dfs[name] = df

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df.loc[len(summary_df)] = {
            "dataset": "TOTAL",
            "total_candidates": int(summary_df["total_candidates"].sum()),
            "core_adrd_hits": int(summary_df["core_adrd_hits"].sum()),
            "generic_only_hits (highlighted yellow)": int(summary_df["generic_only_hits (highlighted yellow)"].sum()),
        }

    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        for name, df in sheet_dfs.items():
            df.to_excel(writer, sheet_name=name, index=False)

    style_workbook(EXCEL_PATH)
    print(f"Created {EXCEL_PATH}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
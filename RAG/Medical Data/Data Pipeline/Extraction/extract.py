#!/usr/bin/env python3
"""
Document check + extraction pipeline for the dementia/ADRD RAG knowledge base.

    python rag_pipeline.py                      # check_only (default)
    python rag_pipeline.py --mode extract       # Docling extraction

Modes
-----
check_only : live-check every included source (HTTP status, redirects, file type,
             PDF signature, bot/login/error pages, thin content), cache good
             downloads, write url_check_report.xlsx. Docling is NOT imported.
extract    : reuse valid cached files (or download), convert with Docling, write
             Markdown + Docling JSON + document-level metadata JSON, quality flags,
             exact-duplicate detection, source_inventory_docling.xlsx and a run log.

Metadata is kept in three layers (see build_metadata_json):
    rag_metadata       -> inherited by chunks later
    source_management  -> traceability only, NOT attached to every chunk
    extraction         -> produced by this pipeline
The original Excel values are never modified; document-derived values are stored
separately under `extracted_candidates`.
"""
from __future__ import annotations

import os
# Must be set before numpy/torch load: cap math-library threads so memory use stays bounded.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import csv
import gc
import hashlib
import html as html_lib
import json
import logging
import os
import re
import shutil
import sys
import time
import traceback
import unicodedata
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pandas as pd
from bs4 import BeautifulSoup

PIPELINE_VERSION = "1.1"
HTML_CLEAN_VERSION = "3"   # bump when the HTML cleaning rules change: re-extracts HTML sources only
log = logging.getLogger("rag")


# =============================================================================
# CONFIGURATION  (edit here, or override a few values from the command line)
# =============================================================================
@dataclass
class Config:
    # --- input / output ---------------------------------------------------
    input_file: Path = Path("ADRD_source_inventory_reassessedV3.xlsx")
    sheet_name: str = "Inventory"            # falls back to the first sheet
    local_files_dir: Path | None = None      # base for relative `local_file` paths (default: folder of input file)
    manual_dir: Path = Path("manual_downloads")  # drop manually saved files here as <row_id>.pdf / <row_id>.html
    cache_dir: Path = Path("rag_cache")
    output_dir: Path = Path(".")             # where the .xlsx reports are written
    mode: str = "check_only"                 # "check_only" | "extract"
    refresh: bool = False                    # ignore cache, re-download everything
    force: bool = False                      # re-run Docling even if nothing changed
    only_ids: tuple = ()                     # process only these row_ids (partial run; writes *_partial.xlsx)

    # --- HTTP ---------------------------------------------------------------
    # Identifies itself (crawler convention) and does not impersonate a browser.
    # Put a real contact address in here.
    user_agent: str = "Mozilla/5.0 (compatible; rag-kb-extractor/1.0; non-commercial research; +mailto:you@example.org)"
    connect_timeout_s: float = 10.0
    read_timeout_s: float = 40.0
    max_retries: int = 2                     # retries for timeouts / connection errors / 429 / 5xx
    backoff_base_s: float = 3.0
    retry_after_cap_s: float = 30.0
    min_delay_per_host_s: float = 1.5        # polite rate limit per host
    max_download_mb: float = 50.0            # larger files are NOT downloaded

    # --- cache ----------------------------------------------------------------
    cache_max_age_days: float = 30.0         # extract mode re-validates cached files older than this

    # --- HTML checks / cleaning ---------------------------------------------
    min_html_main_chars: int = 200           # below this the page is "LOW_CONTENT" (not extracted)
    max_link_text_ratio: float = 0.60        # above this the "main" content is mostly navigation
    unwrap_layout_tables: bool = True        # header-less tables -> plain text (stops merged cells being repeated)

    # --- extraction quality thresholds (flag for review, never reject) -----
    empty_chars: int = 100
    short_chars: int = 1500
    low_page_chars: int = 40                 # a PDF page with fewer chars is "low text"
    low_page_fraction: float = 0.20          # flag if >= this share of pages is low text
    html_text_loss_ratio: float = 0.50       # Docling md < this * cleaned-HTML text => text loss
    garble_replacement_ratio: float = 0.005  # U+FFFD share
    garble_min_normal_ratio: float = 0.85    # share of "normal" characters
    garble_single_letter_ratio: float = 0.25 # share of 1-letter tokens (spaced-out letters)
    garble_cid_count: int = 5                # "(cid:123)" font-mapping failures

    # --- Docling --------------------------------------------------------------
    # --- Docling --------------------------------------------------------------
    docling_timeout_s: float | None = 1800.0
    table_mode: str = "fast"                 # "fast" | "accurate"
    docling_threads: int = 4
    docling_recycle_every: int = 10          # rebuild the Docling converter after N conversions to release memory

    # derived directories
    @property
    def raw_dir(self) -> Path: return self.cache_dir / "raw_files"
    @property
    def md_dir(self) -> Path: return self.cache_dir / "docling_md"
    @property
    def json_dir(self) -> Path: return self.cache_dir / "docling_json"
    @property
    def meta_dir(self) -> Path: return self.cache_dir / "metadata"
    @property
    def log_dir(self) -> Path: return self.cache_dir / "logs"


# Metadata layers (field names are the Excel column names; row_id -> source_id)
RAG_FIELDS = [
    "title", "url", "organization", "document_type", "publication_date", "last_updated",
    "categories", "audience", "kb_categories", "specific_topics", "conditions_covered", "source_type",
]
MGMT_FIELDS = [
    "credibility_notes", "credibility_notes_reassessed", "decision", "local_file",
    "extraction_status", "user_note", "academic_decision", "academic_reason",
    "rag_decision", "rag_reason", "screening_notes", "verification_status", "categories_previous",
]
# Excel header variants accepted for a canonical field (the value is still read untouched).
COLUMN_ALIASES = {"user_note": ["user_note (unnamed in original)"]}

# Statuses produced by the access check. Anything else than OK_* needs a human.
HINTS = {
    "BLOCKED_401": "Login required. Save the file manually (see manual_downloads/).",
    "BLOCKED_403": "Server refused automated access. Not bypassed - open it in your browser and save it to manual_downloads/.",
    "RATE_LIMITED_429": "Rate limited. Re-run later (raise min_delay_per_host_s) or save manually.",
    "NOT_FOUND_404": "Page not found. Find the new URL, or save the document manually.",
    "GONE_410": "Resource permanently removed. Find a replacement or save a copy manually.",
    "BOT_CHALLENGE": "Bot-verification page returned. Not bypassed - open in your browser and save manually.",
    "LOGIN_REQUIRED": "Login page returned instead of content. Save the document manually.",
    "ERROR_PAGE": "An error page was returned with HTTP 200. Check the URL or save manually.",
    "LOW_CONTENT": "Almost no readable text (JavaScript-rendered or empty). Save the rendered page (Print to PDF) manually.",
    "EXPECTED_PDF_GOT_HTML": "URL looks like a PDF but returned an HTML page (landing page / interstitial). Download the PDF manually.",
    "INVALID_PDF": "Declared as PDF but the file has no PDF signature. Download manually.",
    "TOO_LARGE": "File exceeds max_download_mb. Raise the limit or download manually.",
    "TIMEOUT": "Timed out after retries. Re-run later or save manually.",
    "CONNECTION_ERROR": "Could not connect (DNS/TLS/network). Re-run later or save manually.",
    "UNSUPPORTED_TYPE": "File type is not PDF/HTML. Convert/save as PDF or HTML.",
    "EMPTY_FILE": "Empty file.",
    "MISSING_URL": "No URL and no local file for this row.",
    "INVALID_URL": "URL is not http(s). Put local paths in the `local_file` column.",
    "LOCAL_NOT_FOUND": "`local_file` is set but the file does not exist.",
}

BOT_PHRASES = [
    "checking your browser", "performing security verification", "enable javascript and cookies to continue",
    "just a moment", "verify you are human", "verify you are not a robot", "are you a robot",
    "unusual traffic from your", "attention required", "access denied", "request unsuccessful",
]
BOT_MARKERS = ["cf-chl", "challenge-platform", "/cdn-cgi/challenge", "_incapsula_", "px-captcha", "datadome"]
ERROR_TITLE_RE = re.compile(r"^\s*(403|404|500|503)\b|page not found|not found|server error|service unavailable|access denied", re.I)
LOGIN_URL_RE = re.compile(r"/(log-?in|sign-?in|sso|auth)(/|\?|$)", re.I)

JUNK_TAGS = ["script", "style", "noscript", "template", "svg", "iframe", "nav", "aside", "footer", "form", "button", "select"]
JUNK_ROLES = ["navigation", "complementary", "contentinfo", "search", "dialog", "banner"]
BOILER_RE = re.compile(
    r"(cookie|consent|gdpr|breadcrumb|skip-?link|social|share|newsletter|subscribe|sidebar|"
    r"advert|(^|[-_ ])ad([-_ ]|$)|popup|modal|print-only|feedback|related-|pagination)", re.I)
CONTAINER_SELECTORS = ["main", "[role=main]", "article", "#main-content", "#content", ".main-content", "#main", ".content"]
META_DATES = {
    "modified": ["article:modified_time", "og:updated_time", "dcterms.modified", "last-modified", "revised"],
    "published": ["article:published_time", "dcterms.date", "dcterms.created", "date"],
}


# =============================================================================
# SMALL HELPERS
# =============================================================================
def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def age_days(iso: str) -> float:
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds() / 86400
    except Exception:
        return float("inf")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(row_id: str) -> str:
    """Filesystem-safe, collision-resistant name derived from row_id ('ADRD-001' stays 'ADRD-001')."""
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", row_id).strip("._")[:80] or "src"
    if s != row_id:
        s += "_" + hashlib.sha1(row_id.encode("utf-8")).hexdigest()[:6]
    return s


def clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def excel_safe(v):
    """openpyxl rejects control characters; only used for pipeline-generated text."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v) if isinstance(v, str) else v


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_text(text: str) -> str:
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)           # Docling placeholders
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


# =============================================================================
# INVENTORY
# =============================================================================
@dataclass
class Source:
    index: int                 # position among included rows (0-based)
    row_id: str                # stable identifier (Excel `row_id`)
    name: str                  # safe filename stem
    url: str
    local_file: str
    row: dict                  # ALL original columns, untouched strings
    cols: dict = field(default_factory=dict)   # canonical field -> actual Excel column name

    def get(self, canonical: str):
        """Original Excel value for a canonical field, or None if empty/missing."""
        col = self.cols.get(canonical)
        v = self.row.get(col, "") if col else ""
        return v if str(v).strip() != "" else None


def load_inventory(cfg: Config) -> tuple[pd.DataFrame, list[Source]]:
    if not cfg.input_file.exists():
        raise FileNotFoundError(f"Input workbook not found: {cfg.input_file}")
    xl = pd.ExcelFile(cfg.input_file)
    sheet = cfg.sheet_name if cfg.sheet_name in xl.sheet_names else xl.sheet_names[0]
    # dtype=str + no NA parsing => every value is kept exactly as stored in the workbook
    df = xl.parse(sheet, dtype=str, keep_default_na=False, na_values=[])
    log.info("Read sheet '%s': %d rows, %d columns", sheet, len(df), len(df.columns))

    stripped = {str(c).strip(): c for c in df.columns}
    cols = {}
    for canon in ["row_id", "decision", "url"] + RAG_FIELDS + MGMT_FIELDS:
        for cand in [canon] + COLUMN_ALIASES.get(canon, []):
            if cand in stripped:
                cols[canon] = stripped[cand]
                break
    for required in ("row_id", "decision", "url"):
        if required not in cols:
            raise ValueError(f"Required column '{required}' not found. Columns: {list(df.columns)}")
    for canon, actual in cols.items():
        if canon != actual:
            log.warning("Column '%s' is used as '%s' (original header kept in outputs).", actual, canon)
    missing = [c for c in RAG_FIELDS + MGMT_FIELDS if c not in cols]
    if missing:
        log.warning("Columns not found (will be null in metadata): %s", missing)

    inc = df[df[cols["decision"]].astype(str).str.strip() == "Include"].reset_index(drop=True)
    log.info("Included rows (decision == 'Include'): %d of %d", len(inc), len(df))

    sources, seen_ids, seen_names = [], set(), {}
    for i, row in inc.iterrows():
        rid = str(row[cols["row_id"]]).strip()
        if not rid:
            raise ValueError(f"Included row at position {i} has an empty row_id.")
        if rid in seen_ids:
            raise ValueError(f"Duplicate row_id among included rows: {rid}")
        seen_ids.add(rid)
        name = safe_name(rid)
        if name in seen_names:
            raise ValueError(f"row_ids '{rid}' and '{seen_names[name]}' map to the same filename '{name}'.")
        seen_names[name] = rid
        r = {c: row[c] for c in inc.columns}
        sources.append(Source(i, rid, name, str(row[cols["url"]]).strip(),
                              str(row[cols["local_file"]]).strip() if "local_file" in cols else "", r, cols))
    return inc, sources


# =============================================================================
# HTML: inspection and main-content extraction
# =============================================================================
def make_soup(data: bytes) -> BeautifulSoup:
    try:
        return BeautifulSoup(data, "lxml")
    except Exception:
        return BeautifulSoup(data, "html.parser")


def _meta(soup: BeautifulSoup, names: list[str]) -> str | None:
    for n in names:
        el = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
        if el and clean_ws(el.get("content", "")):
            return clean_ws(el["content"])
    return None


BLOCK_TAGS = ["p", "div", "ul", "ol", "table", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre"]


LAYOUT_AVG_CELL_CHARS = 150      # tables whose cells average more than this are page layout (prose), not data
_TAG_FACTORY = BeautifulSoup("", "html.parser")


def _own_rows(t):
    return [tr for tr in t.find_all("tr") if tr.find_parent("table") is t]


def _own_cells(tr):
    return tr.find_all(["td", "th"], recursive=False)


def _span(cell, attr: str) -> int:
    try:
        return max(1, int(str(cell.get(attr, 1)).strip() or 1))
    except ValueError:
        return 1


def is_layout_table(t) -> bool:
    """True for tables used to lay out a page; False for real data tables (rows x columns of short values).
    Layout: wraps another table, has one column or one row, or its cells hold prose (long text)."""
    if t.find("table"):
        return True
    rows = _own_rows(t)
    cells = [c for r in rows for c in _own_cells(r)]
    if not cells:
        return True
    ncols = max(sum(_span(c, "colspan") for c in _own_cells(r)) for r in rows)
    if ncols <= 1 or len(rows) <= 1:
        return True
    avg = sum(len(c.get_text(" ", strip=True)) for c in cells) / len(cells)
    return avg > LAYOUT_AVG_CELL_CHARS


def _unwrap_table(t) -> None:
    """Turn a layout table into plain blocks. Only this table's own rows/cells are touched, so data tables
    nested inside it stay intact."""
    for w in [x for x in t.find_all(["tbody", "thead", "tfoot", "colgroup"]) if x.find_parent("table") is t]:
        w.extract() if w.name == "colgroup" else w.unwrap()
    for tr in _own_rows(t):
        for cell in _own_cells(tr):
            cell.name = "div" if cell.find(BLOCK_TAGS) else "p"
            cell.attrs.pop("colspan", None)
            cell.attrs.pop("rowspan", None)
        tr.name = "div"
    t.name = "div"


def _tidy_data_table(t) -> None:
    """Stop Docling repeating merged-cell text: a title row spanning the whole table becomes a paragraph before
    the table, and any other colspan cell becomes one cell plus empty cells. (rowspan is left as it is.)"""
    rows = _own_rows(t)
    ncols = max(sum(_span(c, "colspan") for c in _own_cells(r)) for r in rows)
    for tr in list(rows):                                   # leading full-width title rows
        cells = _own_cells(tr)
        if len(cells) == 1 and _span(cells[0], "colspan") >= ncols:
            text = cells[0].get_text(" ", strip=True)
            if text:
                p = _TAG_FACTORY.new_tag("p")
                b = _TAG_FACTORY.new_tag("b")
                b.string = text
                p.append(b)
                t.insert_before(p)
            tr.extract()
        else:
            break
    for tr in _own_rows(t):
        for cell in _own_cells(tr):
            n = _span(cell, "colspan")
            if n > 1:
                cell.attrs.pop("colspan", None)
                for _ in range(n - 1):
                    cell.insert_after(_TAG_FACTORY.new_tag("td"))


def unwrap_layout_tables(container) -> tuple[int, int]:
    """Layout tables (e.g. DailyMed page wrappers) become plain blocks; real data tables are kept, with merged
    cells expanded. Returns (layout tables unwrapped, data tables kept).
    Docling copies a merged cell into every grid slot it spans, which repeats text 2-4x, hence the expansion."""
    unwrapped = kept = 0
    for t in reversed(container.find_all("table")):          # innermost first
        if is_layout_table(t):
            _unwrap_table(t)
            unwrapped += 1
        else:
            _tidy_data_table(t)
            kept += 1
    return unwrapped, kept


def extract_main_html(data: bytes, cfg: Config) -> tuple[str, dict]:
    """Return (cleaned HTML of the main content, info). Heuristic boilerplate removal."""
    soup = make_soup(data)
    head_title = clean_ws(soup.title.get_text()) if soup.title else ""
    h1 = soup.find("h1")
    page_h1 = clean_ws(h1.get_text()) if h1 else ""
    info = {
        "extracted_title": page_h1 or _meta(soup, ["og:title"]) or head_title or None,
        "extracted_last_updated": _meta(soup, META_DATES["modified"]),
        "extracted_publication_date": _meta(soup, META_DATES["published"]),
    }

    for tag in soup(JUNK_TAGS):
        tag.extract()
    for el in soup.find_all(attrs={"role": JUNK_ROLES}):
        el.extract()
    for el in soup.find_all(True):
        a = el.attrs or {}
        if ("hidden" in a or str(a.get("aria-hidden", "")).lower() == "true"
                or "display:none" in str(a.get("style", "")).replace(" ", "").lower()):
            el.extract()

    container, how = None, ""
    for sel in CONTAINER_SELECTORS:
        cands = soup.select(sel)
        best = max(cands, key=lambda e: len(e.get_text(" ", strip=True)), default=None)
        if best is not None and len(best.get_text(" ", strip=True)) >= cfg.min_html_main_chars:
            container, how = best, sel
            break
    if container is None:
        container, how = (soup.body or soup), "body_fallback"
        for h in container.find_all("header"):
            if not h.find_parent(["article", "main", "section"]):
                h.extract()

    total = len(container.get_text(" ", strip=True))
    for el in container.find_all(True):
        a = el.attrs or {}
        cls = a.get("class", "")
        ident = f"{a.get('id', '')} {' '.join(cls) if isinstance(cls, list) else cls}"
        if BOILER_RE.search(ident) and len(el.get_text(" ", strip=True)) < 0.6 * total:
            el.extract()

    unwrapped, tables_kept = unwrap_layout_tables(container) if cfg.unwrap_layout_tables else (0, 0)

    if page_h1 and container.find("h1") is None:
        tag = soup.new_tag("h1")
        tag.string = page_h1
        container.insert(0, tag)

    text = container.get_text(" ", strip=True)
    link_chars = sum(len(a.get_text(" ", strip=True)) for a in container.find_all("a"))
    info.update(main_container=how, main_chars=len(text), layout_tables_unwrapped=unwrapped, data_tables_kept=tables_kept,
                link_text_ratio=round(link_chars / len(text), 3) if text else 0.0)
    clean = ("<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>"
             + html_lib.escape(head_title) + "</title></head><body>" + container.decode_contents() + "</body></html>")
    return clean, info


def inspect_html(data: bytes, url: str, cfg: Config) -> dict:
    """Classify an HTML response: OK / BOT_CHALLENGE / LOGIN_REQUIRED / ERROR_PAGE / LOW_CONTENT."""
    soup = make_soup(data)
    for t in soup(["script", "style", "noscript"]):
        t.extract()
    title = clean_ws(soup.title.get_text()) if soup.title else ""
    visible = soup.get_text(" ", strip=True)
    low, tl = visible.lower(), title.lower()
    raw = data[:300000].decode("utf-8", "ignore").lower()
    short = len(visible) < 3000   # challenge / login / error pages are short; real articles are not

    hit = next((p for p in BOT_PHRASES if p in low or p in tl), None) or next((m for m in BOT_MARKERS if m in raw), None)
    if short and hit:
        return {"status": "BOT_CHALLENGE", "note": f"Bot/security verification page (matched '{hit}'; title: '{title[:80]}'; {len(visible)} visible chars)."}
    if short and (soup.select_one("input[type=password]") is not None
                  or (LOGIN_URL_RE.search(urlparse(url).path or "") and re.search(r"sign in|log in|login", tl))):
        return {"status": "LOGIN_REQUIRED", "note": f"Login page (title: '{title[:80]}')."}
    if short and ERROR_TITLE_RE.search(title):
        return {"status": "ERROR_PAGE", "note": f"Error page served with HTTP 200 (title: '{title[:80]}')."}
    _, info = extract_main_html(data, cfg)
    if info["main_chars"] < cfg.min_html_main_chars:
        return {"status": "LOW_CONTENT", "note": f"Only {info['main_chars']} chars of main text.", "info": info}
    return {"status": "OK", "note": f"{info['main_chars']:,} chars of main text (container: {info['main_container']}).", "info": info}


# =============================================================================
# FILE CLASSIFICATION (never trusts extension or Content-Type alone)
# =============================================================================
def classify_file(path: Path, content_type: str, url_or_name: str, cfg: Config) -> dict:
    out = {"ok": False, "status": "", "kind": "", "note": "", "pdf_signature_valid": None, "flags": []}
    size = path.stat().st_size
    if size == 0:
        out.update(status="EMPTY_FILE", note="File is empty.")
        return out
    with open(path, "rb") as f:
        head = f.read(8192)
        f.seek(max(0, size - 1024))
        tail = f.read()
    ct = (content_type or "").lower().split(";")[0].strip()
    declared_pdf = ct == "application/pdf" or urlparse(url_or_name).path.lower().endswith(".pdf") \
        or str(url_or_name).lower().endswith(".pdf")

    if b"%PDF-" in head[:1024]:
        out.update(ok=True, status="OK_PDF", kind="pdf", pdf_signature_valid=True, note=f"Valid PDF signature ({size:,} bytes).")
        if b"%%EOF" not in tail:
            out["flags"].append("PDF_EOF_MISSING")
            out["note"] += " Warning: no %%EOF marker (file may be truncated)."
        return out

    looks_html = ct in ("text/html", "application/xhtml+xml") or re.search(rb"<\s*(!doctype\s+html|html|head|body)\b", head, re.I)
    if looks_html:
        out.update(kind="html", pdf_signature_valid=False if declared_pdf else None)
        verdict = inspect_html(path.read_bytes(), url_or_name, cfg)
        if verdict["status"] != "OK":
            out.update(status=verdict["status"], note=verdict["note"])
        elif declared_pdf:
            out.update(status="EXPECTED_PDF_GOT_HTML", note="Expected a PDF but received an HTML page.")
        else:
            out.update(ok=True, status="OK_HTML", note=f"HTML page. {verdict['note']}")
        return out

    if declared_pdf:
        out.update(status="INVALID_PDF", kind="other", pdf_signature_valid=False,
                   note=f"Declared as PDF (content-type '{ct}') but no PDF signature found.")
    else:
        out.update(status="UNSUPPORTED_TYPE", kind="other", note=f"Not PDF/HTML (content-type '{ct or 'unknown'}').")
    return out


# =============================================================================
# DOWNLOADING (streaming, retries, rate limiting, size cap)
# =============================================================================
class Throttle:
    def __init__(self, delay: float):
        self.delay, self.last = delay, {}

    def wait(self, url: str) -> None:
        host = urlparse(url).netloc.lower()
        gap = time.monotonic() - self.last.get(host, 0.0)
        if gap < self.delay:
            time.sleep(self.delay - gap)
        self.last[host] = time.monotonic()


@dataclass
class FetchResult:
    http_status: int | None = None
    final_url: str = ""
    content_type: str = ""
    etag: str = ""
    last_modified: str = ""
    size: int = 0
    error_status: str = ""     # TIMEOUT / CONNECTION_ERROR / TOO_LARGE
    error_note: str = ""
    redirects: int = 0
    diagnostic: str = ""      # server header + start of the body for non-2xx responses (to understand blocks)


def _diagnostic(r) -> str:
    try:
        body = next(r.iter_bytes(512), b"")[:300].decode("utf-8", "ignore")
    except Exception:
        body = ""
    bits = [f"server={r.headers.get('server', '?')}"]
    if r.headers.get("allow"):
        bits.append(f"allow={r.headers['allow']}")
    return "[" + "; ".join(bits) + (f"; body: {clean_ws(body)[:150]!r}" if body.strip() else "") + "]"


def _retry_wait(headers, attempt: int, cfg: Config) -> float:
    ra = headers.get("retry-after", "")
    wait = float(ra) if ra.isdigit() else cfg.backoff_base_s * (2 ** attempt)
    return min(wait, cfg.retry_after_cap_s)


def fetch_to_file(client: httpx.Client, url: str, dest: Path, cfg: Config,
                  throttle: Throttle, extra_headers: dict | None = None) -> FetchResult:
    """Stream `url` into `dest`. Retries only transient problems; never retries 401/403/404."""
    max_bytes = int(cfg.max_download_mb * 1024 * 1024)
    res = FetchResult()
    for attempt in range(cfg.max_retries + 1):
        res = FetchResult()
        wait = 0.0
        throttle.wait(url)
        try:
            with client.stream("GET", url, headers=extra_headers or {}) as r:
                res.http_status, res.final_url = r.status_code, str(r.url)
                res.content_type = r.headers.get("content-type", "")
                res.etag, res.last_modified = r.headers.get("etag", ""), r.headers.get("last-modified", "")
                res.redirects = len(r.history)
                if r.status_code in (429, 500, 502, 503, 504) and attempt < cfg.max_retries:
                    wait = _retry_wait(r.headers, attempt, cfg)
                elif not (200 <= r.status_code < 300 and r.status_code != 204):
                    res.diagnostic = _diagnostic(r)
                    return res                       # 304, 4xx, exhausted 5xx: caller maps the status
                else:
                    cl = r.headers.get("content-length", "")
                    if cl.isdigit() and int(cl) > max_bytes:
                        res.error_status, res.error_note = "TOO_LARGE", f"Content-Length {int(cl):,} B exceeds limit."
                        return res
                    size = 0
                    with open(dest, "wb") as f:
                        for chunk in r.iter_bytes(65536):
                            size += len(chunk)
                            if size > max_bytes:
                                res.error_status, res.error_note = "TOO_LARGE", f"Download exceeded {cfg.max_download_mb} MB; aborted."
                                break
                            f.write(chunk)
                    res.size = size
                    if res.error_status:
                        dest.unlink(missing_ok=True)
                    return res
        except httpx.TimeoutException as exc:
            res.error_status, res.error_note, wait = "TIMEOUT", f"{type(exc).__name__}: {exc}", cfg.backoff_base_s * (2 ** attempt)
        except httpx.TooManyRedirects as exc:
            res.error_status, res.error_note = "CONNECTION_ERROR", f"Too many redirects: {exc}"
            return res
        except httpx.RequestError as exc:
            res.error_status, res.error_note, wait = "CONNECTION_ERROR", f"{type(exc).__name__}: {exc}", cfg.backoff_base_s * (2 ** attempt)
        if attempt < cfg.max_retries:
            log.info("  transient problem, retry %d/%d in %.0fs", attempt + 1, cfg.max_retries, wait)
            time.sleep(wait)
    return res


def status_from_http(code: int) -> str:
    return {401: "BLOCKED_401", 403: "BLOCKED_403", 404: "NOT_FOUND_404", 410: "GONE_410", 429: "RATE_LIMITED_429"}.get(
        code, f"SERVER_ERROR_{code}" if code >= 500 else f"HTTP_{code}")


# =============================================================================
# ACQUIRE = local file | cached download | live download   (shared by both modes)
# =============================================================================
def new_access() -> dict:
    return dict(check_date=utc_now(), source_kind="", access_status="", access_note="", needs_manual_retrieval=False,
                ready_for_extraction=False, http_status=None, content_type="", file_size_bytes=None, detected_type="",
                pdf_signature_valid=None, final_url="", redirected=None, cache_status="none", raw_file_path="",
                content_sha256="", flags=[])


def finish_failure(res: dict, status: str, note: str) -> dict:
    res.update(access_status=status, access_note=f"{note} {HINTS.get(status, '')}".strip(),
               needs_manual_retrieval=True, ready_for_extraction=False)
    return res


def _sidecar(cfg: Config, src: Source) -> Path:
    return cfg.raw_dir / f"{src.name}.fetch.json"


def find_cached(cfg: Config, src: Source) -> dict | None:
    """A cached download is valid only if URL, file presence, size and SHA-256 all still match."""
    sc = read_json(_sidecar(cfg, src))
    if not sc or sc.get("url") != src.url:
        return None
    p = Path(sc.get("raw_file_path", ""))
    if not p.is_file() or p.stat().st_size != sc.get("size") or sha256_file(p) != sc.get("sha256"):
        return None
    return sc


def result_from_cache(res: dict, sc: dict, cache_status: str, cfg: Config) -> dict:
    p = Path(sc["raw_file_path"])
    cls = classify_file(p, sc.get("content_type", ""), sc.get("final_url") or sc["url"], cfg)
    res.update(source_kind="url", http_status=sc.get("http_status"), content_type=sc.get("content_type", ""),
               file_size_bytes=sc["size"], final_url=sc.get("final_url", ""), redirected=sc.get("final_url") != sc["url"],
               raw_file_path=p.as_posix(), content_sha256=sc["sha256"], cache_status=cache_status,
               detected_type=cls["kind"], pdf_signature_valid=cls["pdf_signature_valid"], flags=cls["flags"])
    if cls["ok"]:
        res.update(access_status=cls["status"], ready_for_extraction=True,
                   access_note=f"{cls['note']} From cache; last live check {sc.get('checked_at', '?')}.")
    else:
        finish_failure(res, cls["status"], cls["note"])
    return res


def file_url_to_path(url: str) -> Path:
    """file:///Y:/dir/a%20b.pdf -> Y:/dir/a b.pdf (on Windows); /dir/a b.pdf on Linux/macOS."""
    from urllib.request import url2pathname
    u = urlparse(url)
    return Path(url2pathname(f"//{u.netloc}{u.path}" if u.netloc else u.path))


def resolve_local(src: Source, cfg: Config) -> dict | None:
    """Priority: `local_file` column > manual_downloads/<name>.(pdf|html|htm) > file:// value in `url` > web URL."""
    if src.local_file and src.local_file.lower() not in {"nan", "none"}:
        base = cfg.local_files_dir or cfg.input_file.parent
        p = Path(src.local_file).expanduser()
        p = p if p.is_absolute() else base / p
        if not p.is_file() and not Path(src.local_file).is_absolute() and Path(src.local_file).is_file():
            p = Path(src.local_file)                       # relative to the current directory
        return {"path": p, "origin": "local_file column"}
    for ext in (".pdf", ".html", ".htm"):
        p = cfg.manual_dir / f"{src.name}{ext}"
        if p.is_file():
            return {"path": p, "origin": "manual_downloads folder"}
    if src.url.lower().startswith("file:"):
        return {"path": file_url_to_path(src.url), "origin": "file:// value in url column"}
    return None


def acquire_local(src: Source, local: dict, cfg: Config, res: dict) -> dict:
    p: Path = local["path"]
    res["source_kind"] = f"local ({local['origin']})"
    if not p.is_file():
        return finish_failure(res, "LOCAL_NOT_FOUND", f"Local path does not exist: {p}.")
    cls = classify_file(p, "", str(p), cfg)
    res.update(file_size_bytes=p.stat().st_size, detected_type=cls["kind"], pdf_signature_valid=cls["pdf_signature_valid"],
               flags=cls["flags"], cache_status="local", content_sha256=sha256_file(p))
    if not cls["ok"]:
        return finish_failure(res, cls["status"], f"{cls['note']} (file: {p})")
    dest = cfg.raw_dir / f"{src.name}.{'pdf' if cls['kind'] == 'pdf' else 'html'}"
    if not dest.exists() or sha256_file(dest) != res["content_sha256"]:
        shutil.copyfile(p, dest)
    res.update(access_status=cls["status"], ready_for_extraction=True, raw_file_path=dest.as_posix(),
               access_note=f"{cls['note']} Source: {p} ({local['origin']}).")
    return res


def acquire(src: Source, cfg: Config, client: httpx.Client, throttle: Throttle, live: bool) -> dict:
    """live=True  (check_only): always contact the server.
       live=False (extract)   : trust a cache entry younger than cache_max_age_days; otherwise revalidate."""
    res = new_access()
    local = resolve_local(src, cfg)
    if local:
        return acquire_local(src, local, cfg, res)
    res["source_kind"] = "url"
    if not src.url or src.url.lower() in {"nan", "none"}:
        return finish_failure(res, "MISSING_URL", "No URL or local file.")
    if urlparse(src.url).scheme not in ("http", "https"):
        return finish_failure(res, "INVALID_URL", f"Unsupported URL '{src.url}'.")

    cached = None if cfg.refresh else find_cached(cfg, src)
    if cached and not live and age_days(cached.get("checked_at", "")) <= cfg.cache_max_age_days:
        return result_from_cache(res, cached, "cache_fresh", cfg)

    def fail(status: str, note: str) -> dict:
        if cached and not live:   # extraction can still proceed from the earlier valid copy
            out = result_from_cache(res, cached, "cache_stale_used", cfg)
            out["access_note"] += f" WARNING: live revalidation failed ({status}: {note}); using the cached copy."
            out["flags"] = out["flags"] + ["LIVE_REVALIDATION_FAILED"]
            return out
        finish_failure(res, status, note)
        if cached:
            res["cache_status"] = "cached_copy_available"
        return res

    cond = {}
    if cached:
        if cached.get("etag"): cond["If-None-Match"] = cached["etag"]
        if cached.get("last_modified"): cond["If-Modified-Since"] = cached["last_modified"]
    part = cfg.raw_dir / f"{src.name}.part"
    fr = fetch_to_file(client, src.url, part, cfg, throttle, cond)
    res.update(http_status=fr.http_status, content_type=fr.content_type, final_url=fr.final_url,
               redirected=bool(fr.final_url) and fr.final_url != src.url)

    if fr.http_status == 304 and cached:
        cached["checked_at"] = utc_now()
        write_json(_sidecar(cfg, src), cached)
        out = result_from_cache(res, cached, "cache_revalidated_304", cfg)
        out["http_status"] = 304
        return out
    if fr.error_status:
        return fail(fr.error_status, fr.error_note)
    if not (200 <= (fr.http_status or 0) < 300) or fr.http_status == 204:
        return fail(status_from_http(fr.http_status), f"HTTP {fr.http_status}. {fr.diagnostic}".strip())

    cls = classify_file(part, fr.content_type, fr.final_url or src.url, cfg)
    res.update(file_size_bytes=fr.size, detected_type=cls["kind"], pdf_signature_valid=cls["pdf_signature_valid"], flags=cls["flags"])
    if not cls["ok"]:
        part.unlink(missing_ok=True)
        return fail(cls["status"], cls["note"])

    ext = "pdf" if cls["kind"] == "pdf" else "html"
    final = cfg.raw_dir / f"{src.name}.{ext}"
    other = cfg.raw_dir / f"{src.name}.{'html' if ext == 'pdf' else 'pdf'}"
    other.unlink(missing_ok=True)
    part.replace(final)
    sha = sha256_file(final)
    now = utc_now()
    write_json(_sidecar(cfg, src), dict(url=src.url, final_url=fr.final_url, http_status=200, content_type=fr.content_type,
                                        etag=fr.etag, last_modified=fr.last_modified, size=fr.size, sha256=sha,
                                        raw_file_path=final.as_posix(), kind=cls["kind"], fetched_at=now, checked_at=now))
    res.update(access_status=cls["status"], access_note=cls["note"], ready_for_extraction=True, raw_file_path=final.as_posix(),
               content_sha256=sha, cache_status="downloaded")
    return res


# =============================================================================
# DOCLING
# =============================================================================
class DoclingRunner:
    converted = 0   # conversions since start; used to recycle the converter
    """Builds one Docling converter lazily. check_only never imports Docling."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._conv = None

        try:
            from importlib.metadata import version
            self.version = version("docling")
        except Exception:
            self.version = "unknown"

    def converter(self):
        if self._conv is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import (
                PdfPipelineOptions,
                TableFormerMode,
            )
            from docling.document_converter import (
                DocumentConverter,
                PdfFormatOption,
            )

            opts = PdfPipelineOptions()

            # OCR disabled: the source documents have selectable text.
            opts.do_ocr = False

            # Preserve table structure.
            opts.do_table_structure = True
            opts.table_structure_options.mode = (
                TableFormerMode.ACCURATE
                if self.cfg.table_mode == "accurate"
                else TableFormerMode.FAST
            )
            opts.table_structure_options.do_cell_matching = True

            opts.accelerator_options.num_threads = self.cfg.docling_threads

            if self.cfg.docling_timeout_s:
                opts.document_timeout = self.cfg.docling_timeout_s

            self._conv = DocumentConverter(
                allowed_formats=[InputFormat.PDF, InputFormat.HTML],
                format_options={
                    InputFormat.PDF: PdfFormatOption(
                        pipeline_options=opts
                    )
                },
            )

        return self._conv

    def release(self):
        """Drop the loaded models so their memory is freed (they are rebuilt on the next conversion)."""
        self._conv = None
        gc.collect()

    def convert(self, path: Path):
        return self.converter().convert(
            str(path),
            raises_on_error=False,
        )

def doc_stats(doc) -> dict:
    """Per-page character counts, heading count and title candidate from Docling's item provenance."""
    pages, headings, title, first_header = defaultdict(int), 0, None, None
    for item, _level in doc.iterate_items():
        label = getattr(item, "label", None)
        lab = getattr(label, "value", str(label or ""))
        txt = getattr(item, "text", None)
        n = len(txt) if isinstance(txt, str) else sum(len(getattr(c, "text", "") or "")
                                                     for c in (getattr(getattr(item, "data", None), "table_cells", None) or []))
        if lab == "section_header":
            headings += 1
            first_header = first_header or clean_ws(txt or "") or None
        if lab == "title" and title is None:
            title = clean_ws(txt or "") or None
        prov = getattr(item, "prov", None) or []
        if prov:
            pages[prov[0].page_no] += n
    return {"page_chars": dict(pages), "headings": headings, "title": title or first_header}


def garble_flags(md: str, cfg: Config) -> list[str]:
    t = re.sub(r"<!--.*?-->|[#*_`|>\-]+", " ", md)
    n = len(t)
    if n == 0:
        return []
    flags = []
    if t.count("�") / n > cfg.garble_replacement_ratio:
        flags.append("GARBLED_TEXT(replacement chars)")
    if len(re.findall(r"\(cid:\d+\)", md)) > cfg.garble_cid_count:
        flags.append("GARBLED_TEXT(unmapped font glyphs)")
    ok_punct = set(".,;:!?()'\"%/&+-–—’‘“”[]")
    if sum(ch.isalnum() or ch.isspace() or ch in ok_punct for ch in t) / n < cfg.garble_min_normal_ratio:
        flags.append("GARBLED_TEXT(unusual characters)")
    tokens = re.findall(r"\w+", t)
    if len(tokens) > 200:
        single = sum(1 for w in tokens if len(w) == 1 and w.lower() not in {"a", "i"} and not w.isdigit())
        if single / len(tokens) > cfg.garble_single_letter_ratio:
            flags.append("GARBLED_TEXT(spaced letters)")
    return flags


def assess_quality(md: str, kind: str, cfg: Config, stats: dict, expected_pages: int | None, processed_pages: int,
                   conv_status: str, html_info: dict | None, raw_flags: list[str], docling_errors: list[str]) -> tuple[list[str], list[str], dict]:
    flags, notes, details = list(raw_flags), [], {}
    n = len(md.strip())
    if n < cfg.empty_chars:
        flags.append("EMPTY_OR_NEAR_EMPTY")
    elif n < cfg.short_chars:
        flags.append("SHORT_OUTPUT")
        notes.append(f"Only {n} chars (may be legitimate for a short source).")
    flags += garble_flags(md, cfg)
    if conv_status not in ("SUCCESS", ""):
        flags.append(f"DOCLING_{conv_status}")
    if docling_errors:
        flags.append("DOCLING_ERRORS")
        notes.append("Docling errors: " + " | ".join(docling_errors)[:600])

    if kind == "pdf":
        total = expected_pages or processed_pages
        details.update(expected_pages=expected_pages, processed_pages=processed_pages)
        if expected_pages and processed_pages < expected_pages:
            flags.append("MISSING_PAGES")
            notes.append(f"Docling returned {processed_pages} of {expected_pages} pages (possibly incomplete).")
        if total:
            low = [p for p in range(1, total + 1) if stats["page_chars"].get(p, 0) < cfg.low_page_chars]
            details["low_text_pages"] = low
            if low:
                notes.append(f"Low-text pages: {low[:30]}{'...' if len(low) > 30 else ''}")
            if len(low) / total >= cfg.low_page_fraction:
                flags.append("LOW_TEXT_PAGES")
                notes.append(
                    "Many pages have little text: possible scanned/image-only pages "
                    "or missing text content. OCR is disabled; review manually."
                )
    elif html_info:
        details.update(main_container=html_info["main_container"], link_text_ratio=html_info["link_text_ratio"],
                       cleaned_html_chars=html_info["main_chars"],
                       layout_tables_unwrapped=html_info.get("layout_tables_unwrapped", 0),
                       data_tables_kept=html_info.get("data_tables_kept", 0))
        if html_info["main_container"] == "body_fallback":
            flags.append("HTML_BODY_FALLBACK")
            notes.append("No <main>/<article> found; whole body used, boilerplate may remain.")
        if html_info["link_text_ratio"] >= cfg.max_link_text_ratio:
            flags.append("MOSTLY_NAVIGATION")
            notes.append(f"{html_info['link_text_ratio']:.0%} of the content is link text.")
        if html_info["main_chars"] and n < cfg.html_text_loss_ratio * html_info["main_chars"]:
            flags.append("HTML_TEXT_LOSS")
            notes.append(f"Docling output ({n} chars) is much shorter than the cleaned page text ({html_info['main_chars']}).")
    return flags, notes, details

def extract_source(src: Source, access: dict, runner: DoclingRunner, cfg: Config) -> dict:
    """Run Docling once on one accessible source and return extraction metadata."""

    raw = Path(access["raw_file_path"])
    kind = access["detected_type"]

    md_path = cfg.md_dir / f"{src.name}.md"
    json_path = cfg.json_dir / f"{src.name}.json"

    ext = dict(
        final_url=access["final_url"] or None,
        extraction_status="",
        extraction_method="",
        extraction_date=utc_now(),
        raw_file_path=access["raw_file_path"],
        markdown_path=None,
        structured_json_path=None,
        content_hash=None,
        extracted_characters=0,
        duplicate_of=None,
        quality_review_status="",
        quality_flags=[],
        extraction_notes="",
        page_count=None,
        docling_version=runner.version,
        pipeline_version=PIPELINE_VERSION,
        reused_from_previous_run=False,
        fingerprint="",
        quality_details={},
        raw_sha256=access["content_sha256"],
    )

    ext["fingerprint"] = fingerprint(
        cfg, runner, access["content_sha256"], access["detected_type"]
    )

    html_info = None
    convert_path = raw
    method = "docling-pdf"

    if kind == "html":
        clean, html_info = extract_main_html(raw.read_bytes(), cfg)

        convert_path = cfg.raw_dir / f"{src.name}.clean.html"
        convert_path.write_text(clean, encoding="utf-8")

        method = "bs4-main-content+docling-html"

    # One conversion attempt. No OCR retry.
    try:
        result = runner.convert(convert_path)

        doc = result.document
        md = doc.export_to_markdown().strip()
        stats = doc_stats(doc)

        status = getattr(
            result.status,
            "name",
            str(result.status),
        )

        errors = [
            f"{getattr(e, 'module_name', '')}: "
            f"{getattr(e, 'error_message', e)}"
            for e in (result.errors or [])
        ]

        expected = getattr(
            getattr(result, "input", None),
            "page_count",
            None,
        )

        processed = len(getattr(doc, "pages", {}) or {})

    except Exception as exc:
        log.warning("  Docling failed: %s", exc)

        ext.update(
            extraction_status="FAILED_EXTRACTION",
            extraction_method=method,
            quality_review_status="FAILED",
            quality_flags=["DOCLING_EXCEPTION"],
            extraction_notes=f"{type(exc).__name__}: {exc}"[:800],
        )

        return ext

    flags, notes, details = assess_quality(
        md,
        kind,
        cfg,
        stats,
        expected,
        processed,
        status,
        html_info,
        access["flags"],
        errors,
    )

    cfg.md_dir.mkdir(parents=True, exist_ok=True)
    cfg.json_dir.mkdir(parents=True, exist_ok=True)

    # Save pure Markdown; metadata is stored separately.
    md_path.write_text(md + "\n", encoding="utf-8")

    try:
        doc.save_as_json(str(json_path))
        ext["structured_json_path"] = json_path.as_posix()

    except Exception as exc:
        flags.append("JSON_SAVE_FAILED")
        notes.append(f"Could not save Docling JSON: {exc}")

    norm = normalize_text(md)

    ext.update(
        markdown_path=md_path.as_posix(),
        extraction_method=method,
        extracted_characters=len(md),
        content_hash=(
            hashlib.sha256(norm.encode("utf-8")).hexdigest()
            if len(norm) >= cfg.empty_chars
            else None
        ),
        page_count=processed if kind == "pdf" else None,
        quality_flags=flags,
        quality_review_status="NEEDS_REVIEW" if flags else "OK",
        quality_details=details,
        extraction_status=(
            "EXTRACTED_NEEDS_REVIEW" if flags else "EXTRACTED"
        ),
        extraction_notes=" ".join(notes) or "No quality flags.",
    )

    ext["_candidates"] = {
        "extracted_title": (
            stats["title"]
            if kind == "pdf"
            else (html_info or {}).get("extracted_title")
        ),
        "extracted_last_updated": (
            (html_info or {}).get("extracted_last_updated")
        ),
        "extracted_publication_date": (
            (html_info or {}).get("extracted_publication_date")
        ),
        "has_section_headings": stats["headings"] > 0,
        "has_page_provenance": bool(stats["page_chars"]) and kind == "pdf",
    }

    return ext

def fingerprint(cfg: Config, runner: DoclingRunner, raw_sha: str, kind: str = "", legacy_html_key: bool = False) -> str:
    settings = dict(
        v=PIPELINE_VERSION,
        docling=runner.version,
        tables=cfg.table_mode,
        ocr=False,
        table_structure=True,
        cell_matching=True,
        threads=cfg.docling_threads,
        timeout=cfg.docling_timeout_s,
        thresholds=[
            cfg.empty_chars,
            cfg.short_chars,
            cfg.low_page_chars,
            cfg.low_page_fraction,
            cfg.min_html_main_chars,
            cfg.max_link_text_ratio,
            cfg.html_text_loss_ratio,
        ],
    )

    if kind == "html":
        settings["html"] = (HTML_CLEAN_VERSION, cfg.unwrap_layout_tables)   # only HTML sources depend on the cleaning rules
    elif legacy_html_key:
        settings["html"] = None      # fingerprints written by my previous patch (kept so those results are still reused)

    return hashlib.sha256(
        (raw_sha + json.dumps(settings, sort_keys=True)).encode()
    ).hexdigest()

def previous_extraction(src: Source, cfg: Config) -> dict | None:
    """Last good extraction block (if its files still exist), regardless of settings changes."""
    prev = read_json(cfg.meta_dir / f"{src.name}.json")
    old = (prev or {}).get("extraction")
    if not old or not old.get("extraction_status", "").startswith("EXTRACTED"):
        return None
    if not (Path(old.get("markdown_path") or "x").is_file() and Path(old.get("structured_json_path") or "x").is_file()):
        return None
    hints = prev.get("chunking_hints") or {}
    old["_candidates"] = {**(prev.get("extracted_candidates") or {}),
                          "has_page_provenance": hints.get("page_numbers_available"),
                          "has_section_headings": hints.get("section_headings_available")}
    old["duplicate_of"] = None
    return old


def try_reuse(src: Source, access: dict, runner: DoclingRunner, cfg: Config) -> dict | None:
    """Skip Docling if raw file + settings are unchanged and previous outputs still exist."""
    if cfg.force:
        return None
    prev = read_json(cfg.meta_dir / f"{src.name}.json")
    old = (prev or {}).get("extraction")
    if not old or not old.get("extraction_status", "").startswith("EXTRACTED"):
        return None
    if any(f in old.get("quality_flags", []) for f in ("DOCLING_PARTIAL_SUCCESS", "DOCLING_FAILURE", "DOCLING_ERRORS")):
        return None                       # incomplete conversions are always retried
    accepted = {fingerprint(cfg, runner, access["content_sha256"], access["detected_type"]),
                fingerprint(cfg, runner, access["content_sha256"], access["detected_type"], legacy_html_key=True)}
    if old.get("fingerprint") not in accepted:
        return None
    if not (Path(old.get("markdown_path") or "x").is_file() and Path(old.get("structured_json_path") or "x").is_file()):
        return None
    old["reused_from_previous_run"] = True
    hints = prev.get("chunking_hints") or {}
    old["_candidates"] = {**(prev.get("extracted_candidates") or {}),
                          "has_page_provenance": hints.get("page_numbers_available"),
                          "has_section_headings": hints.get("section_headings_available")}
    old["duplicate_of"] = None            # recomputed across the corpus afterwards
    old["extraction_notes"] = re.sub(r"\s*Exact text duplicate of .*?\(kept; review\)\.", "", old.get("extraction_notes", ""))
    return old


# =============================================================================
# METADATA / OUTPUT
# =============================================================================
def build_metadata_json(src: Source, access: dict, ext: dict) -> dict:
    cand = ext.get("_candidates") or {}
    rag = {"source_id": src.row_id, **{f: src.get(f) for f in RAG_FIELDS}}
    mgmt = {f: src.get(f) for f in MGMT_FIELDS}
    # the new pipeline status never overwrites the original Excel `extraction_status` ("Pending", ...)
    renamed = {k: src.cols[k] for k in MGMT_FIELDS if k in src.cols and src.cols[k] != k}
    if renamed:
        mgmt["_original_column_names"] = renamed
    return {
        "schema_version": "1.0",
        "source_id": src.row_id,
        "rag_metadata": rag,
        "source_management": mgmt,
        "extraction": {k: v for k, v in ext.items() if not k.startswith("_")},
        "access_check": {k: v for k, v in access.items() if k != "flags"} | {"flags": access["flags"]},
        "extracted_candidates": {k: cand.get(k) for k in ("extracted_title", "extracted_last_updated", "extracted_publication_date")},
        "chunking_hints": {
            "inherit_to_chunks": ["source_id"] + RAG_FIELDS,
            "chunk_level_fields": ["chunk_index", "section_path", "page_numbers"],
            "page_numbers_available": bool(cand.get("has_page_provenance")),
            "section_headings_available": bool(cand.get("has_section_headings")),
            "structured_json_path": ext.get("structured_json_path"),
            "note": "Derive section/page from the Docling JSON at chunking time; leave null when not available. "
                    "source_management fields are intentionally not inherited by chunks.",
        },
    }


ACCESS_COLS = ["check_date", "source_kind", "access_status", "access_note", "needs_manual_retrieval", "ready_for_extraction",
               "http_status", "content_type", "file_size_bytes", "detected_type", "pdf_signature_valid", "final_url",
               "redirected", "cache_status", "raw_file_path", "content_sha256"]
EXT_COLS = ["docling_extraction_status", "extraction_method", "extraction_date", "markdown_path", "structured_json_path",
            "metadata_path", "content_hash", "extracted_characters", "duplicate_of", "quality_review_status", "quality_flags",
            "extraction_notes", "page_count", "extracted_title", "reused_from_previous_run"]


def write_excel(path: Path, original: pd.DataFrame, new_rows: list[dict], extra_sheets: dict | None = None) -> None:
    new = pd.DataFrame(new_rows).apply(lambda col: col.map(excel_safe))
    clash = [c for c in new.columns if c in original.columns]
    if clash:
        raise ValueError(f"New columns clash with original columns: {clash}")
    out = pd.concat([original.reset_index(drop=True).replace("", pd.NA), new], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="Inventory", index=False)
        for name, frame in (extra_sheets or {}).items():
            frame.to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
    log.info("Wrote %s", path)


def run_summary(title: str, statuses: pd.Series) -> None:
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)
    print(statuses.value_counts(dropna=False).to_string())


# =============================================================================
# MAIN LOOP
# =============================================================================
def setup_logging(cfg: Config) -> None:
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    root = logging.getLogger("rag")
    root.setLevel(logging.INFO)
    root.handlers.clear()
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(cfg.log_dir / "pipeline.log", encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)


def process_source(rec: dict, src: Source, cfg: Config, client, throttle, runner) -> None:
    """Acquire one source and (in extract mode) extract it. Fills rec['access'], rec['ext'], rec['converted']."""
    rec["access"] = acquire(src, cfg, client, throttle, live=(cfg.mode == "check_only"))
    a = rec["access"]
    log.info("  access: %s  (%s)", a["access_status"], a["cache_status"])
    if cfg.mode != "extract":
        return
    if a["ready_for_extraction"]:
        rec["ext"] = try_reuse(src, a, runner, cfg)
        if rec["ext"]:
            log.info("  unchanged since last run - reused previous extraction")
        else:
            rec["converted"] = True
            rec["ext"] = extract_source(src, a, runner, cfg)
        log.info("  extract: %s  flags=%s", rec["ext"]["extraction_status"], rec["ext"]["quality_flags"])
    else:
        rec["ext"] = dict(final_url=a["final_url"] or None, extraction_status="NOT_ACCESSIBLE",
                          extraction_method=None, extraction_date=utc_now(), raw_file_path=None,
                          markdown_path=None, structured_json_path=None, content_hash=None,
                          extracted_characters=0, duplicate_of=None, quality_review_status="NOT_EXTRACTED",
                          quality_flags=[a["access_status"]], extraction_notes=a["access_note"])


def run(cfg: Config) -> None:
    for d in (cfg.raw_dir, cfg.md_dir, cfg.json_dir, cfg.meta_dir, cfg.log_dir, cfg.manual_dir):
        d.mkdir(parents=True, exist_ok=True)
    setup_logging(cfg)
    log.info("Mode: %s | input: %s", cfg.mode, cfg.input_file)

    original, sources = load_inventory(cfg)
    if cfg.only_ids:
        wanted = {w.strip() for w in cfg.only_ids if w.strip()}
        known = {s.row_id for s in sources}
        unknown = sorted(wanted - known)
        if unknown:
            raise SystemExit(f"--only: these row_ids are not among the included rows: {', '.join(unknown)}")
        sources = [s for s in sources if s.row_id in wanted]
        log.info("PARTIAL RUN: only %d source(s): %s", len(sources), ", ".join(s.row_id for s in sources))
    throttle = Throttle(cfg.min_delay_per_host_s)
    runner = DoclingRunner(cfg) if cfg.mode == "extract" else None
    records: list[dict] = []
    run_id = uuid.uuid4().hex[:8]

    timeout = httpx.Timeout(cfg.read_timeout_s, connect=cfg.connect_timeout_s)
    with httpx.Client(follow_redirects=True, max_redirects=10, timeout=timeout,
                      headers={"User-Agent": cfg.user_agent, "Accept": "text/html,application/pdf;q=0.9,*/*;q=0.5"}) as client:
        try:
            for n, src in enumerate(sources, 1):
                t0 = time.monotonic()
                rec = {"src": src, "access": None, "ext": None}
                log.info("[%d/%d] %s  %s", n, len(sources), src.row_id, src.local_file or src.url)
                try:
                    try:
                        process_source(rec, src, cfg, client, throttle, runner)
                    except MemoryError:
                        log.warning("  Out of memory - releasing Docling models and retrying this source once")
                        if runner:
                            runner.release()
                        rec["access"] = rec["ext"] = None
                        process_source(rec, src, cfg, client, throttle, runner)
                except Exception as exc:     # one bad source must never stop the run
                    log.error("  UNEXPECTED ERROR: %s: %s\n%s", type(exc).__name__, exc, traceback.format_exc())
                    a = rec["access"] or finish_failure(new_access(), "PIPELINE_ERROR", str(exc))
                    rec["access"] = a
                    prev = previous_extraction(src, cfg) if cfg.mode == "extract" else None
                    if prev:                 # never replace a good earlier result with a failure caused by this run
                        prev["quality_flags"] = list(prev.get("quality_flags", [])) + ["RUN_ERROR_PREVIOUS_RESULT_KEPT"]
                        prev["extraction_notes"] = (prev.get("extraction_notes", "") +
                                                    f" | This run failed ({type(exc).__name__}: {exc}); previous extraction kept.")[:900]
                        rec["ext"] = prev
                        log.warning("  kept the previous extraction for %s", src.row_id)
                    else:
                        rec["ext"] = dict(final_url=None, extraction_status="FAILED_EXTRACTION", extraction_method=None,
                                          extraction_date=utc_now(), raw_file_path=a.get("raw_file_path") or None, markdown_path=None,
                                          structured_json_path=None, content_hash=None, extracted_characters=0, duplicate_of=None,
                                          quality_review_status="FAILED", quality_flags=["PIPELINE_ERROR"],
                                          extraction_notes=f"{type(exc).__name__}: {exc}"[:800])
                if runner and rec.get("converted"):
                    runner.converted += 1
                    if runner.converted % cfg.docling_recycle_every == 0:
                        runner.release()
                gc.collect()
                rec["seconds"] = round(time.monotonic() - t0, 1)
                records.append(rec)
        except KeyboardInterrupt:
            log.warning("Interrupted - writing results for the %d sources processed so far.", len(records))

    done = original.iloc[[r["src"].index for r in records]]       # rows actually processed, in run order
    if cfg.mode == "check_only":
        finish_check(cfg, done, records)
    else:
        finish_extract(cfg, done, records, runner, run_id)


def finish_check(cfg: Config, original: pd.DataFrame, records: list[dict]) -> None:
    rows = [{c: r["access"][c] for c in ACCESS_COLS} for r in records]
    manual = pd.DataFrame([{
        "row_id": r["src"].row_id, "title": r["src"].get("title"), "url": r["src"].url,
        "access_status": r["access"]["access_status"], "what_to_do": r["access"]["access_note"],
        f"save_file_as (in {cfg.manual_dir.as_posix()}/)": f"{r['src'].name}.pdf  or  {r['src'].name}.html",
    } for r in records if r["access"]["needs_manual_retrieval"]])
    write_excel(cfg.output_dir / ("url_check_report_partial.xlsx" if cfg.only_ids else "url_check_report.xlsx"),
                original, rows, {"manual_retrieval": manual})
    run_summary("CHECK COMPLETE (Docling not run)", pd.Series([r["access"]["access_status"] for r in records]))
    ready = sum(r["access"]["ready_for_extraction"] for r in records)
    print(f"\nReady for extraction: {ready}/{len(records)}   Needs manual retrieval: {len(manual)}")
    print("Cached raw files:", cfg.raw_dir)
    print("This report is a snapshot: extract mode re-validates the cache itself and never trusts it.")


def finish_extract(cfg: Config, original: pd.DataFrame, records: list[dict], runner: DoclingRunner, run_id: str) -> None:
    first_seen: dict[str, str] = {}
    for r in records:                                    # exact duplicates, in inventory order
        h = r["ext"].get("content_hash")
        if h:
            r["ext"]["duplicate_of"] = first_seen.get(h)
            first_seen.setdefault(h, r["src"].row_id)
            if r["ext"]["duplicate_of"]:
                r["ext"]["extraction_notes"] += f" Exact text duplicate of {r['ext']['duplicate_of']} (kept; review)."
    rows, logrows = [], []
    for r in records:
        src, a, e = r["src"], r["access"], r["ext"]
        meta_path = cfg.meta_dir / f"{src.name}.json"
        write_json(meta_path, build_metadata_json(src, a, e))
        cand = e.get("_candidates") or {}
        rows.append({**{c: a[c] for c in ACCESS_COLS if c != "final_url"}, "final_url": e.get("final_url") or a["final_url"],
                     "docling_extraction_status": e["extraction_status"],
                     **{k: e.get(k) for k in ("extraction_method", "extraction_date", "markdown_path", "structured_json_path",
                                              "content_hash", "extracted_characters", "duplicate_of", "quality_review_status",
                                              "extraction_notes", "page_count")},
                     "metadata_path": meta_path.as_posix(), "quality_flags": "; ".join(e.get("quality_flags", [])),
                     "extracted_title": cand.get("extracted_title"),
                     "reused_from_previous_run": e.get("reused_from_previous_run", False)})
        logrows.append({"run_id": run_id, "timestamp": utc_now(), "row_id": src.row_id, "access_status": a["access_status"],
                        "extraction_status": e["extraction_status"], "quality_review_status": e["quality_review_status"],
                        "quality_flags": "; ".join(e.get("quality_flags", [])), "extracted_characters": e["extracted_characters"],
                        "duplicate_of": e["duplicate_of"], "reused": e.get("reused_from_previous_run", False),
                        "seconds": r["seconds"], "notes": excel_safe(e["extraction_notes"])})
    write_excel(cfg.output_dir / ("source_inventory_docling_partial.xlsx" if cfg.only_ids else "source_inventory_docling.xlsx"),
                original, rows)
    log_path = cfg.log_dir / "docling_run_log.csv"
    new_file = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(logrows[0].keys()) if logrows else ["run_id"])
        if new_file:
            w.writeheader()
        w.writerows(logrows)
    run_summary("EXTRACTION COMPLETE", pd.Series([r["ext"]["extraction_status"] for r in records]))
    review = [r["src"].row_id for r in records if r["ext"]["quality_review_status"] == "NEEDS_REVIEW"]
    print(f"\nNeeds manual review ({len(review)}): {', '.join(review) or '-'}")
    print(f"Run log: {log_path} | metadata: {cfg.meta_dir}")


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["check_only", "extract"], default="check_only")
    p.add_argument("--input", type=Path)
    p.add_argument("--sheet")
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--manual-dir", type=Path)
    p.add_argument("--local-dir", type=Path, help="base folder for relative local_file paths")
    p.add_argument("--max-mb", type=float, help="maximum download size in MB")
    p.add_argument("--refresh", action="store_true", help="ignore the cache and re-download")
    p.add_argument("--force", action="store_true", help="re-run Docling even if nothing changed")
    p.add_argument("--timeout", type=float, help="Docling timeout per document in seconds")
    p.add_argument("--accurate-tables", action="store_true", help="slower, better table structure")
    p.add_argument("--threads", type=int, help="CPU threads for Docling")
    p.add_argument("--only", nargs="+", metavar="ROW_ID",
                   help="process only these row_ids, e.g. --only ADRD-052 ADRD-060 (commas also accepted)")
    a = p.parse_args(argv)
    cfg = Config(mode=a.mode, refresh=a.refresh, force=a.force)
    if a.only:
        cfg.only_ids = tuple(x for chunk in a.only for x in chunk.split(",") if x.strip())
    if a.input: cfg.input_file = a.input
    if a.sheet: cfg.sheet_name = a.sheet
    if a.cache_dir: cfg.cache_dir = a.cache_dir
    if a.manual_dir: cfg.manual_dir = a.manual_dir
    if a.local_dir: cfg.local_files_dir = a.local_dir
    if a.max_mb: cfg.max_download_mb = a.max_mb
    if a.timeout: cfg.docling_timeout_s = a.timeout
    if a.accurate_tables: cfg.table_mode = "accurate"
    if a.threads: cfg.docling_threads = a.threads
    return cfg


if __name__ == "__main__":
    run(parse_args())
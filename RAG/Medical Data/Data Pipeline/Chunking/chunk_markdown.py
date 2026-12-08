#!/usr/bin/env python3
"""
Chunk cleaned ADRD Markdown documents into a RAG-ready dataset.

Drop-in replacement for chunk_dataset.py that reads cleaned Markdown instead of
Docling JSON, with table-aware splitting and junk-chunk filtering (TOC / link-heavy).

Input:
    rag_cache/metadata/<id>.json       document-level metadata (RAG fields, extraction status)
    rag_cache/docling_md/<id>.md       extracted Markdown (and/or cleaned copies)
Output (rag_dataset/):
    chunks.jsonl            one chunk per line  <- feed to embeddings / vector DB
    chunks.csv              same chunks, flat (open in Excel)
    chunking_report.xlsx    per-source stats + skipped sources + filtered junk chunks
    dataset_manifest.json   exact settings used (for reproducibility)

Usage:
    python chunk_markdown.py
    python chunk_markdown.py --clean-dir rag_cache/docling_md_clean
    python chunk_markdown.py --max-tokens 400 --tokenizer hf --hf-model intfloat/multilingual-e5-base
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

log = logging.getLogger("chunk_md")


# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class Config:
    cache_dir: Path = Path("rag_cache")
    clean_dir: Path | None = None       # optional separate folder with cleaned .md files
    out_dir: Path = Path("rag_dataset")
    max_tokens: int = 512
    merge_peers: bool = True            # merge small adjacent chunks under the same heading path
    tokenizer: str = "openai"           # "openai" (tiktoken) | "hf" (HuggingFace)
    openai_encoding: str = "cl100k_base"
    hf_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    skip_duplicates: bool = False
    only_ok: bool = False
    short_chunk_tokens: int = 30
    filter_junk: bool = True            # filter TOC and link-heavy chunks

    @property
    def meta_dir(self) -> Path: return self.cache_dir / "metadata"
    @property
    def md_dir(self) -> Path: return self.cache_dir / "docling_md"


# =============================================================================
# TOKENIZER
# =============================================================================
class TokenCounter:
    def __init__(self, cfg: Config):
        if cfg.tokenizer == "openai":
            import tiktoken
            self._enc = tiktoken.get_encoding(cfg.openai_encoding)
            self._mode = "openai"
        elif cfg.tokenizer == "hf":
            from transformers import AutoTokenizer
            self._enc = AutoTokenizer.from_pretrained(cfg.hf_model)
            self._mode = "hf"
        else:
            raise ValueError(f"Unknown tokenizer '{cfg.tokenizer}'")

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._mode == "openai":
            return len(self._enc.encode(text, disallowed_special=()))
        return len(self._enc.encode(text, add_special_tokens=False))


# =============================================================================
# JUNK-CHUNK FILTERS (TOC & LINK-HEAVY)
# =============================================================================
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
URL_RE = re.compile(r"https?://\S+")
TOC_DOTS_RE = re.compile(r"\.{3,}\s*\d+\s*\$")
TOC_PAGE_END_RE = re.compile(r"^\s*(?:[-*]\s*)?.{3,80}?\s+\d{1,4}\s*\$")
TOC_HEADINGS = {"table of contents", "contents", "index", "list of tables", "list of figures"}


def detect_junk_reason(text: str, headings: list[str]) -> str | None:
    """Return a reason string if the chunk looks like TOC or link-heavy boilerplate, else None."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "empty"

    # 1. Explicit TOC heading with short/list-like lines
    if headings and any(h.strip().lower() in TOC_HEADINGS for h in headings):
        return "toc_heading"

    # 2. Dotted leaders (e.g., "Introduction .......... 4") or many lines ending in page numbers
    if len(lines) >= 4:
        dot_lines = sum(1 for ln in lines if TOC_DOTS_RE.search(ln))
        if dot_lines / len(lines) >= 0.4:
            return "toc_dotted_leaders"
        page_end_lines = sum(1 for ln in lines if TOC_PAGE_END_RE.match(ln) and not ln.startswith("|"))
        if len(lines) >= 6 and page_end_lines / len(lines) >= 0.65:
            return "toc_page_numbers"

    # 3. Link-heavy / navigation chunks
    link_matches = MD_LINK_RE.findall(text)
    bare_urls = URL_RE.findall(text)
    if len(link_matches) + len(bare_urls) >= 4:
        # Strip markdown links and bare URLs to see how much real prose remains
        stripped = MD_LINK_RE.sub("", text)
        stripped = URL_RE.sub("", stripped)
        stripped = re.sub(r"[\s|*#\-•·>]+", "", stripped)
        raw_non_ws = re.sub(r"\s+", "", text)
        if raw_non_ws and (len(stripped) / len(raw_non_ws)) < 0.30:
            return "link_heavy"

    return None


# =============================================================================
# MARKDOWN PARSING & TABLE-AWARE CHUNKING
# =============================================================================
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\$")


def is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def parse_sections(md_text: str) -> list[tuple[list[str], str]]:
    """Split Markdown into (heading_path, body_text) sections."""
    sections: list[tuple[list[str], str]] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_code_block = False

    def flush():
        body = "\n".join(buf).strip()
        if body:
            path = [h for _, h in heading_stack]
            sections.append((path, body))
        buf.clear()

    for line in md_text.splitlines():
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            buf.append(line)
            continue

        if not in_code_block:
            m = HEADING_RE.match(line.strip())
            if m:
                flush()
                level = len(m.group(1))
                title = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                continue

        buf.append(line)

    flush()
    return sections


def split_into_blocks(body: str) -> list[tuple[str, str]]:
    """
    Split a section body into typed blocks: ('table', text) or ('text', text).
    Keeps contiguous Markdown table lines together as a single block.
    """
    blocks: list[tuple[str, str]] = []
    lines = body.splitlines()
    i, n = 0, len(lines)

    while i < n:
        if is_table_line(lines[i]):
            tbl = []
            while i < n and is_table_line(lines[i]):
                tbl.append(lines[i])
                i += 1
            blocks.append(("table", "\n".join(tbl)))
        else:
            para = []
            while i < n and not is_table_line(lines[i]):
                if not lines[i].strip():
                    if para:
                        blocks.append(("text", "\n".join(para).strip()))
                        para = []
                else:
                    para.append(lines[i])
                i += 1
            if para:
                blocks.append(("text", "\n".join(para).strip()))

    return [(kind, b) for kind, b in blocks if b]


def split_large_table(table_text: str, budget: int, counter: TokenCounter) -> list[str]:
    """Split an oversized Markdown table by rows, repeating header + separator on every chunk."""
    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [table_text]

    # Detect standard 2-line header (header row + |---|---| separator)
    has_sep = bool(re.match(r"^\|[\s:\-|]+\|$", lines[1].strip()))
    header = lines[:2] if has_sep else lines[:1]
    rows = lines[2:] if has_sep else lines[1:]

    chunks, cur = [], list(header)
    for row in rows:
        candidate = "\n".join(cur + [row])
        if len(cur) > len(header) and counter.count(candidate) > budget:
            chunks.append("\n".join(cur))
            cur = list(header) + [row]
        else:
            cur.append(row)
    if len(cur) > len(header) or not chunks:
        chunks.append("\n".join(cur))
    return chunks


def split_large_text(text: str, budget: int, counter: TokenCounter) -> list[str]:
    """Split an oversized paragraph on sentence boundaries (falling back to words)."""
    if counter.count(text) <= budget:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for sent in sentences:
        candidate = f"{cur} {sent}".strip() if cur else sent
        if cur and counter.count(candidate) > budget:
            chunks.append(cur)
            cur = sent
        else:
            cur = candidate
    if cur:
        chunks.append(cur)

    # Hard fallback if a single sentence still exceeds budget
    final: list[str] = []
    for ch in chunks:
        if counter.count(ch) <= budget:
            final.append(ch)
        else:
            words, w_cur = ch.split(), ""
            for w in words:
                cand = f"{w_cur} {w}".strip() if w_cur else w
                if w_cur and counter.count(cand) > budget:
                    final.append(w_cur)
                    w_cur = w
                else:
                    w_cur = cand
            if w_cur:
                final.append(w_cur)
    return final


def contextualize(headings: list[str], text: str) -> str:
    return ("\n".join(headings) + "\n" + text) if headings else text


def chunk_markdown_text(md_text: str, counter: TokenCounter, cfg: Config) -> list[tuple[list[str], str]]:
    """Return list of (section_path, chunk_text) pairs respecting max_tokens."""
    raw_chunks: list[tuple[list[str], str]] = []

    for headings, body in parse_sections(md_text):
        header_tokens = counter.count("\n".join(headings) + "\n") if headings else 0
        budget = max(64, cfg.max_tokens - header_tokens)

        pieces: list[str] = []
        for kind, block in split_into_blocks(body):
            if counter.count(block) <= budget:
                pieces.append(block)
            elif kind == "table":
                pieces.extend(split_large_table(block, budget, counter))
            else:
                pieces.extend(split_large_text(block, budget, counter))

        # Pack pieces within this section up to budget
        cur = ""
        for p in pieces:
            candidate = f"{cur}\n\n{p}" if cur else p
            if cur and counter.count(candidate) > budget:
                raw_chunks.append((headings, cur))
                cur = p
            else:
                cur = candidate
        if cur:
            raw_chunks.append((headings, cur))

    # Optional peer merging (adjacent chunks with identical heading path)
    if cfg.merge_peers and len(raw_chunks) > 1:
        merged: list[tuple[list[str], str]] = [raw_chunks[0]]
        for headings, text in raw_chunks[1:]:
            prev_h, prev_t = merged[-1]
            if prev_h == headings:
                combined = f"{prev_t}\n\n{text}"
                if counter.count(contextualize(headings, combined)) <= cfg.max_tokens:
                    merged[-1] = (prev_h, combined)
                    continue
            merged.append((headings, text))
        return merged

    return raw_chunks


# =============================================================================
# SOURCE SELECTION & CHUNKING
# =============================================================================
def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def resolve_markdown_path(stem: str, cfg: Config) -> tuple[Path | None, bool]:
    """
    Find the best Markdown file for a source.
    Returns (path, is_cleaned). Checks clean_dir and .clean.md first, then falls back to docling_md/<stem>.md.
    """
    if cfg.clean_dir:
        for name in (f"{stem}.md", f"{stem}.clean.md"):
            p = cfg.clean_dir / name
            if p.is_file():
                return p, True

    clean_sibling = cfg.md_dir / f"{stem}.clean.md"
    if clean_sibling.is_file():
        return clean_sibling, True

    raw_md = cfg.md_dir / f"{stem}.md"
    if raw_md.is_file():
        # If clean_md.py wrote in-place, a sibling .removed.txt usually exists
        is_cleaned = (cfg.md_dir / f"{stem}.removed.txt").is_file()
        return raw_md, is_cleaned

    return None, False


def select_sources(cfg: Config) -> tuple[list[dict], list[dict]]:
    todo, skipped = [], []
    for mp in sorted(cfg.meta_dir.glob("*.json")):
        meta = read_json(mp)
        if not meta:
            skipped.append({"source_id": mp.stem, "reason": "unreadable metadata JSON"})
            continue
        sid = meta.get("source_id") or mp.stem
        ext = meta.get("extraction") or {}
        status = ext.get("extraction_status", "")
        md_path, is_cleaned = resolve_markdown_path(mp.stem, cfg)
        title = (meta.get("rag_metadata") or {}).get("title")

        if not status.startswith("EXTRACTED"):
            reason = f"not extracted ({status or 'no status'})"
        elif md_path is None:
            reason = "Markdown file missing"
        elif cfg.skip_duplicates and ext.get("duplicate_of"):
            reason = f"exact duplicate of {ext['duplicate_of']} (skip_duplicates)"
        elif cfg.only_ok and ext.get("quality_review_status") != "OK":
            reason = f"quality_review_status={ext.get('quality_review_status')} (only_ok)"
        else:
            todo.append({"source_id": sid, "meta": meta, "md_path": md_path, "is_cleaned": is_cleaned})
            continue
        skipped.append({"source_id": sid, "title": title, "reason": reason})
    return todo, skipped


def chunk_source(item: dict, counter: TokenCounter, cfg: Config) -> tuple[list[dict], dict, list[dict]]:
    meta = item["meta"]
    sid = item["source_id"]
    rag = meta.get("rag_metadata") or {}
    hints = meta.get("chunking_hints") or {}
    ext = meta.get("extraction") or {}
    inherit = hints.get("inherit_to_chunks") or ["source_id"] + [k for k in rag if k != "source_id"]
    inherited = {k: rag.get(k) for k in inherit}

    md_text = item["md_path"].read_text(encoding="utf-8", errors="replace")
    pieces = chunk_markdown_text(md_text, counter, cfg)

    rows, tokens, junk_log = [], [], []
    for headings, text in pieces:
        text = text.strip()
        if not text:
            continue

        if cfg.filter_junk:
            reason = detect_junk_reason(text, headings)
            if reason:
                junk_log.append({
                    "source_id": sid,
                    "reason": reason,
                    "section_path": " > ".join(headings) if headings else "",
                    "token_count": counter.count(text),
                    "preview": text[:200].replace("\n", " "),
                })
                continue

        ctx = contextualize(headings, text)
        n_tok = counter.count(ctx)
        idx = len(rows)
        rows.append({
            "chunk_id": f"{sid}::{idx:04d}",
            "source_id": sid,
            "chunk_index": idx,
            "text": text,
            "contextualized_text": ctx,
            "token_count": n_tok,
            "section_path": headings or None,
            "page_numbers": None,       # Markdown does not carry PDF page numbers
            "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            **{k: v for k, v in inherited.items() if k != "source_id"},
            "duplicate_of": ext.get("duplicate_of"),
            "source_quality_review_status": ext.get("quality_review_status"),
        })
        tokens.append(n_tok)

    stats = {
        "source_id": sid,
        "title": rag.get("title"),
        "document_type": rag.get("document_type"),
        "md_cleaned": item["is_cleaned"],
        "quality_review_status": ext.get("quality_review_status"),
        "quality_flags": "; ".join(ext.get("quality_flags") or []),
        "chunks": len(rows),
        "junk_filtered": len(junk_log),
        "tokens_min": min(tokens, default=0),
        "tokens_avg": round(sum(tokens) / len(tokens)) if tokens else 0,
        "tokens_max": max(tokens, default=0),
        "over_limit_chunks": sum(t > cfg.max_tokens for t in tokens),
        "short_chunks": sum(t < cfg.short_chunk_tokens for t in tokens),
        "with_section": sum(r["section_path"] is not None for r in rows),
        "with_pages": 0,
        "duplicate_of": ext.get("duplicate_of"),
        "error": "",
    }
    return rows, stats, junk_log


FIXED_FIELDS = {
    "chunk_id", "source_id", "chunk_index", "text", "contextualized_text",
    "token_count", "section_path", "page_numbers", "text_hash",
    "duplicate_of", "source_quality_review_status",
}


def flat(v):
    return "; ".join(map(str, v)) if isinstance(v, list) else v


# =============================================================================
# MAIN
# =============================================================================
def run(cfg: Config) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    if not cfg.meta_dir.is_dir():
        raise FileNotFoundError(f"{cfg.meta_dir} not found - run rag_pipeline.py --mode extract first, or pass --cache-dir.")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    counter = TokenCounter(cfg)
    todo, skipped = select_sources(cfg)
    log.info("%d sources to chunk, %d skipped", len(todo), len(skipped))

    stats, all_rows, all_junk = [], [], []
    jsonl_path = cfg.out_dir / "chunks.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as out:
        for n, item in enumerate(todo, 1):
            sid = item["source_id"]
            try:
                rows, st, junk = chunk_source(item, counter, cfg)
                for r in rows:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                all_rows.extend(rows)
                stats.append(st)
                all_junk.extend(junk)
                log.info(
                    "[%d/%d] %s: %d chunks, %d junk filtered (avg %d tokens, max %d)",
                    n, len(todo), sid, st["chunks"], st["junk_filtered"], st["tokens_avg"], st["tokens_max"],
                )
            except Exception as exc:
                log.error("[%d/%d] %s FAILED: %s\n%s", n, len(todo), sid, exc, traceback.format_exc())
                skipped.append({
                    "source_id": sid,
                    "title": (item["meta"].get("rag_metadata") or {}).get("title"),
                    "reason": f"chunking error: {type(exc).__name__}: {exc}"[:300],
                })

    flat_df = pd.DataFrame([{k: flat(v) for k, v in r.items()} for r in all_rows])
    flat_df.to_csv(cfg.out_dir / "chunks.csv", index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(cfg.out_dir / "chunking_report.xlsx", engine="openpyxl") as xw:
        pd.DataFrame(stats).to_excel(xw, sheet_name="per_source", index=False)
        pd.DataFrame(skipped).to_excel(xw, sheet_name="skipped", index=False)
        pd.DataFrame(all_junk).to_excel(xw, sheet_name="filtered_junk", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"

    tok = [r["token_count"] for r in all_rows]
    manifest = {
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "chunker": "chunk_markdown.py",
        "settings": {
            "max_tokens": cfg.max_tokens,
            "merge_peers": cfg.merge_peers,
            "filter_junk": cfg.filter_junk,
            "tokenizer": cfg.tokenizer,
            "openai_encoding": cfg.openai_encoding if cfg.tokenizer == "openai" else None,
            "hf_model": cfg.hf_model if cfg.tokenizer == "hf" else None,
            "skip_duplicates": cfg.skip_duplicates,
            "only_ok": cfg.only_ok,
        },
        "counts": {
            "sources_chunked": len(stats),
            "sources_skipped": len(skipped),
            "chunks": len(all_rows),
            "junk_chunks_filtered": len(all_junk),
            "tokens_min": min(tok, default=0),
            "tokens_avg": round(sum(tok) / len(tok)) if tok else 0,
            "tokens_max": max(tok, default=0),
            "chunks_over_limit": sum(t > cfg.max_tokens for t in tok),
            "chunks_with_pages": 0,
            "chunks_with_section": sum(r["section_path"] is not None for r in all_rows),
        },
        "fields": {
            "embed_this": "contextualized_text",
            "inherited_rag_metadata": [k for k in (all_rows[0] if all_rows else {}) if k not in FIXED_FIELDS],
        },
    }
    (cfg.out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60 + "\nMARKDOWN CHUNKING COMPLETE\n" + "=" * 60)
    for k, v in manifest["counts"].items():
        print(f"{k:24s} {v}")
    print(f"\nDataset: {jsonl_path}\nReport:  {cfg.out_dir / 'chunking_report.xlsx'}")
    if skipped:
        print(f"Skipped sources: {', '.join(s['source_id'] for s in skipped)} (see 'skipped' sheet)")


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--clean-dir", type=Path, help="optional folder containing cleaned .md files")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--tokenizer", choices=["openai", "hf"])
    p.add_argument("--hf-model")
    p.add_argument("--no-merge-peers", action="store_true")
    p.add_argument("--no-filter-junk", action="store_true", help="disable TOC and link-heavy chunk filtering")
    p.add_argument("--skip-duplicates", action="store_true")
    p.add_argument("--only-ok", action="store_true", help="skip sources flagged NEEDS_REVIEW")
    a = p.parse_args(argv)
    cfg = Config(
        skip_duplicates=a.skip_duplicates,
        only_ok=a.only_ok,
        merge_peers=not a.no_merge_peers,
        filter_junk=not a.no_filter_junk,
    )
    if a.cache_dir: cfg.cache_dir = a.cache_dir
    if a.clean_dir: cfg.clean_dir = a.clean_dir
    if a.out_dir: cfg.out_dir = a.out_dir
    if a.max_tokens: cfg.max_tokens = a.max_tokens
    if a.tokenizer: cfg.tokenizer = a.tokenizer
    if a.hf_model: cfg.hf_model = a.hf_model
    return cfg


if __name__ == "__main__":
    run(parse_args())
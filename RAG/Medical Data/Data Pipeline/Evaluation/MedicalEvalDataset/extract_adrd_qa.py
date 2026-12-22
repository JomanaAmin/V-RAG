#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
extract_adrd_qa.py
==================
Download, inspect, filter and normalize open-ended QA / dialogue items related to
Alzheimer's disease & related dementias (ADRD), Mild Cognitive Impairment (MCI)
and dementia caregiving from six public datasets:

    healthbench   (OpenAI HealthBench; physician rubrics, no static reference answer)
    medicationqa  (truehealth/medicationqa, or GitHub MedInfo2019 xlsx)
    mediqa        (bigbio/mediqa_qa; only accepted/highest-scored answers)
    meddialog     (UCSD26/medical_dialog "processed.en" or bigbio/meddialog)
    pubmedqa      (qiaojin/PubMedQA; only items with a substantial long_answer)
    bioasq        (local BioASQ JSON/JSONL, or an HF id you supply; ideal_answer only)

Pipeline per dataset
--------------------
  scan rows -> extract (question, answer) -> Stage 1 regex -> Stage 2 quality
  (MCQ / true-false / empty / short) -> normalized-question dedup -> optional
  Stage 3 LLM relevance judge -> JSONL.

Output (default ./output):
  candidates_<source>.jsonl                one file per dataset that loaded
  adrd_open_ended_candidates.jsonl         everything combined

Install:
  pip install "datasets>=2.19,<4.0" pandas openpyxl

Examples:
  python extract_adrd_qa.py
  python extract_adrd_qa.py --datasets pubmedqa medicationqa --output-dir out
  python extract_adrd_qa.py --datasets bioasq --bioasq-path D:\\data\\BioASQ-training13b.json
  python extract_adrd_qa.py --verify-llm --llm-base-url http://localhost:8080/v1 --llm-model qwen
"""
from __future__ import annotations

import argparse
import collections
import html
import json
import logging
import re
import shutil
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

log = logging.getLogger("adrd")


class DatasetSkipped(Exception):
    """Raised when a dataset cannot be loaded; the run continues with the others."""


class LLMError(RuntimeError):
    """Raised when the optional LLM judge endpoint fails."""


# =============================================================================
# Stage 1 - keyword regex
# =============================================================================
ADRD_PATTERNS = [
    r"alzheimer", r"dementia", r"mild cognitive impairment", r"\bmci\b",
    r"lewy body", r"frontotemporal", r"vascular dementia", r"sundowning",
    r"memory loss", r"cognitive decline", r"wandering", r"caregiv",
    r"donepezil", r"aricept", r"memantine", r"namenda", r"rivastigmine",
    r"exelon", r"galantamine", r"razadyne", r"lecanemab", r"leqembi",
    r"donanemab", r"kisunla", r"amyloid", r"\btau\b", r"\bapoe\b", r"\bmmse\b", r"\bmoca\b",
    r"forgetful\w*", r"cognitive\s+impairment", r"neurodegenerat\w*",
    r"memory\s+care", r"nursing\s+home", r"assisted\s+living",
    r"delirium", r"demented", r"senil\w*", r"geriatric", r"care\s+partner",
]
ADRD_REGEX = re.compile("|".join(f"(?:{p})" for p in ADRD_PATTERNS), re.IGNORECASE)


def find_terms(text: str) -> set:
    """Return the set of lower-cased ADRD keyword matches found in text."""
    return {m.group(0).lower() for m in ADRD_REGEX.finditer(text or "")}


def stage1_match(item: "Item", mode: str) -> Tuple[bool, set]:
    """
    mode = question : keyword must appear on the question side (question + aux field)
    mode = any      : keyword anywhere (question side or answer)
    mode = balanced : keyword on the question side, OR >= 2 distinct keywords in the answer
                      (default; avoids "tell your caregiver" style passing mentions)
    """
    q_terms = find_terms(f"{item.question}\n{item.aux}")
    a_terms = find_terms(item.answer)
    if mode == "question":
        ok = bool(q_terms)
    elif mode == "any":
        ok = bool(q_terms or a_terms)
    else:
        ok = bool(q_terms) or len(a_terms) >= 2
    return ok, q_terms | a_terms


# =============================================================================
# Stage 2 - MCQ / true-false / empty / short
# =============================================================================
_MCQ_OPT = re.compile(r"(?:^|[\s(\[])([A-E])[\).:]\s+\S")
_TF_Q = re.compile(r"\btrue\s*(?:or|/)\s*false\b|\bT\s*/\s*F\b|^\s*(?:true|false)\s*[:.,\-]", re.I)
_BARE_ANSWERS = {"true", "false", "yes", "no", "maybe", "t", "f", "a", "b", "c", "d", "e",
                 "n/a", "na", "none", "unknown"}


def looks_like_mcq(text: str) -> bool:
    letters = {m.group(1) for m in _MCQ_OPT.finditer(text or "")}
    if {"A", "B"} <= letters and letters & {"C", "D", "E"}:
        return True
    if len(letters) >= 2 and re.search(r"\b(options|choices)\s*:|\bwhich of the following\b", text, re.I):
        return True
    return False


def quality_reason(item: "Item", min_words: int) -> Optional[str]:
    """Return a drop reason (mcq / true_false / empty / short) or None if the item is fine."""
    if not item.question.strip() or not item.answer.strip():
        return "empty"
    if looks_like_mcq(item.question):
        return "mcq"
    if _TF_Q.search(item.question):
        return "true_false"
    bare = re.sub(r"[^\w/]+", "", item.answer.lower())
    if bare in _BARE_ANSWERS or len(item.answer.split()) < min_words:
        return "short"
    return None


# =============================================================================
# Stage 3 - optional LLM judge (OpenAI-compatible endpoint, e.g. llama.cpp server)
# =============================================================================
@dataclass
class LLMConfig:
    base_url: str = "http://localhost:8080/v1"
    model: str = "local-model"
    api_key: str = ""
    timeout: float = 60.0
    max_chars: int = 3000
    retries: int = 2


_LLM_CFG = LLMConfig()

JUDGE_SYSTEM = (
    "You are a careful clinical content reviewer. Decide whether the PRIMARY medical concern of a "
    "question/answer pair is Alzheimer's disease, another dementia (vascular, Lewy body, "
    "frontotemporal...), Mild Cognitive Impairment, dementia-related memory/cognitive decline, "
    "their medications (donepezil, memantine, rivastigmine, galantamine, lecanemab, donanemab), "
    "or caring for a person with dementia (caregiver burden, safety, wandering, sundowning, behaviour). "
    "Answer false if dementia is only a passing mention (e.g. 'my grandmother has dementia' in an otherwise "
    "unrelated question), or if 'caregiver'/'memory' is used in an unrelated sense. "
    'Reply with ONLY a JSON object: {"primary_concern": true|false, "reason": "<one short sentence>"}'
)


def configure_llm(cfg: LLMConfig) -> None:
    global _LLM_CFG
    _LLM_CFG = cfg


def _parse_verdict(content: str) -> Tuple[bool, str]:
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S | re.I).strip()
    m = re.search(r"\{.*\}", content, flags=re.S)
    if not m:
        raise ValueError(f"no JSON object in judge reply: {content[:120]!r}")
    obj = json.loads(m.group(0))
    val = obj.get("primary_concern")
    if isinstance(val, str):
        val = val.strip().lower() in {"true", "yes", "1"}
    if not isinstance(val, bool):
        raise ValueError("judge reply lacks boolean 'primary_concern'")
    return val, str(obj.get("reason", ""))[:300]


def llm_verify_relevance(question: str, answer: str, cfg: Optional[LLMConfig] = None) -> Tuple[bool, str]:
    """
    Ask an OpenAI-compatible chat endpoint whether the PRIMARY concern is ADRD/dementia/MCI/caregiving.
    Returns (is_relevant, reason). Raises LLMError if the endpoint cannot be used.
    """
    cfg = cfg or _LLM_CFG
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    user = f"QUESTION:\n{question[:cfg.max_chars]}\n\nANSWER / REFERENCE:\n{answer[:cfg.max_chars]}"
    payload = {
        "model": cfg.model,
        "temperature": 0,
        "max_tokens": 300,
        "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
    }
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    host = urllib.parse.urlparse(url).hostname or ""
    opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))  # bypass system proxy for local servers
              if host in {"localhost", "127.0.0.1", "::1"} else urllib.request.build_opener())
    last: Optional[Exception] = None
    for attempt in range(cfg.retries + 1):
        try:
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                         headers=headers, method="POST")
            with opener.open(req, timeout=cfg.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return _parse_verdict(body["choices"][0]["message"]["content"])
        except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, IndexError, ValueError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise LLMError(f"LLM judge failed at {url}: {last}")


# =============================================================================
# Generic helpers
# =============================================================================
@dataclass
class Item:
    question: str
    answer: str
    aux: str = ""                      # extra question-side text used for Stage 1 only
    meta: Dict[str, Any] = field(default_factory=dict)
    track: Optional[str] = None        # overrides the source's default track
    origin: Optional[str] = None       # overrides the source's default answer_origin


def norm_key(k: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(k).lower())


def get_ci(row: Dict[str, Any], *names: str) -> Any:
    """Case/punctuation-insensitive key lookup ('Focus (Drug)' == 'focusdrug')."""
    if not isinstance(row, dict):
        return None
    wanted = [norm_key(n) for n in names]
    keymap = {norm_key(k): k for k in row}
    for w in wanted:
        if w in keymap and row[keymap[w]] not in (None, ""):
            return row[keymap[w]]
    return None


def clean_text(s: Any) -> str:
    if not isinstance(s, str):
        return ""
    s = html.unescape(s).replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def as_text(v: Any) -> str:
    if isinstance(v, str):
        return clean_text(v)
    if isinstance(v, list):
        return clean_text(" ".join(as_text(x) for x in v))
    return ""


def normalize_question(q: str) -> str:
    q = unicodedata.normalize("NFKC", q).lower()
    q = re.sub(r"[^\w\s]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s", url)
    req = urllib.request.Request(url, headers={"User-Agent": "adrd-extract/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(dest)
    return dest


def hf_load(repo: str, config: Optional[str], cache_dir: Optional[str]):
    """
    Load an HF dataset trying (1) default, (2) trust_remote_code=True (script datasets, datasets<4),
    (3) the auto-converted parquet branch. Raises DatasetSkipped with all error messages.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise DatasetSkipped('The "datasets" package is missing: pip install "datasets>=2.19,<4.0"') from exc
    errors = []
    for label, kw in (("default", {}), ("trust_remote_code", {"trust_remote_code": True}),
                      ("parquet-branch", {"revision": "refs/convert/parquet"})):
        try:
            pos = [repo] + ([config] if config else [])
            return load_dataset(*pos, cache_dir=cache_dir, **kw)
        except Exception as exc:  # noqa: BLE001 - we want to try every strategy
            errors.append(f"[{label}] {type(exc).__name__}: {str(exc).splitlines()[0][:160] if str(exc) else ''}")
    raise DatasetSkipped(f"Could not load {repo}" + (f" ({config})" if config else "") + ": " + " | ".join(errors))


def iter_hf(ds: Any, name: str) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Yield (split, row) for a Dataset or DatasetDict, logging the discovered schema."""
    splits = list(ds.items()) if isinstance(ds, dict) else [("data", ds)]
    for split, d in splits:
        log.info("[%s] split=%r rows=%d columns=%s", name, split, len(d), d.column_names)
        for row in d:
            yield split, row


def _unwrap(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        for key in ("questions", "data", "rows", "items", "examples", "train"):
            if isinstance(data.get(key), list):
                return [r for r in data[key] if isinstance(r, dict)]
        if data and all(isinstance(v, dict) for v in data.values()):  # e.g. PubMedQA ori_pqal.json {pubid: {...}}
            return [dict(v, pubid=k) for k, v in data.items()]
        return [data]
    return []


def _xml_obj(el) -> Any:
    kids = list(el)
    if not kids and not el.attrib:
        return (el.text or "").strip()
    d: Dict[str, Any] = dict(el.attrib)
    if not kids and el.text and el.text.strip():
        d["text"] = el.text.strip()
    for c in kids:
        d.setdefault(c.tag, []).append(_xml_obj(c))
    return {k: (v[0] if isinstance(v, list) and len(v) == 1 and k.lower() != "answer" else v)
            for k, v in d.items()}


def iter_local(path: Path) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Read .jsonl / .json / .csv / .tsv / .xlsx / .xml from a file or folder."""
    if not path.exists():
        raise DatasetSkipped(f"Local path not found: {path}")
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    n_files = 0
    for f in files:
        suf = f.suffix.lower()
        rows: List[Dict[str, Any]] = []
        if suf == ".jsonl":
            with open(f, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
        elif suf == ".json":
            with open(f, encoding="utf-8") as fh:
                rows = _unwrap(json.load(fh))
        elif suf in (".csv", ".tsv", ".xlsx", ".xls"):
            try:
                import pandas as pd
            except ImportError as exc:
                raise DatasetSkipped("pandas/openpyxl missing: pip install pandas openpyxl") from exc
            if suf in (".csv", ".tsv"):
                df = pd.read_csv(f, sep="\t" if suf == ".tsv" else ",", dtype=str, keep_default_na=False)
            else:
                df = pd.read_excel(f, dtype=str).fillna("")
            rows = df.to_dict("records")
        elif suf == ".xml":
            import xml.etree.ElementTree as ET
            root = ET.parse(f).getroot()
            rows = [_xml_obj(el) for el in root.iter() if el.tag.lower() == "question"]
            rows = [r for r in rows if isinstance(r, dict)]
        else:
            log.debug("Ignoring unsupported file %s", f)
            continue
        n_files += 1
        log.info("[local] %s: %d rows; first-row keys=%s", f.name, len(rows),
                 list(rows[0].keys())[:12] if rows else [])
        for r in rows:
            yield f.name, r
    if n_files == 0:
        raise DatasetSkipped(f"No readable files (.jsonl/.json/.csv/.tsv/.xlsx/.xml) under {path}")


# =============================================================================
# Per-dataset loaders (generators of (split, raw_row)) and extractors (row -> Item)
# =============================================================================
def _cache(args) -> Path:
    return Path(args.output_dir) / "cache"


# ---- HealthBench ------------------------------------------------------------
HB_URLS = {
    "main": "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl",
    "hard": "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/hard_2025-05-08-21-00-10.jsonl",
    "consensus": "https://openaipublic.blob.core.windows.net/simple-evals/healthbench/consensus_2025-05-09-20-00-46.jsonl",
}


def load_healthbench(args):
    if args.healthbench_path:
        yield from iter_local(Path(args.healthbench_path))
        return
    ds = None
    try:
        ds = hf_load("openai/healthbench", None, args.hf_cache_dir)
    except DatasetSkipped as exc:
        log.info("HF 'openai/healthbench' unavailable; using OpenAI public blob URLs. (%s)", str(exc)[:200])
    if ds is not None:
        yield from iter_hf(ds, "healthbench")
        return
    for subset in args.healthbench_subsets:
        try:
            dest = download(HB_URLS[subset], _cache(args) / f"healthbench_{subset}.jsonl")
        except Exception as exc:  # noqa: BLE001
            raise DatasetSkipped(f"Download of HealthBench '{subset}' failed: {exc}") from exc
        for _, row in iter_local(dest):
            yield subset, row


def _fmt_points(p: Any) -> str:
    try:
        return f"{float(p):+g}"
    except (TypeError, ValueError):
        return "?"


def extract_healthbench(row, args) -> Optional[Item]:
    msgs = get_ci(row, "prompt", "messages", "conversation")
    if isinstance(msgs, str):
        msgs = [{"role": "user", "content": msgs}]
    if not isinstance(msgs, list):
        return None
    norm = []
    for m in msgs:
        if isinstance(m, dict):
            content = as_text(m.get("content"))
            role = str(m.get("role", "user")).lower()
        elif isinstance(m, str):
            content, role = clean_text(m), "user"
        else:
            continue
        if content:
            norm.append({"role": role, "content": content})
    if not norm:
        return None
    question = norm[0]["content"] if len(norm) == 1 else "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in norm)
    rubrics = get_ci(row, "rubrics") or []
    lines = []
    for r in rubrics if isinstance(rubrics, list) else []:
        if isinstance(r, dict) and as_text(r.get("criterion")):
            lines.append(f"[{_fmt_points(r.get('points'))}] {as_text(r.get('criterion'))}")
    meta = {
        "reference_type": "rubric_criteria (HealthBench has no single static reference answer; "
                          "reference_answer is the rendered physician rubric, signed points in brackets)",
        "prompt_id": get_ci(row, "promptid"),
        "example_tags": get_ci(row, "exampletags"),
        "rubrics": rubrics,
        "messages": norm,
    }
    if get_ci(row, "idealcompletionsdata") is not None:
        meta["ideal_completions_data"] = get_ci(row, "idealcompletionsdata")
    multi_turn = sum(1 for m in norm if m["role"] == "user") > 1
    return Item(question, "\n".join(lines), meta=meta, track="dialogue" if multi_turn else None)


# ---- MedicationQA -----------------------------------------------------------
MEDQA_GITHUB = ("https://github.com/abachaa/Medication_QA_MedInfo2019/raw/master/"
                "MedInfo2019-QA-Medications.xlsx")


def load_medicationqa(args):
    if args.medicationqa_path:
        yield from iter_local(Path(args.medicationqa_path))
        return
    ds = None
    try:
        ds = hf_load("truehealth/medicationqa", None, args.hf_cache_dir)
    except DatasetSkipped as exc:
        log.info("HF medicationqa failed, trying GitHub xlsx. (%s)", str(exc)[:200])
    if ds is not None:
        yield from iter_hf(ds, "medicationqa")
        return
    try:
        dest = download(MEDQA_GITHUB, _cache(args) / "MedInfo2019-QA-Medications.xlsx")
    except Exception as exc:  # noqa: BLE001
        raise DatasetSkipped(f"GitHub download failed: {exc}") from exc
    yield from iter_local(dest)


def extract_medicationqa(row, args) -> Optional[Item]:
    q = as_text(get_ci(row, "question"))
    if not q:
        return None
    focus = as_text(get_ci(row, "focusdrug", "focus"))
    return Item(q, as_text(get_ci(row, "answer")), aux=focus, meta={
        "focus_drug": focus,
        "question_type": as_text(get_ci(row, "questiontype", "type")),
        "section_title": as_text(get_ci(row, "sectiontitle")),
        "url": as_text(get_ci(row, "url")),
    })


# ---- MEDIQA-QA --------------------------------------------------------------
def load_mediqa(args):
    if args.mediqa_path:
        yield from iter_local(Path(args.mediqa_path))
        return
    yield from iter_hf(hf_load("bigbio/mediqa_qa", "mediqa_qa_source", args.hf_cache_dir), "mediqa")


def _find_text(obj: Any, names: Tuple[str, ...]) -> str:
    """Breadth-first search through nested dicts for the first non-empty text under any of `names`."""
    queue = [obj]
    names_n = {norm_key(n) for n in names}
    while queue:
        cur = queue.pop(0)
        if isinstance(cur, dict):
            for k, v in cur.items():
                if norm_key(k) in names_n and as_text(v):
                    return as_text(v)
            queue.extend(v for v in cur.values() if isinstance(v, dict))
    return ""


def _collect_answers(obj: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if isinstance(obj, dict):
        if any(norm_key(k) == "answertext" for k in obj):
            out.append(obj)
        else:
            for v in obj.values():
                out.extend(_collect_answers(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_collect_answers(v))
    return out


def _num(x: Any) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def extract_mediqa(row, args) -> Optional[Item]:
    q = _find_text(row, ("qtext", "question", "questiontext", "body", "chq"))
    if not q:
        return None
    answers = _collect_answers(row)
    if not answers and as_text(get_ci(row, "answer")):  # flat "question/answer/label" mirrors
        answers = [{"AnswerText": get_ci(row, "answer"), "label": get_ci(row, "label"),
                    "ReferenceScore": get_ci(row, "referencescore")}]
    accepted = []
    for a in answers:
        text = as_text(get_ci(a, "answertext"))
        score, rank = _num(get_ci(a, "referencescore")), _num(get_ci(a, "referencerank"))
        label = get_ci(a, "label")
        if score is not None:
            ok = score >= args.mediqa_min_score
        elif label is not None:
            ok = str(label).strip().lower() in {"1", "1.0", "true", "yes", "correct", "relevant"}
        else:
            ok = False  # strict: cannot verify relevance -> reject
        if ok and text:
            accepted.append((score if score is not None else 1.0, -(rank if rank is not None else 99),
                             len(text), text, score, rank))
    meta = {"qid": as_text(get_ci(row, "qid")) or _find_text(row, ("qid", "questionid", "id")),
            "n_answers_total": len(answers), "n_answers_accepted": len(accepted),
            "min_score_threshold": args.mediqa_min_score}
    if not accepted:
        return Item(q, "", meta=meta)
    best = max(accepted, key=lambda t: t[:3])
    meta.update({"reference_score": best[4], "reference_rank": best[5]})
    return Item(q, best[3], meta=meta)


# ---- MedDialog --------------------------------------------------------------
def load_meddialog(args):
    if args.meddialog_path:
        yield from iter_local(Path(args.meddialog_path))
        return
    errors = []
    for repo, cfg in (("UCSD26/medical_dialog", "processed.en"), ("bigbio/meddialog", "meddialog_en_source")):
        try:
            yield from iter_hf(hf_load(repo, cfg, args.hf_cache_dir), "meddialog")
            return
        except DatasetSkipped as exc:
            errors.append(str(exc))
            log.info("MedDialog source %s failed; trying next.", repo)
    raise DatasetSkipped(" || ".join(errors))


def _speaker(sp: Any) -> str:
    s = str(sp).strip().lower().rstrip(":")
    if s in {"0", "patient", "p", "user"}:
        return "patient"
    if s in {"1", "doctor", "d", "assistant"}:
        return "doctor"
    return "unknown"


def _dialogue_turns(row) -> List[Tuple[str, str]]:
    turns: List[Tuple[str, str]] = []
    dt, utt = get_ci(row, "dialogueturns"), get_ci(row, "utterances")
    if isinstance(dt, list) and dt and isinstance(dt[0], dict):
        for t in dt:
            turns.append((_speaker(t.get("speaker")), clean_text(t.get("utterance") or t.get("text") or "")))
    elif isinstance(utt, list):
        for u in utt:
            if not isinstance(u, str):
                continue
            m = re.match(r"\s*(patient|doctor)\s*:\s*(.*)", u, re.I | re.S)
            turns.append((m.group(1).lower(), clean_text(m.group(2))) if m else ("unknown", clean_text(u)))
    return [(s, t) for s, t in turns if t]


def extract_meddialog(row, args) -> Optional[Item]:
    desc = as_text(get_ci(row, "description"))
    turns = _dialogue_turns(row)
    if not turns:  # flat patient/doctor columns (CSV exports)
        p, d = as_text(get_ci(row, "patient", "patientquestion")), as_text(get_ci(row, "doctor", "doctorresponse"))
        if p:
            return Item(p, d, aux=desc, meta={"description": desc})
        return None
    grouped: List[List[str]] = []  # [speaker, text] merged across consecutive turns
    for sp, tx in turns:
        if grouped and grouped[-1][0] == sp:
            grouped[-1][1] += " " + tx
        else:
            grouped.append([sp, tx])
    pi = next((i for i, g in enumerate(grouped) if g[0] == "patient"), None)
    if pi is None:
        return None
    di = next((i for i in range(pi + 1, len(grouped)) if grouped[i][0] == "doctor"), None)
    return Item(grouped[pi][1], grouped[di][1] if di is not None else "", aux=desc, meta={
        "description": desc, "num_turns": len(turns),
        "dialogue_id": get_ci(row, "dialogueid"), "file_name": get_ci(row, "filename", "fileid"),
        "pair_note": "first (patient_question, doctor_response) pair of the dialogue",
    })


# ---- PubMedQA ---------------------------------------------------------------
def load_pubmedqa(args):
    if args.pubmedqa_path:
        yield from iter_local(Path(args.pubmedqa_path))
        return
    loaded = 0
    for cfg in args.pubmedqa_configs:
        try:
            ds = hf_load("qiaojin/PubMedQA", cfg, args.hf_cache_dir)
        except DatasetSkipped as exc:
            log.warning("PubMedQA config %s skipped: %s", cfg, exc)
            continue
        for split, row in iter_hf(ds, f"pubmedqa/{cfg}"):
            yield f"{cfg}:{split}", row
        loaded += 1
    if not loaded:
        raise DatasetSkipped("None of the requested PubMedQA configs could be loaded.")


def extract_pubmedqa(row, args) -> Optional[Item]:
    q = as_text(get_ci(row, "question"))
    if not q:
        return None
    ctx = get_ci(row, "context", "contexts")
    meta = {"pubid": get_ci(row, "pubid"), "final_decision": get_ci(row, "finaldecision"),
            "note": "reference_answer is the long_answer paragraph; yes/no/maybe label is NOT used as the answer"}
    if isinstance(ctx, dict):
        meta["meshes"] = ctx.get("meshes")
        if args.pubmedqa_keep_context:
            meta["contexts"] = ctx.get("contexts")
    return Item(q, as_text(get_ci(row, "longanswer")), meta=meta)


# ---- BioASQ -----------------------------------------------------------------
BIOASQ_HELP = ("BioASQ needs (free) registration: download the Task B training JSON from "
               "http://participants-area.bioasq.org/datasets/ and pass --bioasq-path <file-or-folder>, "
               "or supply a Hugging Face id you have access to via --bioasq-hf-id [--bioasq-hf-config].")


def load_bioasq(args):
    if args.bioasq_path:
        yield from iter_local(Path(args.bioasq_path))
        return
    if args.bioasq_hf_id:
        yield from iter_hf(hf_load(args.bioasq_hf_id, args.bioasq_hf_config, args.hf_cache_dir), "bioasq")
        return
    raise DatasetSkipped("No BioASQ source given. " + BIOASQ_HELP)


def extract_bioasq(row, args) -> Optional[Item]:
    q = as_text(get_ci(row, "body", "question", "questionbody"))
    if not q:
        return None
    ideal = get_ci(row, "idealanswer")
    ideal_list = ideal if isinstance(ideal, list) else [ideal]
    answers = [clean_text(x) for x in ideal_list if isinstance(x, str) and clean_text(x)]
    best = max(answers, key=len) if answers else ""
    docs = get_ci(row, "documents")
    snippets = get_ci(row, "snippets")
    return Item(q, best, meta={
        "bioasq_id": get_ci(row, "id"), "question_type": get_ci(row, "type"),
        "exact_answer": get_ci(row, "exactanswer"), "ideal_answers_all": answers,
        "documents": docs if isinstance(docs, list) else None,
        "n_snippets": len(snippets) if isinstance(snippets, list) else None,
    })


# =============================================================================
# Source registry
# =============================================================================
@dataclass
class SourceSpec:
    name: str
    track: str
    origin: str
    loader: Callable
    extractor: Callable
    long_form: bool = False
    help: str = ""


SOURCES: Dict[str, SourceSpec] = {s.name: s for s in [
    SourceSpec("healthbench", "single_turn_qa", "rubric_based", load_healthbench, extract_healthbench,
               help="Download the JSONL from " + HB_URLS["main"] + " (see github.com/openai/simple-evals) "
                    "and pass --healthbench-path <file>."),
    SourceSpec("medicationqa", "single_turn_qa", "consumer_qa", load_medicationqa, extract_medicationqa,
               help="Download MedInfo2019-QA-Medications.xlsx from "
                    "https://github.com/abachaa/Medication_QA_MedInfo2019 and pass --medicationqa-path <file>."),
    SourceSpec("mediqa", "single_turn_qa", "consumer_qa", load_mediqa, extract_mediqa,
               help="bigbio/mediqa_qa is script-based (needs datasets<4.0). Otherwise download the MEDIQA 2019 "
                    "Task 3 QA files (XML/JSON) from https://github.com/abachaa/MEDIQA2019 and pass "
                    "--mediqa-path <file-or-folder>. If gated: `huggingface-cli login`."),
    SourceSpec("meddialog", "dialogue", "dialogue_doctor", load_meddialog, extract_meddialog,
               help="Get MedDialog from https://github.com/UCSD-AI4H/Medical-Dialogue-System (or the HF dataset "
                    "UCSD26/medical_dialog) and pass --meddialog-path <jsonl/json/csv>. HF script datasets need "
                    "datasets<4.0."),
    SourceSpec("pubmedqa", "secondary_research_qa", "research_summary", load_pubmedqa, extract_pubmedqa,
               long_form=True,
               help="If HF fails: `huggingface-cli login`, or download ori_pqal.json from "
                    "https://github.com/pubmedqa/pubmedqa and pass --pubmedqa-path <file>."),
    SourceSpec("bioasq", "secondary_research_qa", "ideal_answer", load_bioasq, extract_bioasq,
               long_form=True, help=BIOASQ_HELP),
]}


# =============================================================================
# Pipeline
# =============================================================================
@dataclass
class Stats:
    scanned: int = 0
    stage1: int = 0
    dropped: int = 0
    dupes: int = 0
    llm_rejected: int = 0
    saved: int = 0
    unparsable: int = 0
    status: str = "OK"
    drop_reasons: collections.Counter = field(default_factory=collections.Counter)


def process_source(spec: SourceSpec, args) -> Tuple[Stats, List[Dict[str, Any]]]:
    stats = Stats()
    kept: List[Dict[str, Any]] = []
    seen: set = set()
    min_words = args.min_long_answer_words if spec.long_form else args.min_answer_words
    log.info("=== %s ===", spec.name)
    try:
        for split, row in spec.loader(args):
            if args.max_rows and stats.scanned >= args.max_rows:
                break
            idx = stats.scanned
            stats.scanned += 1
            if stats.scanned % 50000 == 0:
                log.info("[%s] scanned %d rows, %d kept so far", spec.name, stats.scanned, len(kept))
            item = spec.extractor(row, args)
            if item is None:
                stats.unparsable += 1
                continue
            ok, terms = stage1_match(item, args.stage1_mode)
            if not ok:
                continue
            stats.stage1 += 1
            reason = quality_reason(item, min_words)
            if reason:
                stats.dropped += 1
                stats.drop_reasons[reason] += 1
                continue
            key = normalize_question(item.question)
            if key in seen:
                stats.dupes += 1
                continue
            seen.add(key)
            meta = dict(item.meta)
            meta.update({"split": split, "source_row_index": idx, "matched_keywords": sorted(terms)})
            kept.append({
                "id": f"{spec.name}_{idx}",
                "source": spec.name,
                "track": item.track or spec.track,
                "category": "unclassified",
                "question": item.question,
                "reference_answer": item.answer,
                "answer_origin": item.origin or spec.origin,
                "raw_metadata": meta,
            })
    except DatasetSkipped as exc:
        stats.status = "SKIPPED"
        log.warning("Skipping %s: %s\n    How to fix: %s", spec.name, exc, spec.help)
        return stats, []
    except Exception as exc:  # noqa: BLE001 - never crash the whole run
        stats.status = "ERROR"
        log.exception("Unexpected error in %s (%s). Dataset skipped. How to fix: %s", spec.name, exc, spec.help)
        return stats, []

    if stats.scanned == 0:
        stats.status = "EMPTY"
        log.warning("%s yielded 0 rows. %s", spec.name, spec.help)
    elif stats.unparsable == stats.scanned:
        stats.status = "SCHEMA?"
        log.warning("%s: no row had a recognizable question field - schema may differ from expectations.",
                    spec.name)
    elif stats.unparsable:
        log.info("[%s] %d rows had no recognizable question text", spec.name, stats.unparsable)

    if args.verify_llm and kept:  # Stage 3 runs after dedup to minimise LLM calls
        survivors = []
        for n, rec in enumerate(kept, 1):
            try:
                relevant, why = llm_verify_relevance(rec["question"], rec["reference_answer"])
            except LLMError as exc:
                if args.llm_on_error == "drop":
                    stats.llm_rejected += 1
                    continue
                relevant, why = True, f"llm_error_kept: {exc}"
            rec["raw_metadata"]["llm_verdict"] = {"primary_concern": relevant, "reason": why}
            if relevant:
                survivors.append(rec)
            else:
                stats.llm_rejected += 1
            if n % 25 == 0:
                log.info("[%s] LLM-verified %d/%d", spec.name, n, len(kept))
        kept = survivors

    stats.saved = len(kept)
    return stats, kept


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def print_summary(results: Dict[str, Stats], verify: bool) -> None:
    cols = ["Dataset", "Scanned", "Stage1 hits", "Dropped*", "Dupes"] + (["LLM rej."] if verify else []) + \
           ["Saved", "Status"]
    rows = []
    tot = Stats()
    for name, s in results.items():
        r = [name, s.scanned, s.stage1, s.dropped, s.dupes] + ([s.llm_rejected] if verify else []) + \
            [s.saved, s.status]
        rows.append([str(x) for x in r])
        for f in ("scanned", "stage1", "dropped", "dupes", "llm_rejected", "saved"):
            setattr(tot, f, getattr(tot, f) + getattr(s, f))
    rows.append(["TOTAL", tot.scanned, tot.stage1, tot.dropped, tot.dupes] +
                ([tot.llm_rejected] if verify else []) + [tot.saved, ""])
    rows[-1] = [str(x) for x in rows[-1]]
    widths = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(cols)]
    line = "+-" + "-+-".join("-" * w for w in widths) + "-+"

    def fmt(r):
        return "| " + " | ".join(v.ljust(w) if i in (0, len(cols) - 1) else v.rjust(w)
                                 for i, (v, w) in enumerate(zip(r, widths))) + " |"
    print("\n" + line)
    print(fmt(cols))
    print(line)
    for r in rows[:-1]:
        print(fmt(r))
    print(line)
    print(fmt(rows[-1]))
    print(line)
    print("* Dropped = Stage-1 hits removed as MCQ / true-false / empty / short answer.")
    for name, s in results.items():
        if s.drop_reasons:
            print(f"  {name}: dropped reasons -> {dict(s.drop_reasons)}")


# =============================================================================
# CLI
# =============================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Extract ADRD/MCI/caregiving open-ended QA & dialogue candidates.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=["all"], choices=["all"] + list(SOURCES),
                   help="Which datasets to process.")
    p.add_argument("--output-dir", default="output")
    p.add_argument("--hf-cache-dir", default=None, help="Hugging Face datasets cache directory.")
    p.add_argument("--max-rows", type=int, default=0, help="Debug: scan at most N rows per dataset (0 = all).")
    for name in SOURCES:
        p.add_argument(f"--{name}-path", default=None,
                       help=f"Local file/folder for {name} (.jsonl/.json/.csv/.tsv/.xlsx/.xml); skips download.")
    p.add_argument("--healthbench-subsets", nargs="+", default=["main"], choices=list(HB_URLS))
    p.add_argument("--pubmedqa-configs", nargs="+", default=["pqa_labeled", "pqa_artificial"],
                   help="PubMedQA configs (pqa_unlabeled has no long_answer).")
    p.add_argument("--pubmedqa-keep-context", action="store_true", help="Store abstract contexts in raw_metadata.")
    p.add_argument("--bioasq-hf-id", default=None, help="Optional HF dataset id containing BioASQ.")
    p.add_argument("--bioasq-hf-config", default=None)
    p.add_argument("--mediqa-min-score", type=float, default=3.0,
                   help="Minimum MEDIQA ReferenceScore for an answer to count as valid (3-4 = correct).")
    p.add_argument("--stage1-mode", choices=["balanced", "question", "any"], default="balanced",
                   help="balanced: keyword on question side OR >=2 distinct keywords in answer.")
    p.add_argument("--min-answer-words", type=int, default=8, help="Min words for QA/dialogue answers.")
    p.add_argument("--min-long-answer-words", type=int, default=20,
                   help="Min words for PubMedQA long_answer / BioASQ ideal_answer.")
    g = p.add_argument_group("Stage 3: optional LLM relevance judge")
    g.add_argument("--verify-llm", action="store_true", help="Enable llm_verify_relevance() (off by default).")
    g.add_argument("--llm-base-url", default="http://localhost:8080/v1", help="OpenAI-compatible base URL.")
    g.add_argument("--llm-model", default="local-model")
    g.add_argument("--llm-api-key", default="", help="Bearer token if required (not needed for llama.cpp).")
    g.add_argument("--llm-timeout", type=float, default=60.0)
    g.add_argument("--llm-max-chars", type=int, default=3000)
    g.add_argument("--llm-on-error", choices=["keep", "drop"], default="keep")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles: never crash on odd characters
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.verify_llm:
        configure_llm(LLMConfig(args.llm_base_url, args.llm_model, args.llm_api_key,
                                args.llm_timeout, args.llm_max_chars))
        try:  # preflight so a dead endpoint fails fast, not after an hour of scanning
            llm_verify_relevance("What are early signs of Alzheimer's disease?",
                                 "Early signs include progressive memory loss and difficulty planning.")
            log.info("LLM judge reachable at %s", args.llm_base_url)
        except LLMError as exc:
            log.error("%s\nStart your server (e.g. llama-server -m model.gguf --port 8080) or drop --verify-llm.", exc)
            return 2

    selected = list(SOURCES) if "all" in args.datasets else list(dict.fromkeys(args.datasets))
    results: Dict[str, Stats] = {}
    combined: List[Dict[str, Any]] = []
    for name in selected:
        stats, records = process_source(SOURCES[name], args)
        results[name] = stats
        if stats.status in ("OK", "SCHEMA?", "EMPTY"):
            write_jsonl(out_dir / f"candidates_{name}.jsonl", records)
            combined.extend(records)
            log.info("[%s] wrote %d records", name, len(records))
    write_jsonl(out_dir / "adrd_open_ended_candidates.jsonl", combined)
    log.info("Combined file: %s (%d records)", out_dir / "adrd_open_ended_candidates.jsonl", len(combined))
    print_summary(results, args.verify_llm)
    return 0


if __name__ == "__main__":
    sys.exit(main())

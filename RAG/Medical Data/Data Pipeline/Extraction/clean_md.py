"""Clean a COPY of a Docling markdown file. Originals are never modified.
Every removal is logged so nothing disappears silently. Edit the lists below
to add site-specific noise."""
import re, html

VERSION = "v13"

LINK = re.compile(r'\[([^\]]*)\]\(([^)]*)\)')

# Whole blocks (paragraphs / callouts) that are promo, banners or image captions.
PROMO_START = re.compile(
    r'^(share this|read and share|watch this video|find a clinical trial|find clinical trials|'
    r'researchers need volunteers|need help\?|sign up for|subscribe|resource list\b)', re.I)
NOISE_BLOCK = [re.compile(p, re.I) for p in [
    r'infographic\.\s*click through',        # image alt text
    r'^per executive order \d+',             # site-wide banner
    r'^notice$',
    r'^low resolution video$',
    r'^read about this topic in spanish',     # translation prompts
    r'lea sobre este tema en espa',
    r'^learn more$',                          # bare button text
    r'^sections or subsections omitted from the full prescribing information',
]]
# Redirect sentences ("Learn more about ...") removed from inside paragraphs.
# Redirect phrases that can sit anywhere in a block (e.g. after a callout title with no full stop).
REDIRECT_ANY = re.compile(
    r'\b(?:To learn more about|To find clinical trials)\b[^\n]*?[.?!][*_]*(?=\s|$)'
    r'|\b(?:Find|Get) more information here\b[^\n]*?\.(?=\s|$)'
    # the next three must start a sentence or a bullet (the bullet marker is removed with them)
    r'|(?:^[ \t]*[-*][ \t]+|^|(?<=[.!?]\s))For more (?:detailed )?information\b[^\n]*?\b(?:visit|see|download)\b[^\n]*?[.?!](?=\s|$)'
    r'|(?:^[ \t]*[-*][ \t]+|^|(?<=[.!?]\s))For more about\b[^\n]*?\bsee\b[^\n]*?[.?!](?=\s|$)'
    r'|(?:^[ \t]*[-*][ \t]+|^|(?<=[.!?]\s))Watch (?:the |this |these )?videos?\b[^\n]*?[.?!](?=\s|$)',
    re.M)   # case-sensitive: only a capitalised sentence start
REDIRECT_SENT = re.compile(
    r'(^|(?<=[.!?])\s+)(Learn (?:more )?(?:about|how|in)|Read more about|Explore the resources|You (?:also )?may (?:also )?be interested in|Find a (?:complete )?list of)[^\n]*?[.?!][*_]*(?=\s|$)', re.I)
# Sections removed from their heading until the next markdown heading (or the footer).
HEADING_DROP = [re.compile(p, re.I) for p in [      # matched at the START of the heading text
    r'find more resources', r'other articles in this section', r'questions\? contact',
    r'related (articles|topics|links|resources)', r'resources?$', r'(further|additional) reading$', r'on this page', r'table of contents',
    r'you (also )?may (also )?be interested in', r'you may (also )?be interested in', r'don.t just hope', r'help us find', r'donate', r'for more information (about|on)', r'additional resources']]
# Footer: everything from here to the end of the page is dropped.
FOOTER = re.compile(
    r'^(last updated:|last reviewed|this content is provided by|an official website of|alzheimers\.gov$|sources print share|content source:?$)', re.I)
DATE_ONLY = re.compile(r'[A-Z][a-z]+ \d{1,2}, \d{4}')          # e.g. 'August 15, 2024'
CHROME_AFTER_DATE = re.compile(r'(sources print share|content source)', re.I)
CAPTION_GUARD = re.compile(r'\b(below|above|following|shown|shows|figure|see)\b', re.I)   # real sentences that introduce an image
MAX_SECTION_FRACTION = 0.35   # safety: refuse to drop a "section" bigger than this share of the text


def _compact_table(block):
    """Markdown tables from Docling are padded with hundreds of spaces and dashes. Keep every cell, drop the padding,
    shorten the separator row, and drop rows with no text at all."""
    out = []
    for line in block.split('\n'):
        line = line.strip()
        if re.fullmatch(r'\|[\s:|\-]+\|', line) and '-' in line:
            out.append('|' + '---|' * (line.count('|') - 1))
            continue
        cells = [re.sub(r'\s+', ' ', c).strip() for c in re.split(r'(?<!\\)\|', line.strip('|'))]
        if any(cells):
            out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


# Citation markers. Bracketed / <sup> numbers are always stripped. Bare trailing digits ("... habits. 2",
# "... of cases 1.") look like ordinary text, so they are only stripped in documents that show at least two
# unmistakable markers, and only for numbers up to the largest marker seen.
CITE_BRACKET = re.compile(r'[ \t]*(?:\[\d{1,3}(?:\s*[,\u2013-]\s*\d{1,3})*\](?!\()|<sup>\s*\d{1,3}\s*</sup>)')
CITE_AFTER_PUNCT = re.compile(r'(?<=[.!?])[ \t]+(\d{1,2})[ \t]*$', re.M)
CITE_BEFORE_STOP = re.compile(r'(?<=[A-Za-z%)])[ \t]+(\d{1,2})(?=[.!?]$)', re.M)
CITE_MID = re.compile(r'(?<=[.!?])[ \t]+(\d{1,2})(?=[ \t]+[A-Z])')   # '... dementia. 2 Researchers believe'


CITE_NOT_AFTER = {'table', 'figure', 'fig', 'study', 'stage', 'section', 'step', 'group', 'type', 'phase', 'part',
                  'chapter', 'appendix', 'day', 'week', 'month', 'year', 'no', 'number', 'class', 'grade', 'level',
                  'page', 'item', 'example', 'trial', 'arm', 'cohort', 'version', 'scale', 'tier', 'point', 'box'}


def _cite_profile(md):
    nums = [int(n) for n in re.findall(r'\[(\d{1,3})\](?!\()', md)] + [int(n) for n in CITE_AFTER_PUNCT.findall(md)]
    top = max(nums) if nums else 0
    if len(nums) >= 2:                      # mid-text markers extend the range only in sequence (3 after 2, ...)
        mids = {int(n) for n in CITE_MID.findall(md)}
        while top + 1 in mids:
            top += 1
    return (len(nums) >= 2), top


def _strip_citations(text, cite_mode, max_cite):
    """Returns (cleaned text, list of removed markers)."""
    found = [m.group(0).strip() for m in CITE_BRACKET.finditer(text)]
    text = CITE_BRACKET.sub('', text)
    if cite_mode:
        for rx in (CITE_AFTER_PUNCT, CITE_BEFORE_STOP, CITE_MID):
            def sub(m):
                before = text[:m.start()].split()
                if int(m.group(1)) > max_cite or (before and before[-1].lower().strip('.,;:()') in CITE_NOT_AFTER):
                    return m.group(0)
                found.append(m.group(1))
                return ' ' if rx is CITE_MID else ''
            text = rx.sub(sub, text)
    return text, found


LANG_NAMES = re.compile(r'English|Espa\u00f1ol|Spanish|Fran[c\u00e7]ais|Deutsch|\u0627\u0644\u0639\u0631\u0628\u064a\u0629|\u4e2d\u6587|\u7e41\u9ad4|\u7b80\u4f53|\ud55c\uad6d\uc5b4|\u65e5\u672c\u8a9e|\u0420\u0443\u0441\u0441\u043a\u0438\u0439|Ti\u1ebfng')


def _is_language_bar(s):
    if '\n' in s or '|' not in s: return False
    parts = [p.strip() for p in s.strip('|').split('|')]
    return len(parts) >= 2 and all(0 < len(p) <= 20 for p in parts) and any(LANG_NAMES.search(p) for p in parts)


SPL_FOOTER = re.compile(r'^(labeler\s*-|revised:)', re.I)


def _is_nav_list(s, blocks):
    """A bare list of short topic names that merely repeats the page's own headings (an in-page menu)."""
    lines = [l.strip() for l in s.split('\n')]
    if len(lines) < 4 or not all(re.match(r'^[-*]\s+\S', l) for l in lines): return False
    items = [re.sub(r'^[-*]\s+', '', l).strip(' *_').lower() for l in lines]
    if any(len(t.split()) > 5 or re.search(r'[.:;!?]|\]\(', t) for t in items): return False
    heads = [_heading(b)[1].lower() for b in blocks if b.startswith('#')]
    hit = sum(any(h == t or h.startswith(t) for h in heads) for t in items)
    return hit >= max(3, 0.6 * len(items))


def link_density(block):
    total = len(block.strip()) or 1
    return sum(len(m.group(1)) for m in LINK.finditer(block)) / total


def _heading(s):
    m = re.match(r'^(#{1,6})\s*(.*)$', s)
    t = re.sub(r'[*_]', '', m.group(2) if m else s).strip()
    return (len(m.group(1)), t) if m else (0, t)


def clean(md):
    removed = []
    decoded = html.unescape(md)
    if decoded != md:
        removed.append(('note', 'HTML entities decoded (e.g. &amp; -> &)'))
        md = decoded
    zw = re.sub(r'[\u200b-\u200f\u202a-\u202e\u2060\ufeff]', '', md)
    if zw != md:
        removed.append(('note', f'{len(md) - len(zw)} invisible/zero-width characters removed'))
        md = zw
    md = md.replace('\r\n', '\n')
    cite_mode, max_cite = _cite_profile(md)
    blocks = [b.strip() for b in re.split(r'\n\s*\n', md) if b.strip()]
    total_chars = sum(len(b) for b in blocks) or 1
    kept, i, n = [], 0, len(blocks)
    while i < n:
        s = blocks[i]
        nxt = blocks[i + 1] if i + 1 < n else ''
        level, htext = _heading(s)

        date_footer = bool(DATE_ONLY.fullmatch(htext)) and any(
            CHROME_AFTER_DATE.match(blocks[j]) for j in range(i + 1, min(i + 4, n)))
        if FOOTER.match(htext) or date_footer:                   # footer: cut the rest
            if date_footer and kept and not kept[-1].startswith('#') and len(kept[-1].split()) <= 5 \
                    and not kept[-1].endswith(('.', '!', '?', ':')):
                removed.append(('footer_title', kept.pop()))     # e.g. 'About Dementia' just above the date
            for t in blocks[i:]:
                removed.append(('footer', t[:80]))
            break

        if SPL_FOOTER.match(s) and any(re.match(r'document id:', blocks[j], re.I) for j in range(i + 1, min(i + 4, n))) \
                and n - i <= 8:                                  # drug-label metadata (Revised / Document Id / Set id ...)
            for t in blocks[i:]:
                removed.append(('footer', t[:80]))
            break
        if _is_nav_list(s, blocks):
            removed.append(('page_nav_list', s[:80].replace('\n', ' | '))); i += 1; continue

        looks_like_heading = s.startswith('#') or (len(s) < 90 and not s.endswith(('.', ',', ';')))
        if looks_like_heading and any(p.match(htext) for p in HEADING_DROP):   # unwanted section
            j, dropped = i + 1, [s]
            while j < n:
                lv, ht = _heading(blocks[j])
                if FOOTER.match(ht): break
                if blocks[j].startswith('#') and (level == 0 or lv <= level) \
                        and not any(p.match(ht) for p in HEADING_DROP):
                    break
                dropped.append(blocks[j]); j += 1
            if sum(len(t) for t in dropped) / total_chars > MAX_SECTION_FRACTION:
                removed.append(('WARNING_section_too_large_kept', s[:80]))
                kept.append(s); i += 1; continue
            removed.append((f'section_dropped({len(dropped)} blocks)', s[:80]))
            for t in dropped[1:]:
                removed.append(('  in_section', t[:80]))
            i = j; continue

        if re.fullmatch(r'(?:[-*]\s*|#{1,6}\s*)?\[[^\]]*\]\(#[^)]*\)\s*\*?', s):   # in-page link = table-of-contents entry
            removed.append(('toc_entry', s[:80])); i += 1; continue
        if re.fullmatch(r'[-*_\s]+', s):
            removed.append(('empty_bullet_or_rule', s[:40])); i += 1; continue
        if s.startswith('|'):                                    # table: tidy padding, keep every cell
            kept.append(_compact_table(LINK.sub(r'\1', s))); i += 1; continue
        if s == '<!-- image -->':
            removed.append(('image_placeholder', s)); i += 1; continue
        if nxt == '<!-- image -->' and len(s) < 150 and not s.startswith('#') and not s.endswith(':') \
                and (not s.endswith('.') or (s.count('.') == 1 and not CAPTION_GUARD.search(s))):
            removed.append(('image_caption', s)); i += 1; continue
        if _is_language_bar(LINK.sub(r'\1', s)):
            removed.append(('language_switch', s[:60])); i += 1; continue
        if re.fullmatch(r'\[(Español|Spanish|English)\]\([^)]*\)', s):
            removed.append(('language_switch', s)); i += 1; continue
        plain = re.sub(r'^[-*]\s+', '', s)
        chk = re.sub(r'[*_`]', '', re.sub(r'(?m)^\s*(#{1,6}|[-*])\s*', '', LINK.sub(r'\1', s))).strip()
        if PROMO_START.match(chk) or 'Find clinical trials near you' in s \
                or any(p.search(chk) for p in NOISE_BLOCK):
            removed.append(('promo_or_banner', s[:80])); i += 1; continue
        if re.search(r'(\bwww\.\S+|https?://\S+)', LINK.sub(r'\1', s)) and len(s) < 700 and not s.startswith('#') and not SAFETY_KEEP.search(s):
            removed.append(('resource_blurb', s[:80])); i += 1; continue
        if link_density(s) > 0.5 and not s.startswith('#'):
            removed.append(('link_dense', s[:80])); i += 1; continue
        if len(re.findall(r'\.{4,}\s*\d+\s*$', s, re.M)) >= 2:
            removed.append(('toc_dot_leaders', s[:80])); i += 1; continue

        s = LINK.sub(r'\1', s)                                   # keep anchor text, drop URL
        s = re.sub(r'(?<=\S)[ \t]{2,}(?=\S)', ' ', s)           # stray double spaces inside a line (hard line breaks are kept)
        s2 = REDIRECT_ANY.sub('', REDIRECT_SENT.sub('', s)).strip()
        if s2 != s:
            removed.append(('redirect_sentence', s[len(s2):][:80] if not s2 else 'inside: ' + s[:60]))
            if s2 and len(s2) < 60 and not s2.endswith(('.', '!', '?', ':')):     # only a callout title is left
                removed.append(('redirect_callout_title', s2)); i += 1; continue
        if not s2:
            i += 1; continue
        s2 = re.sub(r'(?m)^[ \t]*[-*][ \t]*$\n?', '', s2).strip()           # drop bullets left empty
        s2, cites = _strip_citations(s2, cite_mode, max_cite)
        if cites:
            removed.append(('citation_markers', f"{', '.join(cites)}  in: {s2[:50]}"))
        s2 = re.sub(r'\s+([.,;:])', r'\1', s2)
        s2 = re.sub(r'\(\s+', '(', s2); s2 = re.sub(r'\s+\)', ')', s2)
        kept.append(s2); i += 1
    # Drop headings left with no text under them (their content was removed above).
    final = []
    for idx, b in enumerate(kept):
        if b.startswith('#'):
            nxt_b = kept[idx + 1] if idx + 1 < len(kept) else None
            lvl = len(re.match(r'#+', b).group())
            nxt_lvl = len(re.match(r'#+', nxt_b).group()) if nxt_b and nxt_b.startswith('#') else None
            if nxt_b is None or (nxt_lvl is not None and nxt_lvl <= lvl):
                removed.append(('empty_heading', b[:80])); continue
        final.append(b)
    return '\n\n'.join(final) + '\n', removed


# Removed text containing these is flagged for a human look (possible real medical content).
SAFETY_KEEP = re.compile(r'adverse reaction|side effects?|poison control|medwatch|overdose|emergency', re.I)
MEDICAL_FLAG = re.compile(r'(\d\s?(mg|mcg|ml|%)|\bdose|\bdosage|\bside effects?\b|\bcontraindicat)', re.I)
NAV_RULES = ('footer', '  in_section', 'section_dropped', 'note')


def _org_and_raw(src, cache_dir):
    """Read organization and raw file name from the source's metadata JSON, if present."""
    import json, pathlib
    m = pathlib.Path(cache_dir) / "metadata" / f"{src.stem}.json"
    try:
        d = json.loads(m.read_text(encoding="utf-8"))
        return (d.get("rag_metadata", {}).get("organization", ""),
                d.get("extraction", {}).get("raw_file_path", "") or "")
    except Exception:
        return "", ""


if __name__ == "__main__":
    import argparse, pathlib, sys, random, csv
    ap = argparse.ArgumentParser(description=f"clean_md.py {VERSION} - clean COPIES of markdown files; originals are never modified.")
    ap.add_argument("input", help="a .md file, or a folder of .md files (e.g. rag_cache/docling_md)")
    ap.add_argument("--out-dir", default="rag_cache/docling_md_clean", help="folder for cleaned copies and logs")
    ap.add_argument("--sample", type=int, default=0, help="clean N randomly chosen files from a folder")
    ap.add_argument("--seed", type=int, default=1, help="random seed, so a sample can be repeated")
    ap.add_argument("--cache-dir", default="rag_cache", help="used to look up organization / skip PDF sources")
    ap.add_argument("--include-pdf", action="store_true", help="also clean markdown that came from PDFs (skipped by default)")
    a = ap.parse_args()
    print(f"clean_md.py {VERSION}")

    inp = pathlib.Path(a.input)
    if inp.is_file():
        files = [inp]
    elif inp.is_dir():
        files = sorted(inp.glob("*.md"))
        if not a.include_pdf:
            kept = []
            for f in files:
                _, raw = _org_and_raw(f, a.cache_dir)
                if not raw.lower().endswith(".pdf"):
                    kept.append(f)
            print(f"{len(files) - len(kept)} PDF-derived file(s) skipped (use --include-pdf to clean them)")
            files = kept
        if a.sample:
            random.Random(a.seed).shuffle(files)
            files = sorted(files[:a.sample])
    else:
        sys.exit(f"Not found: {inp}")
    if not files:
        sys.exit("No markdown files to clean.")

    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in files:
        raw = src.read_text(encoding="utf-8")
        cleaned, removed = clean(raw)
        (out / src.name).write_text(cleaned, encoding="utf-8")
        log = [f"[{r}] {t.replace(chr(10), ' ')}" for r, t in removed]
        (out / f"{src.stem}.removed.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
        pct = 100 * (1 - len(cleaned) / max(len(raw), 1))
        flagged = [t for r, t in removed if not r.startswith(NAV_RULES) and MEDICAL_FLAG.search(t)]
        org, _ = _org_and_raw(src, a.cache_dir)
        review = []
        if pct > 50: review.append("MORE_THAN_50_PERCENT_REMOVED")
        if flagged: review.append("REMOVED_TEXT_HAS_DOSE_OR_NUMBERS")
        if any(r.startswith("WARNING") for r, _ in removed): review.append("SECTION_TOO_LARGE_KEPT")
        rows.append({"source": src.stem, "organization": org, "chars_before": len(raw),
                     "chars_after": len(cleaned), "percent_removed": round(pct, 1),
                     "blocks_removed": len(removed), "review": "; ".join(review)})
        print(f"{src.stem}: {len(raw)} -> {len(cleaned)} chars ({pct:.0f}% removed)"
              + (f"  <-- CHECK: {'; '.join(review)}" if review else ""))

    import datetime
    rep = out / "clean_report.csv"
    try:
        with open(rep, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    except OSError:                      # on Windows this usually means the file is open in Excel
        alt = out / f"clean_report_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
        with open(alt, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"\nNOTE: {rep.name} is locked (open in Excel?). Report saved as {alt.name} instead.")
        rep = alt
    print(f"\nCleaned copies : {out}")
    print(f"Per-file logs  : {out}\\<id>.removed.txt   (every removed block)")
    print(f"Summary report : {rep}")
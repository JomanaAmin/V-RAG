"""Re-assess grounding chunks with a free LLM judge (Gemini Free Tier or Local Ollama).

Usage:
  python judge_grounding.py --dry-run
  python judge_grounding.py                                      # Gemini free tier (default)
  python judge_grounding.py --provider ollama --model qwen3:14b  # Local GPU via Ollama
Resumable: finished queries are cached in judgments.jsonl and skipped on rerun.
"""
import argparse, json, os, random, re, time
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--provider", choices=["gemini", "ollama"], default="gemini")
ap.add_argument("--model", default=None, help="Defaults to gemini-3.8-flash (gemini) or qwen3:14b (ollama)")
ap.add_argument("--sleep", type=float, default=12.5, help="Seconds between Gemini free-tier calls (default 12.5s for ~5 RPM)")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--seed", type=int, default=13)
args = ap.parse_args()

if args.model is None:
    args.model = "gemini-3.8-flash" if args.provider == "gemini" else "qwen3:14b"

chunks = pd.read_csv("chunks.csv").set_index("chunk_id")["contextualized_text"].to_dict()
pq = pd.read_csv("per_query_by_model.csv")
tmpl = pd.read_csv("query_template.csv").set_index("qid")
MODELS = list(pq.columns[4:])

def split_ids(s):
    return [x.strip() for x in str(s).split(";") if x.strip() and str(s) != "nan"]

# ---------- 1. candidates per query ----------
rows = []
for _, r in pq.iterrows():
    qid = r["qid"]
    expected = split_ids(tmpl.loc[qid, "expected_chunk_ids"]) or split_ids(r["EXPECTED CHUNK ID"])
    retrieved = {}  # chunk_id -> list of "model#rank"
    for m in MODELS:
        for rank, cid in enumerate(re.findall(r"(ADRD-\d+::\d+)\(", str(r[m])), 1):
            retrieved.setdefault(cid, []).append(f"{m}#{rank}")
    cands = list(dict.fromkeys(expected + list(retrieved)))
    missing = [c for c in cands if c not in chunks]
    assert not missing, f"{qid}: chunk_ids missing from chunks.csv: {missing}"
    rows.append(dict(qid=qid, type=r["type"], query=r["query"], expected=expected,
                     retrieved_by=retrieved, candidates=cands))

# ---------- 2. prompt & strict JSON schema ----------
SYSTEM = """You are a careful relevance judge for a retrieval-grounded Q&A system about Alzheimer's disease and dementia care.
You will get one user query and several candidate passages (labelled P1, P2, ...). Decide which passages are suitable as GROUNDING for answering the query, i.e. a good answer could be written from that passage's content.

Rules:
- Judge only from the passage text. Ignore the order of the passages; it is random.
- The query may be in English or Egyptian Arabic; the passages are in English. Judge on meaning.
- Verdicts per passage:
  "answers"  = directly and substantially answers the query on its own
  "partial"  = contains relevant material that addresses only part of the query, or only supports an answer
  "irrelevant" = does not help answer the query, or is only topically adjacent
- primary_labels = the best passage(s) to ground an answer: every passage that directly answers the query, or that is needed together with others to cover distinct parts of it. Several are fine when they are genuinely equally good or complementary; do not pad. Empty if nothing is adequate (e.g. the query is out of scope), and then set no_grounding_available=true.
- secondary_labels = acceptable but weaker passages (partial or supporting). Never repeat a primary label here.
- Be strict: sharing keywords with the query is not enough. The passage must contain the actual information asked for.
- reasoning: 1-2 sentences explaining why the primary passage(s) beat the others (or why none are adequate)."""

def make_schema(labels):
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "label": {"type": "string", "enum": labels},
                        "verdict": {"type": "string", "enum": ["answers", "partial", "irrelevant"]},
                        "reason": {"type": "string"}
                    },
                    "required": ["label", "verdict", "reason"]
                }
            },
            "primary_labels": {"type": "array", "items": {"type": "string", "enum": labels}},
            "secondary_labels": {"type": "array", "items": {"type": "string", "enum": labels}},
            "no_grounding_available": {"type": "boolean"},
            "reasoning": {"type": "string"}
        },
        "required": ["verdicts", "primary_labels", "secondary_labels", "no_grounding_available", "reasoning"]
    }

def build_prompt(row):
    rng = random.Random(f"{args.seed}-{row['qid']}")
    order = row["candidates"][:]
    rng.shuffle(order)
    label_map = {f"P{i+1}": cid for i, cid in enumerate(order)}
    body = "\n\n".join(f"<passage label=\"{l}\">\n{chunks[c]}\n</passage>" for l, c in label_map.items())
    return f"<query>{row['query']}</query>\n\n{body}", label_map

if args.dry_run:
    for row in rows[:1]:
        p, lm = build_prompt(row)
        print(SYSTEM, "\n----\n", p[:1500], "\n...\n", lm)
    print(f"\n{len(rows)} queries; avg {sum(len(r['candidates']) for r in rows)/len(rows):.1f} candidates")
    raise SystemExit

# ---------- 3. call the judge ----------
if args.provider == "gemini":
    from google import genai
    from google.genai import types
    gemini_client = genai.Client(http_options=types.HttpOptions(timeout=120_000))  # reads GEMINI_API_KEY
else:
    from openai import OpenAI
    ollama_client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

def call_judge(prompt, labels):
    schema = make_schema(labels)
    if args.provider == "gemini":
        for attempt in range(8):
            try:
                resp = gemini_client.models.generate_content(
                    model=args.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM,
                        temperature=0,
                        response_mime_type="application/json",
                        response_json_schema=schema,
                    ),
                )
                return json.loads(resp.text)
            except Exception as e:
                msg = str(e)
                is_transient = any(
                    code in msg
                    for code in ("429", "500", "503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED")
                )
                if is_transient and attempt < 7:
                    wait = min(120, 10 * (2 ** attempt))
                    print(f"Transient error ({msg[:80]}...), retrying in {wait}s (attempt {attempt + 1}/7)...")
                    time.sleep(wait)
                else:
                    raise
    else:
        resp = ollama_client.chat.completions.create(
            model=args.model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "submit_judgment", "strict": True, "schema": schema},
            },
        )
        return json.loads(resp.choices[0].message.content)

cache = {}
if os.path.exists("judgments.jsonl"):
    for line in open("judgments.jsonl", encoding="utf-8"):
        d = json.loads(line)
        cache[d["qid"]] = d

with open("judgments.jsonl", "a", encoding="utf-8") as out:
    for row in rows:
        if row["qid"] in cache:
            continue
        prompt, label_map = build_prompt(row)
        j = call_judge(prompt, list(label_map))

        # Deduplicate while preserving order, then validate
        j["primary_labels"] = list(dict.fromkeys(j["primary_labels"]))
        j["secondary_labels"] = [l for l in dict.fromkeys(j["secondary_labels"]) if l not in j["primary_labels"]]
        bad = [l for l in j["primary_labels"] + j["secondary_labels"] if l not in label_map]
        assert not bad, f"{row['qid']}: invalid labels {bad}"

        d = dict(qid=row["qid"], label_map=label_map, judgment=j)
        out.write(json.dumps(d, ensure_ascii=False) + "\n")
        out.flush()
        cache[row["qid"]] = d
        print("done", row["qid"])

        if args.provider == "gemini" and args.sleep > 0:
            time.sleep(args.sleep)

# ---------- 4. results ----------
summary, detail = [], []
for row in rows:
  d = cache[row["qid"]]
  lm = d["label_map"]
  j = d["judgment"]
  verdict = {lm[v["label"]]: v for v in j["verdicts"] if v["label"] in lm}
  chosen = [lm[l] for l in j["primary_labels"]]
  secondary = [lm[l] for l in j["secondary_labels"]]
  answers = [c for c, v in verdict.items() if v["verdict"] == "answers"]
  exp = row["expected"]
  summary.append(
      dict(
          qid=row["qid"],
          type=row["type"],
          query=row["query"],
          expected_chunk_ids="; ".join(exp),
          primary_grounding_chunk_ids="; ".join(chosen),
          secondary_relevant_chunk_ids="; ".join(secondary),
          llm_fully_answers="; ".join(answers),
          n_candidates=len(row["candidates"]),
          expected_in_llm_grounding=bool(exp)
          and all(e in chosen for e in exp),
          any_expected_in_llm_grounding=any(e in chosen for e in exp),
          differs_from_expected=set(chosen) != set(exp),
          new_chunks_not_expected="; ".join(
              c for c in chosen if c not in exp
          ),
          no_grounding_available=j["no_grounding_available"],
          reasoning=j["reasoning"],
      )
  )
  for cid in row["candidates"]:
    v = verdict.get(cid, {})
    detail.append(
        dict(
            qid=row["qid"],
            query=row["query"],
            chunk_id=cid,
            is_expected=cid in exp,
            retrieved_by="; ".join(row["retrieved_by"].get(cid, [])),
            llm_verdict=v.get("verdict"),
            llm_role=(
                "primary"
                if cid in chosen
                else ("secondary" if cid in secondary else "none")
            ),
            reason=v.get("reason"),
        )
    )

with pd.ExcelWriter("grounding_assessment.xlsx") as xw:
  pd.DataFrame(summary).to_excel(xw, sheet_name="per_query", index=False)
  pd.DataFrame(detail).to_excel(xw, sheet_name="per_chunk", index=False)
print("wrote grounding_assessment.xlsx")
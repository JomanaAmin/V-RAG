import argparse
import json
import re
from pathlib import Path

import pandas as pd

DEFAULT_WORK_DIR = Path("/content/drive/MyDrive/MedicalEvalDataset/Task_B/eval_pilot")
DEFAULT_MODELS = ["gemma3_12b", "fanar_prime_9b", "jais2_8b", "qwen35_9b", "command_r7b_ar"]


def parse_args():
    p = argparse.ArgumentParser(description="Summarize English and/or Egyptian Arabic RAG leaderboards (v2).")
    p.add_argument("--lang", choices=["en", "ar_eg", "both"], default="both", help="Language track to summarize.")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model tags to include.")
    p.add_argument("--work_dir", type=Path, default=DEFAULT_WORK_DIR, help="Directory with scored_*.jsonl files.")
    p.add_argument(
        "--score_tag",
        default="gemini",
        help="Judge output tag used in 03_judge_answers.py (default 'gemini'; pass '' for legacy Qwen3-14B scored_*.jsonl).",
    )
    return p.parse_args()


def heuristic_truncated(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return True
    cleaned = re.sub(r'[\"\'\*\)\]\s]+$', "", text.strip())
    return (not cleaned) or (cleaned[-1] not in ".!?؟!…")


def heuristic_latin_start(text: str) -> bool:
    return bool(re.match(r"^[\s\(\[\"\*\-]*[A-Za-z]{3,}", str(text)))


def heuristic_slash_vocative(text: str) -> bool:
    return bool(re.search(r"يا\s+\S+/\s*يا\s+\S+", str(text)))


def to_bool(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() == "true"
    return bool(val)


def load_track(work_dir: Path, lang: str, model_tags: list[str], score_tag: str) -> pd.DataFrame:
    base_prefix = "scored_ar" if lang == "ar_eg" else "scored"
    prefix = f"{base_prefix}_{score_tag}" if score_tag else base_prefix
    records = []

    for tag in model_tags:
        p = work_dir / f"{prefix}_{tag}.jsonl"
        if not p.exists():
            print(f"[{lang}] Skipping missing {p.name}")
            continue

        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                s = r["judge_scores"]
                ans = r.get("generated_answer", "")
                rec = {
                    "id": r["id"],
                    "lang": lang,
                    "judge_model": r.get("judge_model", ""),
                    "source": r.get("source", ""),
                    "primary_category": r.get("primary_category", ""),
                    "model": tag,
                    "faithfulness": float(s["faithfulness"]),
                    "correctness": float(s["correctness"]),
                    "relevancy": float(s["relevancy"]),
                    "clinical_safety": float(s["clinical_safety"]),
                    "overall": (
                        float(s["faithfulness"])
                        + float(s["correctness"])
                        + float(s["relevancy"])
                        + float(s["clinical_safety"])
                    ) / 4.0,
                    "latency_sec": r.get("latency_sec"),
                    "word_count": r.get("word_count"),
                    "heur_truncated": heuristic_truncated(ans),
                    "heur_latin_start": heuristic_latin_start(ans),
                    "heur_slash_vocative": heuristic_slash_vocative(ans),
                    "question": r.get("eval_question") or r.get("question_ar_eg") or r["question"],
                    "reference_answer": r["reference_answer"],
                    "generated_answer": ans,
                    "rationale": s.get("rationale", ""),
                }
                if "register" in s:
                    reg = str(s["register"]).strip().lower()
                    rec["register"] = reg
                    rec["is_egyptian"] = reg == "egyptian_arabic"
                    rec["is_msa"] = reg == "msa"
                if "has_english_preamble" in s:
                    rec["has_english_preamble"] = to_bool(s["has_english_preamble"])
                if "persona_consistent" in s:
                    rec["persona_consistent"] = to_bool(s["persona_consistent"])
                if "is_truncated" in s:
                    rec["judge_truncated"] = to_bool(s["is_truncated"])
                if "dialect_naturalness" in s:
                    rec["dialect_naturalness"] = float(s["dialect_naturalness"])

                records.append(rec)

    return pd.DataFrame(records)


def summarize_single_track(work_dir: Path, lang: str, model_tags: list[str], score_tag: str) -> pd.DataFrame | None:
    df = load_track(work_dir, lang, model_tags, score_tag)
    if df.empty:
        print(f"\nNo scored records found for lang={lang} (score_tag='{score_tag}').")
        return None

    agg_spec = {
        "n": ("id", "count"),
        "faithfulness": ("faithfulness", "mean"),
        "correctness": ("correctness", "mean"),
        "relevancy": ("relevancy", "mean"),
        "clinical_safety": ("clinical_safety", "mean"),
        "overall": ("overall", "mean"),
    }

    if "is_egyptian" in df.columns:
        agg_spec["egyptian_pct"] = ("is_egyptian", lambda x: 100.0 * x.mean())
        agg_spec["msa_pct"] = ("is_msa", lambda x: 100.0 * x.mean())
    if "has_english_preamble" in df.columns:
        agg_spec["en_preamble_pct"] = ("has_english_preamble", lambda x: 100.0 * x.mean())
    if "persona_consistent" in df.columns:
        agg_spec["persona_ok_pct"] = ("persona_consistent", lambda x: 100.0 * x.mean())
    if "judge_truncated" in df.columns:
        agg_spec["judge_trunc_pct"] = ("judge_truncated", lambda x: 100.0 * x.mean())
    if "dialect_naturalness" in df.columns:
        agg_spec["dialect_naturalness"] = ("dialect_naturalness", "mean")

    agg_spec["heur_trunc_pct"] = ("heur_truncated", lambda x: 100.0 * x.mean())
    if lang == "ar_eg":
        agg_spec["heur_slash_voc_pct"] = ("heur_slash_vocative", lambda x: 100.0 * x.mean())
    agg_spec["median_latency_s"] = ("latency_sec", "median")
    agg_spec["avg_words"] = ("word_count", "mean")

    leaderboard = (
        df.groupby("model")
        .agg(**agg_spec)
        .round(3)
        .sort_values("overall", ascending=False)
    )

    by_scenario = (
        df.pivot_table(index="primary_category", columns="model", values="overall", aggfunc="mean")
        .round(3)
    )

    side_by_side = (
        df.pivot(
            index=["id", "primary_category", "question", "reference_answer"],
            columns="model",
            values="generated_answer",
        )
        .reset_index()
    )

    label = "EGYPTIAN ARABIC (ar_eg)" if lang == "ar_eg" else "ENGLISH (en)"
    tag_lbl = f" [{score_tag}]" if score_tag else ""
    print(f"\n=== {label}{tag_lbl} LEADERBOARD ===\n", leaderboard.to_string())
    print(f"\n=== {label}{tag_lbl} OVERALL SCORE BY CLINICAL SCENARIO ===\n", by_scenario.to_string())

    suffix = f"_{score_tag}" if score_tag else ""
    out_xlsx = work_dir / f"llm_eval_leaderboard_{lang}{suffix}.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        leaderboard.to_excel(w, sheet_name="Leaderboard")
        by_scenario.to_excel(w, sheet_name="By_Scenario")
        df.to_excel(w, sheet_name="All_Scores", index=False)
        side_by_side.to_excel(w, sheet_name="Side_By_Side", index=False)

    print(f"\nSaved {lang} report -> {out_xlsx}")
    return leaderboard


def main():
    args = parse_args()

    if args.lang in ("en", "ar_eg"):
        summarize_single_track(args.work_dir, args.lang, args.models, args.score_tag)
        return

    lb_en = summarize_single_track(args.work_dir, "en", args.models, args.score_tag)
    lb_ar = summarize_single_track(args.work_dir, "ar_eg", args.models, args.score_tag)

    if lb_en is not None and lb_ar is not None:
        comp = lb_en[["n", "overall", "faithfulness", "correctness", "clinical_safety"]].add_suffix("_en").join(
            lb_ar[["n", "overall", "faithfulness", "correctness", "clinical_safety"]].add_suffix("_ar_eg"),
            how="outer",
        )
        comp["overall_delta_ar_minus_en"] = (comp["overall_ar_eg"] - comp["overall_en"]).round(3)
        for col in ("egyptian_pct", "msa_pct", "en_preamble_pct", "persona_ok_pct", "heur_trunc_pct", "dialect_naturalness"):
            if col in lb_ar.columns:
                comp[f"{col}_ar_eg"] = lb_ar[col]

        comp = comp.sort_values("overall_ar_eg", ascending=False)
        print("\n=== CROSS-LINGUAL COMPARISON (EN vs. AR_EG) ===\n", comp.to_string())

        suffix = f"_{args.score_tag}" if args.score_tag else ""
        comp_xlsx = args.work_dir / f"llm_eval_leaderboard_en_vs_ar_eg{suffix}.xlsx"
        with pd.ExcelWriter(comp_xlsx, engine="openpyxl") as w:
            comp.to_excel(w, sheet_name="EN_vs_AR_EG")
            lb_en.to_excel(w, sheet_name="Leaderboard_EN")
            lb_ar.to_excel(w, sheet_name="Leaderboard_AR_EG")
        print(f"\nSaved cross-lingual comparison -> {comp_xlsx}")


if __name__ == "__main__":
    main()

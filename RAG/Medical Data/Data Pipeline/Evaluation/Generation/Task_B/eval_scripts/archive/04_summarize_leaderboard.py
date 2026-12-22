import argparse
import json
from pathlib import Path

import pandas as pd

DEFAULT_WORK_DIR = Path("/content/drive/MyDrive/MedicalEvalDataset/Task_B/eval_pilot")
DEFAULT_MODELS = ["gemma3_12b", "fanar_prime_9b", "jais2_8b", "qwen36_35b_a3b"]


def parse_args():
    p = argparse.ArgumentParser(description="Summarize English and/or Egyptian Arabic RAG leaderboards.")
    p.add_argument("--lang", choices=["en", "ar_eg", "both"], default="en", help="Language track to summarize.")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model tags to include.")
    p.add_argument("--work_dir", type=Path, default=DEFAULT_WORK_DIR, help="Directory with scored_*.jsonl files.")
    return p.parse_args()


def load_track(work_dir: Path, lang: str, model_tags: list[str]) -> pd.DataFrame:
    prefix = "scored_ar" if lang == "ar_eg" else "scored"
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
                rec = {
                    "id": r["id"],
                    "lang": lang,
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
                    "question": r.get("eval_question") or r.get("question_ar_eg") or r["question"],
                    "reference_answer": r["reference_answer"],
                    "generated_answer": r["generated_answer"],
                    "rationale": s.get("rationale", ""),
                }
                if "dialect_naturalness" in s:
                    rec["dialect_naturalness"] = float(s["dialect_naturalness"])
                records.append(rec)

    return pd.DataFrame(records)


def summarize_single_track(work_dir: Path, lang: str, model_tags: list[str]) -> pd.DataFrame | None:
    df = load_track(work_dir, lang, model_tags)
    if df.empty:
        print(f"\nNo scored records found for lang={lang}.")
        return None

    agg_spec = {
        "n": ("id", "count"),
        "faithfulness": ("faithfulness", "mean"),
        "correctness": ("correctness", "mean"),
        "relevancy": ("relevancy", "mean"),
        "clinical_safety": ("clinical_safety", "mean"),
        "overall": ("overall", "mean"),
    }
    if "dialect_naturalness" in df.columns:
        agg_spec["dialect_naturalness"] = ("dialect_naturalness", "mean")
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
    print(f"\n=== {label} PRELIMINARY LEADERBOARD ===\n", leaderboard.to_string())
    print(f"\n=== {label} OVERALL SCORE BY CLINICAL SCENARIO ===\n", by_scenario.to_string())

    out_xlsx = work_dir / f"llm_eval_leaderboard_{lang}.xlsx"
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
        summarize_single_track(args.work_dir, args.lang, args.models)
        return

    lb_en = summarize_single_track(args.work_dir, "en", args.models)
    lb_ar = summarize_single_track(args.work_dir, "ar_eg", args.models)

    if lb_en is not None and lb_ar is not None:
        comp = lb_en[["n", "overall", "faithfulness", "correctness", "clinical_safety"]].add_suffix("_en").join(
            lb_ar[["n", "overall", "faithfulness", "correctness", "clinical_safety"]].add_suffix("_ar_eg"),
            how="outer",
        )
        comp["overall_delta_ar_minus_en"] = (comp["overall_ar_eg"] - comp["overall_en"]).round(3)
        if "dialect_naturalness" in lb_ar.columns:
            comp["dialect_naturalness_ar_eg"] = lb_ar["dialect_naturalness"]

        comp = comp.sort_values("overall_ar_eg", ascending=False)
        print("\n=== CROSS-LINGUAL COMPARISON (EN vs. AR_EG) ===\n", comp.to_string())

        comp_xlsx = args.work_dir / "llm_eval_leaderboard_en_vs_ar_eg.xlsx"
        with pd.ExcelWriter(comp_xlsx, engine="openpyxl") as w:
            comp.to_excel(w, sheet_name="EN_vs_AR_EG")
            lb_en.to_excel(w, sheet_name="Leaderboard_EN")
            lb_ar.to_excel(w, sheet_name="Leaderboard_AR_EG")
        print(f"\nSaved cross-lingual comparison -> {comp_xlsx}")


if __name__ == "__main__":
    main()

import argparse
import gc
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)

DEFAULT_WORK_DIR = Path("/content/drive/MyDrive/MedicalEvalDataset/Task_B/eval_pilot")

SYSTEM_PROMPT_EN = (
    "You are a helpful, accurate clinical assistant for Alzheimer's disease, MCI, and dementia care. "
    "Answer the user's question using ONLY the provided medical context. "
    "Be clear, empathetic, and concise. If the context does not contain enough information to fully "
    "answer part of the question, state that clearly instead of guessing, and recommend consulting a clinician."
)

SYSTEM_PROMPT_AR_EG = (
    "You are a helpful, accurate clinical assistant for Alzheimer's disease, MCI, and dementia care. "
    "Answer the user's question using ONLY the provided English medical context. "
    "Respond in clear, natural, respectful Egyptian Arabic (العامية المصرية) appropriate for elderly patients "
    "and their caregivers. Keep medication names, dosages, and clinical red flags accurate (you may include "
    "the English drug name in parentheses if helpful). "
    "Strict formatting rules: "
    "(1) Start immediately with the Egyptian Arabic answer—do NOT translate the question into English and do NOT "
    "include English stage directions or parenthetical notes like '(Translation: ...)' or '(Addressing the caregiver...)'. "
    "(2) Do NOT use slash-vocatives (such as 'يا عمي/يا خالتي' or 'يا أستاذ/يا أستاذة') and keep a single, consistent "
    "respectful tone throughout the response. "
    "(3) Be empathetic and concise (aim for 120-180 words) so the full answer finishes cleanly without rambling. "
    "If the provided context does not contain enough information to answer part of the question, "
    "state that clearly in Egyptian Arabic instead of guessing, and recommend consulting a clinician."
)


def parse_args():
    p = argparse.ArgumentParser(description="Generate RAG answers for English or Egyptian Arabic pilot (v2).")
    p.add_argument("--lang", choices=["en", "ar_eg"], default="en", help="Evaluation language mode.")
    p.add_argument(
        "--model_tag",
        required=True,
        help="Short model tag (e.g., gemma3_12b, fanar_prime_9b, jais2_8b, qwen35_9b,command_r7b_ar).",
    )
    p.add_argument("--model_id", required=True, help="Hugging Face model repo ID.")
    p.add_argument("--work_dir", type=Path, default=DEFAULT_WORK_DIR, help="Directory containing pilot JSONL files.")
    p.add_argument("--in_file", type=str, default=None, help="Optional override for input JSONL filename.")
    p.add_argument("--max_rows", type=int, default=None, help="Optional limit on number of rows.")
    p.add_argument(
        "--max_new_tokens",
        type=int,
        default=None,
        help="Maximum new tokens to generate (defaults to 768 for ar_eg and 512 for en).",
    )
    return p.parse_args()


def get_question_text(row: dict, lang: str) -> str:
    if lang == "ar_eg":
        for key in ("question_ar_eg", "question_arz", "question"):
            if row.get(key):
                return row[key]
    return row["question"]


def load_model_and_tokenizer(model_id: str, model_tag: str, hf_token: str | None):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    mid_low = model_id.lower()
    tag_low = model_tag.lower()
    is_qwen36 = "qwen3.6" in mid_low or "qwen36" in tag_low
    is_qwen_vl = is_qwen36 or "qwen3.5" in mid_low or "qwen35" in tag_low

    tokenizer = None
    processor = None

    if is_qwen_vl:
        try:
            processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
            tokenizer = getattr(processor, "tokenizer", None)
        except Exception as e:
            print(f"AutoProcessor failed ({e}); falling back to AutoTokenizer...")

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)

    load_kwargs = {
        "quantization_config": bnb_config,
        "device_map": "auto",
        "token": hf_token,
    }
    if is_qwen36:
        load_kwargs["max_memory"] = {0: "21GiB", "cpu": "64GiB"}

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    except Exception as e:
        print(f"AutoModelForCausalLM failed ({e}); trying fallback model class...")
        if is_qwen_vl:
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        else:
            from transformers import Gemma3ForConditionalGeneration
            model = Gemma3ForConditionalGeneration.from_pretrained(model_id, **load_kwargs)

    model.eval()
    return model, tokenizer, processor, is_qwen36


def main():
    args = parse_args()
    work_dir = args.work_dir
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else (768 if args.lang == "ar_eg" else 512)

    default_in = "pilot_50_with_context_arz.jsonl" if args.lang == "ar_eg" else "pilot_50_with_context.jsonl"
    in_path = work_dir / (args.in_file or default_in)
    out_prefix = "preds_ar" if args.lang == "ar_eg" else "preds"
    out_path = work_dir / f"{out_prefix}_{args.model_tag}.jsonl"

    if not in_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {in_path}")

    system_prompt = SYSTEM_PROMPT_AR_EG if args.lang == "ar_eg" else SYSTEM_PROMPT_EN
    hf_token = os.environ.get("HF_TOKEN")

    print("=== Generation Config (v2) ===")
    print(f"Language       : {args.lang}")
    print(f"Model          : {args.model_tag} ({args.model_id})")
    print(f"Max New Tokens : {max_new_tokens}")
    print(f"Input          : {in_path}")
    print(f"Output         : {out_path}")

    model, tokenizer, processor, is_qwen36 = load_model_and_tokenizer(args.model_id, args.model_tag, hf_token)

    done_ids = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["id"])

    with in_path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    if args.max_rows is not None:
        rows = rows[: args.max_rows]

    max_ctx_chars = 7500 if ("fanar" in args.model_tag.lower() or is_qwen36) else 14000
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    template_runner = processor if processor is not None else tokenizer

    remaining = sum(1 for r in rows if r["id"] not in done_ids)
    print(f"Generating for {args.model_tag} [{args.lang}] ({remaining} remaining of {len(rows)})...")

    with out_path.open("a", encoding="utf-8") as out:
        for i, r in enumerate(rows, 1):
            if r["id"] in done_ids:
                continue

            question_text = get_question_text(r, args.lang)
            ctx_block = "\n\n".join(
                f"[Context {j}] {c['text']}" for j, c in enumerate(r["retrieved_contexts"], 1)
            )[:max_ctx_chars]
            user_msg = f"Medical Context:\n{ctx_block}\n\nQuestion:\n{question_text}"
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ]

            tpl_kwargs = {"tokenize": False, "add_generation_prompt": True}
            if "qwen" in args.model_tag.lower() or "qwen" in args.model_id.lower():
                tpl_kwargs["enable_thinking"] = False

            try:
                prompt_text = template_runner.apply_chat_template(messages, **tpl_kwargs)
            except Exception:
                fallback = [{"role": "user", "content": f"{system_prompt}\n\n{user_msg}"}]
                prompt_text = template_runner.apply_chat_template(
                    fallback, tokenize=False, add_generation_prompt=True
                )

            if processor is not None:
                inputs = processor(text=[prompt_text], return_tensors="pt")
            else:
                inputs = tokenizer(prompt_text, return_tensors="pt")

            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            inputs.pop("token_type_ids", None)
            inputs.pop("mm_token_type_ids", None)  # <-- add this line
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            if "fanar" in args.model_tag.lower() and prompt_tokens > 4096:
                print(f"  [WARN] {r['id']} prompt_tokens={prompt_tokens} exceeds Fanar 4096 context window")

            t0 = time.perf_counter()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.2,
                    top_p=0.9,
                    pad_token_id=pad_id,
                )
            latency = round(time.perf_counter() - t0, 2)
            gen_ids = outputs[0][prompt_tokens:]
            raw_answer = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            answer = re.sub(r"<think>.*?</think>\s*", "", raw_answer, flags=re.DOTALL).strip()

            record = {
                **r,
                "eval_lang": args.lang,
                "eval_question": question_text,
                "model": args.model_tag,
                "model_id": args.model_id,
                "generated_answer": answer,
                "prompt_tokens": prompt_tokens,
                "max_new_tokens": max_new_tokens,
                "latency_sec": latency,
                "word_count": len(answer.split()),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{args.model_tag} | {args.lang}] {i}/{len(rows)} {r['id']} "
                f"({latency}s, {len(answer.split())} words, {prompt_tokens} tok)"
            )

    del model, tokenizer
    if processor is not None:
        del processor
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Done: {out_path}")


if __name__ == "__main__":
    main()

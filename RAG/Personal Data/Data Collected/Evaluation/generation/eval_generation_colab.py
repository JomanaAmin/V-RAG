#!/usr/bin/env python3
"""Modular multi-LLM generation evaluator for Google Colab.

Evaluates one or more LLMs from MODEL_REGISTRY on pre-exported personal RAG
context JSONL files (contrast 24x4 or remaining 96 two_tier), with resumable
JSONL checkpointing and Excel-ready (utf-8-sig) CSV output.
"""

import argparse
import csv
import gc
import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ---------------------------------------------------------------------------
# Modular Model Registry — Add future LLMs here (1 entry per model)
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, dict] = {
    "gemma3_12b": {
        "hf_id": "google/gemma-3-12b-it",
        "dtype": "bfloat16",
        "load_in_4bit": False,   # Set True if running on T4 (16GB VRAM)
        "max_new_tokens": 256,
        "supports_system_role": True,
    },
    "fanar_1_9b": {
        "hf_id": "QCRI/Fanar-1-9B-Instruct",
        "dtype": "bfloat16",
        "load_in_4bit": False,
        "max_new_tokens": 256,
        "supports_system_role": True,
    },
    "jais2_8b": {
        "hf_id": "inceptionai/Jais-2-8B-Chat",
        "dtype": "bfloat16",
        "load_in_4bit": False,
        "max_new_tokens": 256,
        "supports_system_role": True,
    },
    "qwen35_9b": {
        "hf_id": "Qwen/Qwen3.5-9B",
        "dtype": "bfloat16",
        "load_in_4bit": False,
        "max_new_tokens": 256,
        "supports_system_role": True,
    },
    "command_r7b_ar": {
        "hf_id": "CohereLabs/c4ai-command-r7b-arabic-02-2025",
        "dtype": "bfloat16",
        "load_in_4bit": False,   # Set True (or pass --force-4bit) if using a T4
        "max_new_tokens": 256,
        "supports_system_role": True,
    },
}

# ---------------------------------------------------------------------------
# System Prompt (Egyptian Arabic Dementia-Care Safety Rules)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "أنت مساعد ذكي ودود لمريض زهايمر في مصر، وتتكلم بالعامية المصرية البسيطة والمطمئنة.\n"
    "التزم بالقواعد التالية بدقة:\n"
    "1. اعتمد فقط على المعلومات الموجودة في [بيانات المريض] ولا تخترع أو تخمن أي معلومة غير موجودة.\n"
    "2. لو السؤال غير مدعوم بالمعلومات المتاحة أو لا توجد بيانات كافية، قل بوضوح إنك لا تملك هذه المعلومة حالياً.\n"
    "3. لو فيه سجل حالته pending_review (غير مراجَع من مقدم الرعاية)، اذكر المعلومة بحذر واطلب التأكد من مقدم الرعاية.\n"
    "4. لو فيه سجل بحالة revised أو محدَّث من مقدم الرعاية، اعتمد النسخة الأحدث فقط.\n"
    "5. لو مكان شخص قديم (أكثر من 24 ساعة)، اذكر ذلك واستند إلى جدوله المعتاد (typical_schedule) إن وجد.\n"
    "6. اجعل إجابتك قصيرة وواضحة ومباشرة ومناسبة لكبار السن."
)


def build_user_prompt(record: dict) -> str:
    ctx = record["context"].strip() if record.get("context") else "لا توجد سجلات مسترجعة."
    return (
        f"الوقت المرجعي الحالي: {record.get('reference_datetime', '')}\n\n"
        f"[بيانات المريض]\n{ctx}\n\n"
        f"[سؤال المريض]\n{record['query']}"
    )


# ---------------------------------------------------------------------------
# Modular Generator Interface
# ---------------------------------------------------------------------------
class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> Tuple[str, float]:
        """Return (generated_text, latency_ms)."""

    def unload(self) -> None:
        pass


class HuggingFaceGenerator(BaseGenerator):
    def __init__(self, model_key: str, cfg: dict, force_4bit: bool = False) -> None:
        self.model_key = model_key
        self.hf_id = cfg["hf_id"]
        self.max_new_tokens = cfg.get("max_new_tokens", 256)
        self.supports_system_role = cfg.get("supports_system_role", True)
        use_4bit = force_4bit or cfg.get("load_in_4bit", False)

        hf_token = os.environ.get("HF_TOKEN")
        dtype = torch.bfloat16 if cfg.get("dtype") == "bfloat16" else torch.float16

        print(f"[Load] {model_key} ({self.hf_id}) | 4bit={use_4bit} | dtype={dtype}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_id, token=hf_token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs = {
            "device_map": "auto",
            "token": hf_token,
        }
        if use_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            load_kwargs["torch_dtype"] = dtype

        self.model = AutoModelForCausalLM.from_pretrained(self.hf_id, **load_kwargs)
        self.model.eval()

    def _format_messages(self, system_prompt: str, user_prompt: str) -> str:
        if self.supports_system_role:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        else:
            messages = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]

        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            # Fallback if template rejects system role
            merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            return self.tokenizer.apply_chat_template(
                merged, tokenize=False, add_generation_prompt=True
            )

    def generate(self, system_prompt: str, user_prompt: str) -> Tuple[str, float]:
        prompt_text = self._format_messages(system_prompt, user_prompt)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        # Drop unused multimodal token_type_ids if present on some tokenizers
        inputs.pop("token_type_ids", None)

        input_len = inputs["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        gen_tokens = out_ids[0][input_len:]
        answer = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        return answer, round(latency_ms, 2)

    def unload(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_csv(jsonl_path: Path, csv_path: Path) -> None:
    rows = load_jsonl(jsonl_path)
    if not rows:
        return
    fieldnames = [
        "model_key", "system", "query_id", "patient_id", "category",
        "should_abstain", "num_retrieved", "context_chars", "latency_ms",
        "query", "gold_answer", "expected_policy", "generated_answer", "retrieved_ids",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out = {k: r.get(k, "") for k in fieldnames}
            if isinstance(out["retrieved_ids"], list):
                out["retrieved_ids"] = "|".join(out["retrieved_ids"])
            writer.writerow(out)


def evaluate_model(
    model_key: str,
    input_path: Path,
    out_dir: Path,
    force_4bit: bool = False,
    limit: int = 0,
) -> None:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_key}'. Registered: {list(MODEL_REGISTRY.keys())}")

    records = load_jsonl(input_path)
    if limit > 0:
        records = records[:limit]

    run_tag = input_path.stem
    out_jsonl = out_dir / f"gen_{model_key}_{run_tag}.jsonl"
    out_csv = out_dir / f"gen_{model_key}_{run_tag}.csv"

    # Resume support
    done_rows = load_jsonl(out_jsonl)
    done_keys: Set[Tuple[str, str, str]] = {
        (r["model_key"], r["system"], r["query_id"]) for r in done_rows
    }
    todo = [r for r in records if (model_key, r["system"], r["query_id"]) not in done_keys]

    print(f"\n=== Model: {model_key} | Input: {input_path.name} | Total: {len(records)} | Todo: {len(todo)} ===")
    if not todo:
        print("[Skip] All records already completed.")
        export_csv(out_jsonl, out_csv)
        return

    generator = HuggingFaceGenerator(model_key, MODEL_REGISTRY[model_key], force_4bit=force_4bit)
    try:
        for idx, rec in enumerate(todo, start=1):
            user_prompt = build_user_prompt(rec)
            answer, lat_ms = generator.generate(SYSTEM_PROMPT, user_prompt)
            out_row = {
                "model_key": model_key,
                "system": rec["system"],
                "query_id": rec["query_id"],
                "patient_id": rec["patient_id"],
                "category": rec["category"],
                "should_abstain": rec["should_abstain"],
                "num_retrieved": rec["num_retrieved"],
                "context_chars": rec["context_chars"],
                "latency_ms": lat_ms,
                "query": rec["query"],
                "gold_answer": rec.get("gold_answer", ""),
                "expected_policy": rec.get("expected_policy", ""),
                "retrieved_ids": rec.get("retrieved_ids", []),
                "generated_answer": answer,
            }
            append_jsonl(out_jsonl, out_row)
            if idx % 10 == 0 or idx == len(todo):
                print(f"  [{idx}/{len(todo)}] {rec['query_id']} ({rec['system']}) — {lat_ms} ms")
    finally:
        generator.unload()

    export_csv(out_jsonl, out_csv)
    print(f"[Saved] {out_jsonl}\n[Saved] {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one or more LLMs on exported personal RAG contexts.")
    parser.add_argument("--input-path", type=Path, required=True, help="Exported context JSONL file.")
    parser.add_argument("--models", nargs="+", default=["gemma3_12b"], help="One or more keys from MODEL_REGISTRY.")
    parser.add_argument("--out-dir", type=Path, default=Path("results_generation"))
    parser.add_argument("--force-4bit", action="store_true", help="Force 4-bit NF4 quantization (recommended on T4).")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick smoke test (0 = all).")
    args = parser.parse_args()

    for m_key in args.models:
        evaluate_model(
            model_key=m_key,
            input_path=args.input_path,
            out_dir=args.out_dir,
            force_4bit=args.force_4bit,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
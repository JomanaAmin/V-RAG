import argparse
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Tuple

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from medical_retriever import EMBED_MODEL, MedicalRetriever
from personal_query_router import RetrievalPlan, RuleBasedQueryRouter, normalize_arabic

# --- Defaults (anchored to __file__) ---
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SQLITE_PATH = BASE_DIR / "stores" / "personal_tier1.db"
DEFAULT_TIER2_PATH = BASE_DIR / "stores" / "qdrant_tier2"
DEFAULT_TIER2_COLLECTION = "personal_tier2_memories"
DEFAULT_MEDICAL_PATH = BASE_DIR / "stores" / "qdrant_medical"
DEFAULT_MEDICAL_COLLECTION = "medical_corpus"

RouteType = Literal["personal", "medical", "hybrid"]

# Medical intent keywords (Egyptian Arabic + English) for top-level routing
_MEDICAL_CUES = [
    "اعراض", "علاج", "الزهايمر", "خرف", "الذاكره", "اثار جانبيه", "اعراض جانبيه",
    "تفاعل", "تعارض", "مسكن", "ينفع اخد", "ممكن اخد", "هل يسبب", "خطر",
    "نصائح", "رعايه", "تدهور", "مراحل", "وقايه", "تمارين للذاكره",
    "alzheimer", "dementia", "symptom", "treatment", "side effect", "interaction",
    "medication safety", "memory loss", "caregiver", "cognitive",
]

SYSTEM_PROMPT = """أنت مساعد ذكي ودود وداعم لكبار السن ومقدمي الرعاية في مصر (V-RAG).
اتبع القواعد التالية بدقة:
1. اعتمد فقط على السياق المرفق (البيانات الشخصية و/أو المعلومات الطبية). لا تخترع أي معلومة غير موجودة.
2. إذا لم تتوفر معلومة كافية في السياق، اعتذر بلطف وقل بوضوح إن المعلومة غير متوفرة حالياً، واقترح مراجعة مقدم الرعاية أو الطبيب.
3. سياسات أمان الذاكرة:
   - إذا كانت حالة السجل `pending_review` (من محادثة المريض ولم يراجعها مقدم الرعاية بعد)، اذكر المعلومة بحذر ووضح أنها في انتظار تأكيد مقدم الرعاية.
   - إذا كانت حالة السجل `revised`، اعتمد التعديل الأخير لمقدم الرعاية كحقيقة نهائية.
   - إذا كان تحديث مكان شخص (`whereabouts_updated_at`) أقدم من 24 ساعة مقارنة بالوقت الحالي، لا تجزم بمكانه الآن؛ اذكر أنه آخر مكان مسجّل واسترشد بجدوله المعتاد (`typical_schedule`).
4. في الأسئلة الطبية أو الهجينة: قدّم معلومات واضحة ومبسطة، ولا تغيّر جرعات الأدوية أبداً، وذكّر بمراجعة الطبيب المعالج عند الحاجة.
5. أجب بنفس لغة المستخدم (عامية مصرية دافئة وهادئة إذا سأل بالعربي، أو إنجليزية واضحة إذا سأل بالإنجليزي)."""


def classify_route(
    query: str,
    personal_plan: RetrievalPlan,
) -> RouteType:
    """Classify query into personal, medical, or hybrid."""
    q_norm = normalize_arabic(query)
    has_personal = bool(personal_plan.targets)
    has_medical = any(cue in q_norm for cue in _MEDICAL_CUES)

    if has_personal and has_medical:
        return "hybrid"
    if has_medical and not has_personal:
        return "medical"
    return "personal"


def _med_keyword_matches(row_text: str, keywords: List[str]) -> bool:
    generic = {"دواء", "ادويه", "جرعه", "حبايه", "كبسوله", "قرص"}
    specific = [k for k in keywords if k not in generic]
    if not specific:
        return False
    for kw in specific:
        stem = kw[:-1] if kw.endswith("ي") and len(kw) > 3 else kw
        if kw in row_text or stem in row_text:
            return True
    return False


class RAGOrchestrator:
    """Unified V-RAG orchestrator connecting Personal Two-Tier + Medical Qdrant + LLM."""

    def __init__(
        self,
        sqlite_path: Path = DEFAULT_SQLITE_PATH,
        tier2_qdrant_path: Path = DEFAULT_TIER2_PATH,
        tier2_collection: str = DEFAULT_TIER2_COLLECTION,
        medical_qdrant_path: Optional[Path] = DEFAULT_MEDICAL_PATH,
        medical_collection: str = DEFAULT_MEDICAL_COLLECTION,
        embed_model_name: str = EMBED_MODEL,
        llm_fn: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        self.sqlite_conn = sqlite3.connect(str(sqlite_path), check_same_thread=False)
        self.sqlite_conn.row_factory = sqlite3.Row
        self.personal_router = RuleBasedQueryRouter(sqlite_path=sqlite_path)

        # Load BAAI/bge-m3 once and share it across Personal Tier 2 and Medical Qdrant
        self.embed_model = SentenceTransformer(embed_model_name)
        self.tier2_client = QdrantClient(path=str(tier2_qdrant_path))
        self.tier2_collection = tier2_collection

        self.medical_retriever: Optional[MedicalRetriever] = None
        if medical_qdrant_path and Path(medical_qdrant_path).exists():
            self.medical_retriever = MedicalRetriever(
                qdrant_path=Path(medical_qdrant_path),
                collection_name=medical_collection,
                embed_model=self.embed_model,
            )

        self.llm_fn = llm_fn

    def _retrieve_personal(
        self,
        plan: RetrievalPlan,
        tier2_top_k: int = 2,
    ) -> Tuple[List[str], List[dict], bool]:
        cur = self.sqlite_conn.cursor()
        pid = plan.patient_id
        ids: List[str] = []
        records: List[dict] = []
        caregiver_alert = False

        def add_record(rid: str, payload: dict) -> None:
            nonlocal caregiver_alert
            if rid not in ids:
                ids.append(rid)
                records.append({"record_id": rid, "data": payload})
                if payload.get("caregiver_alert") in (True, 1, "yes"):
                    caregiver_alert = True

        # Tier 2: Episodic memories in Qdrant
        if plan.use_tier2 and plan.tier2_query:
            q_vec = self.embed_model.encode(plan.tier2_query, normalize_embeddings=True).tolist()
            pid_filter = models.Filter(
                must=[models.FieldCondition(key="patient_id", match=models.MatchValue(value=pid))]
            )
            hits = self.tier2_client.query_points(
                collection_name=self.tier2_collection,
                query=q_vec,
                query_filter=pid_filter,
                limit=tier2_top_k,
                with_payload=True,
            ).points
            for pt in hits:
                add_record(pt.payload["memory_id"], pt.payload)

        # Tier 1: Profile blocks
        for btype in ("medical_baseline", "care_safety", "preferences"):
            if btype in plan.targets:
                row = cur.execute(
                    "SELECT record_id, content_json FROM profile_blocks WHERE patient_id = ? AND block_type = ?",
                    (pid, btype),
                ).fetchone()
                if row:
                    add_record(row["record_id"], json.loads(row["content_json"]))

        # Tier 1: People
        if "people" in plan.targets:
            if plan.person_ids:
                ph = ",".join("?" for _ in plan.person_ids)
                rows = cur.execute(
                    f"SELECT * FROM people WHERE patient_id = ? AND person_id IN ({ph})",
                    [pid, *plan.person_ids],
                ).fetchall()
            else:
                rows = cur.execute("SELECT * FROM people WHERE patient_id = ?", (pid,)).fetchall()
            for r in rows:
                add_record(r["person_id"], dict(r))

        # Tier 1: Item locations
        if "item_locations" in plan.targets:
            if plan.item_ids:
                ph = ",".join("?" for _ in plan.item_ids)
                rows = cur.execute(
                    f"SELECT * FROM item_locations WHERE patient_id = ? AND item_id IN ({ph})",
                    [pid, *plan.item_ids],
                ).fetchall()
            else:
                rows = cur.execute("SELECT * FROM item_locations WHERE patient_id = ?", (pid,)).fetchall()
            for r in rows:
                add_record(r["item_id"], dict(r))

        # Tier 1: Medications
        if "medications" in plan.targets:
            all_meds = [
                dict(r)
                for r in cur.execute("SELECT * FROM medications WHERE patient_id = ?", (pid,)).fetchall()
            ]
            matched = [
                m for m in all_meds
                if _med_keyword_matches(normalize_arabic(f"{m['name']} {m['purpose']}"), plan.med_keywords)
            ]
            if matched and plan.med_period:
                selected = [m for m in matched if m["period"] == plan.med_period] or matched
            elif matched:
                selected = matched
            elif plan.med_period:
                selected = [m for m in all_meds if m["period"] == plan.med_period] or all_meds
            else:
                selected = all_meds
            for m in selected:
                add_record(m["med_id"], m)

        # Tier 1: Daily logs
        if "daily_logs" in plan.targets:
            sql = "SELECT * FROM daily_logs WHERE patient_id = ?"
            params: List[str] = [pid]
            if plan.log_date:
                sql += " AND date = ?"
                params.append(plan.log_date)

            selected = [dict(r) for r in cur.execute(sql, params).fetchall()]
            if plan.log_category:
                by_cat = [r for r in selected if r["category"] == plan.log_category]
                if by_cat:
                    selected = by_cat
            if plan.log_period:
                by_per = [r for r in selected if r["period"] == plan.log_period]
                if by_per:
                    selected = by_per
            if plan.person_ids and selected:
                ph = ",".join("?" for _ in plan.person_ids)
                p_rows = cur.execute(
                    f"SELECT name FROM people WHERE person_id IN ({ph})",
                    plan.person_ids,
                ).fetchall()
                first_tokens = [normalize_arabic(pr["name"]).split()[0] for pr in p_rows if pr["name"]]
                by_person = [
                    r for r in selected
                    if any(
                        tok in normalize_arabic(f"{r['event_name']} {r['description']} {r['entities_json']}")
                        for tok in first_tokens
                    )
                ]
                if by_person:
                    selected = by_person
            for r in selected:
                add_record(r["event_id"], r)

        return ids, records, caregiver_alert

    def _build_user_prompt(
        self,
        query: str,
        reference_datetime: str,
        personal_records: List[dict],
        medical_hits: List[dict],
    ) -> str:
        sections: List[str] = [f"الوقت الحالي المرجعي: {reference_datetime}"]

        if personal_records:
            personal_blob = "\n".join(
                f"- [{r['record_id']}] {json.dumps(r['data'], ensure_ascii=False)}"
                for r in personal_records
            )
            sections.append(f"### السياق الشخصي للمريض:\n{personal_blob}")

        if medical_hits:
            med_blob = "\n".join(
                f"- [{h['chunk_id']} | {h['source']}] {h['text']}"
                for h in medical_hits
            )
            sections.append(f"### المراجع الطبية الموثوقة:\n{med_blob}")

        if not personal_records and not medical_hits:
            sections.append("### السياق:\nلا توجد سجلات مطابقة في قاعدة البيانات.")

        sections.append(f"### سؤال المستخدم:\n{query}")
        return "\n\n".join(sections)

    def run(
        self,
        patient_id: str,
        query: str,
        reference_datetime: Optional[str] = None,
        medical_mode: Literal["auto", "dense", "hybrid", "sparse"] = "auto",
        medical_top_k: int = 5,
        tier2_top_k: int = 2,
        force_route: Optional[RouteType] = None,
    ) -> dict:
        """End-to-end orchestration: route -> retrieve -> build prompt -> generate."""
        t0 = time.perf_counter()
        ref_dt = reference_datetime or datetime.now().isoformat(timespec="seconds")

        personal_plan = self.personal_router.route(patient_id, query, ref_dt)
        route: RouteType = force_route or classify_route(query, personal_plan)

        personal_ids: List[str] = []
        personal_records: List[dict] = []
        caregiver_alert = False
        medical_hits: List[dict] = []

        if route in ("personal", "hybrid"):
            personal_ids, personal_records, caregiver_alert = self._retrieve_personal(
                personal_plan, tier2_top_k=tier2_top_k
            )

        if route in ("medical", "hybrid") and self.medical_retriever is not None:
            medical_hits = self.medical_retriever.retrieve(
                query=query,
                top_k=medical_top_k,
                mode=medical_mode,
            )

        user_prompt = self._build_user_prompt(query, ref_dt, personal_records, medical_hits)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        t_gen = time.perf_counter()
        answer: Optional[str] = None
        if self.llm_fn is not None:
            answer = self.llm_fn(SYSTEM_PROMPT, user_prompt)
        gen_ms = (time.perf_counter() - t_gen) * 1000.0

        return {
            "patient_id": patient_id,
            "query": query,
            "route": route,
            "answer": answer,
            "caregiver_alert": caregiver_alert,
            "personal_record_ids": personal_ids,
            "medical_sources": [
                {"chunk_id": h["chunk_id"], "source": h["source"], "score": h["score"]}
                for h in medical_hits
            ],
            "prompt_preview": user_prompt,
            "latency_ms": {
                "retrieval": round(retrieval_ms, 2),
                "generation": round(gen_ms, 2),
            },
        }

    def close(self) -> None:
        self.sqlite_conn.close()
        self.tier2_client.close()
        if self.medical_retriever is not None:
            self.medical_retriever.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test RAGOrchestrator (retrieval-only dry run).")
    parser.add_argument("--patient-id", type=str, default="P001")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--ref-dt", type=str, default="2026-12-13T12:30:00")
    parser.add_argument("--medical-mode", choices=["auto", "dense", "hybrid", "sparse"], default="auto")
    args = parser.parse_args()

    orch = RAGOrchestrator()
    res = orch.run(
        patient_id=args.patient_id,
        query=args.query,
        reference_datetime=args.ref_dt,
        medical_mode=args.medical_mode,
    )
    orch.close()

    print(f"\n[RAGOrchestrator] route={res['route']} | alert={res['caregiver_alert']} | retrieval={res['latency_ms']['retrieval']}ms")
    print("  Personal IDs   :", res["personal_record_ids"])
    print("  Medical sources:", res["medical_sources"])
    print("\n--- Prompt sent to LLM ---")
    print(res["prompt_preview"][:1200])


if __name__ == "__main__":
    main()
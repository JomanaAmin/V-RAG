#!/usr/bin/env python3
"""Top-level query router classifying queries into: personal, medical, or hybrid.

Reuses RuleBasedQueryRouter from personal_query_router.py for the personal tier1/tier2
retrieval plan so the app backend stays modular and consistent with eval runs.
"""

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional

from personal_query_router import (
    SQLITE_PATH,
    RetrievalPlan,
    RuleBasedQueryRouter,
    normalize_arabic,
)

RouteLabel = Literal["personal", "medical", "hybrid"]


@dataclass
class UnifiedRouteResult:
    patient_id: str
    query: str
    route: RouteLabel
    reasons: List[str] = field(default_factory=list)
    personal_plan: Optional[RetrievalPlan] = None
    medical_query: Optional[str] = None

    def to_dict(self) -> Dict:
        data = asdict(self)
        return data


class UnifiedQueryRouter:
    """Classifies Egyptian Arabic & English queries into personal, medical, or hybrid."""

    # General clinical / ADRD knowledge cues (Arabic normalized + English)
    GENERAL_MEDICAL_CUES = [
        # Symptoms, diagnosis, disease mechanics
        "اعراض", "اسباب", "علاج", "الوقايه", "مراحل", "الفرق بين", "يعني ايه",
        "ايه هو", "ايه هي", "مرض الزهايمر", "الخرف", "الذاكره", "النسيان",
        "تدهور", "سلسله", "رعشه", "التهابات", "عدوي", "الضغط العالي",
        "انخفاض الضغط", "انخفاض السكر", "ارتفاع السكر", "السكري", "الكوليسترول",
        "هذيان", "اكتئاب", "قلق شديد", "توهم", "تشوش", "ارق",
        # Medication pharmacology & safety (general)
        "اعراض جانبيه", "اثار جانبيه", "تفاعل", "تفاعلات", "تعارض", "بيتعارض",
        "ينفع اخد", "ممكن اخد", "آمن", "امن", "خطر", "مضاعفه الجرعه", "لو نسيت",
        "نسيت جرعه", "نسيان الجرعه", "جرعه زايده", "قبل الاكل ولا بعد",
        "مسكن", "مضاد حيوي", "فيتامين", "مكمل", "بنسلين", "اسبرين",
        # Caregiving / clinical management
        "اتعامل ازاي", "اعمل ايه لو", "ازاي اتعامل", "امتي اروح للدكتور",
        "امتي اروح المستشفي", "طوارئ طبيه", "صيام", "تغذيه", "رياضه",
        # English clinical terms
        "alzheimer", "dementia", "mci", "side effect", "interaction",
        "dosage", "missed dose", "double dose", "symptom", "treatment",
        "diagnosis", "stage", "what is", "how to manage", "can i take",
        "safe to take", "antibiotic", "painkiller", "donepezil", "memantine",
        "rivastigmine", "lisinopril", "metformin", "amlodipine", "atorvastatin",
    ]

    # First-person / patient-anchored cues that pull a medical query into HYBRID
    PERSONAL_MEDICAL_ANCHORS = [
        "ادويتي", "دوايا", "ادويه الصبح", "ادويه بالليل", "جرعتي", "حبوب",
        "حساسيتي", "عندي حساسيه", "تشخيصي", "حالتي", "صحتي", "ضغطي", "سكري",
        "دوا بتاعي", "الدوا بتاعي", "مع ادويتي", "مع دوا", "يناسبني", "مناسب ليا",
        "بالنسبه ليا", "في حالتي", "مع سني", "تناسب حالتي", "الوالده", "الوالد",
        "ماما", "بابا", "تيتا", "جدو", "my meds", "my medication", "my allergy",
        "my diagnosis", "for me", "with my",
    ]

    # Strong safety-bridge cues: even without explicit "my", these benefit from
    # checking the patient's active meds & allergies in SQLite.
    INTERACTION_OR_SAFETY_CUES = [
        "تفاعل", "تعارض", "بيتعارض", "ينفع اخد", "ممكن اخد", "مسكن",
        "مضاد حيوي", "صيام", "مضاعفه الجرعه", "لو نسيت جرعه", "نسيت الجرعه",
        "interaction", "can i take", "safe to take", "missed dose", "double dose",
        "antibiotic", "painkiller", "fasting",
    ]

    def __init__(self, sqlite_path: Path = SQLITE_PATH) -> None:
        self.personal_router = RuleBasedQueryRouter(sqlite_path=sqlite_path)

    def _find_hits(self, q_norm: str, cues: List[str]) -> List[str]:
        return [cue for cue in cues if cue in q_norm]

    def route(
        self,
        patient_id: str,
        query: str,
        reference_datetime: str = "2026-12-13T12:30:00",
    ) -> UnifiedRouteResult:
        q_norm = normalize_arabic(query)
        reasons: List[str] = []

        # 1. Run personal router first
        personal_plan = self.personal_router.route(
            patient_id=patient_id,
            query=query,
            reference_datetime=reference_datetime,
        )
        has_personal_targets = bool(personal_plan.targets)

        # 2. Check medical & hybrid cues
        med_hits = self._find_hits(q_norm, self.GENERAL_MEDICAL_CUES)
        anchor_hits = self._find_hits(q_norm, self.PERSONAL_MEDICAL_ANCHORS)
        safety_hits = self._find_hits(q_norm, self.INTERACTION_OR_SAFETY_CUES)

        has_medical_intent = bool(med_hits)
        has_personal_anchor = bool(anchor_hits)
        has_safety_bridge = bool(safety_hits)

        # 3. Decide route
        if has_medical_intent and (has_personal_targets or has_personal_anchor or has_safety_bridge):
            route: RouteLabel = "hybrid"
            reasons.append(f"medical_cues={med_hits[:3]}")
            if has_personal_targets:
                reasons.append(f"personal_targets={personal_plan.targets}")
            if has_personal_anchor:
                reasons.append(f"personal_anchors={anchor_hits[:3]}")
            if has_safety_bridge and not (has_personal_targets or has_personal_anchor):
                reasons.append(f"safety_bridge={safety_hits[:3]}")

            # Ensure patient's active meds & allergies are always pulled for hybrid safety
            for required_target in ("medications", "medical_baseline"):
                if required_target not in personal_plan.targets:
                    personal_plan.targets.append(required_target)

            return UnifiedRouteResult(
                patient_id=patient_id,
                query=query,
                route=route,
                reasons=reasons,
                personal_plan=personal_plan,
                medical_query=query,
            )

        if has_medical_intent and not has_personal_targets:
            reasons.append(f"medical_cues={med_hits[:4]}")
            return UnifiedRouteResult(
                patient_id=patient_id,
                query=query,
                route="medical",
                reasons=reasons,
                personal_plan=None,
                medical_query=query,
            )

        # Default to personal (covers all REMORA categories + unsupported personal abstention)
        reasons.append(
            f"personal_targets={personal_plan.targets}" if has_personal_targets else "default_personal_or_abstain"
        )
        return UnifiedRouteResult(
            patient_id=patient_id,
            query=query,
            route="personal",
            reasons=reasons,
            personal_plan=personal_plan,
            medical_query=None,
        )


def run_smoke_test(sqlite_path: Path) -> None:
    router = UnifiedQueryRouter(sqlite_path=sqlite_path)
    test_cases = [
        ("P001", "أخدت حباية الضغط النهارده الصبح؟", "personal"),
        ("P001", "حنان فين دلوقتي؟", "personal"),
        ("P001", "إيه الأعراض الجانبية الشائعة لدواء أريسيبت؟", "medical"),
        ("P001", "What is the difference between Alzheimer's disease and MCI?", "medical"),
        ("P001", "ممكن أخد مضاد حيوي أو مسكن مع أدوية الصبح بتاعتي؟", "hybrid"),
        ("P001", "أنا نسيت آخد جرعة الضغط الصبح، ينفع أضاعف الجرعة بالليل؟", "hybrid"),
        ("P002", "هل الصيام آمن لحالتي مع أدوية السكر؟", "hybrid"),
        ("P001", "إيه سبب تشخيصي وإمتى اتشخصت؟", "personal"),
    ]

    print("=== Unified Router Smoke Test ===")
    passed = 0
    for pid, q, expected in test_cases:
        res = router.route(pid, q)
        ok = res.route == expected
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        t_list = res.personal_plan.targets if res.personal_plan else []
        print(f"[{status}] expected={expected:<8} got={res.route:<8} | targets={t_list} | {q}")
    print(f"\nPassed {passed}/{len(test_cases)} smoke tests.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test UnifiedQueryRouter (personal / medical / hybrid).")
    parser.add_argument("--sqlite-path", type=Path, default=SQLITE_PATH)
    parser.add_argument("--patient-id", type=str, default=None)
    parser.add_argument("--query", type=str, default=None)
    args = parser.parse_args()

    if args.patient_id and args.query:
        router = UnifiedQueryRouter(sqlite_path=args.sqlite_path)
        res = router.route(args.patient_id, args.query)
        import json
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        run_smoke_test(args.sqlite_path)


if __name__ == "__main__":
    main()
import argparse
import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

SQLITE_PATH = Path("stores/personal_tier1.db")
EVAL_PATH = Path("eval_remora_personal.jsonl")

_ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")


def normalize_arabic(text: str) -> str:
    text = text.lower()
    text = _ARABIC_DIACRITICS.sub("", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


@dataclass
class RetrievalPlan:
    patient_id: str
    targets: List[str] = field(default_factory=list)
    # Tier 1 filters
    person_ids: List[str] = field(default_factory=list)
    med_keywords: List[str] = field(default_factory=list)
    med_period: Optional[str] = None
    item_ids: List[str] = field(default_factory=list)
    log_date: Optional[str] = None
    log_period: Optional[str] = None
    log_category: Optional[str] = None
    # Tier 2 (Qdrant episodic memories)
    use_tier2: bool = False
    tier2_query: Optional[str] = None

    def predicted_tier(self) -> str:
        has_t1 = any(t != "tier2_memories" for t in self.targets)
        if self.use_tier2 and not has_t1:
            return "tier2_qdrant"
        if has_t1:
            return "tier1_sqlite"
        return "none_abstain"

    def to_dict(self) -> dict:
        return asdict(self)


class RuleBasedQueryRouter:
    """Lightweight Egyptian Arabic rule-based router shared by Architectures 2 & 3."""

    EPISODIC_CUES = [
        "احكيلي", "صوره", "الصوره", "من امتي", "قلت ايه", "كنت قلت",
        "اللي فات", "المسابقه", "بطوله", "فرح ", "تخرج", "رحله", "افتتاح",
        "حفل", "الحكايه اللي قلت",
    ]
    MEDICAL_BASELINE_CUES = [
        "حساسيه", "اتشخصت", "تشخيص", "تاريخ تشخيص", "مرض", "الزهايمر",
    ]
    CARE_SAFETY_CUES = [
        "طوارئ", "بتهديني", "بتريحني", "تريحني", "قلقان", "متضايق", "اهدي",
        "ارتاح", "تريح اعصابي",
    ]
    PREFERENCES_CUES = [
        "مغنيين", "المغنيين", "اسمعهم", "مزيكا", "المزيكا", "اغاني", "الاغاني",
        "بحب اسمع", "بحب اكل", "مفضله", "هوايات",
    ]
    MED_CUES = [
        "دواء", "ادويه", "جرعه", "حبايه", "كبسوله", "قرص", "الضغط", "ضغطي",
        "السكر", "الكوليسترول", "اريسيبت", "اكسيلون", "ابيكسا", "جلوكوفاج",
        "زيستريل", "نورفاسك", "ليبيتور", "ميتفورمين", "دونيبيزيل", "ريفاستيجمين",
        "ميمانتين", "ليسينوبريل", "املوديبين", "اتورفاستاتين",
    ]
    ITEM_CUES = [
        "مش لاقي", "مش لاقيه", "بتتشال فين", "بتتحط فين", "مكانها", "مكانه",
        "نضاره", "كراسه", "علبه الادويه", "عدسه", "العدسه", "لوح الطاوله",
        "علبه الطاوله", "نوته", "طاره", "مفاتيح", "رشاشه", "اقلام", "رقعه",
    ]
    LOG_CUES = [
        "النهارده", "امبارح", "اخدت", "فطرت", "سقيت", "عدت عليا", "ورايا",
        "مين جاي", "هيزورني", "هيكلمني", "هكلمها", "هتكلمني", "هتتصل",
        "هشوفه", "هتيجي", "هنعمل ايه", "الساعه كام النهارده", "ميعاد",
    ]

    def __init__(self, sqlite_path: Path = SQLITE_PATH) -> None:
        self.sqlite_path = sqlite_path
        self._patient_entities: Dict[str, dict] = {}
        self._load_entity_catalog()

    def _load_entity_catalog(self) -> None:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        for row in cur.execute("SELECT patient_id, person_id, name, relation FROM people"):
            pid = row["patient_id"]
            self._patient_entities.setdefault(pid, {"people": [], "items": [], "meds": []})
            norm_name = normalize_arabic(row["name"])
            # Strip leading "د." / "د" for doctor names so first name matches cleanly
            tokens = [t for t in re.split(r"[\s.]+", norm_name) if len(t) >= 3 and t != "دكتور"]
            self._patient_entities[pid]["people"].append(
                {
                    "person_id": row["person_id"],
                    "name": row["name"],
                    "norm_name": norm_name,
                    "first_token": tokens[0] if tokens else norm_name,
                    "tokens": tokens,
                }
            )

        for row in cur.execute("SELECT patient_id, item_id, item_name FROM item_locations"):
            pid = row["patient_id"]
            self._patient_entities.setdefault(pid, {"people": [], "items": [], "meds": []})
            norm_item = normalize_arabic(row["item_name"])
            tokens = [t for t in re.split(r"[\s،]+", norm_item) if len(t) >= 3]
            self._patient_entities[pid]["items"].append(
                {
                    "item_id": row["item_id"],
                    "item_name": row["item_name"],
                    "norm_name": norm_item,
                    "tokens": tokens,
                }
            )

        for row in cur.execute("SELECT patient_id, med_id, name, period, purpose FROM medications"):
            pid = row["patient_id"]
            self._patient_entities.setdefault(pid, {"people": [], "items": [], "meds": []})
            self._patient_entities[pid]["meds"].append(
                {
                    "med_id": row["med_id"],
                    "norm_text": normalize_arabic(f"{row['name']} {row['purpose']}"),
                    "period": row["period"],
                }
            )

        conn.close()

    def _resolve_date(self, q_norm: str, ref_dt: datetime) -> Optional[str]:
        if "امبارح" in q_norm or "السبت" in q_norm:
            return (ref_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        if "الجمعه" in q_norm and "الجايه" not in q_norm:
            return (ref_dt - timedelta(days=2)).strftime("%Y-%m-%d")
        if any(w in q_norm for w in ["النهارده", "الحد", "دلوقتي", "ورايا", "الساعه كام"]):
            return ref_dt.strftime("%Y-%m-%d")
        return None

    def _resolve_period(self, q_norm: str) -> Optional[str]:
        if any(w in q_norm for w in ["الصبح", "الصباح", "فطرت", "فطار", "الساعه 8"]):
            if "بالليل" not in q_norm and "الساعه 8" not in q_norm:
                return "morning"
            if "الصبح" in q_norm:
                return "morning"
        if any(w in q_norm for w in ["بعد الضهر", "العصر", "الغدا", "يتغدي", "اخر النهار"]):
            return "afternoon"
        if any(w in q_norm for w in ["بالليل", "المساء", "العشا", "الساعه 8"]):
            return "evening"
        return None

    def _resolve_log_category(self, q_norm: str) -> Optional[str]:
        if any(w in q_norm for w in ["اخدت", "دواء", "ادويه", "حبايه", "جرعه"]):
            return "medication"
        if any(w in q_norm for w in ["فطرت", "فطار"]):
            return "meal"
        if any(w in q_norm for w in ["سقيت", "زرع"]):
            return "activity"
        if any(w in q_norm for w in ["عدت عليا", "زياره"]):
            return "social"
        if any(w in q_norm for w in ["هيكلمني", "هكلمها", "هتكلمني", "هتتصل", "مكالمه"]):
            return "family_contact"
        return None

    def route(
        self,
        patient_id: str,
        query: str,
        reference_datetime: str = "2026-12-13T12:30:00",
    ) -> RetrievalPlan:
        q_norm = normalize_arabic(query)
        ref_dt = datetime.fromisoformat(reference_datetime)
        plan = RetrievalPlan(patient_id=patient_id)
        catalog = self._patient_entities.get(patient_id, {"people": [], "items": [], "meds": []})

        # 1. Check for Tier 2 episodic reminiscence (years 19xx/20xx or episodic cues)
        has_past_year = bool(re.search(r"\b(19\d{2}|20[0-2]\d)\b", q_norm))
        if has_past_year or any(cue in q_norm for cue in self.EPISODIC_CUES):
            # Avoid routing "ميعاد ... الأسبوع اللي فات" or "غيّرلي جرعة ... الأسبوع اللي فات" to Tier 2
            if not any(w in q_norm for w in ["جرعه", "تحليل", "اشعه", "كشف", "ضغط الدم"]):
                plan.use_tier2 = True
                plan.tier2_query = query
                plan.targets.append("tier2_memories")
                return plan

        # 2. Match specific people for this patient
        for person in catalog["people"]:
            if person["norm_name"] in q_norm or (
                len(person["first_token"]) >= 3 and person["first_token"] in q_norm
            ):
                plan.person_ids.append(person["person_id"])
        if plan.person_ids:
            plan.targets.append("people")

        # 3. Match household item locations
        item_cue_hit = any(cue in q_norm for cue in self.ITEM_CUES)
        if item_cue_hit:
            for item in catalog["items"]:
                overlap = sum(1 for tok in item["tokens"] if tok in q_norm)
                if overlap >= 1:
                    plan.item_ids.append(item["item_id"])
            if plan.item_ids or any(w in q_norm for w in ["مش لاقي", "مش لاقيه", "بتتشال فين", "بتتحط فين"]):
                plan.targets.append("item_locations")

        # 4. Match medical baseline (allergies, diagnosis, diagnosis date)
        if any(cue in q_norm for cue in self.MEDICAL_BASELINE_CUES):
            plan.targets.append("medical_baseline")

        # 5. Match care & safety (emergency contact, comfort preferences)
        if any(cue in q_norm for cue in self.CARE_SAFETY_CUES):
            plan.targets.append("care_safety")

        # 6. Match preferences (music, favorites, hobbies)
        if any(cue in q_norm for cue in self.PREFERENCES_CUES):
            plan.targets.append("preferences")

        # 7. Match medications (don't trigger solely on "علبة الأدوية" item lookup)
        if not ("علبه الادويه" in q_norm and item_cue_hit):
            matched_med_cues = [cue for cue in self.MED_CUES if cue in q_norm]
            if matched_med_cues:
                plan.targets.append("medications")
                plan.med_keywords = matched_med_cues
                plan.med_period = self._resolve_period(q_norm)

        # 8. Match operational daily_logs (past adherence or today's schedule)
        log_date = self._resolve_date(q_norm, ref_dt)
        has_log_intent = any(cue in q_norm for cue in self.LOG_CUES)
        # Skip daily_logs if the user is ONLY asking "X فين دلوقتي؟" (pure whereabouts)
        pure_whereabouts = (
            bool(plan.person_ids)
            and any(w in q_norm for w in ["فين دلوقتي", "فين النهارده"])
            and not any(
                w in q_norm
                for w in ["هيكلمني", "هكلمها", "هتكلمني", "هتتصل", "هشوفه", "هتيجي", "الساعه كام", "هنعمل ايه"]
            )
        )
        if has_log_intent and log_date and not pure_whereabouts:
            plan.targets.append("daily_logs")
            plan.log_date = log_date
            plan.log_period = self._resolve_period(q_norm)
            plan.log_category = self._resolve_log_category(q_norm)

        # Deduplicate while preserving order
        plan.targets = list(dict.fromkeys(plan.targets))
        return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Test RuleBasedQueryRouter on REMORA benchmark.")
    parser.add_argument("--eval-path", type=Path, default=EVAL_PATH)
    parser.add_argument("--sqlite-path", type=Path, default=SQLITE_PATH)
    parser.add_argument("--show-samples", type=int, default=8)
    args = parser.parse_args()

    router = RuleBasedQueryRouter(args.sqlite_path)
    rows = [
        json.loads(line)
        for line in args.eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    answerable = [r for r in rows if not r["should_abstain"]]
    tier_matches = 0
    mismatches = []

    for r in answerable:
        plan = router.route(r["patient_id"], r["query"], r["reference_datetime"])
        if plan.predicted_tier() == r["expected_tier"]:
            tier_matches += 1
        else:
            mismatches.append((r["query_id"], r["expected_tier"], plan.predicted_tier(), r["query"]))

    print(
        f"[Router Test] Answerable tier accuracy: {tier_matches}/{len(answerable)} "
        f"({100.0 * tier_matches / max(len(answerable), 1):.1f}%)"
    )
    if mismatches:
        print("\n[Tier Mismatches]")
        for m in mismatches[:15]:
            print(" ", m)

    print(f"\n[Sample Plans — first {args.show_samples}]")
    for r in rows[: args.show_samples]:
        plan = router.route(r["patient_id"], r["query"], r["reference_datetime"])
        print(f"  {r['query_id']} ({r['category']}): targets={plan.targets} | date={plan.log_date} | period={plan.log_period} | cat={plan.log_category} | people={plan.person_ids}")


if __name__ == "__main__":
    main()
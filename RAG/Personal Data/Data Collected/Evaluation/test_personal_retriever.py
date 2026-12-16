"""Unit tests for the deterministic layer of personal_retriever.py. No LLM calls.

Run: pytest -q test_personal_retriever.py
"""

from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from personal_retriever import (RetrievalPlan, build_calendar, execute_personal_retrieval,
                                load_patient, normalize)

TODAY, YESTERDAY, DAY_BEFORE = "2026-12-13", "2026-12-12", "2026-12-11"


def make_plan(**kw) -> RetrievalPlan:
    base = dict(route="personal_only", personal_blocks=[], static_fields=[], person_query=None,
                date_filter=None, category_filter=None, status_filter=None, medical_search_query=None)
    return RetrievalPlan(**{**base, **kw})


def log(day, slot, category, status, name="x"):
    return {"event_name": name, "date": day, "time_slot": slot, "category": category,
            "location": "Home", "description": f"{category} {status}", "entities": [], "status": status}


def person(name, relation, **kw):
    return {"name": name, "relation": relation, "role": "Family", "age": 40, "occupation": "x",
            "location": "Cairo", "typical_schedule": "x", "current_whereabouts": "x",
            "image_path": "x.jpg", **kw}


def build_patient(pid, name, **over):
    patient = {
        "patient_id": pid,
        "user_profile": {"name": name, "age": 72, "birthplace": "Cairo, Egypt", "location": "Maadi, Cairo",
                         "living_situation": "Lives with her daughter's family"},
        "life_history_and_preferences": {"former_career": "Teacher", "favorites": ["Umm Kulthum", "Basbousa"]},
        "medical_profile": {"diagnosis": "Alzheimer's Disease (Mild)", "comorbidities": ["Hypertension"],
                            "allergies": ["Penicillin"],
                            "medications": [{"name": "Donepezil (Aricept)", "dosage": "5mg"}]},
        "care_and_safety": {"comfort_preferences": ["Old songs"], "emotional_triggers": ["Nursing homes"],
                            "emergency_contact": {"name": "Hanan El-Banna (حنان البنا)", "relation": "Daughter",
                                                  "phone": "+20-100-000-0001"}},
        "people": [
            person("Hanan El-Banna (حنان البنا)", "Daughter"),
            person("Khaled El-Banna (خالد البنا)", "Son"),
            person("Mona Adel (منى عادل)", "Daughter-in-law"),
            person("Youssef Hassan (يوسف حسن)", "Son-in-law"),
            person("Salma Hassan (سلمى حسن)", "Granddaughter"),
            person("Omar Hassan (عمر حسن)", "Grandson"),
            person("Ahmed Saad (أحمد سعد)", "Husband"),
            person("Fatma Saad (فاطمة سعد)", "Sister"),
        ],
        "daily_logs_and_events": [
            log(DAY_BEFORE, "08:00-08:15", "medication", "completed"),
            log(YESTERDAY, "08:00-08:15", "medication", "completed"),
            log(YESTERDAY, "08:30-09:00", "meal", "missed"),
            log(YESTERDAY, "20:00-20:15", "medication", "missed"),
            log(TODAY, "08:00-08:15", "medication", "completed"),
            log(TODAY, "08:30-09:00", "meal", "completed"),
            log(TODAY, "16:00-17:00", "activity", "scheduled"),
            log(TODAY, "20:00-20:15", "medication", "scheduled"),
        ],
    }
    patient.update(over)
    return patient


@pytest.fixture
def p1():
    return build_patient("P001", "Hoda Mansour (هدى منصور)")


@pytest.fixture
def p2():
    return build_patient(
        "P002", "Sherif Nabil (شريف نبيل)",
        medical_profile={"diagnosis": "Alzheimer's Disease (Moderate)", "comorbidities": ["Diabetes"],
                         "allergies": ["Sulfa drugs"],
                         "medications": [{"name": "Memantine (Alzmenda)", "dosage": "10mg"}]},
        people=[person("Tarek Nabil (طارق نبيل)", "Son")],
        daily_logs_and_events=[log(TODAY, "09:00-09:15", "therapy", "scheduled")])


def ids(patient, **plan_kw):
    return execute_personal_retrieval(patient, make_plan(**plan_kw))[1]


# ---------------------------------------------------------------- static blocks
def test_single_field_allergies(p1):
    records, found = execute_personal_retrieval(
        p1, make_plan(personal_blocks=["medical_profile"], static_fields=["allergies"]))
    assert found == ["medical_profile|allergies"]
    assert records[0]["value"] == ["Penicillin"]


def test_single_field_medications(p1):
    records, found = execute_personal_retrieval(
        p1, make_plan(personal_blocks=["medical_profile"], static_fields=["medications"]))
    assert found == ["medical_profile|medications"]
    assert records[0]["value"][0]["name"] == "Donepezil (Aricept)"


def test_multi_field_location_and_living_situation(p1):
    assert ids(p1, personal_blocks=["user_profile"], static_fields=["location", "living_situation"]) == [
        "user_profile|location", "user_profile|living_situation"]


def test_emergency_contact_is_one_record(p1):
    records, found = execute_personal_retrieval(
        p1, make_plan(personal_blocks=["care_and_safety"], static_fields=["emergency_contact"]))
    assert found == ["care_and_safety|emergency_contact"]
    assert records[0]["value"]["relation"] == "Daughter"


def test_empty_static_fields_returns_whole_block(p1):
    assert ids(p1, personal_blocks=["medical_profile"]) == [f"medical_profile|{k}" for k in p1["medical_profile"]]


def test_fields_from_another_block_fall_back_to_whole_block(p1):
    found = ids(p1, personal_blocks=["medical_profile", "care_and_safety"], static_fields=["allergies"])
    assert "medical_profile|allergies" in found and "medical_profile|medications" not in found
    assert {f"care_and_safety|{k}" for k in p1["care_and_safety"]} <= set(found)  # no requested field -> all


def test_unknown_fields_only_falls_back_to_whole_block(p1):
    assert len(ids(p1, personal_blocks=["user_profile"], static_fields=["nonsense"])) == len(p1["user_profile"])


# ---------------------------------------------------------------- people
HANAN = "people|Hanan El-Banna (حنان البنا)"


@pytest.mark.parametrize("query", ["حنان", "Hanan", "hanan", "حنّان", "البنا حنان", "Hanan El-Banna"])
def test_person_by_arabic_or_english_name(p1, query):
    assert ids(p1, personal_blocks=["people"], person_query=query) == [HANAN]


def test_family_name_matches_all_family_members(p1):
    found = ids(p1, personal_blocks=["people"], person_query="البنا")
    assert HANAN in found and "people|Khaled El-Banna (خالد البنا)" in found and len(found) == 2


@pytest.mark.parametrize("query, expected", [
    ("بنتي", "Hanan"), ("Daughter", "Hanan"), ("ابني", "Khaled"), ("جوزي", "Ahmed"),
    ("حفيدي", "Omar"), ("حفيدتي", "Salma"), ("أختي", "Fatma"),
    ("جوز بنتي", "Youssef"), ("مرات ابني", "Mona")])
def test_kinship_terms_match_only_that_relation(p1, query, expected):
    found = ids(p1, personal_blocks=["people"], person_query=query)
    assert len(found) == 1 and expected in found[0]


def test_son_does_not_match_grandson_or_son_in_law(p1):
    assert ids(p1, personal_blocks=["people"], person_query="ابني") == ["people|Khaled El-Banna (خالد البنا)"]


def test_relation_plus_name(p1):
    assert ids(p1, personal_blocks=["people"], person_query="بنتي حنان") == [HANAN]
    assert ids(p1, personal_blocks=["people"], person_query="بنتي خالد") == []


def test_two_relations_in_one_query(p1):
    assert len(ids(p1, personal_blocks=["people"], person_query="بنتي وابني")) == 2


@pytest.mark.parametrize("query, expected", [("احمد", "Ahmed"), ("أحمد", "Ahmed"), ("فاطمه", "Fatma"),
                                              ("فاطمة", "Fatma"), ("الحنان", "Hanan")])
def test_arabic_alef_and_teh_marbuta_normalization(p1, query, expected):
    found = ids(p1, personal_blocks=["people"], person_query=query)
    assert len(found) == 1 and expected in found[0]


def test_no_match_and_no_query(p1):
    assert ids(p1, personal_blocks=["people"], person_query="مصطفى") == []
    assert len(ids(p1, personal_blocks=["people"])) == len(p1["people"])  # no query -> everyone


def test_person_record_returns_full_person(p1):
    records, _ = execute_personal_retrieval(p1, make_plan(personal_blocks=["people"], person_query="حنان"))
    assert records[0]["value"]["current_whereabouts"] == "x" and records[0]["block"] == "people"


def test_normalize():
    assert normalize("أُحْمَد") == normalize("احمد")
    assert normalize("فاطمة") == normalize("فاطمه")
    assert normalize("El-Banna") == "el banna"


# ---------------------------------------------------------------- daily logs
LOGS = "daily_logs_and_events"


def test_today_scheduled_excludes_completed(p1):
    found = ids(p1, personal_blocks=[LOGS], date_filter=TODAY, status_filter="scheduled")
    assert found == [f"{LOGS}|{TODAY}|16:00-17:00|activity", f"{LOGS}|{TODAY}|20:00-20:15|medication"]


def test_yesterday_missed_medication(p1):
    assert ids(p1, personal_blocks=[LOGS], date_filter=YESTERDAY, category_filter="medication",
               status_filter="missed") == [f"{LOGS}|{YESTERDAY}|20:00-20:15|medication"]


def test_yesterday_missed_meal_differs_from_missed_medication(p1):
    meal = ids(p1, personal_blocks=[LOGS], date_filter=YESTERDAY, category_filter="meal", status_filter="missed")
    assert meal == [f"{LOGS}|{YESTERDAY}|08:30-09:00|meal"]


def test_filters_are_independent(p1):
    assert len(ids(p1, personal_blocks=[LOGS], date_filter=TODAY)) == 4
    assert len(ids(p1, personal_blocks=[LOGS], category_filter="medication")) == 5
    assert len(ids(p1, personal_blocks=[LOGS], status_filter="missed")) == 2
    assert len(ids(p1, personal_blocks=[LOGS])) == 8
    assert ids(p1, personal_blocks=[LOGS], date_filter="2026-12-20") == []


def test_log_filters_ignored_when_logs_not_requested(p1):
    assert ids(p1, personal_blocks=["user_profile"], static_fields=["age"], date_filter=TODAY) == ["user_profile|age"]


# ---------------------------------------------------------------- routes
@pytest.mark.parametrize("route", ["medical_only", "unanswerable"])
def test_non_personal_routes_return_nothing(p1, route):
    plan = make_plan(route=route, personal_blocks=["medical_profile", "people", LOGS],
                     static_fields=["allergies"], person_query="حنان", date_filter=TODAY,
                     medical_search_query="x")
    assert execute_personal_retrieval(p1, plan) == ([], [])


def test_hybrid_returns_the_personal_part(p1):
    plan = make_plan(route="hybrid", personal_blocks=["medical_profile"], static_fields=["medications"],
                     medical_search_query="aspirin interactions")
    assert execute_personal_retrieval(p1, plan)[1] == ["medical_profile|medications"]


def test_multiple_blocks_in_one_plan(p1):
    found = ids(p1, personal_blocks=["medical_profile", "people"], static_fields=["allergies"], person_query="بنتي")
    assert found == ["medical_profile|allergies", HANAN]


# ---------------------------------------------------------------- isolation and purity
def test_patient_isolation(p1, p2):
    for kw in [dict(personal_blocks=["medical_profile"]), dict(personal_blocks=["people"]),
               dict(personal_blocks=[LOGS]), dict(personal_blocks=["user_profile"])]:
        records, _ = execute_personal_retrieval(p1, make_plan(**kw))
        text = json.dumps(records, ensure_ascii=False)
        for leak in ("Sherif", "شريف", "Tarek", "Sulfa", "Memantine", "09:00-09:15"):
            assert leak not in text
    records, _ = execute_personal_retrieval(p2, make_plan(personal_blocks=["medical_profile"], static_fields=["allergies"]))
    assert records[0]["value"] == ["Sulfa drugs"]
    assert ids(p2, personal_blocks=["people"], person_query="حنان") == []  # P001's daughter is not in P002


def test_executor_does_not_mutate_input_or_leak_references(p1):
    before = copy.deepcopy(p1)
    records, _ = execute_personal_retrieval(
        p1, make_plan(personal_blocks=["medical_profile"], static_fields=["allergies"]))
    records[0]["value"].append("tampered")  # mutate the returned copy
    assert p1 == before


def test_load_patient_reads_the_right_file_only(tmp_path, p1, p2):
    for patient in (p1, p2):
        (tmp_path / f"{patient['patient_id']}.json").write_text(json.dumps(patient, ensure_ascii=False), encoding="utf-8")
    assert load_patient(tmp_path, "P001")["patient_id"] == "P001"
    assert load_patient(tmp_path, "P002")["user_profile"]["name"].startswith("Sherif")
    for bad in ("../P001", "P1", "p001", "P001.json", ""):
        with pytest.raises(ValueError):
            load_patient(tmp_path, bad)
    with pytest.raises(FileNotFoundError):
        load_patient(tmp_path, "P009")


# ---------------------------------------------------------------- the contract itself
def test_every_property_is_required_in_the_schema():
    schema = RetrievalPlan.model_json_schema()
    assert set(schema["required"]) == set(schema["properties"])


@pytest.mark.parametrize("bad", ["2026-13-45", "13/12/2026", "tomorrow", "2026-12-1"])
def test_bad_dates_rejected(bad):
    with pytest.raises(ValidationError):
        make_plan(date_filter=bad)


def test_extra_keys_and_bad_enums_rejected():
    with pytest.raises(ValidationError):
        RetrievalPlan(route="personal_only", personal_blocks=[], static_fields=[], person_query=None,
                      date_filter=None, category_filter=None, status_filter=None,
                      medical_search_query=None, extra="x")
    with pytest.raises(ValidationError):
        make_plan(status_filter="done")
    with pytest.raises(ValidationError):
        make_plan(personal_blocks=["billing"])


def test_medical_query_cleared_unless_medical_route():
    assert make_plan(route="personal_only", medical_search_query="x").medical_search_query is None
    assert make_plan(route="hybrid", medical_search_query=" aspirin ").medical_search_query == "aspirin"
    assert make_plan(person_query="  ").person_query is None


def test_calendar_window():
    calendar = build_calendar("2026-12-13T12:00:00")
    assert [(d, wd) for d, wd, _ in calendar] == [("2026-12-11", "Friday"), ("2026-12-12", "Saturday"),
                                                  ("2026-12-13", "Sunday")]

#!/usr/bin/env python3
"""Convert per-patient v6 JSON files into natural-language JSONL chunks.

Designed for a vector/hybrid RAG ablation baseline (e.g., Qdrant with
BAAI/bge-m3 dense vectors + Qdrant/bm25 sparse vectors).

Uses only the Python standard library: json, pathlib, argparse, typing.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

PROFILE_FILE = "profile_v6.json"
DAILY_LOGS_FILE = "daily_logs_v6.json"
TIER2_MEMORIES_FILE = "tier2_memories_v6.json"


# ---------------------------------------------------------------------------
# Formatting & Validation Helpers
# ---------------------------------------------------------------------------

def is_present(value: Any) -> bool:
    """Return True if a value is non-None and non-empty."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) > 0
    return True


def clean_list(items: Optional[List[Any]]) -> List[str]:
    """Filter out None/blank entries and convert remaining items to strings."""
    if not items or not isinstance(items, list):
        return []
    result: List[str] = []
    for item in items:
        if item is not None:
            text = str(item).strip()
            if text:
                result.append(text)
    return result


def join_list(items: Optional[List[Any]]) -> str:
    """Join a list of items into a readable comma-separated string."""
    return ", ".join(clean_list(items))


def clean_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Drop None or empty values from a metadata dict (preserving booleans)."""
    cleaned: Dict[str, Any] = {}
    for key, value in meta.items():
        if isinstance(value, bool):
            cleaned[key] = value
        elif isinstance(value, list):
            items = clean_list(value)
            if items:
                cleaned[key] = items
        elif is_present(value):
            cleaned[key] = value
    return cleaned


def load_json_file(path: Path, expected_type: type) -> Any:
    """Load a JSON file and validate its top-level Python type."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {path}: {exc}") from exc

    if not isinstance(data, expected_type):
        raise ValueError(
            f"Invalid top-level structure in {path}: "
            f"expected {expected_type.__name__}, got {type(data).__name__}."
        )
    return data


def build_header(patient_id: str, user_profile: Dict[str, Any]) -> str:
    """Build the standardized self-contained patient header."""
    name = (user_profile.get("name") or "Unknown").strip()
    preferred = user_profile.get("preferred_name")
    if is_present(preferred):
        return f"Patient: {name} (Preferred name: {str(preferred).strip()}, ID: {patient_id}). "
    return f"Patient: {name} (ID: {patient_id}). "

def make_chunk(
    chunk_id: str,
    record_id: str,
    patient_id: str,
    source_file: str,
    section: str,
    header: str,
    sentences: List[str],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Construct a standardized JSONL chunk dictionary."""
    # Canonicalize IDs: prefix bare block names (e.g., PROFILE -> P001_PROFILE)
    # without double-prefixing IDs that already contain patient_id (e.g., MEM_P001_001).
    canonical_id = record_id if patient_id in record_id else f"{patient_id}_{record_id}"
    chunk_id = canonical_id
    record_id = canonical_id
    # Join sentences and collapse accidental double periods (e.g., ".." -> ".")
    body = " ".join(s.strip() for s in sentences if s and s.strip())
    while ".." in body:
        body = body.replace("..", ".")

    full_metadata: Dict[str, Any] = {
        "patient_id": patient_id,
        "section": section,
        "record_id": record_id,
    }
    full_metadata.update(metadata)
    return {
        "chunk_id": chunk_id,
        "record_id": record_id,
        "patient_id": patient_id,
        "source_file": source_file,
        "section": section,
        "text": f"{header}{body}".strip(),
        "metadata": clean_metadata(full_metadata),
    }
# ---------------------------------------------------------------------------
# Linearizers: profile_v6.json
# ---------------------------------------------------------------------------

def linearize_user_profile(
    patient_id: str, header: str, profile: Dict[str, Any]
) -> Dict[str, Any]:
    sentences: List[str] = ["User Profile."]
    field_labels: List[Tuple[str, str]] = [
        ("name", "Full name"),
        ("preferred_name", "Preferred name"),
        ("gender", "Gender"),
        ("age", "Age"),
        ("birthday", "Birthday"),
        ("birthplace", "Birthplace"),
        ("ethnicity", "Ethnicity"),
        ("religion", "Religion"),
        ("first_language", "First language"),
        ("location", "Location"),
        ("living_situation", "Living situation"),
    ]
    details = [
        f"{label}: {profile[key]}"
        for key, label in field_labels
        if is_present(profile.get(key))
    ]
    if details:
        sentences.append("; ".join(details) + ".")

    metadata = {
        "name": profile.get("name"),
        "preferred_name": profile.get("preferred_name"),
        "location": profile.get("location"),
        "first_language": profile.get("first_language"),
    }
    return make_chunk(
        chunk_id=f"{patient_id}_PROFILE",
        record_id="PROFILE",
        patient_id=patient_id,
        source_file=PROFILE_FILE,
        section="user_profile",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


def linearize_preferences(
    patient_id: str, header: str, prefs: Dict[str, Any]
) -> Dict[str, Any]:
    sentences: List[str] = ["Life History and Preferences."]

    if is_present(prefs.get("former_career")):
        sentences.append(f"Former career: {prefs['former_career']}.")

    habits = join_list(prefs.get("daily_habits"))
    if habits:
        sentences.append(f"Daily habits: {habits}.")

    hobbies = join_list(prefs.get("hobbies_and_skills"))
    if hobbies:
        sentences.append(f"Hobbies and skills: {hobbies}.")

    favorites = prefs.get("favorites")
    if isinstance(favorites, dict):
        fav_parts: List[str] = []
        for key, label in (
            ("music", "Music"),
            ("movies", "Movies"),
            ("food_and_drink", "Food and drink"),
        ):
            val = join_list(favorites.get(key))
            if val:
                fav_parts.append(f"{label}: {val}")
        if fav_parts:
            sentences.append("Favorites — " + "; ".join(fav_parts) + ".")

    if is_present(prefs.get("future_aspirations")):
        sentences.append(f"Future aspirations: {prefs['future_aspirations']}.")

    metadata = {
        "former_career": prefs.get("former_career"),
    }
    return make_chunk(
        chunk_id=f"{patient_id}_PREFERENCES",
        record_id="PREFERENCES",
        patient_id=patient_id,
        source_file=PROFILE_FILE,
        section="life_history_and_preferences",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


def linearize_medical_baseline(
    patient_id: str, header: str, medical: Dict[str, Any]
) -> Dict[str, Any]:
    sentences: List[str] = ["Medical Baseline."]

    if is_present(medical.get("diagnosis")):
        diag_text = f"Diagnosis: {medical['diagnosis']}"
        if is_present(medical.get("diagnosis_date")):
            diag_text += f" (diagnosed {medical['diagnosis_date']})"
        sentences.append(diag_text + ".")

    for key, label in (
        ("comorbidities", "Comorbidities"),
        ("allergies", "Allergies"),
        ("treatments", "Treatments"),
        ("behavioral_and_memory_challenges", "Behavioral and memory challenges"),
    ):
        val = join_list(medical.get(key))
        if val:
            sentences.append(f"{label}: {val}.")

    metadata = {
        "diagnosis": medical.get("diagnosis"),
        "diagnosis_date": medical.get("diagnosis_date"),
        "allergies": medical.get("allergies"),
    }
    return make_chunk(
        chunk_id=f"{patient_id}_MEDICAL_BASELINE",
        record_id="MEDICAL_BASELINE",
        patient_id=patient_id,
        source_file=PROFILE_FILE,
        section="medical_baseline",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


def linearize_medication(
    patient_id: str, header: str, med: Dict[str, Any]
) -> Dict[str, Any]:
    med_id = med.get("med_id")
    if not is_present(med_id):
        raise ValueError(f"Patient {patient_id}: medication entry missing 'med_id'.")
    med_id = str(med_id).strip()

    med_title = str(med.get("name") or "Unnamed medication").strip()
    if is_present(med.get("dosage")):
        med_title = f"{med_title} {med['dosage']}"

    sentences: List[str] = [f"Medication: {med_title}."]

    schedule_parts: List[str] = []
    if is_present(med.get("frequency")):
        schedule_parts.append(f"Frequency: {med['frequency']}")
    if is_present(med.get("time")):
        schedule_parts.append(f"Time: {med['time']}")
    if is_present(med.get("period")):
        schedule_parts.append(f"Period: {med['period']}")
    if schedule_parts:
        sentences.append("; ".join(schedule_parts) + ".")

    if is_present(med.get("purpose")):
        sentences.append(f"Purpose: {med['purpose']}.")
    if is_present(med.get("instructions")):
        sentences.append(f"Instructions: {med['instructions']}.")

    prov_parts: List[str] = []
    if is_present(med.get("verification_status")):
        prov_parts.append(f"Verification status: {med['verification_status']}")
    if is_present(med.get("source")):
        prov_parts.append(f"Source: {med['source']}")
    if is_present(med.get("last_updated_at")):
        prov_parts.append(f"Last updated: {med['last_updated_at']}")
    if prov_parts:
        sentences.append("; ".join(prov_parts) + ".")

    metadata = {
        "name": med.get("name"),
        "dosage": med.get("dosage"),
        "source": med.get("source"),
        "verification_status": med.get("verification_status"),
        "last_updated_at": med.get("last_updated_at"),
        "period": med.get("period"),
    }
    return make_chunk(
        chunk_id=f"{patient_id}_{med_id}",
        record_id=med_id,
        patient_id=patient_id,
        source_file=PROFILE_FILE,
        section="medications",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


def linearize_care_and_safety(
    patient_id: str, header: str, care: Dict[str, Any]
) -> Dict[str, Any]:
    sentences: List[str] = ["Care and Safety."]

    for key, label in (
        ("comfort_preferences", "Comfort preferences"),
        ("emotional_triggers", "Emotional triggers"),
        ("support_networks", "Support networks"),
    ):
        val = join_list(care.get(key))
        if val:
            sentences.append(f"{label}: {val}.")

    ec = care.get("emergency_contact")
    if isinstance(ec, dict):
        ec_parts: List[str] = []
        if is_present(ec.get("name")):
            ec_parts.append(str(ec["name"]))
        if is_present(ec.get("relation")):
            ec_parts.append(f"({ec['relation']})")
        if is_present(ec.get("phone")):
            ec_parts.append(f"phone: {ec['phone']}")
        if ec_parts:
            sentences.append("Emergency contact: " + " ".join(ec_parts) + ".")

    metadata = {
        "emergency_contact_name": ec.get("name") if isinstance(ec, dict) else None,
        "emergency_contact_relation": ec.get("relation") if isinstance(ec, dict) else None,
        "emergency_contact_phone": ec.get("phone") if isinstance(ec, dict) else None,
    }
    return make_chunk(
        chunk_id=f"{patient_id}_CARE_SAFETY",
        record_id="CARE_SAFETY",
        patient_id=patient_id,
        source_file=PROFILE_FILE,
        section="care_and_safety",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


def linearize_person(
    patient_id: str, header: str, person: Dict[str, Any]
) -> Dict[str, Any]:
    person_id = person.get("person_id")
    if not is_present(person_id):
        raise ValueError(f"Patient {patient_id}: person entry missing 'person_id'.")
    person_id = str(person_id).strip()

    name = str(person.get("name") or "Unnamed person").strip()
    sentences: List[str] = [f"Person: {name}."]

    info_parts: List[str] = []
    for key, label in (
        ("relation", "Relation"),
        ("role", "Role"),
        ("age", "Age"),
        ("occupation", "Occupation"),
        ("phone", "Phone"),
        ("location", "Location"),
    ):
        if is_present(person.get(key)):
            info_parts.append(f"{label}: {person[key]}")
    if info_parts:
        sentences.append("; ".join(info_parts) + ".")

    if is_present(person.get("typical_schedule")):
        sentences.append(f"Typical schedule: {person['typical_schedule']}.")

    if is_present(person.get("current_whereabouts")):
        wb_text = f"Current whereabouts: {person['current_whereabouts']}"
        wb_prov: List[str] = []
        if is_present(person.get("whereabouts_source")):
            wb_prov.append(f"source: {person['whereabouts_source']}")
        if is_present(person.get("whereabouts_updated_at")):
            wb_prov.append(f"updated: {person['whereabouts_updated_at']}")
        if wb_prov:
            wb_text += " (" + ", ".join(wb_prov) + ")"
        sentences.append(wb_text + ".")

    metadata = {
        "name": person.get("name"),
        "relation": person.get("relation"),
        "role": person.get("role"),
        "location": person.get("location"),
        "current_whereabouts": person.get("current_whereabouts"),
        "whereabouts_source": person.get("whereabouts_source"),
        "whereabouts_updated_at": person.get("whereabouts_updated_at"),
        "image_path": person.get("image_path"),
    }
    return make_chunk(
        chunk_id=f"{patient_id}_{person_id}",
        record_id=person_id,
        patient_id=patient_id,
        source_file=PROFILE_FILE,
        section="people",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


def linearize_routine(
    patient_id: str, header: str, routine: Dict[str, Any]
) -> Dict[str, Any]:
    routine_id = routine.get("routine_id")
    if not is_present(routine_id):
        raise ValueError(f"Patient {patient_id}: daily_routine entry missing 'routine_id'.")
    routine_id = str(routine_id).strip()

    activity = str(routine.get("activity_name") or "Unnamed activity").strip()
    sentences: List[str] = [f"Daily Routine: {activity}."]

    details: List[str] = []
    days = join_list(routine.get("days_of_week"))
    if days:
        details.append(f"Days: {days}")
    if is_present(routine.get("time_slot")):
        details.append(f"Time: {routine['time_slot']}")
    if is_present(routine.get("period")):
        details.append(f"Period: {routine['period']}")
    if is_present(routine.get("category")):
        details.append(f"Category: {routine['category']}")
    if is_present(routine.get("location")):
        details.append(f"Location: {routine['location']}")
    if details:
        sentences.append("; ".join(details) + ".")

    if is_present(routine.get("notes")):
        sentences.append(f"Notes: {routine['notes']}.")

    metadata = {
        "activity_name": routine.get("activity_name"),
        "days_of_week": routine.get("days_of_week"),
        "time_slot": routine.get("time_slot"),
        "period": routine.get("period"),
        "category": routine.get("category"),
        "location": routine.get("location"),
    }
    return make_chunk(
        chunk_id=f"{patient_id}_{routine_id}",
        record_id=routine_id,
        patient_id=patient_id,
        source_file=PROFILE_FILE,
        section="daily_routine",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


def linearize_item_location(
    patient_id: str, header: str, item: Dict[str, Any]
) -> Dict[str, Any]:
    item_id = item.get("item_id")
    if not is_present(item_id):
        raise ValueError(f"Patient {patient_id}: item_locations entry missing 'item_id'.")
    item_id = str(item_id).strip()

    item_name = str(item.get("item_name") or "Unnamed item").strip()
    sentences: List[str] = [f"Item Location: {item_name}."]

    default_parts: List[str] = []
    if is_present(item.get("default_location")):
        default_parts.append(f"Default location: {item['default_location']}")
    if is_present(item.get("room")):
        default_parts.append(f"Room: {item['room']}")
    if default_parts:
        sentences.append("; ".join(default_parts) + ".")

    if is_present(item.get("last_known_location")):
        lk_text = f"Last known location: {item['last_known_location']}"
        lk_prov: List[str] = []
        if is_present(item.get("source")):
            lk_prov.append(f"source: {item['source']}")
        if is_present(item.get("last_updated_at")):
            lk_prov.append(f"updated: {item['last_updated_at']}")
        if lk_prov:
            lk_text += " (" + ", ".join(lk_prov) + ")"
        sentences.append(lk_text + ".")
    elif is_present(item.get("source")):
        sentences.append(f"Source: {item['source']}.")

    metadata = {
        "item_name": item.get("item_name"),
        "room": item.get("room"),
        "default_location": item.get("default_location"),
        "last_known_location": item.get("last_known_location"),
        "last_updated_at": item.get("last_updated_at"),
        "source": item.get("source"),
    }
    return make_chunk(
        chunk_id=f"{patient_id}_{item_id}",
        record_id=item_id,
        patient_id=patient_id,
        source_file=PROFILE_FILE,
        section="item_locations",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Linearizer: daily_logs_v6.json
# ---------------------------------------------------------------------------

def linearize_daily_log(
    patient_id: str, header: str, event: Dict[str, Any]
) -> Dict[str, Any]:
    event_id = event.get("event_id")
    if not is_present(event_id):
        raise ValueError(f"Patient {patient_id}: daily log entry missing 'event_id'.")
    event_id = str(event_id).strip()

    event_name = str(event.get("event_name") or "Unnamed event").strip()
    sentences: List[str] = [f"Daily Log Event: {event_name}."]

    when_where: List[str] = []
    for key, label in (
        ("date", "Date"),
        ("time_slot", "Time"),
        ("period", "Period"),
        ("category", "Category"),
        ("location", "Location"),
    ):
        if is_present(event.get(key)):
            when_where.append(f"{label}: {event[key]}")
    if when_where:
        sentences.append("; ".join(when_where) + ".")

    if is_present(event.get("description")):
        sentences.append(f"Description: {event['description']}")

    entities = join_list(event.get("entities"))
    if entities:
        sentences.append(f"Entities mentioned: {entities}.")

    if is_present(event.get("verbatim_quote")):
        sentences.append(f'Verbatim quote: "{event["verbatim_quote"]}".')

    prov_parts: List[str] = []
    if is_present(event.get("status")):
        prov_parts.append(f"Status: {event['status']}")
    if is_present(event.get("source")):
        prov_parts.append(f"Source: {event['source']}")
    if is_present(event.get("verification_status")):
        prov_parts.append(f"Verification status: {event['verification_status']}")
    if isinstance(event.get("caregiver_alert"), bool):
        prov_parts.append(f"Caregiver alert: {'yes' if event['caregiver_alert'] else 'no'}")
    if is_present(event.get("logged_at")):
        prov_parts.append(f"Logged at: {event['logged_at']}")
    reviewed_at = event.get("reviewed_at")
    prov_parts.append(f"Reviewed at: {reviewed_at if is_present(reviewed_at) else 'unreviewed'}")
    sentences.append("; ".join(prov_parts) + ".")

    metadata = {
        "date": event.get("date"),
        "time_slot": event.get("time_slot"),
        "period": event.get("period"),
        "category": event.get("category"),
        "location": event.get("location"),
        "status": event.get("status"),
        "source": event.get("source"),
        "verification_status": event.get("verification_status"),
        "caregiver_alert": event.get("caregiver_alert"),
        "logged_at": event.get("logged_at"),
        "reviewed_at": reviewed_at if is_present(reviewed_at) else "unreviewed",
        "entities": event.get("entities"),
    }
    return make_chunk(
        chunk_id=f"{patient_id}_{event_id}",
        record_id=event_id,
        patient_id=patient_id,
        source_file=DAILY_LOGS_FILE,
        section="daily_logs_and_events",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Linearizer: tier2_memories_v6.json
# ---------------------------------------------------------------------------

def linearize_tier2_memory(
    patient_id: str, header: str, memory: Dict[str, Any]
) -> Dict[str, Any]:
    memory_id = memory.get("memory_id")
    if not is_present(memory_id):
        raise ValueError(f"Patient {patient_id}: tier2 memory entry missing 'memory_id'.")
    memory_id = str(memory_id).strip()

    chunk_id = memory_id if patient_id in memory_id else f"{patient_id}_{memory_id}"
    payload = memory.get("payload")
    if not isinstance(payload, dict):
        raise ValueError(
            f"Patient {patient_id}: tier2 memory '{memory_id}' missing valid 'payload' dict."
        )

    sentences: List[str] = ["Personal Memory."]
    if is_present(memory.get("text")):
        sentences.append(str(memory["text"]).strip())

    ctx_parts: List[str] = []
    if is_present(payload.get("memory_type")):
        ctx_parts.append(f"Memory type: {payload['memory_type']}")
    if is_present(payload.get("topic")):
        ctx_parts.append(f"Topic: {payload['topic']}")
    people = join_list(payload.get("people"))
    if people:
        ctx_parts.append(f"People: {people}")
    if is_present(payload.get("place")):
        ctx_parts.append(f"Place: {payload['place']}")
    if is_present(payload.get("event_date")):
        ctx_parts.append(f"Event date: {payload['event_date']}")
    if is_present(payload.get("emotional_tone")):
        ctx_parts.append(f"Emotional tone: {payload['emotional_tone']}")
    if ctx_parts:
        sentences.append("; ".join(ctx_parts) + ".")

    if is_present(payload.get("verbatim_quote")):
        sentences.append(f'Verbatim quote: "{payload["verbatim_quote"]}".')

    prov_parts: List[str] = []
    if is_present(payload.get("speaker")):
        prov_parts.append(f"Speaker: {payload['speaker']}")
    if is_present(payload.get("timestamp")):
        prov_parts.append(f"Timestamp: {payload['timestamp']}")
    if prov_parts:
        sentences.append("; ".join(prov_parts) + ".")

    metadata = {
        "memory_type": payload.get("memory_type"),
        "topic": payload.get("topic"),
        "people": payload.get("people"),
        "place": payload.get("place"),
        "event_date": payload.get("event_date"),
        "emotional_tone": payload.get("emotional_tone"),
        "speaker": payload.get("speaker"),
        "timestamp": payload.get("timestamp"),
        "media_path": payload.get("media_path"),
    }
    return make_chunk(
        chunk_id=chunk_id,
        record_id=memory_id,
        patient_id=patient_id,
        source_file=TIER2_MEMORIES_FILE,
        section="tier2_memories",
        header=header,
        sentences=sentences,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Patient Processing & I/O
# ---------------------------------------------------------------------------

def process_patient_folder(patient_dir: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """Load, validate, and chunk all three v6 JSON files for one patient."""
    profile_data = load_json_file(patient_dir / PROFILE_FILE, dict)
    logs_data = load_json_file(patient_dir / DAILY_LOGS_FILE, dict)
    memories_data = load_json_file(patient_dir / TIER2_MEMORIES_FILE, list)

    profile_pid = profile_data.get("patient_id")
    logs_pid = logs_data.get("patient_id")
    if not is_present(profile_pid):
        raise ValueError(f"Missing 'patient_id' in {patient_dir / PROFILE_FILE}")
    if not is_present(logs_pid):
        raise ValueError(f"Missing 'patient_id' in {patient_dir / DAILY_LOGS_FILE}")

    patient_id = str(profile_pid).strip()
    if str(logs_pid).strip() != patient_id:
        raise ValueError(
            f"patient_id mismatch in {patient_dir}: "
            f"{PROFILE_FILE}='{patient_id}' vs {DAILY_LOGS_FILE}='{logs_pid}'"
        )

    for idx, mem in enumerate(memories_data):
        if not isinstance(mem, dict):
            raise ValueError(
                f"Malformed entry at index {idx} in {patient_dir / TIER2_MEMORIES_FILE}: expected dict."
            )
        payload = mem.get("payload")
        if not isinstance(payload, dict):
            raise ValueError(
                f"Missing/invalid 'payload' at index {idx} in {patient_dir / TIER2_MEMORIES_FILE}."
            )
        mem_pid = payload.get("patient_id")
        if str(mem_pid).strip() != patient_id:
            raise ValueError(
                f"patient_id mismatch in {patient_dir / TIER2_MEMORIES_FILE} (index {idx}): "
                f"expected '{patient_id}', got '{mem_pid}'."
            )

    user_profile = profile_data.get("user_profile") or {}
    if not isinstance(user_profile, dict):
        raise ValueError(f"Invalid 'user_profile' in {patient_dir / PROFILE_FILE}")

    header = build_header(patient_id, user_profile)
    chunks: List[Dict[str, Any]] = []

    # 1. profile_v6.json
    chunks.append(linearize_user_profile(patient_id, header, user_profile))

    prefs = profile_data.get("life_history_and_preferences") or {}
    if isinstance(prefs, dict):
        chunks.append(linearize_preferences(patient_id, header, prefs))

    medical = profile_data.get("medical_profile") or {}
    if isinstance(medical, dict):
        chunks.append(linearize_medical_baseline(patient_id, header, medical))
        for med in medical.get("medications") or []:
            chunks.append(linearize_medication(patient_id, header, med))

    care = profile_data.get("care_and_safety") or {}
    if isinstance(care, dict):
        chunks.append(linearize_care_and_safety(patient_id, header, care))

    for person in profile_data.get("people") or []:
        chunks.append(linearize_person(patient_id, header, person))

    for routine in profile_data.get("daily_routine") or []:
        chunks.append(linearize_routine(patient_id, header, routine))

    for item in profile_data.get("item_locations") or []:
        chunks.append(linearize_item_location(patient_id, header, item))

    # 2. daily_logs_v6.json
    for event in logs_data.get("daily_logs_and_events") or []:
        chunks.append(linearize_daily_log(patient_id, header, event))

    # 3. tier2_memories_v6.json
    for memory in memories_data:
        chunks.append(linearize_tier2_memory(patient_id, header, memory))

    return patient_id, chunks


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    """Write records to a UTF-8 JSONL file with ensure_ascii=False."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert per-patient v6 JSON files into object-level natural-language JSONL chunks."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Root directory containing one subfolder per patient (e.g., data/patients/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("personal_all_chunked.jsonl"),
        help="Path to the combined output JSONL file (default: personal_all_chunked.jsonl).",
    )
    parser.add_argument(
        "--per-patient-dir",
        type=Path,
        default=None,
        help="Optional directory to also export {patient_id}_chunks.jsonl per patient.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist or is not a folder: {input_dir}")

    patient_dirs = sorted(p for p in input_dir.iterdir() if p.is_dir())
    if not patient_dirs:
        raise ValueError(f"No patient subfolders found in {input_dir}")

    all_chunks: List[Dict[str, Any]] = []
    seen_chunk_ids: Set[str] = set()
    section_counts: Dict[str, int] = {}

    for patient_dir in patient_dirs:
        patient_id, patient_chunks = process_patient_folder(patient_dir)

        for chunk in patient_chunks:
            cid = chunk["chunk_id"]
            if cid in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id detected: '{cid}' (patient {patient_id})")
            seen_chunk_ids.add(cid)

            sec = chunk["section"]
            section_counts[sec] = section_counts.get(sec, 0) + 1

        if args.per_patient_dir is not None:
            per_patient_path = args.per_patient_dir / f"{patient_id}_chunks.jsonl"
            write_jsonl(per_patient_path, patient_chunks)

        all_chunks.extend(patient_chunks)

    write_jsonl(args.output, all_chunks)

    # Summary Report
    print("=== Chunking Summary ===")
    print(f"Patients processed: {len(patient_dirs)}")
    print(f"Total chunks written: {len(all_chunks)}")
    print(f"Combined output: {args.output}")
    if args.per_patient_dir is not None:
        print(f"Per-patient output dir: {args.per_patient_dir}")

    print("\nChunks by section:")
    for section, count in sorted(section_counts.items()):
        print(f"  - {section}: {count}")

    print("\nPreview (first 2 chunks):")
    for idx, chunk in enumerate(all_chunks[:2], start=1):
        print(f"\n[{idx}] {json.dumps(chunk, ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    main()
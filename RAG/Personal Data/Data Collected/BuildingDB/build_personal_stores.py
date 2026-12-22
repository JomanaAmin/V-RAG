import json
import sqlite3
import uuid
from pathlib import Path
from typing import Set

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

# --- Paths & Config ---
DATA_DIR = Path("data/patients")
STORES_DIR = Path("stores")
SQLITE_PATH = STORES_DIR / "personal_tier1.db"
QDRANT_PATH = STORES_DIR / "qdrant_tier2"
QDRANT_COLLECTION = "personal_tier2_memories"
EVAL_PATH = Path("eval_remora_personal.jsonl")
EMBED_MODEL = "BAAI/bge-m3"


def create_sqlite_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.executescript(
        """
        DROP TABLE IF EXISTS patients;
        DROP TABLE IF EXISTS profile_blocks;
        DROP TABLE IF EXISTS medications;
        DROP TABLE IF EXISTS people;
        DROP TABLE IF EXISTS daily_routine;
        DROP TABLE IF EXISTS item_locations;
        DROP TABLE IF EXISTS daily_logs;

        CREATE TABLE patients (
            patient_id TEXT PRIMARY KEY,
            name TEXT,
            preferred_name TEXT,
            gender TEXT,
            age INTEGER,
            birthday TEXT,
            birthplace TEXT,
            ethnicity TEXT,
            religion TEXT,
            first_language TEXT,
            location TEXT,
            living_situation TEXT,
            former_career TEXT,
            future_aspirations TEXT
        );

        -- Holds P00X_MEDICAL_BASELINE, P00X_CARE_SAFETY, P00X_PREFERENCES
        CREATE TABLE profile_blocks (
            record_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            block_type TEXT NOT NULL,
            content_json TEXT NOT NULL
        );

        CREATE TABLE medications (
            med_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            name TEXT,
            dosage TEXT,
            frequency TEXT,
            time TEXT,
            period TEXT,
            purpose TEXT,
            instructions TEXT,
            verification_status TEXT,
            source TEXT,
            last_updated_at TEXT
        );

        CREATE TABLE people (
            person_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            name TEXT,
            relation TEXT,
            role TEXT,
            age INTEGER,
            occupation TEXT,
            phone TEXT,
            location TEXT,
            typical_schedule TEXT,
            current_whereabouts TEXT,
            whereabouts_updated_at TEXT,
            whereabouts_source TEXT,
            image_path TEXT
        );

        CREATE TABLE daily_routine (
            routine_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            activity_name TEXT,
            days_of_week_json TEXT,
            time_slot TEXT,
            period TEXT,
            category TEXT,
            location TEXT,
            notes TEXT
        );

        CREATE TABLE item_locations (
            item_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            item_name TEXT,
            default_location TEXT,
            room TEXT,
            last_known_location TEXT,
            last_updated_at TEXT,
            source TEXT
        );

        CREATE TABLE daily_logs (
            event_id TEXT PRIMARY KEY,
            patient_id TEXT NOT NULL,
            date TEXT,
            time_slot TEXT,
            period TEXT,
            event_name TEXT,
            category TEXT,
            location TEXT,
            description TEXT,
            entities_json TEXT,
            status TEXT,
            source TEXT,
            verification_status TEXT,
            caregiver_alert INTEGER,
            verbatim_quote TEXT,
            logged_at TEXT,
            reviewed_at TEXT
        );

        CREATE INDEX idx_meds_pid ON medications(patient_id);
        CREATE INDEX idx_people_pid ON people(patient_id);
        CREATE INDEX idx_items_pid ON item_locations(patient_id);
        CREATE INDEX idx_logs_pid_date ON daily_logs(patient_id, date, period, category);
        """
    )
    conn.commit()


def load_sqlite(patient_dirs: list[Path]) -> Set[str]:
    STORES_DIR.mkdir(parents=True, exist_ok=True)
    if SQLITE_PATH.exists():
        SQLITE_PATH.unlink()

    conn = sqlite3.connect(SQLITE_PATH)
    create_sqlite_schema(conn)
    cur = conn.cursor()
    indexed_ids: Set[str] = set()

    for pdir in patient_dirs:
        profile = json.loads((pdir / "profile_v6.json").read_text(encoding="utf-8"))
        logs = json.loads((pdir / "daily_logs_v6.json").read_text(encoding="utf-8"))

        pid = profile["patient_id"]
        up = profile["user_profile"]
        lh = profile["life_history_and_preferences"]
        mp = profile["medical_profile"]
        cs = profile["care_and_safety"]

        cur.execute(
            """
            INSERT INTO patients VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid, up["name"], up.get("preferred_name"), up["gender"], up["age"],
                up["birthday"], up["birthplace"], up["ethnicity"], up["religion"],
                up["first_language"], up["location"], up["living_situation"],
                lh["former_career"], lh["future_aspirations"],
            ),
        )

        # Profile blocks aligned with benchmark gold_record_ids
        blocks = [
            (
                f"{pid}_MEDICAL_BASELINE",
                "medical_baseline",
                {
                    "diagnosis": mp["diagnosis"],
                    "diagnosis_date": mp.get("diagnosis_date"),
                    "comorbidities": mp["comorbidities"],
                    "allergies": mp["allergies"],
                    "treatments": mp["treatments"],
                    "behavioral_and_memory_challenges": mp["behavioral_and_memory_challenges"],
                },
            ),
            (f"{pid}_CARE_SAFETY", "care_safety", cs),
            (
                f"{pid}_PREFERENCES",
                "preferences",
                {
                    "daily_habits": lh["daily_habits"],
                    "hobbies_and_skills": lh["hobbies_and_skills"],
                    "favorites": lh["favorites"],
                },
            ),
        ]
        for rec_id, btype, payload in blocks:
            cur.execute(
                "INSERT INTO profile_blocks VALUES (?, ?, ?, ?)",
                (rec_id, pid, btype, json.dumps(payload, ensure_ascii=False)),
            )
            indexed_ids.add(rec_id)

        for m in mp["medications"]:
            cur.execute(
                "INSERT INTO medications VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    m["med_id"], pid, m["name"], m["dosage"], m["frequency"],
                    m["time"], m["period"], m["purpose"], m["instructions"],
                    m["verification_status"], m["source"], m["last_updated_at"],
                ),
            )
            indexed_ids.add(m["med_id"])

        for p in profile["people"]:
            cur.execute(
                "INSERT INTO people VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    p["person_id"], pid, p["name"], p["relation"], p["role"],
                    p.get("age"), p["occupation"], p.get("phone"), p["location"],
                    p["typical_schedule"], p.get("current_whereabouts"),
                    p.get("whereabouts_updated_at"), p.get("whereabouts_source"),
                    p.get("image_path"),
                ),
            )
            indexed_ids.add(p["person_id"])

        for r in profile["daily_routine"]:
            cur.execute(
                "INSERT INTO daily_routine VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    r["routine_id"], pid, r["activity_name"],
                    json.dumps(r["days_of_week"], ensure_ascii=False),
                    r["time_slot"], r["period"], r["category"],
                    r["location"], r["notes"],
                ),
            )
            indexed_ids.add(r["routine_id"])

        for it in profile["item_locations"]:
            cur.execute(
                "INSERT INTO item_locations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    it["item_id"], pid, it["item_name"], it["default_location"],
                    it["room"], it.get("last_known_location"),
                    it.get("last_updated_at"), it["source"],
                ),
            )
            indexed_ids.add(it["item_id"])

        for ev in logs["daily_logs_and_events"]:
            cur.execute(
                "INSERT INTO daily_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ev["event_id"], pid, ev["date"], ev["time_slot"], ev["period"],
                    ev["event_name"], ev["category"], ev["location"], ev["description"],
                    json.dumps(ev["entities"], ensure_ascii=False), ev["status"],
                    ev["source"], ev["verification_status"],
                    int(bool(ev["caregiver_alert"])), ev.get("verbatim_quote"),
                    ev["logged_at"], ev.get("reviewed_at"),
                ),
            )
            indexed_ids.add(ev["event_id"])

    conn.commit()
    conn.close()
    print(f"[SQLite] Built {SQLITE_PATH} with {len(indexed_ids)} indexed Tier 1 records.")
    return indexed_ids


def load_qdrant_tier2(patient_dirs: list[Path]) -> Set[str]:
    memories = []
    for pdir in patient_dirs:
        mems = json.loads((pdir / "tier2_memories_v6.json").read_text(encoding="utf-8"))
        memories.extend(mems)

    print(f"[Qdrant] Loading {EMBED_MODEL} to embed {len(memories)} Tier 2 memories...")
    model = SentenceTransformer(EMBED_MODEL)
    texts = [m["text"] for m in memories]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    client = QdrantClient(path=str(QDRANT_PATH))
    if client.collection_exists(QDRANT_COLLECTION):
        client.delete_collection(QDRANT_COLLECTION)

    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE),
    )

    points = []
    indexed_ids: Set[str] = set()
    for mem, vec in zip(memories, vectors):
        mid = mem["memory_id"]
        indexed_ids.add(mid)
        payload = {"memory_id": mid, "text": mem["text"], **mem["payload"]}
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, mid)),
                vector=vec.tolist(),
                payload=payload,
            )
        )

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    client.close()
    print(f"[Qdrant] Built {QDRANT_PATH} ({QDRANT_COLLECTION}) with {len(indexed_ids)} memories.")
    return indexed_ids


def validate_benchmark(all_ids: Set[str]) -> None:
    if not EVAL_PATH.exists():
        print(f"[Validate] Skipped: {EVAL_PATH} not found.")
        return

    missing = []
    total = 0
    abstain_count = 0

    for line_no, line in enumerate(EVAL_PATH.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        total += 1
        if row["should_abstain"]:
            abstain_count += 1
        for gid in row["gold_record_ids"]:
            if gid not in all_ids:
                missing.append((line_no, row["query_id"], gid))

    if missing:
        print(f"[Validate] FAILED — {len(missing)} missing gold_record_ids:")
        for item in missing[:20]:
            print("  ", item)
    else:
        print(
            f"[Validate] PASSED — All {total} queries "
            f"({total - abstain_count} answerable, {abstain_count} abstention) "
            f"match SQLite + Qdrant IDs 100%."
        )


def main() -> None:
    patient_dirs = sorted(p for p in DATA_DIR.iterdir() if p.is_dir() and p.name.startswith("P"))
    if not patient_dirs:
        raise FileNotFoundError(f"No patient folders found under {DATA_DIR.resolve()}")

    sqlite_ids = load_sqlite(patient_dirs)
    qdrant_ids = load_qdrant_tier2(patient_dirs)
    validate_benchmark(sqlite_ids | qdrant_ids)


if __name__ == "__main__":
    main()
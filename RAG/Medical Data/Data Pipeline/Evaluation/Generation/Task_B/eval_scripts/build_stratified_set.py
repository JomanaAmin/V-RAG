import json
import random
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TASK_B_DIR = SCRIPT_DIR.parent
GENERATION_DIR = TASK_B_DIR.parent
EVAL_ROOT = GENERATION_DIR.parent

IN_PATH = (
    GENERATION_DIR
    / "releases"
    / "v2_pos_fallback"
    / "adrd_eval_v2_clinical_only.jsonl"
)


OUT_DIR = TASK_B_DIR / "eval_pilot"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PATH = OUT_DIR / "pilot_50_clinical.jsonl"

print("Input:", IN_PATH)
print("Input exists:", IN_PATH.exists())
print("Output:", OUT_PATH)
random.seed(42)

with open(IN_PATH, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

# Group by primary_category
by_cat = defaultdict(list)
for r in rows:
    by_cat[r["primary_category"]].append(r)

# Priority order so small, high-signal sources are guaranteed representation
SOURCE_PRIORITY = {
    "alzheimerrag": 0,
    "healthbench": 1,
    "medicationqa": 2,
    "mediqa": 3,
    "pubmedqa": 4,
    "meddialog": 5,
}

PER_CAT = 10
pilot = []

for cat, items in sorted(by_cat.items()):
    random.shuffle(items)
    # Take up to 4 non-meddialog items first, then fill remaining slots with meddialog
    non_md = sorted(
        [x for x in items if x["source"] != "meddialog"],
        key=lambda x: SOURCE_PRIORITY.get(x["source"], 9),
    )
    md = [x for x in items if x["source"] == "meddialog"]
    chosen = non_md[:4] + md[: max(0, PER_CAT - len(non_md[:4]))]
    if len(chosen) < PER_CAT:
        chosen += non_md[4 : 4 + (PER_CAT - len(chosen))]
    pilot.extend(chosen[:PER_CAT])

with open(OUT_PATH, "w", encoding="utf-8") as f:
    for r in pilot:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

from collections import Counter
print(f"Saved {len(pilot)} pilot rows -> {OUT_PATH}")
print("By scenario:", dict(Counter(r["primary_category"] for r in pilot)))
print("By source:  ", dict(Counter(r["source"] for r in pilot)))
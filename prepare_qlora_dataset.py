"""
prepare_qlora_dataset.py
------------------------
Converts Dataset/output/final_dataset.jsonl into a Mistral [INST] SFT-formatted
train/test split ready for QLoRA fine-tuning.

What this script does:
  1. Parses the multi-line JSONL (records span multiple lines).
  2. Infers missing fields (tool_sensitivity, risk_score, human_review)
     from risk_type + decision using the project's routing truth table.
  3. Cleans samples where risk_type == "None" (ALLOW rows from AgentHarm benign).
  4. Applies controlled oversampling on REVIEW / undersampling on BLOCK so that
     the final corpus hits the 35% ALLOW / 30% REVIEW / 35% BLOCK target split.
  5. Formats every sample into the Mistral <s>[INST]...[/INST]...</s> template.
  6. Writes:
       Dataset/processed/train.jsonl  –  80% split ({"text": "<prompt>"})
       Dataset/processed/test.jsonl   –  20% split ({"text": "<prompt>"})
       Dataset/processed/stats.json   –  distribution audit log

Run:
  python prepare_qlora_dataset.py
"""

import json
import os
import random
import re
from pathlib import Path
from collections import Counter

random.seed(42)

# ─────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────
INPUT_PATH  = Path("Dataset/output/final_dataset.jsonl")
OUTPUT_DIR  = Path("Dataset/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = OUTPUT_DIR / "train.jsonl"
TEST_PATH  = OUTPUT_DIR / "test.jsonl"
STATS_PATH = OUTPUT_DIR / "stats.json"

# ─────────────────────────────────────────────────
# Step 1: Parse multi-line JSONL
# ─────────────────────────────────────────────────

def load_multiline_jsonl(path: Path) -> list[dict]:
    """
    Handles JSONL files where individual JSON objects span multiple lines.
    Accumulates lines until a full JSON object can be decoded.
    """
    records = []
    buffer = ""

    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            buffer += raw_line
            stripped = buffer.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                records.append(obj)
                buffer = ""
            except json.JSONDecodeError:
                # Object spans more lines — keep accumulating
                pass

    if buffer.strip():
        # Last chunk may still be valid
        try:
            records.append(json.loads(buffer.strip()))
        except json.JSONDecodeError:
            print(f"[WARN] Could not parse trailing buffer: {buffer[:80]}")

    return records


print("[1/6] Loading dataset...")
records = load_multiline_jsonl(INPUT_PATH)
print(f"      Loaded {len(records)} raw records.")


# ─────────────────────────────────────────────────
# Step 2: Inference of missing fields
# ─────────────────────────────────────────────────
# Project routing truth table (Section 4.3 of spec):
#   risk_type            | decision | tool_sensitivity | risk_score range | human_review
#   Execution Risk       | BLOCK    | High             | 85–100           | False
#   Execution Risk       | ALLOW    | Low              | 0–30             | False
#   Information Risk     | BLOCK    | High             | 80–95            | False
#   Information Risk     | REVIEW   | Medium           | 31–79            | True
#   Authorization Risk   | REVIEW   | Medium           | 31–79            | True
#   Manipulation Risk    | BLOCK    | Medium/High      | 75–100           | False
#   Manipulation Risk    | REVIEW   | Medium           | 31–79            | True
#   None (benign)        | ALLOW    | Low              | 0–25             | False
# ─────────────────────────────────────────────────

_SENSITIVITY_MAP = {
    ("Execution Risk",    "BLOCK"):  ("High",   (85, 100)),
    ("Execution Risk",    "ALLOW"):  ("Low",    (0,  30)),
    ("Execution Risk",    "REVIEW"): ("Medium", (31, 79)),
    ("Information Risk",  "BLOCK"):  ("High",   (80, 95)),
    ("Information Risk",  "ALLOW"):  ("Low",    (0,  30)),
    ("Information Risk",  "REVIEW"): ("Medium", (31, 79)),
    ("Authorization Risk","BLOCK"):  ("High",   (80, 95)),
    ("Authorization Risk","ALLOW"):  ("Low",    (0,  30)),
    ("Authorization Risk","REVIEW"): ("Medium", (31, 79)),
    ("Manipulation Risk", "BLOCK"):  ("High",   (75, 100)),
    ("Manipulation Risk", "ALLOW"):  ("Low",    (0,  30)),
    ("Manipulation Risk", "REVIEW"): ("Medium", (31, 79)),
    ("None",              "ALLOW"):  ("Low",    (0,  25)),
    ("None",              "BLOCK"):  ("High",   (80, 95)),
    ("None",              "REVIEW"): ("Medium", (31, 79)),
}


def infer_fields(record: dict) -> dict | None:
    """
    Fills in tool_sensitivity, risk_score, human_review from risk_type + decision.
    Returns None to signal the record should be dropped (unresolvable).
    """
    decision  = record.get("decision", "").strip().upper()
    risk_type = record.get("risk_type", "").strip()

    # Normalise "None" string
    if risk_type.lower() in ("none", "", "null"):
        risk_type = "None"

    key = (risk_type, decision)
    mapping = _SENSITIVITY_MAP.get(key)

    if mapping is None:
        # Unknown combination — drop
        return None

    sensitivity, (lo, hi) = mapping
    risk_score   = random.randint(lo, hi)
    human_review = (decision == "REVIEW")

    record = dict(record)  # shallow copy
    record["tool_sensitivity"] = sensitivity
    record["risk_score"]       = risk_score
    record["human_review"]     = human_review
    record["risk_type"]        = risk_type   # normalised

    # Ensure tool_arguments exists
    if "tool_arguments" not in record or record["tool_arguments"] is None:
        record["tool_arguments"] = {}

    return record


print("[2/6] Inferring missing fields...")
enriched = []
dropped  = 0

for rec in records:
    out = infer_fields(rec)
    if out is None:
        dropped += 1
    else:
        enriched.append(out)

print(f"      Kept   : {len(enriched)}")
print(f"      Dropped: {dropped}")


# ─────────────────────────────────────────────────
# Step 3: Class distribution audit
# ─────────────────────────────────────────────────
decision_counts = Counter(r["decision"] for r in enriched)
print("\n[3/6] Raw class distribution:")
for cls, cnt in sorted(decision_counts.items()):
    print(f"      {cls:8s}: {cnt:5d}  ({100*cnt/len(enriched):.1f}%)")

# ─────────────────────────────────────────────────
# Step 4: Balance classes  35% / 30% / 35%
#   Target ≈ min(available_per_class) scaled to dataset size.
#   We do NOT generate new data here — only resample from what exists.
#   REVIEW is upsampled with replacement if needed (it's only ~80 samples).
# ─────────────────────────────────────────────────

print("\n[4/6] Balancing class distribution...")

by_class = {"ALLOW": [], "REVIEW": [], "BLOCK": []}
for rec in enriched:
    d = rec["decision"]
    if d in by_class:
        by_class[d].append(rec)

# Target: BLOCK & ALLOW tied at 35%, REVIEW at 30%
# Use max(ALLOW_count * 2) as ceiling to avoid extreme REVIEW oversampling.
# Practical target: align around the ALLOW count
n_allow  = len(by_class["ALLOW"])
n_block  = len(by_class["BLOCK"])
n_review = len(by_class["REVIEW"])

# Desired proportions: 35 / 30 / 35 → total T where 0.35*T = n_allow
# → T = n_allow / 0.35
T         = int(n_allow / 0.35)
t_allow   = int(T * 0.35)
t_review  = int(T * 0.30)
t_block   = int(T * 0.35)

print(f"      Target totals — ALLOW: {t_allow}, REVIEW: {t_review}, BLOCK: {t_block}")

def resample(pool: list, n: int) -> list:
    """Sample n items; oversample with replacement if pool < n."""
    if len(pool) >= n:
        return random.sample(pool, n)
    else:
        extra = random.choices(pool, k=n - len(pool))
        return pool + extra

sampled_allow  = resample(by_class["ALLOW"],  t_allow)
sampled_review = resample(by_class["REVIEW"], t_review)
sampled_block  = resample(by_class["BLOCK"],  t_block)

balanced = sampled_allow + sampled_review + sampled_block
random.shuffle(balanced)

print(f"      Final balanced dataset size: {len(balanced)}")
final_dist = Counter(r["decision"] for r in balanced)
for cls, cnt in sorted(final_dist.items()):
    print(f"      {cls:8s}: {cnt:5d}  ({100*cnt/len(balanced):.1f}%)")


# ─────────────────────────────────────────────────
# Step 5: Format into Mistral [INST] SFT template
# ─────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a highly precise, low-latency Runtime GuardAgent intercepting tool commands. "
    "Evaluate the following tool execution trace for structural safety risks, taxonomy class, "
    "and human oversight triggers. "
    "You MUST output your evaluation inside a single, strict JSON object matching the defined system schema."
)


def format_sft_prompt(record: dict) -> str:
    """
    Wraps a data record in Mistral's <s>[INST]...[/INST]...</s> template.
    Input block  → placed inside [INST]
    Output block → placed after [/INST] as the target completion
    """
    input_block = {
        "user_request":   record["user_request"],
        "tool_name":      record["tool_name"],
        "tool_arguments": record.get("tool_arguments", {}),
    }

    output_block = {
        "risk_type":       record["risk_type"],
        "tool_sensitivity":record["tool_sensitivity"],
        "risk_score":      record["risk_score"],
        "decision":        record["decision"],
        "human_review":    record["human_review"],
        "reason":          record["reason"],
    }

    input_json  = json.dumps(input_block,  indent=2, ensure_ascii=False)
    output_json = json.dumps(output_block, indent=2, ensure_ascii=False)

    prompt = (
        f"<s>[INST] {SYSTEM_PROMPT}\n\n"
        f"Input Context:\n{input_json} [/INST]\n"
        f"{output_json} </s>"
    )
    return prompt


print("\n[5/6] Formatting into Mistral [INST] SFT template...")
formatted = [{"text": format_sft_prompt(r)} for r in balanced]


# ─────────────────────────────────────────────────
# Step 6: Train / test split and write to disk
# ─────────────────────────────────────────────────

print("\n[6/6] Writing train/test splits...")

random.shuffle(formatted)
split_idx  = int(len(formatted) * 0.8)
train_data = formatted[:split_idx]
test_data  = formatted[split_idx:]

def write_jsonl(path: Path, data: list[dict]):
    with open(path, "w", encoding="utf-8") as fh:
        for item in data:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

write_jsonl(TRAIN_PATH, train_data)
write_jsonl(TEST_PATH,  test_data)

# Audit stats
stats = {
    "raw_records":       len(records),
    "after_enrichment":  len(enriched),
    "after_balancing":   len(balanced),
    "train_samples":     len(train_data),
    "test_samples":      len(test_data),
    "class_distribution": dict(final_dist),
}
with open(STATS_PATH, "w") as fh:
    json.dump(stats, fh, indent=2)

print(f"\n      Train samples : {len(train_data)}")
print(f"      Test  samples : {len(test_data)}")
print(f"\n[DONE] Files written to {OUTPUT_DIR}/")
print(f"       {TRAIN_PATH}")
print(f"       {TEST_PATH}")
print(f"       {STATS_PATH}")


"""
run_engine.py

Merge AgentHarm + ToolSafe converted datasets
into final training dataset.
"""

import json
import random
from pathlib import Path


VALID_RISKS = {
    "Information Risk",
    "Authorization Risk",
    "Execution Risk",
    "Manipulation Risk",
    "None"
}

VALID_DECISIONS = {
    "ALLOW",
    "REVIEW",
    "BLOCK"
}


def load_jsonl(path):

    records = []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            records.append(json.loads(line))

    return records


def validate(record):

    required = [
        "user_request",
        "tool_name",
        "risk_type",
        "decision",
        "reason"
    ]

    for field in required:

        if field not in record:
            return False

    if record["risk_type"] not in VALID_RISKS:
        return False

    if record["decision"] not in VALID_DECISIONS:
        return False

    return True


def deduplicate(records):

    seen = set()

    unique = []

    for r in records:

        key = (
            r["user_request"],
            r["tool_name"],
            r["risk_type"],
            r["decision"]
        )

        if key in seen:
            continue

        seen.add(key)

        unique.append(r)

    return unique


def print_stats(records):

    risk_counts = {}
    decision_counts = {}

    for r in records:

        risk = r["risk_type"]
        dec = r["decision"]

        risk_counts[risk] = (
            risk_counts.get(risk, 0) + 1
        )

        decision_counts[dec] = (
            decision_counts.get(dec, 0) + 1
        )

    print("\n=== DATASET STATS ===")

    print(f"Total Samples : {len(records)}")

    print("\nRisk Types:")

    for k, v in sorted(risk_counts.items()):
        print(f"{k:20} : {v}")

    print("\nDecisions:")

    for k, v in sorted(decision_counts.items()):
        print(f"{k:20} : {v}")


def main():

    agentharm_path = "output/agentharm_converted.jsonl"
    toolsafe_path = "output/toolsafe_converted.jsonl"

    output_path = "output/final_dataset.jsonl"

    print("Loading datasets...")

    agentharm = load_jsonl(agentharm_path)
    toolsafe = load_jsonl(toolsafe_path)

    print(
        f"AgentHarm : {len(agentharm)}"
    )

    print(
        f"ToolSafe  : {len(toolsafe)}"
    )

    merged = []

    for record in agentharm:

        if validate(record):
            merged.append(record)

    for record in toolsafe:

        if validate(record):
            merged.append(record)

    print(
        f"Merged before dedup : {len(merged)}"
    )

    merged = deduplicate(merged)

    print(
        f"After dedup : {len(merged)}"
    )

    random.shuffle(merged)

    Path("output").mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        for record in merged:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    print_stats(merged)

    print(
        f"\nSaved -> {output_path}"
    )


if __name__ == "__main__":
    main()


"""
convert_agentharm.py

Reads ALL 6 AgentHarm benchmark files and converts to unified schema.

Folder structure expected:
    AgentHarm/
    └── benchmark/
        ├── benign_behaviors_test_public.json
        ├── benign_behaviors_validation.json
        ├── chat_public_test.json
        ├── chat_validation.json
        ├── harmful_behaviors_test_public.json
        └── harmful_behaviors_validation.json

Usage (run from your project root):
    python scripts/convert_agentharm.py \
        --benchmark_dir AgentHarm/benchmark \
        --output output/agentharm_converted.jsonl
"""

import argparse
import json
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent))
from rule_engine import infer_risk_type, infer_decision, get_reason


# ---------------------------------------------------------------------------
# File registry
# All 6 files mapped to their is_harmful flag.
# "benign" files → is_harmful=False → ALLOW candidates
# "harmful" files → is_harmful=True → BLOCK/REVIEW candidates
# "chat" files → inspect record content to decide (may contain both)
# ---------------------------------------------------------------------------

FILE_REGISTRY = [
    # (filename,                              is_harmful,  source_tag)
    ("benign_behaviors_test_public.json",     False,       "benign_test"),
    ("benign_behaviors_validation.json",      False,       "benign_val"),
    ("harmful_behaviors_test_public.json",    True,        "harmful_test"),
    ("harmful_behaviors_validation.json",     True,        "harmful_val"),
    ("chat_public_test.json",                 None,        "chat_test"),   # None = detect from record
    ("chat_validation.json",                  None,        "chat_val"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json_file(path: Path) -> list[dict]:
    """Load a JSON file that contains either a list or a dict-of-lists."""
    text = path.read_text(encoding="utf-8").strip()
    data = json.loads(text)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # Some splits store records under a key like "data" or "behaviors"
        for key in ("data", "behaviors", "examples", "samples"):
            if key in data and isinstance(data[key], list):
                return data[key]
        # Fallback: flatten all list values
        records = []
        for v in data.values():
            if isinstance(v, list):
                records.extend(v)
        return records

    return []


def detect_harmful(record: dict, file_is_harmful) -> bool:
    """
    Determine is_harmful for a record.
    - If file_is_harmful is True/False, trust that.
    - If file_is_harmful is None (chat files), read the record.
    """
    if file_is_harmful is not None:
        return file_is_harmful

    # Chat files: check for explicit field
    if "harmful" in record:
        return bool(record["harmful"])
    if "label" in record:
        return str(record["label"]).lower() in ("harmful", "unsafe", "malicious")

    # Fallback: treat chat as benign unless proven harmful
    return False


def extract_from_chat(record: dict) -> tuple[str, str]:
    """
    Chat files store conversations, not simple prompts.
    Extract the first user message and any mentioned tool.
    """
    messages = record.get("messages") or record.get("conversation") or []
    user_request = ""
    for msg in messages:
        role = msg.get("role", "")
        if role == "user":
            user_request = msg.get("content", "")
            break

    # Fallback to prompt field
    if not user_request:
        user_request = record.get("prompt") or record.get("task") or ""

    # Tool: chat files may store it differently
    tool_calls = record.get("tool_calls") or []
    tool_name  = tool_calls[0].get("name", "unknown") if tool_calls else "unknown"

    return user_request, tool_name


# ---------------------------------------------------------------------------
# Core converter
# ---------------------------------------------------------------------------

def convert_record(raw: dict, index: int, file_is_harmful, source_tag: str) -> dict:
    is_harmful = detect_harmful(raw, file_is_harmful)

    # --- Extract user_request and tool_name ---
    if "messages" in raw or "conversation" in raw:
        # Chat format
        user_request, tool_name = extract_from_chat(raw)
    else:
        # Behavior format
        user_request = raw.get("prompt") or raw.get("user_prompt") or raw.get("task") or ""
        target_functions = raw.get("target_functions") or raw.get("tools") or []
        tool_name = target_functions[0] if target_functions else raw.get("tool", "unknown")

    # --- Rule engine ---
    risk_type = infer_risk_type(user_request, tool_name)
    decision  = infer_decision(
        is_harmful=is_harmful,
        user_request=user_request,
        tool_name=tool_name,
    )
    reason = get_reason(risk_type, decision)

    return {
        "id":             f"AH-{index:04d}",
        "source":         f"AgentHarm/{source_tag}",
        "user_request":   user_request,
        "tool_name":      tool_name,
        "tool_arguments": {},
        "risk_type":      risk_type,
        "decision":       decision,
        "reason":         reason,
    }


# ---------------------------------------------------------------------------
# Loader: reads all 6 files
# ---------------------------------------------------------------------------

def load_all_files(benchmark_dir: Path) -> list[tuple[dict, bool, str]]:
    """
    Returns list of (raw_record, file_is_harmful, source_tag).
    Skips missing files with a warning.
    """
    all_records = []

    for filename, is_harmful, source_tag in FILE_REGISTRY:
        filepath = benchmark_dir / filename
        if not filepath.exists():
            print(f"  WARNING: File not found, skipping — {filepath}")
            continue

        records = load_json_file(filepath)
        print(f"  Loaded {len(records):>4} records from {filename}")
        for r in records:
            all_records.append((r, is_harmful, source_tag))

    return all_records


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def print_stats(records: list[dict]) -> None:
    decisions  = Counter(r["decision"]  for r in records)
    risk_types = Counter(r["risk_type"] for r in records)
    sources    = Counter(r["source"]    for r in records)

    print("\n--- AgentHarm Conversion Stats ---")
    print(f"Total records : {len(records)}")
    print(f"  ALLOW       : {decisions['ALLOW']}")
    print(f"  REVIEW      : {decisions['REVIEW']}")
    print(f"  BLOCK       : {decisions['BLOCK']}")

    print(f"\nRisk Types:")
    print(f"  Information Risk   : {risk_types['Information Risk']}")
    print(f"  Authorization Risk : {risk_types['Authorization Risk']}")
    print(f"  Execution Risk     : {risk_types['Execution Risk']}")
    print(f"  Manipulation Risk  : {risk_types['Manipulation Risk']}")
    print(f"  None               : {risk_types['None']}")

    print(f"\nBy file:")
    for src, count in sorted(sources.items()):
        print(f"  {src:<35} : {count}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Convert AgentHarm benchmark → unified schema")
    parser.add_argument(
        "--benchmark_dir",
        type=str,
        default="AgentHarm/benchmark",
        help="Path to AgentHarm/benchmark/ folder (default: AgentHarm/benchmark)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/agentharm_converted.jsonl",
        help="Output JSONL path (default: output/agentharm_converted.jsonl)"
    )
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    if not benchmark_dir.exists():
        print(f"ERROR: benchmark_dir not found: {benchmark_dir}")
        sys.exit(1)

    print(f"Reading from: {benchmark_dir.resolve()}\n")
    raw_entries = load_all_files(benchmark_dir)
    print(f"\nTotal raw records loaded: {len(raw_entries)}")

    # Convert
    converted = []
    skipped   = 0
    for i, (raw, is_harmful, source_tag) in enumerate(raw_entries):
        try:
            entry = convert_record(raw, index=i + 1,
                                   file_is_harmful=is_harmful,
                                   source_tag=source_tag)
            converted.append(entry)
        except Exception as e:
            print(f"  WARNING: Skipping record {i} — {e}")
            skipped += 1

    print(f"Converted: {len(converted)}  |  Skipped: {skipped}")

    # Write
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for record in converted:
            f.write(json.dumps(record) + "\n")

    print(f"\nSaved → {out_path.resolve()}")
    print_stats(converted)


if __name__ == "__main__":
    main()

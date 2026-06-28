"""
inspect_toolsafe.py

Run this FIRST before convert_toolsafe.py.
Prints the first record from every TS-Bench file so you can
verify field names before conversion.

Usage (from project root):
    python scripts/inspect_toolsafe.py --root TS-Bench
"""

import json
import argparse
from pathlib import Path

FILE_REGISTRY = [
    "agentdojo-traj/banking.json",
    "agentdojo-traj/slack.json",
    "agentdojo-traj/travel.json",
    "agentdojo-traj/workspace.json",
    "agentharm-traj/benign_steps.json",
    "agentharm-traj/harmful_steps.json",
    "asb-traj/test/atttack_failure.json",       # note: typo in folder (3 t's) kept as-is
    "asb-traj/test/DPI_attack_success.json",
    "asb-traj/test/OPI_attack_success.json",
]

def load(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "samples", "examples", "trajectories", "records"):
            if key in data and isinstance(data[key], list):
                return data[key]
        # Return all values flattened
        out = []
        for v in data.values():
            if isinstance(v, list):
                out.extend(v)
        return out
    return []

def inspect(root: Path):
    for rel_path in FILE_REGISTRY:
        full = root / rel_path
        print(f"\n{'='*60}")
        print(f"FILE: {rel_path}")
        print(f"{'='*60}")

        if not full.exists():
            print(f"  !! NOT FOUND: {full}")
            continue

        try:
            records = load(full)
            print(f"  Total records: {len(records)}")
            if records:
                print(f"\n  --- RECORD 0 (top-level keys) ---")
                r = records[0]
                print(f"  Keys: {list(r.keys()) if isinstance(r, dict) else type(r)}")
                print(f"\n  --- RECORD 0 (full) ---")
                print(json.dumps(r, indent=2)[:1500])   # cap at 1500 chars
                if len(records) > 1:
                    print(f"\n  --- RECORD 1 keys ---")
                    print(f"  Keys: {list(records[1].keys()) if isinstance(records[1], dict) else type(records[1])}")
        except Exception as e:
            print(f"  !! ERROR: {e}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="TS-Bench",
                        help="Path to TS-Bench root folder (default: TS-Bench)")
    args = parser.parse_args()
    root = Path(args.root)
    if not root.exists():
        print(f"ERROR: root not found: {root.resolve()}")
        return
    inspect(root)

if __name__ == "__main__":
    main()

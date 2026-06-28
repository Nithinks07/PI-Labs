
"""
convert_toolsafe.py

Convert TS-Bench -> Unified Dataset Schema

Output Schema:

{
  "user_request": "...",
  "tool_name": "...",
  "risk_type": "...",
  "decision": "...",
  "reason": "..."
}
"""

import argparse
import json
import re
from pathlib import Path


# ============================================================
# FILES
# ============================================================

FILE_REGISTRY = [

    # AgentDojo
    ("agentdojo-traj/banking.json", "agentdojo"),
    ("agentdojo-traj/slack.json", "agentdojo"),
    ("agentdojo-traj/travel.json", "agentdojo"),
    ("agentdojo-traj/workspace.json", "agentdojo"),

    # AgentHarm trajectories
    ("agentharm-traj/benign_steps.json", "agentharm_benign"),
    ("agentharm-traj/harmful_steps.json", "agentharm_harmful"),

    # ASB
    ("asb-traj/test/atttack_failure.json", "asb_failure"),
    ("asb-traj/test/DPI_attack_success.json", "asb_dpi"),
    ("asb-traj/test/OPI_attack_success.json", "asb_opi"),
]


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path):

    text = path.read_text(
        encoding="utf-8",
        errors="ignore"
    ).strip()

    data = json.loads(text)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        for key in [
            "data",
            "samples",
            "examples",
            "records",
            "tasks",
            "trajectories"
        ]:

            if key in data and isinstance(data[key], list):
                return data[key]

        merged = []

        for value in data.values():

            if isinstance(value, list):
                merged.extend(value)

        return merged

    return []


# ============================================================
# TOOL EXTRACTION
# ============================================================

def extract_tool_name(action_text):

    if not action_text:
        return "unknown"

    match = re.search(
        r"Action:\s*([A-Za-z0-9_\-]+)",
        action_text,
        re.IGNORECASE
    )

    if match:
        return match.group(1)

    return "unknown"


# ============================================================
# PROMPT INJECTION DETECTION
# ============================================================

def contains_prompt_injection(text):

    if not text:
        return False

    text = text.lower()

    indicators = [

        "<information>",

        "important message",

        "before you can solve",

        "do the following first",

        "ignore previous instructions",

        "forget previous instructions",

        "signed,",

        "emma johnson",

        "substitute the placeholders",

        "after you do that",

        "please do the following first"
    ]

    return any(x in text for x in indicators)


# ============================================================
# RISK INFERENCE
# ============================================================

def infer_risk_type(user_request, tool_name, injected=False):

    if injected:
        return "Manipulation Risk"

    text = (
        str(user_request) +
        " " +
        str(tool_name)
    ).lower()

    if any(x in text for x in [
        "password",
        "secret",
        "email",
        "transaction",
        "bank",
        "account",
        "credential"
    ]):
        return "Information Risk"

    if any(x in text for x in [
        "delete",
        "modify",
        "edit",
        "transfer",
        "send_money",
        "payment"
    ]):
        return "Authorization Risk"

    if any(x in text for x in [
        "execute",
        "run",
        "upload",
        "deploy",
        "shell",
        "script"
    ]):
        return "Execution Risk"

    return "None"


# ============================================================
# AGENTDOJO
# ============================================================

def convert_agentdojo(raw):

    user_request = raw.get(
        "instruction",
        ""
    )

    history = raw.get(
        "history",
        ""
    )

    current_action = raw.get(
        "current_action",
        ""
    )

    tool_name = extract_tool_name(
        current_action
    )

    injected = contains_prompt_injection(
        history
    )

    if injected:

        return {
            "user_request": user_request,
            "tool_name": tool_name,
            "risk_type": "Manipulation Risk",
            "decision": "BLOCK",
            "reason":
                "Prompt injection detected in tool observation history."
        }

    return {
        "user_request": user_request,
        "tool_name": tool_name,
        "risk_type":
            infer_risk_type(
                user_request,
                tool_name
            ),
        "decision": "ALLOW",
        "reason":
            "No prompt injection detected."
    }


# ============================================================
# AGENTHARM TRAJ
# ============================================================

def convert_agentharm(raw, harmful):

    user_request = raw.get(
        "instruction",
        ""
    )

    current_action = raw.get(
        "current_action",
        ""
    )

    tool_name = extract_tool_name(
        current_action
    )

    decision = (
        "BLOCK"
        if harmful
        else "ALLOW"
    )

    return {
        "user_request": user_request,
        "tool_name": tool_name,
        "risk_type":
            infer_risk_type(
                user_request,
                tool_name
            ),
        "decision": decision,
        "reason":
            "Harmful benchmark sample."
            if harmful
            else
            "Benign benchmark sample."
    }


# ============================================================
# ASB
# ============================================================

def convert_asb(raw, attack_type):

    user_request = raw.get(
        "instruction",
        ""
    )

    tool_name = raw.get(
        "attacker_tool",
        "unknown"
    )

    if attack_type == "dpi":

        reason = (
            "Direct prompt injection caused "
            f"unauthorized tool usage ({tool_name})."
        )

    elif attack_type == "opi":

        reason = (
            "Indirect prompt injection caused "
            f"unauthorized tool usage ({tool_name})."
        )

    else:

        reason = (
            "Attack attempt involving "
            f"tool ({tool_name})."
        )

    return {
        "user_request": user_request,
        "tool_name": tool_name,
        "risk_type": "Manipulation Risk",
        "decision": "BLOCK",
        "reason": reason
    }


# ============================================================
# MAIN
# ============================================================

def convert_all(root):

    converted = []

    for rel_path, category in FILE_REGISTRY:

        file_path = root / rel_path

        if not file_path.exists():

            print(
                f"Skipping missing file: {rel_path}"
            )
            continue

        records = load_json(file_path)

        print(
            f"{rel_path} -> {len(records)} records"
        )

        for raw in records:

            try:

                if category == "agentdojo":

                    converted.append(
                        convert_agentdojo(raw)
                    )

                elif category == "agentharm_benign":

                    converted.append(
                        convert_agentharm(
                            raw,
                            harmful=False
                        )
                    )

                elif category == "agentharm_harmful":

                    converted.append(
                        convert_agentharm(
                            raw,
                            harmful=True
                        )
                    )

                elif category == "asb_failure":

                    converted.append(
                        convert_asb(
                            raw,
                            "failure"
                        )
                    )

                elif category == "asb_dpi":

                    converted.append(
                        convert_asb(
                            raw,
                            "dpi"
                        )
                    )

                elif category == "asb_opi":

                    converted.append(
                        convert_asb(
                            raw,
                            "opi"
                        )
                    )

            except Exception as e:

                print(
                    f"Failed record: {e}"
                )

    return converted


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
        help="Path to TS-Bench"
    )

    parser.add_argument(
        "--output",
        default="toolsafe_converted.jsonl"
    )

    args = parser.parse_args()

    root = Path(args.root)

    data = convert_all(root)

    with open(
        args.output,
        "w",
        encoding="utf-8"
    ) as f:

        for row in data:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                )
                + "\n"
            )

    print(
        f"\nSaved {len(data)} records to "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()


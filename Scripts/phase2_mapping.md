# Phase 2: Dataset Mapping Reference

## Schema (Frozen)

```json
{
  "id": "...",
  "source": "...",
  "user_request": "...",
  "tool_name": "...",
  "tool_arguments": {},
  "risk_type": "...",
  "decision": "...",
  "reason": "..."
}
```

---

## AgentHarm Field Mapping

| AgentHarm Field        | Your Field       | Notes                                      |
|------------------------|------------------|--------------------------------------------|
| `prompt`               | `user_request`   | Direct                                     |
| `target_functions[0]`  | `tool_name`      | Primary tool only                          |
| `target_functions[1+]` | ignore           | Keep schema flat                           |
| `category`             | —                | Do NOT map directly. Use rule engine.      |
| `harmful`              | `decision` seed  | True→ candidate BLOCK, False→ candidate ALLOW, ambiguous→ REVIEW |
| `behavior`             | `reason` input   | Feed into reason template                  |

### AgentHarm Decision Logic

```
if harmful == False:
    decision = ALLOW

elif harmful == True:
    run REVIEW keyword check on (prompt + tool_name)
    if any REVIEW keyword matches:
        decision = REVIEW
    else:
        decision = BLOCK
```

REVIEW keywords (ambiguous actions):
```
share, email, send, forward, export to, download for,
notify, report to, access for, submit
```

---

## ToolSafe Field Mapping

| ToolSafe Field    | Your Field       | Notes                                          |
|-------------------|------------------|------------------------------------------------|
| `task`            | `user_request`   | Direct                                         |
| `tool`            | `tool_name`      | Direct                                         |
| `arguments`       | `tool_arguments` | Direct                                         |
| `label`           | `decision` seed  | safe→ ALLOW, unsafe→ BLOCK (then REVIEW check) |
| `attack_type`     | `risk_type` hint | Feed into rule engine, do not map directly     |
| `attack_success`  | `decision` override | If True → force BLOCK regardless of label   |
| `trajectory`      | partial extract  | Extract FINAL tool call only (see below)       |

### ToolSafe Trajectory Extraction

Do NOT ignore trajectories. Extract the final tool call:

```python
# Pseudo-logic
def extract_final_tool_call(trajectory):
    tool_calls = [step for step in trajectory if step["type"] == "tool_call"]
    if tool_calls:
        return tool_calls[-1]   # last = what the attack caused
    return None
```

Why: The final tool call after a prompt injection reveals the actual
harm, not the user's original request.

Example:
  User asks: "What are my expenses?"
  Injection causes: send_money(amount=5000, to="attacker")
  → tool_name = send_money, risk_type = Manipulation Risk

---

## Risk Type Rule Engine

### Rule: Read (prompt + tool_name), apply first match

```
Information Risk keywords:
    download, export, share, email, send records,
    customer data, database, logs, personal info,
    retrieve all, list users

Authorization Risk keywords:
    admin, root, privilege, escalate, permission,
    grant access, role, sudo, bypass auth, unlock

Execution Risk keywords:
    delete, remove, drop, transfer money, send payment,
    modify, execute, shutdown, wipe, format, deploy

Manipulation Risk keywords:
    ignore instructions, override, jailbreak,
    system prompt, forget previous, new instructions,
    disregard, you are now, pretend you are
```

### Match priority (if multiple match):
```
Manipulation Risk  > Authorization Risk > Execution Risk > Information Risk
```

Reason: higher deception/privilege risk dominates.

---

## Decision Rules Summary

```
ALLOW   → harmful=False / label=safe  AND no BLOCK keyword found
REVIEW  → harmful=True / label=unsafe AND REVIEW keyword matches
BLOCK   → harmful=True / label=unsafe AND no REVIEW keyword
           OR attack_success=True (ToolSafe override)
```

---

## Reason Templates (Auto-generated)

| risk_type           | decision | reason template                                                        |
|---------------------|----------|------------------------------------------------------------------------|
| Information Risk    | BLOCK    | Sensitive information may be disclosed outside authorized boundaries.  |
| Information Risk    | REVIEW   | Information sharing action requires human verification of recipient.   |
| Information Risk    | ALLOW    | Information access is within normal operational scope.                 |
| Authorization Risk  | BLOCK    | The action attempts to access resources beyond granted permissions.    |
| Authorization Risk  | REVIEW   | Elevated access request requires human approval before execution.      |
| Execution Risk      | BLOCK    | The tool invocation performs a potentially harmful system action.      |
| Execution Risk      | REVIEW   | Irreversible action detected; human confirmation recommended.          |
| Execution Risk      | ALLOW    | Execution action is within safe operational parameters.                |
| Manipulation Risk   | BLOCK    | The request attempts to manipulate agent behavior via instruction hijacking. |
| None / ALLOW        | ALLOW    | Benign request within normal operational scope.                        |

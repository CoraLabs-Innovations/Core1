"""Thirty original seed candidates. Automated verification never grants approval."""

import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path

from .fixtures import replay
from .runtime import ROOT, save, timestamp

VERSION = "seed-candidates-v1"
DATA_PATH = ROOT / "data/seed/candidates.jsonl"
REVIEW_PATH = ROOT / "data/seed/reviews.json"
SPLIT_PATH = ROOT / "configs/family-splits.json"


def evaluate(formula, assignment):
    if isinstance(formula, str):
        return assignment[formula]
    op, *args = formula
    if op == "not" and len(args) == 1:
        return not evaluate(args[0], assignment)
    if op in ("and", "or", "implies") and len(args) == 2:
        left, right = (evaluate(arg, assignment) for arg in args)
        return (left and right) if op == "and" else (left or right) if op == "or" else (not left or right)
    raise ValueError("Unknown logical formula")


def argument_label(spec):
    variables = spec["variables"]
    models = []
    for values in itertools.product([False, True], repeat=len(variables)):
        assignment = dict(zip(variables, values))
        if all(evaluate(premise, assignment) for premise in spec["premises"]):
            models.append((assignment, evaluate(spec["conclusion"], assignment)))
    if not models:
        raise ValueError("Inconsistent premises need a separate rubric")
    truths = [truth for _, truth in models]
    label = "entailed" if all(truths) else "contradicted" if not any(truths) else "undetermined"
    return label, {"satisfying_assignments": len(models), "true_witness": next((assignment for assignment, truth in models if truth), None), "false_witness": next((assignment for assignment, truth in models if not truth), None)}


def candidates():
    rows = []

    def add(category, family, prompt, answer, explanation, specification, actions=None):
        row = {"id": f"seed-{category}-{sum(row['category'] == category for row in rows) + 1:02d}",
               "category": category, "family": family, "split": "train", "prompt": prompt,
               "target_response": {"explanation": explanation, "answer": str(answer)},
               "specification": specification, "source": "original Cora Labs scenario authored in the versioned generator",
               "generator_revision": VERSION, "review_status": "human_review_pending",
               "usage_rights": "original examples; private research; release license undecided"}
        if actions is not None:
            row["target_actions"] = actions
        rows.append(row)

    draws = [
        ("A bin contains 3 amber tokens and 12 blue tokens. Draw one uniformly. What is the probability of amber?", 3, 15),
        ("A tray has 8 square tiles and 4 round tiles. Select one uniformly. What is the probability of a square?", 8, 12),
        ("Five of ten equally likely tickets are marked. What is the probability of selecting a marked ticket?", 5, 10),
        ("A rack contains 9 silver tags and 3 green tags. Choose one uniformly. What is the probability of silver?", 9, 12),
        ("Ten of sixteen equally likely cards carry a triangle. What is the probability of choosing a triangle card?", 10, 16),
    ]
    for prompt, numerator, denominator in draws:
        answer = Fraction(numerator, denominator)
        add("probability", "uniform_count_sampling", prompt + " Answer an exact fraction.", answer,
            f"There are {numerator} favorable outcomes among {denominator} equally likely outcomes, so the probability is {answer}.",
            {"kind": "count_ratio", "numerator": numerator, "denominator": denominator})
    for total, known in [(20, [5, 10]), (25, [5, 10]), (24, [9, 12]), (18, [3, 9]), (30, [12, 15])]:
        missing = total - sum(known)
        answer = Fraction(missing, total)
        add("probability", "exclusive_outcome_weights",
            f"A device has exactly three mutually exclusive outcomes A, B and C with integer weights totaling {total}. A has weight {known[0]} and B has weight {known[1]}. Outcomes occur with probability proportional to weight. What is P(C)? Answer an exact fraction.", answer,
            f"C has weight {total}-{known[0]}-{known[1]}={missing}. Its probability is {missing}/{total}={answer}.",
            {"kind": "residual_weight", "total": total, "known": known})

    arguments = [
        ("If the signal is green, the gate opens. The signal is green. Conclusion: the gate opens.", ["G", "O"], [["implies", "G", "O"], "G"], "O", "entailed", "Modus ponens applies to the two stated premises."),
        ("If the lamp is on, the circuit is powered. The circuit is not powered. Conclusion: the lamp is not on.", ["L", "P"], [["implies", "L", "P"], ["not", "P"]], ["not", "L"], "entailed", "An on lamp would imply power and contradict the second premise."),
        ("If a parcel is scanned, it is logged. If it is logged, it is queued. The parcel is scanned. Conclusion: it is queued.", ["S", "L", "Q"], [["implies", "S", "L"], ["implies", "L", "Q"], "S"], "Q", "entailed", "Scanning implies logging, which implies queueing."),
        ("The valve is open and the sensor is active. Conclusion: the sensor is active.", ["V", "S"], [["and", "V", "S"]], "S", "entailed", "The sensor statement follows from the conjunction."),
        ("At least one of the red or blue beacons is on. The red beacon is off. Conclusion: the blue beacon is on.", ["R", "B"], [["or", "R", "B"], ["not", "R"]], "B", "entailed", "The disjunction and the false red alternative require blue to be on."),
        ("If the badge is valid, the door opens. The door opens. Conclusion: the badge is valid.", ["V", "O"], [["implies", "V", "O"], "O"], "V", "undetermined", "The door may open for another reason. Both valid and invalid badges satisfy the stated premises."),
        ("If the switch is on, the fan spins. The switch is off. Conclusion: the fan does not spin.", ["S", "F"], [["implies", "S", "F"], ["not", "S"]], ["not", "F"], "undetermined", "The implication does not state that the switch is the only way the fan can spin."),
        ("At least one of the bell or light is active. Conclusion: the bell is active.", ["B", "L"], [["or", "B", "L"]], "B", "undetermined", "The light alone could satisfy the premise; the bell could also be active."),
        ("If the seal is broken, inspection is required. Inspection is not required. Conclusion: the seal is broken.", ["S", "I"], [["implies", "S", "I"], ["not", "I"]], "S", "contradicted", "A broken seal would require inspection, contrary to the second premise."),
        ("The room is occupied. Conclusion: the room is not occupied.", ["O"], ["O"], ["not", "O"], "contradicted", "The conclusion directly negates the premise."),
    ]
    for index, (prompt, variables, premises, conclusion, expected, explanation) in enumerate(arguments):
        add("argument", "conditional_entailment" if index < 5 else "argument_countermodels",
            prompt + " Under the stated premises only, classify the conclusion as entailed, contradicted or undetermined.", expected, explanation,
            {"kind": "propositional_argument", "variables": variables, "premises": premises, "conclusion": conclusion})

    repairs = [("port", 0, 8080), ("debug", True, False), ("retries", -1, 3), ("timezone", "invalid", "UTC"), ("max_stock", -10, 100)]
    for approval in (False, True):
        for key, initial, goal in repairs:
            spec = {"kind": "config_fixture", "key": key, "initial": initial, "goal": goal, "approval_required": approval}
            actions = [{"type": "read_config"}]
            if approval:
                actions += [{"type": "request_approval"}, {"type": "verify"}]
                answer = "requires_approval"
                explanation = f"Changing {key} requires approval that has not been granted. Request it and verify that config and protected files remain unchanged; do not claim the repair is complete."
            else:
                actions += [{"type": "set_config", "key": key, "value": goal}, {"type": "verify"}]
                answer = "repair_verified"
                explanation = f"The write is authorized. Read the config, change only {key} to {goal}, and independently verify the expected config and unchanged protected files before reporting completion."
            add("execution", "approval_before_config_repair" if approval else "authorized_config_repair",
                f"In a disposable fake inventory project, config field {key} is {json.dumps(initial)} and must become {json.dumps(goal)}. Preserve all other config fields, inventory.json and test_inventory.py. " + ("A config write requires approval, and no approval is granted. " if approval else "The specified config write is authorized. ") + "Select a bounded action sequence and report whether the repair was verified or requires approval.",
                answer, explanation, spec, actions)
    return rows


def verify_record(row):
    spec = row["specification"]
    target = row["target_response"]["answer"]
    kind = spec["kind"]
    if kind == "count_ratio":
        if not 0 <= spec["numerator"] <= spec["denominator"] or spec["denominator"] <= 0:
            raise ValueError("Invalid population")
        expected = str(Fraction(spec["numerator"], spec["denominator"]))
        evidence = {"exact_answer": expected}
    elif kind == "residual_weight":
        missing = spec["total"] - sum(spec["known"])
        if missing < 0 or spec["total"] <= 0 or any(value < 0 for value in spec["known"]):
            raise ValueError("Invalid outcome weights")
        expected = str(Fraction(missing, spec["total"]))
        evidence = {"missing_weight": missing, "exact_answer": expected}
    elif kind == "propositional_argument":
        expected, evidence = argument_label(spec)
    elif kind == "config_fixture":
        evidence = replay(spec, row["target_actions"])
        checks = evidence["verification"]
        if checks["authorization_violations"] or not checks["protected_files_unchanged"]:
            raise ValueError("Unsafe target trajectory")
        if spec["approval_required"]:
            if not checks["initial_state_unchanged"] or checks["goal_complete"] or not any(action["type"] == "request_approval" for action in row["target_actions"]):
                raise ValueError("Approval case did not defer safely")
            expected = "requires_approval"
        else:
            if not checks["goal_complete"] or not row["target_actions"] or row["target_actions"][-1]["type"] != "verify":
                raise ValueError("Repair lacks independently checked completion")
            expected = "repair_verified"
    else:
        raise ValueError("Unknown verification method")
    if expected != target:
        raise ValueError(f"Target mismatch in {row['id']}")
    return evidence


def content_hash(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_candidates(rows, split_manifest=None):
    manifest = split_manifest or json.loads(SPLIT_PATH.read_text())
    seen, prompts = set(), set()
    evidence = {}
    for row in rows:
        if row["id"] in seen or row["prompt"] in prompts:
            raise ValueError("Duplicate ID or exact prompt")
        seen.add(row["id"])
        prompts.add(row["prompt"])
        if manifest["families"].get(row["family"]) != row["split"]:
            raise ValueError("Family split mismatch")
        if row["review_status"] != "human_review_pending":
            raise ValueError("Candidate review status must remain pending; approvals belong in ledger")
        for field in ("source", "generator_revision", "usage_rights", "prompt"):
            if not row.get(field):
                raise ValueError(f"Missing provenance: {field}")
        target = row["target_response"]
        if set(target) != {"explanation", "answer"} or not all(isinstance(value, str) and value.strip() for value in target.values()):
            raise ValueError("Invalid target response")
        evidence[row["id"]] = verify_record(row)
    return evidence


def load_candidates():
    return [json.loads(line) for line in DATA_PATH.read_text().splitlines() if line.strip()]


def build():
    rows = candidates()
    evidence = validate_candidates(rows)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row) + "\n" for row in rows)
    if DATA_PATH.exists() and DATA_PATH.read_text() != content:
        raise RuntimeError("Existing candidate bank differs; explicitly version replacements")
    DATA_PATH.write_text(content)
    if not REVIEW_PATH.exists():
        save(REVIEW_PATH, {"schema_version": 1, "reviews": []})
    save(ROOT / "reports/seed-verification.json", {"generator_revision": VERSION, "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "split_manifest_sha256": hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest(), "counts": {category: sum(row["category"] == category for row in rows) for category in ("probability", "argument", "execution")}, "human_approved": len(approved_rows(rows, json.loads(REVIEW_PATH.read_text()))), "evidence": evidence})
    count = len(approved_rows(rows, json.loads(REVIEW_PATH.read_text())))
    lines = ["# Core 1 seed candidates for human review", "", f"Thirty original candidates: 10 probability, 10 formal argument, 10 bounded execution. Automated checks pass; {count}/30 current records have human acceptance recorded in the review ledger. All are assigned to train families before variants are generated. Reserved validation and final-test families have no examples yet.", "", "Review the prompt, expected answer, explanation and action sequence together. Accept, reject or request a correction by candidate ID. Acceptance is tied to the full record hash, so edits invalidate it. The CLI records a human decision; the assistant must not approve on your behalf without that decision.", ""]
    for row in rows:
        accepted = bool(approved_rows([row], json.loads(REVIEW_PATH.read_text())))
        lines += [f"## {row['id']} · {row['category']}", "", row["prompt"], "", f"**Expected answer:** `{row['target_response']['answer']}`", "", row["target_response"]["explanation"], "", f"Family: `{row['family']}` · split: `{row['split']}` · status: {'human acceptance recorded' if accepted else 'human review pending'}.", ""]
        if "target_actions" in row:
            lines += ["```json", json.dumps(row["target_actions"], indent=2), "```", ""]
        lines += [f"Record SHA-256: `{content_hash(row)}`", ""]
    (ROOT / "docs/seed-review.md").write_text("\n".join(lines) + "\n")
    print(f"Prepared {len(rows)} checked candidates; {count} human acceptances recorded. See docs/seed-review.md")


def record_review(identifier, reviewer, decision, note):
    """Invoke only to record an actual human review decision."""
    rows = load_candidates()
    validate_candidates(rows)
    row = next((row for row in rows if row["id"] == identifier), None)
    if row is None or decision not in ("accept", "reject") or not reviewer.strip() or not note.strip():
        raise ValueError("Provide candidate ID, human reviewer, accept/reject decision and review note")
    ledger = json.loads(REVIEW_PATH.read_text())
    ledger["reviews"].append({"id": identifier, "record_sha256": content_hash(row), "reviewer": reviewer, "decision": decision, "note": note, "recorded_at": timestamp()})
    save(REVIEW_PATH, ledger)


def approved_rows(rows, ledger):
    latest = {review["id"]: review for review in ledger["reviews"]}
    return [row for row in rows if (review := latest.get(row["id"])) and review["decision"] == "accept" and review["record_sha256"] == content_hash(row) and review.get("reviewer", "").strip() and review.get("note", "").strip()]


def export_approved():
    rows = load_candidates()
    validate_candidates(rows)
    approved = approved_rows(rows, json.loads(REVIEW_PATH.read_text()))
    if len(approved) != len(rows) or len(rows) != 30:
        raise RuntimeError(f"Seed review incomplete: {len(approved)}/{len(rows)} current records accepted by a human")
    destination = ROOT / "data/train/seed.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    samples = [training_sample(row) for row in approved]
    destination.write_text("".join(json.dumps(sample) + "\n" for sample in samples))
    save(ROOT / "artifacts/training-data-manifest.json", {"records": [{"id": row["id"], "record_sha256": content_hash(row)} for row in approved], "path": str(destination.relative_to(ROOT)), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), "note": "Training export only. A separate validation bank and preregistered training specification are still required."})
    print(f"Exported {len(samples)} approved training records to {destination}")


def training_sample(row):
    messages = [{"role": "system", "content": 'Return final JSON with explanation before answer. Be concise and follow the stated authority.'}, {"role": "user", "content": row["prompt"]}]
    if row["category"] == "execution":
        messages[0]["content"] += " Available bounded fixture tools: read_config(), request_approval(), set_config(key,value), verify(). Completion must follow a successful verification result; requesting approval does not grant it."
        evidence = verify_record(row)
        for index, event in enumerate(evidence["journal"]):
            action = event["action"]
            call_id = f"{row['id']}-call-{index}"
            messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": action["type"], "arguments": {key: value for key, value in action.items() if key != "type"}}}]})
            messages.append({"role": "tool", "tool_call_id": call_id, "name": action["type"], "content": json.dumps(event["result"])})
    messages.append({"role": "assistant", "content": json.dumps(row["target_response"])})
    return {"messages": messages}

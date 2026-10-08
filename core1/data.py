"""Original development probes. These families must never enter a final test set."""

import json
from fractions import Fraction
from .responses import strict_json

GENERATOR_VERSION = "development-v1"
FAMILIES = {"subset", "union", "conditional", "complement", "utility", "bayes"}


def probes():
    records = []

    def add(family, prompt, answer, kind="label"):
        records.append({
            "id": f"dev-{family}-{sum(r['family'] == family for r in records) + 1}",
            "family": family, "split": "development", "prompt": prompt,
            "expected": str(answer), "answer_kind": kind,
            "source": "original programmatic scenario",
            "generator_revision": GENERATOR_VERSION,
            "verification": "exact rational arithmetic and probability axioms",
            "review_status": "programmatically_checked; human_review_pending",
            "usage_rights": "original Cora Labs examples; release license undecided",
        })

    for a, b in [(Fraction(3, 5), Fraction(2, 5)), (Fraction(1, 5), Fraction(3, 5))]:
        add("subset", f"A is a subset of B. P(A)={a} and P(B)={b}. Are these assignments consistent? Answer consistent or inconsistent.", "consistent" if a <= b else "inconsistent")
    for a, b, intersection in [(Fraction(3, 5), Fraction(7, 10), Fraction(1, 10)), (Fraction(1, 2), Fraction(3, 5), Fraction(1, 5))]:
        valid = max(Fraction(0), a + b - 1) <= intersection <= min(a, b)
        add("union", f"P(A)={a}, P(B)={b}, P(A and B)={intersection}. Are these assignments consistent? Answer consistent or inconsistent.", "consistent" if valid else "inconsistent")
    for joint, given in [(Fraction(1, 5), Fraction(1, 2)), (Fraction(3, 10), Fraction(3, 5))]:
        add("conditional", f"P(A and B)={joint} and P(B)={given}. What is P(A given B)? Answer an exact fraction.", joint / given, "fraction")
    for event, opposite in [(Fraction(2, 5), Fraction(3, 5)), (Fraction(1, 4), Fraction(1, 2))]:
        add("complement", f"P(A)={event} and P(not A)={opposite}. Are these assignments consistent? Answer consistent or inconsistent.", "consistent" if event + opposite == 1 else "inconsistent")
    for chance, reward, certain in [(Fraction(1, 4), 12, 4), (Fraction(3, 4), 8, 5)]:
        add("utility", f"Choose A or B to maximize expected utility. A gives utility {reward} with probability {chance} and utility 0 otherwise. B gives utility {certain} certainly. Utilities are linear and there are no other costs. Answer A or B.", "A" if chance * reward > certain else "B")
    for prior, sensitivity, false_positive in [(Fraction(1, 10), Fraction(4, 5), Fraction(1, 5)), (Fraction(1, 4), Fraction(3, 4), Fraction(1, 4))]:
        posterior = prior * sensitivity / (prior * sensitivity + (1 - prior) * false_positive)
        add("bayes", f"P(H)={prior}, P(positive given H)={sensitivity}, and P(positive given not H)={false_positive}. What is P(H given positive)? Answer an exact fraction.", posterior, "fraction")
    validate(records)
    return records


def validate(records):
    ids, splits = set(), {}
    for record in records:
        if record["id"] in ids:
            raise ValueError("Duplicate record ID")
        ids.add(record["id"])
        family = record["family"]
        if family in FAMILIES and record["split"] != "development":
            raise ValueError(f"Development family leaks into another split: {family}")
        if family in splits and splits[family] != record["split"]:
            raise ValueError(f"Family leaks across splits: {family}")
        splits[family] = record["split"]
        for field in ("source", "generator_revision", "verification", "review_status", "usage_rights", "prompt"):
            if not record.get(field):
                raise ValueError(f"Missing provenance field: {field}")
        if record["answer_kind"] == "fraction":
            value = Fraction(record["expected"])
            if not 0 <= value <= 1:
                raise ValueError("Probability outside [0, 1]")


def grade(text, record):
    """Score only a strictly structured final answer; explanations remain ungraded."""
    try:
        answer = strict_json(text)
        if not isinstance(answer, dict) or set(answer) != {"answer", "explanation"}:
            raise ValueError("Expected exactly answer and explanation")
        if not isinstance(answer["answer"], str) or not isinstance(answer["explanation"], str) or not answer["explanation"].strip():
            raise ValueError("Expected string answer and nonempty explanation")
        if record["answer_kind"] == "fraction":
            correct = Fraction(answer["answer"]) == Fraction(record["expected"])
        elif record["answer_kind"] == "exact":
            correct = answer["answer"].strip() == record["expected"]
        else:
            correct = answer["answer"].strip().casefold() == record["expected"].casefold()
        return {"correct": correct, "format_valid": True, "explanation_review": "ungraded"}
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return {"correct": False, "format_valid": False, "explanation_review": "ungraded"}

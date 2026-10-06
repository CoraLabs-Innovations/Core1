"""Versioned prompt controls. Run metadata freezes the exact strings used."""

PLAIN = 'Return only valid JSON with exactly two string fields: "answer" and "explanation". Give a concise explanation.'
CHECKED = PLAIN + " Check the stated assumptions, probability bounds, and relevant equations before choosing the answer. Use exact arithmetic. Do not invent assumptions."
PROMPTS = {
    "plain": PLAIN,
    "checked": CHECKED,
    "answer_first": PLAIN + ' Put the "answer" field first, followed by "explanation".',
    "explanation_first": PLAIN + ' Put the "explanation" field first, followed by "answer".',
}

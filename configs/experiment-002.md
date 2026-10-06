# Experiment 002: final-answer order control

Established October 6, 2026, before this experiment's inference.

Experiment 001 often returned a wrong answer field followed by an explanation that reached a different result. This diagnostic asks whether emitting the explanation before the answer improves strict final-answer correctness without changing the model or output-token budget.

Compare `answer_first` and `explanation_first` on the same twelve development probes. Instructions differ only in field order. Keep the pinned checkpoint, seed 17, temperature zero, thinking disabled, 192-token cap, 64-token prefill steps and existing resource limits. Alternate modes within each case. Record exact prompt strings and this specification's hash in run metadata.

Primary metric: paired strict final-answer correctness. Report format failures, truncations, output tokens, latency and actual emitted field order separately. Explanations remain ungraded. If the model ignores field order, report that rather than interpreting the run as a successful order intervention.

These cases have already been inspected during development. This is an explicitly post-baseline diagnostic, not a new held-out test or evidence of weight-learning improvement. Preserve Experiment 001. Any gain can motivate a stronger prompt-only control before adapter training, but cannot establish generalization.

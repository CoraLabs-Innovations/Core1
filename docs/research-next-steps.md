# Core1: next research decision after experiments 008–012

October 11, 2026. This is a proposed work plan, not a completed experiment or approved new training dataset.

## Established

Linux CPU inference, guarded execution, complete-trajectory LoRA updates, optimizer/RNG checkpoint restoration and fresh-process adapter loading work. Those are engineering results. No learned capability improvement has been demonstrated.

The small development set benefits from a 768-token thinking protocol (9/12 versus 7/12 direct answers), at approximately 63 times the observed CPU generation time. The corresponding retention control fails readiness (6/12, including 0/4 strings). Every unsuccessful thinking-retention response runs out of tokens before a final answer. These observations motivate studying completion efficiency, not making the benchmark easier.

## What must not happen

- Do not replace failed retention questions with ones the model can answer, silently increase the budget, discard truncations or grade reasoning fragments as final answers
- Do not call tests already used for selecting protocols an unseen final benchmark
- Do not mix MLX 4-bit and CPU BF16 outcomes into a learned-improvement claim
- Do not enlarge training merely because four mechanical optimizer updates succeeded
- Do not manufacture human approval for new or rewritten training traces

## Next validation design, before spending on more training

1. Audit checkpoint/tokenizer provenance and implementation fidelity against the pinned official artifacts. Preserve load metadata and the existing model-content hashes; separate any implementation repair from model selection or training. No arbitrary remote code or additional paid service is needed for this audit.
2. Design a larger, independently generated evaluation bank with arithmetic, string operations, list operations, probability and bounded decision tasks. Prespecify family counts, difficulty ranges, deterministic reference solvers and tests for those solvers. Include edge cases. Validate instructions and answer formats before running the model; keep source-family overlap and limitations explicit.
3. Separate protocol development, retention monitoring and locked final evaluation. Freeze generation seeds, instance hashes, scoring rules, budget, decoding settings and all planned comparisons before model outputs. Do not reveal or execute final-test instances while choosing a protocol. A new bank is not automatically proof of independence; document how it avoids reuse of the observed questions and templates.
4. Treat completion rate and cost as primary outcomes alongside exact accuracy: complete-final-answer rate, per-family accuracy, actual generated tokens, wall time, peak RSS and truncation. Report accuracy at matched token caps AND actual-compute cost. If a common protocol cannot finish basic controls within the declared budget, record that rather than adjusting thresholds after seeing results.
5. Only then declare a trained-versus-untouched comparison using the same checkpoint, backend, prompt, decoding and inference budget. The existing approved seeds may support a narrowly bounded experiment. Additional concise-reasoning or tool traces must be presented for genuine human review before training. Keep training-data changes separate from inference-protocol changes.

## Decision gates

- Provenance or runtime discrepancy: fix and revalidate the implementation under a new declared attempt, without overwriting historical evidence
- Baseline still cannot meet preregistered validity/completion requirements: pause a preservation claim; compare a separately declared candidate or investigate an explicitly budgeted completion intervention using development data only
- Baseline valid and training data genuinely approved: run a small fixed training plan with frozen untouched and trained controls, include all tasks, and stop on resource guards
- Improvement only from extra thinking: report an inference-cost trade-off, not a learned gain
- No improvement: keep the negative result and change one declared factor in a new experiment, rather than repeating the same held-out test until it passes

No new paid compute, hosted service, public release, merge, model selection, final benchmark execution or expanded training is established by this plan. Current evidence remains in the private draft PR and research bundle for review.

## Literature-informed update, October 11

The requested primary-source review is now in `docs/literature-review-2026-10-11.md`. It changes the immediate priority: first distinguish total-output truncation from an explicit reasoning-to-answer transition. Test a reserved-answer controller on development data, preserving a fixed total token allowance and reporting all additional compute. This does not relax the failed retention gate or authorize retuning that bank. Model-appropriate sampled thinking and concise verified supervision follow as separate declared comparisons.

## Controlled completion result

Experiment013 is now complete:11/12 development answers correct and12/12 complete, versus9/12 correct and complete in the historical768-token thinking control. Two paired wins, no losses; no training. The fixed total response cap includes controller-injected delimiters, while the second-call prefill is recorded separately. The remaining error is a completed wrong answer. Preserve this as development evidence and validate independently before any learning or preservation claim; do not retune the failed retention bank. Full evidence: `reports/controlled-completion-013.md`.

## Fresh synthetic validation (014)

The unchanged controller scored5/12 correct and completed8/12 on twelve fresh probability scenarios; ordinary greedy thinking exhausted768tokens on all12. Five paired wins, no losses, but absolute reliability remains poor. All12 controller cases required forced closure; four still truncated afterward, and three completed answers were wrong or malformed. This is narrow synthetic near-transfer, authored and programmatically checked by the same assistant, not independent human review. The runtime interruption and unchanged recovery are fully documented in `reports/synthetic-transfer-014.md`.

The favorable relative pilot criterion passed, but a weak, systematically truncating baseline limits the conclusion. Before larger training, compare a separately declared model-appropriate sampled-thinking policy and direct-answer baseline; distinguish protocol choice from learning and keep this observed validation bank out of final-test claims. Do not tune final-answer reserves until this bank passes. Any future training comparison needs a credible common inference policy and independently frozen preservation evaluation. No increased compute budget or new human approvals are implied.

## Current direction after experiment 015 (October 12)

The latency-first comparison did not find a practical baseline: direct greedy scored 1/12 with a 2.13-second median; three direct sampled seeds each scored 0/12; all 36 short sampled-thinking responses exhausted the 192-token cap, with median times around 46–47 seconds. See `reports/latency-baselines-015.md`.

After these results, the founder explicitly withdrew the speed requirement at 09:50 UTC. Prioritize accuracy and reliable final-answer completion. Continue recording runtime and actual compute, but do not apply the provisional five-/ten-second gates to future decisions. Preserve experiment 015 as historical evidence rather than changing its criteria retrospectively. Next investigations should audit the inference setup and prompt, and separately declare any more generous reasoning budget or tool-assisted baseline. Expanded training remains held; no extra paid compute, final-test reuse or public release is implied.

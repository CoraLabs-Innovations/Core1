# Frozen synthetic transfer pilot: experiment014

Preregistered October11,2026 before inference at commit141c4e13e8fcbe213912f49666ddff438445d642. Completed 2026-10-11T23:15:33.843667+00:00 with a documented runtime-interruption recovery. Untouched pinned Qwen3.5-2B BF16 CPU; greedy seed17, four threads, same768-token response cap. No training.

## Result

- Ordinary thinking: **0/12 correct**, 0/12 complete
- Reserved-answer controller: **5/12 correct**, 8/12 complete
- Paired wins: 5; paired losses: 0
- Forced reasoning closures: 12; correct after forced closure: 5
- Preregistered favorable-pilot criterion (higher total correctness and no family aggregate regression): **True**

All12 questions remain in each denominator, including truncations and formatting failures. Case outcomes and family totals are in the adjacent JSON report. A forced closing delimiter does not guarantee concise final output: some responses continue explanatory prose after the boundary and exhaust the remaining allowance. Completion and correctness remain separate measures. This tests inference control, not learned capability. The failed experiment012 retention-readiness gate remains in force.

## Scope

Twelve new questions, two per structural family: draws without replacement, first-hit events, random-walk endpoints, conditioned coin counts, conditioned dice sums and redundant components. They differ from the original development templates but share elementary probability reasoning. This is near-transfer on a tiny correlated synthetic set, not a broad benchmark, an independent external review or evidence of novel science. There is no claim that these mathematical structures were absent from pretraining or all earlier training examples.

The same assistant authored and verified scenarios before observing any model outputs. Labels were checked by exhaustive finite-space enumeration against separately calculated constants. Three incorrect draft constants were detected and corrected before freeze. Human review remains pending; no approval records were created. These families are reserved for validation rather than future training/final tests. No old retention bank or final test was read or rerun.

Both arms used fresh workers with alternating order by case index, and the unchanged013 controller with64-token final reserve. No reserve sweep, selection of successful attempts, case replacement or answer extraction from reasoning was used.

## Runtime interruption and recovery

At22:32UTC the execution service reported a transport failure and changed executor key. Nine completed arm responses persisted: baseline cases1–5, controller cases1–4. Controller case5 had no completed response. The original run is preserved as interrupted. An explicit recovery addendum was written before resuming at22:33UTC, preserving every completed response, including failures, and evaluating only missing slots. Original input hashes, model verification, package versions, reported OS, Python, architecture and CPU count matched. Physical host identity and load are not assured. Recovery status and per-case source paths are retained.

The interrupted attempt's compute is unknown. Recorded completed-response time and tokens do not include that wasted partial attempt and therefore undercount total experiment expenditure. This is a recovered experiment, not an uninterrupted fresh replication. Infrastructure interruption is distinct from a model truncation; completed model failures were never retried.

## Compute ledger

|Metric|Ordinary thinking|Controller|
|---|---:|---:|
|Response tokens including injections|9216|8781|
|Completed-attempt generation seconds|1936.81|1882.13|
|Peak RSS,GiB|4.817|4.885|
|Maximum swap growth,MiB|0.00|0.00|
|Truncations|12|4|

Controller model-generated tokens: 8769; injected delimiters: 12; generation calls: 24; summed input-prefix tokens across calls: 10584. The implementation re-prefills, so matched output caps are not matched FLOPs. Timings exclude model loading and the interrupted attempt; no speedup claim is warranted.

## Verification and interpretation

Frozen source,tests,configuration,dependency lock,model manifest and original case-file hashes match both working inputs and archives. Parent scoring rechecked each exact final token span and controller counters. Local suite62tests:61pass and1MLX-only skip; pure environment50pass,12optional skips. Neither case filtering nor a new training run occurred.

The result is descriptive. It does not establish broad generalization, statistical certainty, preserved unrelated capabilities, or actual tool execution. The observation that a delimiter can still be followed by reasoning deserves further study, but tuning on these observed questions would make them development data. Keep the current report intact and declare any next protocol separately.

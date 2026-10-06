# Independent evaluation 004 — incomplete

The final explanation-first adapter arm stopped twice on sustained system-swap growth. Four attempts across the comparison stopped on this guard. Resource limits were preserved and failed outputs/logs retained. This experiment did not finish and is not reported as a complete benchmark.

| Model / prompt | Reasoning | Execution plans | Retention | Finished cases |
|---|---:|---:|---:|---:|
| Base / plain | 5/12 | 0/6 | 1/12 | 30/30 |
| Base / explanation-first | 5/12 | 0/6 | 0/12 | 30/30 |
| Adapter / plain | 5/12 | 0/6 | 1/12 | 30/30 |
| Adapter / explanation-first | 5/12 | 0/4 | Not run | 16/30 |

The twelve-update smoke adapter showed no reasoning gain in either matched prompt comparison. The declared reasoning advancement requirement was therefore not met; the full gate cannot be evaluated because the last arm lacks two execution and twelve retention responses. Explanations remain ungraded. Format failures count as wrong.

The original 18 validation and 12 retention cases were frozen with artifact/source hashes before generation. All requests used seed 17, greedy decoding, thinking disabled and a 192-token cap. Human review of these original evaluation cases remains pending. The final-test families were not used. Execution plans were replayed in disposable fixtures; this is not interactive tool use.

Complete and partial category metrics, resource failures and provenance are in the [JSON report](independent-evaluation-004.json). The [original protocol](../configs/experiment-004.md) remains unchanged. A separately declared [continuation protocol](../configs/experiment-005.md) preserves completed responses and repeats base controls on the remaining cases in small fresh-worker batches. Its result must describe that changed process layout explicitly.

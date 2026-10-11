# Development decoding diagnostic: October 11, 2026

After commissioning the portable backend, experiment 010 tested whether a sampled decoding recipe from the pinned upstream model card would improve the untouched model on the twelve existing development probes. Neither retention nor final-test cases were used, and no weights changed.

| Arm | Correct | Seed |
|---|---:|---:|
| Greedy | 7/12 | 17 |
| Sampled recipe | 5/12 | 17 |
| Sampled recipe | 6/12 | 23 |
| Sampled recipe | 5/12 | 47 |

The sampled recipe did not outperform greedy in any of these three runs. This does not support switching to that recipe on the basis of these development cases. It does not prove greedy is generally superior, and the small related sample is not a broad benchmark. The comparison changes a recipe, not one isolated factor; sampling implementations also differ across serving engines.

Both arms used bare-answer prompting, the same pinned untouched Qwen checkpoint, BF16 CPU, thinking disabled and a 192-new-token cap. Sampling used temperature 1, top-p 1, top-k 20 and a presence penalty of 2 on previously generated token IDs only. The presence-penalty processor was tested for prompt exclusion, repeated-token handling and non-mutation of input scores before execution. Every arm ran in a fresh monitored worker with frozen inputs and source snapshots.

The failed retention controls from experiment 008 remain failed. No new retention claim, training gain, model release or expansion of training is justified here. The next research decision is to investigate the short non-thinking protocol and checkpoint/runtime compatibility with a separately declared control, not repeatedly adjust this bank until it passes.

Full outputs, per-family scores, paired case wins/losses and resource evidence: [JSON](decoding-diagnostic-010.json). Declared protocol: [experiment 010](../configs/experiment-010.md). Primary model guidance: [pinned Qwen model card](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md).

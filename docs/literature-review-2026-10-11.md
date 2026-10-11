# Core1: evidence-led research direction

**Review date: October 11, 2026.** Focused reading of primary methods, experimental settings and limitations from arXiv, ACL Anthology, NeurIPS proceedings, OpenReview-linked work and official model documentation. This is a targeted research review, not an exhaustive systematic review or a reproduction of these papers. Paper results below belong to their authors; Core1 implications are proposals, not measured gains.

## The immediate correction to our research direction

Experiments 011–012 measured unrestricted thinking under a hard total-output cap. Six of twelve retention cases never reached the final-answer channel. That does **not** distinguish inability to solve a task from inability to finish within our protocol. We should retain those failures but test an explicit transition from reasoning to final answer, with a reserved answer allowance inside an unchanged total budget. That is a more informative next intervention than increasing the cap again or changing failed questions.

Also, the pinned [official Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/README.md) explicitly warns about thinking loops and failure to terminate. Our greedy run is not an exact reproduction of its recommended sampled thinking recipe. Earlier sampling experiment 010 tested **non-thinking** settings, so its negative result does not settle sampled thinking. These are important model/protocol caveats, not proof that changing sampling will solve the problem.

## A. Methods closest to the observed failure

### 1. s1: Simple test-time scaling

[Muennighoff et al., arXiv v3](https://arxiv.org/html/2501.19393v3), particularly section 3.1 and appendix E. Budget forcing can end reasoning with a channel delimiter and allow a final answer; it can also prolong reasoning. Its main training demonstration uses a 32B model, 1,000 curated examples and 16 H100 GPUs for 26 minutes. Low example count therefore does not mean CPU-scale training. **Core1 inference:** adapt the early-exit mechanism, not the headline capability claim; count injected delimiters and answer tokens in our total budget. This is a training-free controller candidate, not a reproduction of s1 training.

### 2. Qwen3 Technical Report

[Qwen team, 2025](https://arxiv.org/html/2505.09388v1), thinking-mode fusion and thinking-budget sections. The report separates thinking from non-thinking behavior and describes interrupting reasoning with a transition instruction before final response generation. **Core1 inference:** distinguish a reasoning-stage budget from a total-generation budget. However, this report is about Qwen3, not proof of identical behavior in Qwen3.5-2B; verify the actual pinned tokenizer and model-specific documentation before adapting the mechanism.

### 3. Token-Budget-Aware LLM Reasoning (TALE)

[ACL Findings 2025 record](https://aclanthology.org/2025.findings-acl.1274/); [readable preprint v2, methods 4–6](https://arxiv.org/html/2412.18547v2). Budget-aware prompting and estimation aim to shorten reasoning. The preprint shows that requesting an excessively small budget can paradoxically increase output length. Its search procedure uses known answers, which cannot be used to tune a supposedly unseen test. **Core1 inference:** a fixed concise-budget prompt is a cheap control, but estimate/search budgets on development data only and include estimator cost. The publisher PDF failed to load during this pass, so detailed method notes refer specifically to v2, not an unverified claim about every revision.

### 4. Making Small Language Models Efficient Reasoners: Intervention, Supervision, Reinforcement

[Zhang et al., arXiv 2505.07961 v1](https://arxiv.org/html/2505.07961v1), sections 4–6. The authors investigate stopping control, a targeted end-token logit intervention and length-penalized GRPO (TLDR), including 1.5B/7B settings. **Core1 inference:** stopping behavior deserves direct measurement. Do not confuse targeted end-token scaling with ordinary global temperature sampling. We should first test a transparent deterministic controller; implementing RL would add rollout, reward and optimization costs. Claimed efficiency reductions are paper-specific, not guaranteed here. The logit-scaling formula also needs implementation scrutiny when logits are negative; do not copy it blindly.

## B. How a small model should learn

### 5. Small Models Struggle to Learn from Strong Reasoners

[Li et al., arXiv 2502.12143 v1](https://arxiv.org/html/2502.12143v1), sections 3–4. Experiments across Qwen2.5/Llama students find that long or strong-teacher traces do not consistently help the smallest models. Mixed simpler/complex traces can outperform a single source. Their setup uses 7,500 MATH prompts and substantially larger evaluation token limits than ours. **Core1 inference:** compare concise verified explanations with longer ones at matched training-token cost; do not assume the strongest teacher or longest rationale is best for 2B. Transfer to Qwen3.5 remains untested.

### 6. Distilling Step-by-Step!

[Hsieh et al., ACL Findings 2023](https://aclanthology.org/2023.findings-acl.507/), [paper sections 3–5](https://aclanthology.org/2023.findings-acl.507.pdf). Label prediction and rationale prediction are separate supervised tasks. The model can predict labels without generating rationales at deployment. These are task-specific T5 experiments, not evidence that a tiny general assistant surpasses a giant model everywhere. **Core1 inference:** rationale supervision and verbose inference need not be coupled. A future ablation should compare answer-only supervision, joint explanation/answer supervision and separate-task supervision with identical data and evaluation.

### 7. STaR: Bootstrapping Reasoning With Reasoning

[Zelikman et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html); [methods and limitations](https://arxiv.org/html/2203.14465). The loop generates rationales, retains successful trajectories, optionally rationalizes known answers and fine-tunes. The paper cautions that initial reasoning must be sufficiently capable and that correct guesses can admit bad rationales. **Core1 inference:** final-answer correctness alone is not reliable trace approval. Use independent step checks and actual human review for newly authored training records. Never rationalize evaluation answers into training data.

### 8. Let's Verify Step by Step

[Lightman et al., arXiv 2305.20050](https://arxiv.org/html/2305.20050v1), process-versus-outcome supervision and PRM800K appendix. Step-level supervision improves their math reward-model setup, backed by a large human-labeled dataset. **Core1 inference:** verify intermediate calculations and action preconditions, not only the final label. A deterministic arithmetic/fixture verifier is feasible here; reproducing a large learned process reward model is a separate project. Fluent explanations and correct final answers are insufficient proof of sound reasoning.

### 9. DeepSeek-R1

[DeepSeek-AI, arXiv 2501.12948 v1](https://arxiv.org/html/2501.12948v1), sections 2.4 and 3. Small distilled models are trained with supervised data from the stronger system; the reported distillation uses roughly 800,000 examples. Evaluation uses long output limits and nonzero-temperature sampling, with repetition concerns under greedy decoding. **Core1 inference:** distinguish training a small student from recreating the full RL pipeline. Thirty seeds and four optimizer steps demonstrate mechanics, not this scale of distillation. Count teacher generation, data filtering and multiple inference samples in the cost ledger.

## C. Engineering and longer-term research

### 10. LoRA and QLoRA

[LoRA, Hu et al.](https://arxiv.org/pdf/2106.09685), sections 4 and 7, studies low-rank updates to frozen weights; target matrices and rank matter. Our last-block rank-2 smoke is a minimal engineering test, not an established optimal adaptation configuration.

[QLoRA, Dettmers et al.](https://arxiv.org/pdf/2305.14314), methods and quantization experiments, combines frozen low-bit weights with adapter training and memory-saving techniques. Our current CPU BF16 path is **LoRA, not QLoRA**. Do not conflate historical MLX 4-bit behavior with a verified portable QLoRA implementation. Hardware-specific kernels and a numerical parity test are prerequisites for any later quantized backend claim.

### 11. ReAct: Synergizing Reasoning and Acting

[Yao et al., ICLR 2023 paper](https://arxiv.org/html/2210.03629v3). Interleaved reasoning, actions and observations support grounded task solving. **Core1 inference:** execution evaluation must check resulting fixture state, permissions and intermediate observations. A model describing a command is not evidence that it executed successfully. Retain the enumerated disposable-fixture action space; broader real-server access is neither necessary nor an evaluation shortcut.

### 12. SCoRe: Training Language Models to Self-Correct via Reinforcement Learning

[Kumar et al., arXiv 2409.12917](https://arxiv.org/html/2409.12917v1), sections 4–5. Offline correction traces can suffer distribution mismatch or learn unhelpful editing behavior. The proposed multi-turn RL explicitly addresses those issues in Gemini experiments. **Core1 inference:** if we later add revision, report both wrong-to-right and right-to-wrong transitions. Another attempt is not automatically an improvement. Full SCoRe training is not a small CPU drop-in method.

### 13. Nested Learning / Hope

[Behrouz et al., primary paper](https://arxiv.org/html/2512.24695v1), sections 8–9; [Google Research explanation](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/?version=published). This treats learning systems as interacting optimization processes with different update timescales. Hope and continuum memory concern architectural/learning changes, not ordinary chat history. Reported adaptation experiments include 15B-token continual pretraining. **Core1 inference:** useful long-term research direction, but not an immediate remedy for final-answer truncation or a feature we can claim by adding a cache. Keep it separate from the current adapter project.

## What changes now

1. **First: controlled completion, without training.** Compare the existing hard-stop thinking baseline with a controller that reserves final-answer capacity within the same total cap. Freeze the transition point before outputs. Record whether closure was natural or forced, token counts by phase, and any additional prefill cost.
2. **Second: a model-appropriate sampled-thinking control.** Do not reuse non-thinking sampling results as evidence about thinking. Prespecify a small seed set, report every seed, and avoid retention-driven parameter selection.
3. **Third: independently verified concise supervision.** After baseline validity, compare learning objectives and trace lengths. Keep genuinely reviewed seeds separate from generated candidates; no automatic approval.
4. **Defer expensive mechanisms.** RL, learned process rewards, new architectures and continual learning remain research options, not immediate fixes. Inspect official code/licensing and reproduce a tiny numerical case before adopting any implementation.

## Evaluation contract for the next experiment

Use development data only while validating the controller. Keep all original experiment results immutable. A diagnostic on already seen probes is explicitly development work, not new generalization evidence. No retuning on the failed retention bank. Before a learning claim, freeze a new validation design with task-family separation, independent reference solvers, adequate sample counts and confidence intervals.

Score complete final answers only. Preserve raw responses and forced-boundary metadata. Report accuracy, completion, format validity, per-family outcomes, paired wins/losses, actual generated and injected tokens, total wall time and memory. If a two-stage implementation reprocesses its prefix, count that work instead of calling equal output caps equal compute. Any observed improvement in this controller experiment is an inference-policy change, not learned reasoning.

## Reading order

Start with s1 section 3.1, the pinned Qwen warning and Qwen3's budget section. Then read Small Models Struggle, Distilling Step-by-Step and STaR's limitations. Follow with process supervision and LoRA/QLoRA. Treat TLDR, SCoRe and Nested Learning as more expensive or longer-term directions. For every new proposal, record the claimed mechanism, assumptions, actual model/data/compute, failure modes, official implementation status and the smallest falsifiable Core1 experiment.

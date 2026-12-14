# E1: RTN precision sweep on Llama-3.2-3B-Instruct

Local protocol version 1, finalized on 12 December 2026 (El Salvador), before this checkpoint's test scoring. This implements the E1 scope of the original proposal. It is not a public preregistration, a claim of advisor approval or a confirmatory multi-model study. The earlier 1B pilot informed engineering choices; its test observations were already known, and overlapping task examples are not independent validation data.

## Question and scope

At which tested precisions does the same 3B checkpoint lose task accuracy relative to FP16, and do aggregate scores conceal changes in individual answers? GSM8K strict final-answer exact match and paired transitions are the main multi-step-task outcomes. ARC accuracy and WikiText perplexity provide complementary observations. Perplexity is a possible signal, not the definition of task failure. This single-checkpoint sweep cannot validate a predictor, establish causality or generalize to other architectures.

## Fixed model and quantizer

Use `meta-llama/Llama-3.2-3B-Instruct` at revision `0cb88a4f764b7a12671c53f0838cd831a0843b95`, FP16, CUDA, SDPA attention and deterministic settings with seed `20261210`. Independently reload the pristine checkpoint for FP16, then RTN 8, 6, 4, 3 and 2 bits. Do not quantize a previously quantized variant. Record all checkpoint shard hashes, complete initial model-state hashes and the effective generation configuration.

Quantization is asymmetric affine, weight-only RTN with groups of 128 along each linear weight's input-feature dimension. For each group, Q=2^b-1, a=min(min(w),0), c=max(max(w),0), s=(c-a)/Q, z=clip(round(-a/s),0,Q), q=clip(round(w/s)+z,0,Q), and reconstructed weights s(q-z). Round ties to even before adding z. Compute FP16-input scales in FP32, reconstruct to FP16, preserve exact zero groups and use only valid weights in partial groups. Reject nonfinite inputs/results. Preserve embedding/output-head storage including aliases, biases and norms. The numerical contract is in `src/quantization/rtn.py` and its scalar-oracle tests.

These are simulated bit widths: reconstructed weights, activations and arithmetic remain floating point. No compressed checkpoint or low-bit kernel is measured, so nominal bit width is not a storage, energy or speed claim. RTN requires no calibration data.

## Fixed datasets and selection

The configuration pins immutable dataset revisions. `manifest.json` records split lengths, actual row indices/native IDs, question and option hashes, gold labels, the WikiText token hash and all target counts. Private caches retain full source text; repository evidence contains compact identifiers and observations. Prepare the manifest before scoring any variant, then reuse it unchanged.

- ARC-Challenge: all 1,172 test questions from `allenai/ai2_arc`, revision `210d026faf9955653af8916fad021475a3f00453`, subset `ARC-Challenge`. Applying sorted seeded sampling to the entire split returns its original order.
- GSM8K: 400 of 1,319 test questions from `openai/gsm8k`, revision `740312add88f781978c0658806c59bc2815b9866`, subset `main`. Select `sorted(random.Random(20261210).sample(range(1319),400))` once. Do not replace hard examples or invalid outputs.
- WikiText-2: all raw test rows from `Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, subset `wikitext-2-raw-v1`.

No evaluation examples are used for calibration or prompt tuning. The same datasets appeared in the 1B development pilot; this is a disclosed design iteration, not a held-out discovery/validation split. No human review of generated failures is inferred from automated scoring.

## Task contracts

### ARC-Challenge

Zero-shot raw context is `Question: {question}\nAnswer:` and each candidate continuation is a leading space followed by the option text. Add no chat template, BOS or EOS. Verify that combined tokenization preserves the context-token prefix; score every continuation token with the causal shift and FP32 cross entropy. Primary prediction maximizes mean log probability per continuation token; summed log probability is secondary. Ties choose the first source option. No question/option is truncated; reject a context exceeding 2,048 tokens.

This project-specific scoring contract is retained from the pilot to avoid silently changing the primary metric. It is not asserted to reproduce an exact lm-evaluation-harness or Meta configuration. In particular, normalization and special-token choices affect comparability. Do not tune the protocol to approach a published score.

### GSM8K

Use the pinned tokenizer chat template with one user message and a generation prompt. The exact user prefix in `src/evaluation/benchmarks.py` asks for step-by-step work ending in a separate `#### <number>` line without units/currency. Zero demonstrations. Greedy generation, one beam, maximum **1,024 new tokens**, fixed **batch size one**, explicit attention mask and EOS padding when needed. Check prompt plus generation budget is at most 2,048 tokens; no prompt truncation. Record full prompt, input/output token IDs, raw completion, effective generation settings, parsed prediction and EOS/token-cap termination.

The generation budget doubles the pilot's 512-token cap because the pilot exposed truncations. Batch size one is chosen from a controlled memory preflight before E1 test scoring: batch two completed on Windows but reported allocations exceeding physical VRAM, so success alone did not establish resident-memory feasibility. Batch-one cached 2,048-token prefill and bounded-logits scoring fit within reported physical capacity. Automatic OS paging cannot be excluded by CUDA device labels alone. No explicit CPU offload, BF16 substitution or model-size substitution is allowed. Cross-batch or cross-hardware output equivalence is not assumed.

Score exact match after the frozen terminal-marker parser and exact decimal string normalization. Accept signed integers/decimals, properly grouped thousands commas, optional final punctuation and trailing whitespace. There is no last-number fallback, units, fractions or scientific notation. Missing/invalid parses score zero. Token-capped generations remain in the denominator even if they contain a valid final answer. Report invalid and token-cap counts separately. This measures performance under an answer-format requirement, not isolated arithmetic ability.

### WikiText-2

Join every test text row, including empty rows, with `\n\n`. Tokenize without special tokens or chat formatting. Use every token in independent non-overlapping windows of 2,048 (stride 2,048). Retain a final shorter window with at least two tokens; a singleton tail has no next-token target. The first token in every window is context-only. Save exact starts, lengths and scored-target counts in the manifest.

Compute PPL=exp(sum NLL / total scored targets), never mean window PPL. Run the complete attention window through the transformer, then apply the output head in chunks of 32 positions to bound logits memory. Compare this scoring path with a direct causal-LM forward on 63 real next-token targets before task scoring. This is full-corpus evaluation under an explicit context-reset convention, not a claim of equivalence to a sliding-window or BOS-based published perplexity.

## Analysis fixed before the sweep

Report all six variants, denominators, absolute scores and paired contrasts against FP16. Use 1,000 percentile bootstrap resamples with seed `20261210`, jointly sampling the same example indices for baseline and quantized observations. Keep ARC primary/secondary and GSM formatting diagnostics separate.

For each task, report score difference with a 95% paired interval, C->I and I->C counts, both-correct/both-incorrect counts and normalized prediction disagreement. Distinct invalid GSM completions share a null parsed prediction, so this disagreement statistic understates changes among invalid raw outputs. C->I and I->C need not sum to all changed predictions.

For accuracy/exact match, recovery R=100*S_quantized/S_FP16 is available only if FP16 has at least 10 correct answers. This is an operational denominator guard, not a guarantee of ratio stability. Count zero-baseline bootstrap draws and withhold the unconditional ratio interval if any occur. Never discard those draws silently. Always retain absolute differences.

The operational threshold is 95% recovery, with 90% sensitivity analysis. Record separately (a) a point estimate below the threshold and (b) a 95% recovery interval whose upper bound is below it. A negative score-difference interval answers a different question from crossing 95%. The proposal's 99/95/50 bands are descriptive conventions: a point >=99% does not establish equivalence, and a point <50% does not alone establish population collapse. Include boundary-degenerate intervals, non-monotonic outcomes and inconclusive neighboring precisions explicitly.

No multiplicity correction is applied to the ten primary task/precision contrasts. Even with a locally fixed protocol, intervals and threshold flags are descriptive, not family-wise confirmatory evidence. A discrete candidate breakpoint is the first tested width on descent with an interval entirely below a threshold; report unresolved higher widths and non-monotonicity rather than claiming a unique continuous boundary.

Report PPL and PPL_q/PPL_FP16 separately from recovery. Resample paired non-overlapping windows, retaining their target counts. Adjacent windows are not guaranteed independent; these exchangeable-block intervals are descriptive. Do not turn PPL into a failure definition or infer a validated predictor from six configurations on one checkpoint.

## Execution, evidence and interruption

Task order is WikiText -> ARC -> GSM for each variant. Preserve executed-source snapshots, config/protocol/manifest hashes, dependency lock, versions, GPU/driver, original shard hashes, independent initial-state hashes, excluded-state hashes and post-evaluation state checks. Save an atomic file per observation. Resume only with identical recorded sources, protocol, datasets, checkpoint hashes and recorded environment; independently reload/reconstruct the interrupted variant. A file lock prevents two writers to one run. Recompute incomplete batches in their original grouping and reject conflicting saved observations.

Only completed variants are exported to task JSONL, and only six completed variants with all integrity checks pass the full-run gate. Partial data remains available locally and must be labelled incomplete. Timings after resume measure only the current attempt and are not comparable speed measurements. Do not retrospectively change the frozen protocol to obtain favorable results; corrections require an explicit audit and preserved originals, or a separately named experiment.

Full prompts/completions remain in ignored local raw records. Compact predictions, loss sums/counts, confidence intervals, figures and provenance are prepared for repository review. Reproduction requires official Meta access and the pinned datasets. No credentials, weights, account identity, full cached corpora or automatic remote publication are included.

## Human failure annotation and completion gate

After the complete sweep, prepare up to ten GSM8K baseline-correct/3-bit-wrong examples in manifest order. If fewer exist, retain all and report the shortfall; do not substitute unrelated examples. Raw paired responses remain local. Human annotators may use F1 format, F2 intermediate calculation, F3 incomplete/contradictory response, F4 degeneration and F7 factual loss relative to baseline; F5 long-context retrieval/F6 tool errors are not tested here. Mark ambiguity/multiple labels and justify labels from visible text. Generated rationales are not faithful traces of hidden computation.

Automated candidates are not completed human annotations. E1's computational sweep, analysis and ten-case human review have distinct status fields. Do not describe the entire proposed E1 as finished while required human review remains pending. AI assistance with implementation, execution and drafting is recorded in `research/ai-use.md`; the researchers retain responsibility for review and claims.

## Sources and attribution

- [Meta checkpoint](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), official model card and license; immutable revision above.
- [ARC](https://huggingface.co/datasets/allenai/ai2_arc), Allen Institute for AI; dataset card identifies CC-BY-SA-4.0; arXiv:1803.05457.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k), OpenAI; dataset card identifies MIT; arXiv:2110.14168.
- [WikiText](https://huggingface.co/datasets/Salesforce/wikitext), original corpus authors / Salesforce mirror; card lists CC-BY-SA-3.0 and GFDL; arXiv:1609.07843.

This repository does not redistribute the full datasets or model. The original proposal remains preserved outside the repository; this document records resolved implementation choices and limits without rewriting that original.

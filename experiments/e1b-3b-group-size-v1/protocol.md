# E1b v1: group-size ablation on a new GSM8K cohort

Locally finalized on 13 December 2026, after the user authorized FP16 and RTN3 groups 128/64/32 with 200 new problems, before evaluating any E1b test completion. The hypothesis follows E1's observed outcomes. This is a locally fixed follow-up, not public preregistration, advisor approval or a change to E1. Human scientific/code review remains pending; AI assistance is disclosed.

## Question and primary contrast

Does changing the number of weights sharing a scale/zero point alter the same checkpoint's 3-bit task performance? The primary outcome is strict GSM8K accuracy difference **group32 minus group128**, paired on the same 200 questions. A positive or negative interval, an inconclusive result and non-monotone groups are all valid outcomes. No rescue, optimum group size or equivalence is assumed.

Secondary outcomes are group64 minus group128; each quantized group's difference/recovery versus the newly measured FP16 reference; C->I/I->C and canonical prediction disagreement; invalid parses, token-cap rates, WikiText perplexity and selected-weight reconstruction error. Do not substitute a favorable secondary comparison for the primary.

## Fixed model, execution and quantizer

- Checkpoint: `meta-llama/Llama-3.2-3B-Instruct`, revision `0cb88a4f764b7a12671c53f0838cd831a0843b95`.
- Configurations and order: pristine `fp16`, then independently initialized `g128`, `g64`, `g32`. All quantized configurations use **three bits**. Reload the original checkpoint for every configuration; no chained quantization.
- FP16 parameters, CUDA only, SDPA attention, evaluation/inference mode, deterministic settings and inference seed 20261210. No BF16, smaller-model or CPU-offload substitution. Record hardware/driver/library versions; automatic OS paging cannot be ruled out from CUDA labels alone.
- Preserve embedding/output-head storage including aliases, biases and norms. Apply the unchanged E1 RTN contract to eligible Linear weights, groups along input features, row workspace chunks of 128.
- Zero-inclusive asymmetric affine RTN: Q=2^3-1; a=min(min(w),0), c=max(max(w),0), s=(c-a)/Q, z=clip(round(-a/s),0,Q), q=clip(round(w/s)+z,0,Q), reconstruction s(q-z). Ties to even before adding z; FP32 scale calculations for FP16 input; reconstructed weights remain FP16. Handle zero/constant and final short groups as in the tested original code, reject nonfinite data.

These are quality measurements with floating-point fake quantization. No real packing, low-bit kernel, scale-storage tradeoff, compression speedup or energy gain is measured. All groups use the same eligible matrices; record quantized counts and exclusions.

## New GSM cohort

Use pinned `openai/gsm8k`, subset `main`, revision `740312add88f781978c0658806c59bc2815b9866`, test split (1319 rows). Exclude the union of all GSM row indices in the frozen E1 and 1B-pilot manifests. The verified union is 400 items, leaving **919 eligible items**. The pilot's IDs are included in the E1 set; this is checked from actual manifests, not assumed from seeds.

From the sorted eligible list, select `sorted(random.Random(20261213).sample(eligible,200))` once. `manifest.json` stores actual IDs, row indices, gold answers, question/prompt/token hashes, exclusion indices and the hashes of the prior manifests. The same selection/order is used for all four configurations, producing 800 new task generations. Never replace failed, invalid or difficult examples.

These problems were not used in our previous model inference runs. They are not certified absent from checkpoint pretraining; public benchmark contamination is not controlled by this selection. The hypothesis was informed by E1, while the new model outputs are not inspected before fixing this follow-up protocol. No calibration or task-outcome-based tuning is used.

## GSM prompt and scoring

Keep the unchanged E1 user instruction and strict parser in `src/evaluation/benchmarks.py`: solve step by step and end with a separate `#### <number>` line, no units/currency. Render the pinned tokenizer's chat template with a generation prompt and no duplicated special tokens. Record template/prompt/input hashes and validate them against the manifest.

Use greedy generation, one beam, batch **one**, maximum **1024 new tokens**, explicit attention mask and EOS padding as needed. Prompt plus generation budget must fit 2048 tokens without truncation. Store raw prompts/completions, input/output IDs, parsed answers, termination reasons and effective generation settings in ignored raw records.

The exact decimal parser accepts the frozen terminal marker, signed integers/decimals, correctly grouped thousands commas and optional terminal punctuation. It rejects unsupported representations and has no last-number fallback. Missing/invalid parses score zero. Token-limited generations remain in the denominator; report invalid and capped counts separately. This outcome includes format and termination effects and is not a direct measurement of isolated latent reasoning.

## WikiText and reconstruction diagnostics

Use the same pinned `Salesforce/wikitext`, `wikitext-2-raw-v1` test split and revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Join all rows with two newlines, no added special tokens, independent non-overlapping 2048-token windows and a retained final short window of at least two tokens. There are 142 windows, 289076 input tokens and 288934 next-token targets per configuration. The first token of each window is context-only.

**Recompute all four configurations' WikiText losses** rather than reusing E1 observations. This slightly expands the draft's optional reuse plan and produces 568 fresh window observations. The corpus was already used in E1, so repeated PPL is not independent validation. Compute exp(total NLL / total target count), not mean window PPL. Bound output-head logits to 32 positions without truncating transformer attention; check the path against a direct short real-token forward.

Before quantization, simulate each selected matrix's reconstruction without mutation. Accumulate squared reconstruction error and original energy in FP64 row chunks. Report per-layer error sums, MSE and normalized MSE, plus the global ratio sum(error)/sum(original energy) over selected weights. A zero-energy denominator is explicitly undefined, not silently divided by zero. Confirm the diagnostic leaves the pristine model unchanged, then apply the unchanged quantizer independently. Scalar-reference and model-immutability checks precede the run.

The original E1 pristine and RTN3/group128 model-state hashes are preserved in `reference-e1.json` as consistency controls. On the recorded environment, require the new pristine state and group128 reconstruction to match those hashes before using their test outcomes. A mismatch requires an audit or separately named experiment, not silent continuation. Lower weight error is a diagnostic observation, not proof of behavioral improvement or a causal reasoning mechanism.

## Prespecified uncertainty

Use 1000 paired percentile bootstrap resamples with analysis seed 20261213 and 95% intervals. Resample the same example indices jointly for each contrast. Report the primary group32/group128 absolute difference and interval irrespective of direction. Secondary comparisons are descriptive and unadjusted; no family-wise confirmation is claimed. A near-zero difference or wide interval does not establish equivalence. A 200-item cohort limits precision for subtle losses.

For comparisons versus FP16, retain recovery R=100*S_group/S_FP16 only if FP16 has at least ten correct answers. Count zero-baseline bootstrap draws and withhold the unconditional ratio interval if any occur. The same guard applies to the optional ratio versus group128, although the primary is always the absolute difference. Keep the 95/90 threshold convention separate from evidence of a nonzero difference; point estimates alone do not establish crossing or equivalence.

Prediction disagreement uses normalized numeric answers; different invalid strings share null. Report C->I and I->C separately, with all 200 examples as denominator. For PPL ratios, jointly resample aligned windows and retain target counts. Adjacent windows are not guaranteed independent, so exchangeable-block intervals are descriptive.

## Feasibility, integrity and stopping

Before formal outcome scoring, test groups 32/64/128 against an independent scalar oracle, CUDA FP16 behavior, disjoint selection, checkpoint labels, reconstruction statistics and diagnostic nonmutation. A controlled FP16/group32 preflight uses repeated non-benchmark tokens for 2048-token memory checks and **training** items 0/1 for timing at 128 new tokens. It does not score E1b test examples, choose prompts/groups based on accuracy or act as calibration. The allocation checks must stay within physical VRAM; record observed peaks and timing separately from results.

Task order is WikiText then GSM for every configuration. Preserve source/config/protocol/manifest/reference hashes, original checkpoint shard hashes, initial/excluded/evaluated-state hashes and per-observation atomic checkpoints. Resume only under unchanged scientific sources, artifacts and recorded environment. An incomplete generation is recomputed in its original batch; conflicting saved records cause a refusal. Completed task JSONL exports occur after each task; only four fully passed variants satisfy the final-analysis gate.

A scientific/runtime error is recorded and stops blind recovery; all partial observations are preserved. Missing processes may be restarted by independent console-free Windows controllers with an exclusive lock and hot standby. Operational supervision can be corrected without changing frozen inference/scoring. Completion runs raw/source checks, analysis, compact verification and plots; it makes no human labels, Git changes or external publication. Generated figures still require inspection.

Target completion and verification by 14 December, preserving 15 December for interpretation and application review. A timing estimate is not a guaranteed completion time. Do not shorten the cohort, drop a group, alter the parser/budget or stop for favorable results to meet a deadline. If incomplete, report that status honestly. The ETH application deadline is 16 December at 06:00 El Salvador time.

## Attribution and limits

GSM8K is attributed to OpenAI ([dataset](https://huggingface.co/datasets/openai/gsm8k), MIT; arXiv:2110.14168). WikiText is attributed to its original corpus authors / Salesforce mirror ([dataset](https://huggingface.co/datasets/Salesforce/wikitext), dataset card lists CC-BY-SA-3.0/GFDL; arXiv:1609.07843). The checkpoint follows the official [Meta model](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) terms. Full corpora, weights and credentials remain excluded from Git.

The follow-up can measure a within-checkpoint group-size effect on these outcomes. It does not isolate cross-architecture effects, validate a general PPL predictor, prove reasoning mechanisms, establish universal safe groups or add an independently replicated second inference run. Original E1 human annotations and E1b human scientific/code review remain separate pending work. Human review is never inferred from successful automated checks.

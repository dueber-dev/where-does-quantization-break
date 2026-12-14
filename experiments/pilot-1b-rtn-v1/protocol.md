# Exploratory 1B RTN pilot v1

Protocol finalized locally on 2026-12-12 before any pilot variant scoring. This is a timestamped local protocol, not a public preregistration or advisor-approved final E1. The scientific purpose is to validate an end-to-end paired evaluation and obtain limited preliminary observations suitable for an accurately described student project.

## Fixed scope

Model: `meta-llama/Llama-3.2-1B-Instruct`, revision `9213176726f574b556790deb65791e0c5aa438b6`, loaded as FP16 on one RTX 5060 Laptop GPU. Independently reload FP16, RTN 4-bit and RTN 2-bit from that pristine revision. Use group size 128 along input features, zero-inclusive asymmetric min/max RTN, ties-to-even before adding zero point, FP32 scale computations, and preserve embeddings/output-head shared storage, biases and norms. All reconstructed weights remain FP16. This does not measure real low-bit storage/kernel efficiency.

Formal E1 remains the proposed 3B model with six precisions and 400 GSM8K items. This pilot does not replace, complete or silently reduce E1.

The manifest pins dataset revisions, split sizes, actual IDs/row indices, question/choice hashes, numeric gold/choice labels and the WikiText token hash. Selection is `sorted(random.Random(20261210).sample(range(split_length), n))`, independently applied per task, before variant evaluation. All variants see exactly those examples in the same order. Data content is cached locally; curated repository evidence contains identifiers and predictions, not the full third-party question corpus. No evaluation data is used for calibration; RTN requires none.

## Tasks and metrics

**ARC-Challenge:** 128 test items from pinned `allenai/ai2_arc`. Zero-shot raw continuation scoring with context `Question: {question}\nAnswer:` and each candidate continuation ` {choice text}`. No chat template and no added BOS/EOS. Verify that tokenization of each concatenation preserves the context-token prefix. Score every continuation token using causal log probabilities in FP32 cross entropy. The **primary** prediction maximizes mean log probability per continuation token. Summed log probability is a separately reported secondary score. Ties choose the first original option. This explicit local protocol is not asserted to reproduce Meta numbers or an exact lm-evaluation-harness task, especially where normalization/BOS/chat differs.

**GSM8K:** 64 test items from pinned `openai/gsm8k`, subset `main`. Zero-shot instruction asks for step-by-step work ending in a separate `#### <number>` line, without units/currency. Render the pinned tokenizer's chat template with a generation prompt, with no duplicate special tokens. Greedy (`do_sample=False`, one beam), maximum **512 new tokens**, fixed batches of four and left padding with EOS plus an explicit attention mask. This batch size is fixed across variants; numerical agreement with unbatched generation is not assumed.

The primary metric is exact match of the normalized final numeric answer, counting absent/invalid parses as incorrect. The parser accepts an ending `####` numeric marker, signed integers/decimals and correctly grouped thousands commas, optional terminal period/exclamation, and trailing whitespace. It has no last-number fallback, fractions, units or scientific notation. Decimal normalization avoids float rounding. This evaluates reasoning plus required answer formatting, not pure latent arithmetic ability. Report parse-invalid and token-limit rates separately. EOS termination is distinguished from max-token termination, and truncated examples are not dropped from the denominator.

**WikiText-2:** pinned `Salesforce/wikitext`, `wikitext-2-raw-v1`, test split. Join all text rows with two newlines, tokenize without chat formatting or added special tokens, and use the **first 16,384 tokens** in eight non-overlapping windows of 2,048. Each window is independent; its first token is context-only, so exactly **16,376 next-token targets** are scored. Remaining corpus tokens are excluded. Compute token-weighted NLL and PPL=exp(total NLL / total targets), never mean window PPL. Applying the same `lm_head` to hidden-state chunks of at most 64 positions limits logits memory and does not truncate attention context. Check that this matches a direct causal-LM forward on a short real-token integration example before the pilot scoring. This is a fixed prefix subset, not full WikiText-2 perplexity.

## Paired analysis fixed in advance

Report absolute accuracy/exact match, denominators, 95% percentile bootstrap intervals and paired score differences. Use 1,000 resamples with seed 20261210 and joint example resampling for each baseline/variant contrast. Report canonical final-prediction disagreement and C->I / I->C transitions separately. Invalid GSM answers share a None sentinel, so that disagreement measure cannot distinguish two different unparseable raw outputs; raw completions remain available locally.

Recovery is 100*quantized_score/baseline_score only when the baseline has at least **10 correct examples**. This guard is a declared pilot convention, not a guarantee of a stable ratio. If any bootstrap sample has zero baseline, count it, withhold the unconditional recovery interval, and do not silently discard those resamples. Always report absolute paired score differences.

For 95% and sensitivity 90% thresholds, distinguish a point estimate below the cutoff from a recovery interval entirely below it. These are exploratory unadjusted comparisons, not confirmatory claims or a unique breakpoint. Do not claim equivalence from a near-100% point estimate. Bootstrap PPL ratios by jointly resampling the eight windows; non-overlapping adjacent windows are not guaranteed statistically independent, so exchangeable-block intervals are only descriptive approximations.

PPL is a possible signal, not a task-failure definition. Three configurations on one model cannot validate a general PPL-based predictor, causal mechanism or dense/MoE architectural hypothesis. Include null, improved and non-monotonic outcomes rather than selecting favorable tasks/examples.

## Evidence and integrity

Record actual prompts, input/output IDs, completions, scores, raw option log probabilities, termination, source/config/manifest hashes, versions, initial model-state hash, excluded-state hashes and original weight-file hash. Full prompts and completions go to ignored `results/raw/`; the compact per-example prediction table and summary are reviewable repository artifacts. Source snapshots preserve the code actually executed. No credentials, account identity or weights are committed. A successful local run does not require a commit, push or visibility change.

PPL -> ARC -> GSM is the fixed task order for each independently loaded variant. Timing/memory are diagnostic and not a quantization speedup study; workloads and completion lengths differ and caches warm up within the process. Check correctness before performance interpretation. If a run fails, preserve partial records and do not report them as complete results.

Human researchers still need to review the AI-assisted implementation, scoring contract, raw-error interpretations and any application wording. The motivation-letter contribution should not claim sole/unassisted implementation, a completed paper or conclusions beyond this pilot. A final letter should express the applicant's own reasons and words, consistent with [ETH's application instructions](https://inf.ethz.ch/studies/summer-research-fellowship/how-to-apply.html).

## Data attribution

- [ARC](https://huggingface.co/datasets/allenai/ai2_arc), Allen Institute for AI; dataset card identifies CC-BY-SA-4.0. Original paper: arXiv:1803.05457.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k), OpenAI; dataset card identifies MIT. Original paper: arXiv:2110.14168.
- [WikiText](https://huggingface.co/datasets/Salesforce/wikitext), original WikiText corpus authors / Salesforce mirror; card lists CC-BY-SA-3.0 and GFDL. Original paper: arXiv:1609.07843.

The compact repository prediction artifacts do not redistribute the full datasets. Reproduction downloads the pinned official dataset sources under their respective terms.

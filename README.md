# Where Does Quantization Break?

Reproducible experiments on how round-to-nearest weight quantization changes Llama task performance. This repository contains the reproduction code and protocols, observation-level results, and a bounded interpretation of the completed pilot, E1 and E1b.

Start with [REPRODUCING.md](REPRODUCING.md). The saved results can be checked without downloading a model; new inference requires official model access and a compatible GPU environment. [RESULTS.md](RESULTS.md) describes the public observations and their provenance.

## Completed experiments

| Experiment | Controlled comparison | Evaluation |
|---|---|---|
| 1B pilot | FP16, 4-bit and 2-bit RTN, group128 | 128 ARC questions, 64 GSM8K problems, WikiText prefix |
| E1 | Llama 3B at FP16 and 8/6/4/3/2 bits, group128 | 1172 ARC questions, 400 GSM8K problems, full WikiText test |
| E1b | Same 3B checkpoint, FP16 and three-bit groups 128/64/32 | 200 GSM8K problems excluded from earlier project inference; recomputed WikiText |

E1 found a large GSM strict-accuracy loss at three-bit group128. E1b held bit width, checkpoint, prompt, parser and decoding fixed while varying group size:

| E1b configuration | GSM correct / 200 | Strict accuracy | Invalid parses | WikiText perplexity |
|---|---:|---:|---:|---:|
| FP16 | 159 | 79.5% | 0 | 11.0521 |
| Three-bit group128 | 31 | 15.5% | 110 | 18.4248 |
| Three-bit group64 | 116 | 58.0% | 1 | 16.6915 |
| Three-bit group32 | 133 | 66.5% | 1 | 15.2287 |

The primary group32-minus-group128 difference is **+51.0 percentage points**, paired 95% bootstrap interval **[43.0, 59.0]**. Smaller groups provide substantial partial recovery in this experiment; group32 remains 13 points below FP16. Strict scoring includes answer-format effects. See [FINDINGS.md](FINDINGS.md) for the conclusion, limits and untested follow-up hypothesis.

These are **fake-quantization quality experiments**: reconstructed weights and kernels remain FP16. Packed storage, speed and energy benefits were not measured. The work does not establish a universal safe bit width, an internal reasoning mechanism or a general perplexity predictor.

## Verify the recorded evidence

In the recorded Python environment:

```powershell
.\.venv\Scripts\python.exe scripts/verify_public_observations.py
.\.venv\Scripts\python.exe scripts/verify_pilot.py
.\.venv\Scripts\python.exe scripts/verify_e1.py
.\.venv\Scripts\python.exe scripts/verify_e1b.py
```

These checks rescore saved completions and verify compact evidence; they do not independently repeat model inference. Frozen configurations, protocols and manifests remain under `configs/` and `experiments/`. Model weights, copied benchmark prompts, caches, local machine logs and personal planning notes are excluded. [ATTRIBUTION.md](ATTRIBUTION.md) identifies the model and data sources; [AI_USE.md](AI_USE.md) records substantial assistance.

# Observation-level results

Each experiment contains `observations/` and `results/`. The first exposes individual measured outcomes; the second contains compact scored evidence, summaries and provenance.

| Experiment | Task observations | WikiText windows |
|---|---:|---:|
| 1B pilot | 576 | 24 |
| E1 | 9432 | 852 |
| E1b | 800 | 568 |

`observations/gsm.jsonl` preserves generated completion text, output token IDs, parsed predictions, gold values, correctness and termination information. `arc.jsonl`, where applicable, preserves per-option scores and predicted/gold labels. `wikitext.jsonl` preserves per-window negative log-likelihood sums and scored-target counts.

These are explicitly **public projections of local raw observations**, not byte-identical copies of the complete raw run directories. Copied benchmark prompts, input/context token IDs, ARC choice text, batch timing exports, machine/controller logs and private source snapshots are omitted. Included strings, numeric values and output token arrays are unchanged. Questions can be recovered from the pinned datasets and selection manifests. Some generated answers may naturally repeat parts of a question.

Every observation manifest lists original source JSONL hashes and public export hashes/counts. `scripts/verify_public_observations.py` checks export integrity, exact GSM completion rescoring and consistency with all compact predictions/windows. On the original machine, adding `--raw-root results/raw` also compares every included field against the hash-checked original records. Neither operation independently repeats inference.

Original protocols, configurations, selected IDs and result provenance remain unchanged. Local raw run states and executed-source snapshots are preserved privately. The public exports are sufficient to inspect saved answers and reproduce their scoring, while generating new model outputs follows [REPRODUCING.md](REPRODUCING.md).

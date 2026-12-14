# Numeric scoring audit

During implementation review, after inference started but before aggregate analysis, an independent numerical edge case showed that `Decimal.normalize()` can round numeric strings longer than the active Decimal context precision. That could incorrectly turn a long decimal close to an integer into that integer. This was a scoring implementation bug relative to the intended exact numeric comparison, not a new benchmark definition selected from results.

Replaced it with fixed-point formatting and string trimming, preserving every digit. Two explicit long-number regression cases were added; the final suite has 79 passing cases (77 passed before pilot inference). All 192 saved GSM8K completions were re-scored with the audited function, without changing the prompts, IDs, generation settings, raw completions or original raw records.

**No prediction or correctness label changed in this pilot.** `summary.json` records the audit, original executed source hashes and current analysis/scorer hashes. The raw source snapshot retains the version that actually ran. This distinction preserves provenance and permits independent scrutiny of the correction.

The parser still has no last-number fallback and rejects fractions, units and scientific notation. Format invalidity remains a separate diagnostic, and strict final-answer exact match should not be interpreted as pure latent reasoning accuracy.

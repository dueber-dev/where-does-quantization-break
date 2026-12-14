# Model, data and writing references

The experiments use official [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) and [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) checkpoints. Their model cards and terms apply; no weights or access credentials are distributed here. Immutable model revisions appear in the configurations and reproduction guide.

Benchmark sources are [ARC-Challenge / Allen Institute for AI](https://huggingface.co/datasets/allenai/ai2_arc), [GSM8K / OpenAI](https://huggingface.co/datasets/openai/gsm8k) and [WikiText / Salesforce mirror](https://huggingface.co/datasets/Salesforce/wikitext). On 14 December 2026 their dataset cards list CC-BY-SA-4.0, MIT, and CC-BY-SA-3.0/GFDL respectively. Dataset revisions and selected IDs are recorded in the frozen manifests. Public observation exports omit copied prompts and source corpora. Source terms remain distinct from the project's own code; no blanket third-party relicensing is implied.

Writing references consulted on 14 December 2026:

- [K-Dense scientific-writing skill](https://www.skills.sh/k-dense-ai/scientific-agent-skills/scientific-writing) and its [evidence-bound writing principles](https://raw.githubusercontent.com/K-Dense-AI/scientific-agent-skills/main/skills/scientific-writing/references/writing_principles.md): consulted for evidence traceability, uncertainty and separating observations from interpretations. No skill package or external writing service was installed or given project files.
- Drake JM, Han BA (2025), [How to write a scientific paper in fifteen steps](https://doi.org/10.1371/journal.pcbi.1013505), PLOS Computational Biology 21(9): e1013505: consulted for structuring the research question, rationale and interpretation before polishing prose.

The presentation uses direct statements, explicit denominators and paired uncertainty, with a separate untested hypothesis. These sources guide reporting; they are not evidence for the measured quantization results. Scientific claims trace to the saved experiment records.

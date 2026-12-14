# Reproducing the experiments

There are two distinct operations: checking saved observations and generating a new inference run. The first needs no model or GPU; the second requires official checkpoint access, the datasets and suitable CUDA hardware. Commands below use PowerShell from the repository root.

## 1. Recorded environment

The original runs used Windows x64, Python 3.12.10, PyTorch 2.11.0+cu128, Transformers 5.27.0 and an RTX 5060 Laptop GPU with 8 GB VRAM. `requirements.lock` records 75 exact package versions for that observed Windows environment. It is not a portable cross-platform lock. `.gitattributes` disables line-ending conversion so Git preserves the bytes used by the recorded hashes. Different GPUs, kernels or software may produce different outputs; record such a reproduction separately.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip check
```

## 2. Check saved results without inference

```powershell
.\.venv\Scripts\python.exe scripts/verify_public_snapshot.py
.\.venv\Scripts\python.exe scripts/verify_public_observations.py
.\.venv\Scripts\python.exe scripts/verify_pilot.py
.\.venv\Scripts\python.exe scripts/verify_e1.py
.\.venv\Scripts\python.exe scripts/verify_e1b.py
```

The snapshot verifier checks the declared publication files/hashes. The observation verifier checks public export hashes, exact final-number rescoring from saved GSM completions, ARC scores and window records against compact results. The experiment verifiers recompute saved scores, transitions and paired uncertainty. This is reproducible analysis, not independent inference replication or proof that arbitrary files came from a model.

To rerun numerical/software tests in the recorded environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

There were 79 final pilot cases, 82 pre-E1 cases and 95 pre-E1b cases. These counts describe software validation, not independent scientific experiments. Some tests require CUDA and are skipped where unavailable.

## 3. Authenticate and download pinned checkpoints

Obtain access to the official Meta model pages listed in [ATTRIBUTION.md](ATTRIBUTION.md), then authenticate locally. Never put a token in Git, a command argument or an experiment configuration.

```powershell
.\.venv\Scripts\hf.exe auth login --no-add-to-git-credential
.\.venv\Scripts\python.exe scripts/check_gpu.py
.\.venv\Scripts\python.exe scripts/download_models.py --model 1b --revision 9213176726f574b556790deb65791e0c5aa438b6
.\.venv\Scripts\python.exe scripts/download_models.py --model 3b --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95
```

Only the pilot needs 1B; E1/E1b need 3B. The commands create ignored private caches and local model manifests. Frozen public manifests identify the selected questions and pinned dataset versions; preparation rebuilds and checks private question/token caches rather than resampling them.

## 4. Optional: reproduce the developmental 1B pilot

```powershell
.\.venv\Scripts\python.exe scripts/prepare_pilot.py
.\.venv\Scripts\python.exe scripts/run_pilot.py
```

After successful completion, replace `<new-pilot-run>` below with the raw directory printed by that run. Angle-bracket names are placeholders, not literal commands. Choose a new analysis directory:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_pilot.py --run results/raw/<new-pilot-run> --output results/processed/my-pilot
.\.venv\Scripts\python.exe scripts/verify_pilot.py --results results/processed/my-pilot
```

The pilot scorer had a documented numeric edge-case correction after inference; rescoring changed no saved prediction or correctness label. See the [scoring audit](experiments/pilot-1b-rtn-v1/scoring-audit.md). The two original affected source files are preserved under `experiments/pilot-1b-rtn-v1/scoring-source/`; current code uses the corrected parser. The pilot has different generation settings and a shorter WikiText sample than E1. It is a developmental comparison, not an independent replication of E1.

## 5. Reproduce E1: precision sweep

Read the [E1 protocol](experiments/e1-3b-rtn-v1/protocol.md) and [configuration](configs/e1-3b-rtn-v1.yaml). It fixes FP16/8/6/4/3/2 bits, group128, the same 400 GSM and 1172 ARC items, and full-test WikiText. Every configuration reloads the pristine checkpoint. Embeddings/output-head aliases, biases and norms remain high precision. GSM uses greedy batch-one generation with a 1024-token cap and a strict terminal numeric marker.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_e1.py
.\.venv\Scripts\python.exe scripts/run_e1.py
```

If interrupted, resume the same printed run with unchanged scientific sources, artifacts and environment:

```powershell
.\.venv\Scripts\python.exe scripts/run_e1.py --resume results/raw/<new-e1-run>
```

After all six configurations pass, analyze into a new directory:

```powershell
.\.venv\Scripts\python.exe scripts/finalize_e1.py --run results/raw/<new-e1-run> --output results/processed/my-e1
.\.venv\Scripts\python.exe scripts/plot_e1_recovery.py --results results/processed/my-e1
.\.venv\Scripts\python.exe scripts/verify_e1.py --results results/processed/my-e1
```

## 6. Reproduce E1b: fixed bits, different group sizes

Read the [E1b protocol](experiments/e1b-3b-group-size-v1/protocol.md) and [configuration](configs/e1b-3b-group-size-v1.yaml). The previous E1/pilot manifests are needed to reconstruct the 200 disjoint GSM items; rerunning earlier inference is not required. It fixes FP16 and three-bit groups 128/64/32, the same prompt/parser/decoding and full recomputed WikiText. The primary is paired group32-minus-group128 strict accuracy.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_e1b.py
.\.venv\Scripts\python.exe scripts/preflight_e1b.py
.\.venv\Scripts\python.exe scripts/run_e1b.py
```

The preflight uses synthetic memory inputs and two training-only timing controls, without choosing settings from new test outcomes. Do not run competing GPU jobs. If interrupted, use the printed directory:

```powershell
.\.venv\Scripts\python.exe scripts/run_e1b.py --resume results/raw/<new-e1b-run>
```

After all four configurations pass:

```powershell
.\.venv\Scripts\python.exe scripts/finalize_e1b.py --run results/raw/<new-e1b-run> --output results/processed/my-e1b
.\.venv\Scripts\python.exe scripts/verify_e1b.py --results results/processed/my-e1b
```

The recorded pristine/group128 reference hashes are strict consistency gates for the original environment. A mismatch needs investigation and a separately documented reproduction; do not silently overwrite the frozen reference to force a pass.

## Preserve the original record

Do not overwrite `experiments/*/results/`, change frozen manifests or shorten a sample after seeing outcomes. New raw runs stay under ignored `results/raw/`, with analysis under a new `results/processed/` directory. The public observation exports are field-selected derivatives of the original runs, not full private run directories; the strict finalizers require a newly completed raw run with its state/source snapshots.

`scripts/export_public_observations.py` can reconstruct the original publication exports only when the three original local raw runs are available. It requires their hashes to match recorded provenance, preserves all included values, and refuses to overwrite an export. It is not a command for importing arbitrary new inference as the original evidence.

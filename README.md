# CIR-Feat

Corruption-Invariant Residual Adaptation for the lightweight XFeat local
feature detector and descriptor.

![CIR-Feat architecture](paper/figures/method/fig01_cirfeat_architecture.png)

CIR-Feat augments a frozen XFeat representation with a 9,953-parameter gated
Haar-frequency residual. A post-hoc multiplier controls the robustness--clean
fidelity operating point, and an optional 2,097-parameter head predicts an
image-wise multiplier.

## Research status

The evidence supports a deliberately narrower conclusion than universal
robustness. On the strict 88-sequence HPatches population, the calibrated
three-seed severity-5 estimate is positive but its hierarchical 95% confidence
interval crosses zero. Across the complete 15-corruption, five-severity
profile, the fixed adapter does not improve the aggregate over XFeat. The
adaptive head is exploratory and strongest on severe corruptions.

The repository is therefore organized around one falsifiable question:

> Can a sub-10k-parameter residual adapter improve a frozen XFeat operating
> point under selected corruptions without materially damaging clean images?

## Research scope

- Frozen official XFeat backbone and heads.
- Three controlled variants: spatial, frequency, and frequency with a gate.
- Clean-to-corrupted HPatches evaluation with ten single and five compound
  corruptions, deterministic severity levels, and five unseen corruption types.
- Paired, pair-level statistics and explicit efficiency reporting.
- Adapter-only training on unlabeled natural images.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/cirfeat/` | Model, corruptions, evaluation, and training library |
| `configs/` | Versioned experiment configurations |
| `scripts/` | Training, evaluation, analysis, and figure generation |
| `tests/` | Unit and smoke tests |
| `paper/springer_submission/` | Self-contained Springer Nature LaTeX source |
| `paper/results/` | Compact result tables used by the manuscript |
| `docs/` | Runbooks and reproducibility notes |
| `vendor/accelerated_features/` | Apache-2.0 XFeat runtime snapshot |

Datasets, checkpoints, remote-session archives, and generated experiment
outputs are intentionally excluded from Git.

## Quick start

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

.\.venv\Scripts\python.exe scripts\download_data.py hpatches
.\.venv\Scripts\python.exe scripts\run_evaluation.py --methods sift xfeat --profile pilot
.\.venv\Scripts\python.exe -m pytest
```

For Linux/Vast.ai:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install -e '.[dev]'
python scripts/train_adapter.py --config configs/train_frequency_gated.yaml
```

## Paper

The accompanying manuscript is submitted separately and is not included in this
code-only repository. This repository contains the model, evaluation, corruption
generator, analysis scripts, and configurations needed to reproduce every number
and figure in the paper. Datasets, checkpoints, and generated evaluation
outputs are excluded from version control and are downloaded or produced by the
scripts.

## Three-hour GPU run

The deployment archive is intentionally code-only; the remote bootstrap
downloads HPatches and COCO from their public release URLs. From PowerShell:

```powershell
.\scripts\deploy_vast.ps1 -HostName <HOST> -Port <PORT>
ssh -p <PORT> root@<HOST> `
  "cd /workspace/cirfeat && bash scripts/run_vast_experiments.sh"
.\scripts\pull_vast_results.ps1 -HostName <HOST> -Port <PORT>
```

Set `MAX_STEPS=20` on the remote command for a billing-safe preflight. The
default run trains all three variants at seed 0, evaluates the 10-sequence gate,
computes paired confidence intervals, trains the gate winner at seeds 1 and 2,
and creates a checksummed result archive. The full HPatches-C evaluation is
deliberately run locally after downloading the winning checkpoints, so paid GPU
time is reserved for training.

## Data policy

Downloaded datasets and generated corruptions are excluded from version
control. Corruptions are generated on demand from a saved seed and a
versioned parameter table; the original HPatches homographies are never
modified.

## Upstream

The XFeat runtime modules and detector weights required by CIR-Feat are
vendored at
`vendor/accelerated_features` and retains its Apache-2.0 license and original
attribution. CIR-Feat is released under the Apache License 2.0.

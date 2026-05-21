# PyTorch Paper Reproducibility Snapshot

This directory contains the PyTorch research implementation for *Continuous
Neural Reparameterization as a Deep Geometric Prior for UV Unwrapping*. It is
included inside `NeuralUVAtlas` so the repository contains both the Rust atlas
implementation and the paper-side reproducibility code.

The snapshot is intentionally code-focused. It includes solver code, scripts,
configuration, and requirements. It excludes raw datasets, cached generated
results, copied paper figures, and LaTeX manuscript sources.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/run_manuscript_results.py --help
python -m compileall -q src scripts experiments/critique_response
```

Optional baselines and dataset helpers are listed in `requirements-optional.txt`.
They are needed for libigl baselines, xatlas preprocessing, notebooks, and
Hugging Face dataset access, but not for the basic neural solver or cached table
regeneration.

## Contents

```text
configs/                         Hyperparameters
src/                             SIREN, LBO features, losses, optimizer, metrics
scripts/                         Paper experiment and figure entry points
experiments/critique_response/   Reproducibility scripts for added probes
```

## Main Entry Points

```bash
# Compact smoke run, after meshes are available
python scripts/run_manuscript_results.py \
  --mode all \
  --quick \
  --meshes hand bob camel \
  --ablation-meshes hand bob camel \
  --skip-baselines \
  --continue-on-error

# NTK subspace diagnostic
python scripts/run_ntk_subspace_study.py

# Review bundle
python scripts/create_review_bundle.py
```

The Rust CLI can call this PyTorch solver through
`paper/scripts/paper_neural_solver_adapter.py`; see the root README and
`docs/paper_reproducibility.md`.

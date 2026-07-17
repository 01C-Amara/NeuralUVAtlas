# PyTorch Paper Reproducibility Snapshot

This directory contains the PyTorch research implementation for
*Validation-First Neural Reparameterization for Fixed-Chart UV Mapping*. It is
included inside `NeuralUVAtlas` so the repository contains both the Rust atlas
implementation and the paper-side reproducibility code.

The snapshot is intentionally code-focused. It includes solver code, scripts,
configuration, and requirements. It excludes raw datasets, cached generated
results, copied paper figures, and LaTeX manuscript sources.

## Quick Start

```bash
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# POSIX shell: source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/run_manuscript_results.py --help
python -m compileall -q src scripts experiments/critique_response
```

Optional baselines and dataset helpers are listed in `requirements-optional.txt`.
They are needed for libigl baselines, xatlas preprocessing, notebooks, and
Hugging Face dataset access, but not for the basic neural solver or cached table
regeneration.

## GeoInt Six-Arm Ablation

The GeoInt component-ablation runner has a local CPU check that uses the
repository's `fixtures/simple_quad.obj` and is not paper evidence:

```bash
QUICK_ROOT=/tmp/geoint-quick-check
python experiments/critique_response/run_geoint_component_ablation.py \
  run --quick --device cpu --out-dir "$QUICK_ROOT"
python experiments/critique_response/run_geoint_component_ablation.py \
  aggregate --scope quick --out-dir "$QUICK_ROOT"
python experiments/critique_response/run_geoint_component_ablation.py \
  verify --scope quick --out-dir "$QUICK_ROOT"
```

Paper runs use the exact ordered arms `full`, `no_lbo`, `no_tutte`,
`no_barrier`, `no_rejection`, and `neither`, all with seed 17. The clean matrix
is 9 smoke, 18 compact (Hand/Bob/Camel x 6), and 282 broader attempts (47 x 6):
309 attempts over 50 unique inputs. The broader inputs contain 1,443 parsed
components, not 1,443 statistical samples. Compact and broader tables remain
separate. Use the CPython 3.14.3 lock in `requirements-geoint-lock.txt` and do
not install `robust-laplacian`; the runner requires the manual cotangent backend.

Every attempt durably records its stage; determinism and allocator failures
stop only after that record is written. Resume and verification enforce exact
typed NPZ shapes, configured spectral widths, finite preprocessing, bounded
faces, and the configured warm-up target before recomputing UV metrics.

Raw publication evidence is kept outside this repository. Given a separately
supplied 323-file evidence bundle and its SHA-256-pinned manifest, the
`tables` subcommand validates all 309 records and regenerates the compact and
broader exports byte-for-byte. The repository license CSV still has unresolved
input-rights entries, and the historical broader cuts do not record the xatlas
version and options needed for exact regeneration. See
[`../docs/paper_reproducibility.md`](../docs/paper_reproducibility.md) for the
fresh-run, release-gate, and table-regeneration commands.

The known concrete preprocessing mismatch is `77948_xatlas_cut`: repeated
fresh cuts made with pinned xatlas 0.0.11 match each other byte-for-byte but
differ from the historical cut, whose xatlas version and options were not
recorded. Paper verification stays closed until that provenance and the other
release gates are resolved.

## Matched Direct-UV Control

`experiments/critique_response/run_matched_direct_uv.py` compares the SIREN
parameterization with direct per-vertex UV optimization. Both arms use the same
frozen input, exact Tutte start, area-mean extended Symmetric Dirichlet energy,
barrier, Adam/cosine schedule, 200-step schedule hold plus 4,800 energy steps,
invalid-step rejection, seed 17, and acceptance rule; only the optimized
variables differ.

The publication run uses the same CPython 3.14.3 environment frozen by
`requirements-geoint-lock.txt`. Do not install `robust-laplacian` (including
through `requirements-optional.txt`): the canonical neural arm uses the manual
cotangent LBO backend, and the publication gate records and checks that choice.

Run its focused tests from this `paper/` directory:

```bash
python -m pytest -q experiments/critique_response/test_matched_direct_uv.py
```

After the separately supplied inputs pass the adjacent 50-input manifest, a
small CPU interface check can run the first compact input with reduced budgets:

```bash
INPUT_ROOT=/path/to/geoint-inputs
OUT_DIR=/tmp/matched-direct-uv-smoke
python experiments/critique_response/run_matched_direct_uv.py run \
  --scope compact --limit 1 --iterations 5 --warmup-iterations 1 \
  --compact-dir "$INPUT_ROOT/compact" --broader-dir "$INPUT_ROOT/broader" \
  --output-dir "$OUT_DIR" --device cpu
```

This deliberately writes `summary.partial.json`, not publication TeX. The full
3 compact + 47 broader run and its audit contract are documented in
[`../docs/paper_reproducibility.md`](../docs/paper_reproducibility.md). Exact
historical processed inputs remain subject to the existing license and xatlas
provenance release gates; this code snapshot does not claim that they are
redistributable or exactly regenerable.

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

# Strict evidence-bundle table regeneration
python experiments/critique_response/run_geoint_component_ablation.py tables --help
```

The Rust CLI can call this PyTorch solver through
`paper/scripts/paper_neural_solver_adapter.py`; see the root README and
`docs/paper_reproducibility.md`.

# Paper Reproducibility

This artifact has two complementary parts in one repository. The Rust crates are
the atlas construction and validation layer. The `paper/` directory is the
curated code-only PyTorch research implementation used for the fixed-chart
neural solver, compact experiments, NTK--LBO diagnostics, and figure-generation
scripts.

## Layout

```text
NeuralUVAtlas/
  crates/          Rust atlas implementation
  paper/           PyTorch paper implementation and reproducibility snapshot
  docs/            Artifact documentation
```

The `paper/` snapshot intentionally excludes raw datasets, bulky generated
experiment folders, copied paper figures, cached result artifacts, and LaTeX
manuscript sources. It is meant to provide the code needed to regenerate results
when the external datasets and optional baselines are available.

## Python Environment

```bash
cd paper
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Optional baselines and dataset helpers are listed separately because they can be
platform-specific:

```bash
python -m pip install -r requirements-optional.txt
```

The core PyTorch solver does not require the optional packages. Optional
packages enable `libigl` baselines, xatlas preprocessing, notebooks, and
Hugging Face dataset access.

## Fast Smoke Checks

```bash
python scripts/run_manuscript_results.py --help
python -m compileall -q src scripts experiments/critique_response
```

Regenerate a compact smoke run with fewer iterations after downloading the small benchmark meshes:

```bash
python scripts/download_meshes.py
python scripts/run_manuscript_results.py \
  --mode all \
  --quick \
  --meshes hand bob camel \
  --ablation-meshes hand bob camel \
  --skip-baselines \
  --continue-on-error
```

## Main Paper Entry Points

- Compact benchmark, ablations, and manuscript tables:

  ```bash
  python scripts/run_manuscript_results.py --mode all \
    --meshes hand bob camel \
    --ablation-meshes hand bob camel
  ```

- NTK--LBO subspace study:

  ```bash
  python scripts/run_ntk_subspace_study.py
  ```

- NTK trajectory probe used for the critique-response analysis:

  ```bash
  python experiments/critique_response/run_ntk_trajectory_probe.py
  ```

- Runtime Pareto probes:

  ```bash
  python experiments/critique_response/run_runtime_pareto.py
  python experiments/critique_response/run_compact_runtime_pareto.py
  ```

- Thingi spectral-feature ablation:

  ```bash
  python experiments/critique_response/run_thingi_spectral_ablation.py
  ```

- BFF and OptCuts baseline adapters:

  ```bash
  python experiments/critique_response/run_bff_compact_baseline.py
  python experiments/critique_response/run_optcuts_baseline.py
  ```

  These require external baseline builds or Docker images and are therefore not
  part of the minimal smoke path.

## Generated-Mesh And Rust Atlas Checks

The Amara Spatial and large-scale atlas checks combine both repositories. Use
the PyTorch repository for dataset selection and paper-side summaries, and the
Rust repository for the atlas CLI:

```bash
cd paper
python scripts/download_amara_spatial_sample.py
python scripts/run_raw_mesh_pipeline.py --help
python scripts/summarize_amara_results.py --help
python scripts/run_rust_amara_sweep.py --help
```

The Rust CLI can also call the PyTorch solver directly through the external
adapter:

```bash
cd ..
cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/paper_neural.obj \
  --solver paper-neural \
  --paper-runner paper/scripts/paper_neural_solver_adapter.py \
  --external-arg --iterations --external-arg 500 \
  --external-arg --device --external-arg cpu \
  --strict --json
```

## Result Locations

PyTorch experiment outputs are written under `paper/experiments/` by the
corresponding scripts; generated outputs are not committed by default. Rust
atlas reports are emitted as JSON from `neuraluv-cli --json` or with
`--report PATH`.

For paper review, the minimal reproducibility path in this repository is: Rust
tests and fixture smokes from the root README, PyTorch script help/syntax checks,
and the Rust-to-PyTorch adapter smoke. Longer runs reproduce the extended
benchmarks when the external datasets and baseline solvers are available.

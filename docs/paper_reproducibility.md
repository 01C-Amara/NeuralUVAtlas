# Paper Reproducibility

This artifact has two complementary parts. `NeuralUVAtlas` is the Rust atlas
construction and validation layer. `NeuralUVReparameterization` is the PyTorch
research implementation used for the fixed-chart neural solver, compact
experiments, NTK--LBO diagnostics, figures, and `main.tex` paper build.

## Expected Layout

Keep the repositories as siblings so adapter paths in the README work without
extra configuration:

```text
workspace/
  NeuralUVAtlas/
  NeuralUVReparameterization/
```

## Python Environment

```bash
cd ../NeuralUVReparameterization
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
python scripts/run_manuscript_results.py --mode tables-from-cache
latexmk -pdf -interaction=nonstopmode main.tex
```

If the cached experiment outputs are not present, regenerate a compact smoke run
with fewer iterations:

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

- Review bundle and final PDF source package:

  ```bash
  python scripts/create_review_bundle.py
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
cd ../NeuralUVReparameterization
python scripts/download_amara_spatial_sample.py
python scripts/run_raw_mesh_pipeline.py --help
python scripts/summarize_amara_results.py --help
python scripts/run_rust_amara_sweep.py --help
```

The Rust CLI can also call the PyTorch solver directly through the external
adapter:

```bash
cd ../NeuralUVAtlas
cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/paper_neural.obj \
  --solver paper-neural \
  --paper-runner ../NeuralUVReparameterization/scripts/paper_neural_solver_adapter.py \
  --external-arg --iterations --external-arg 500 \
  --external-arg --device --external-arg cpu \
  --strict --json
```

## Result Locations

PyTorch experiment outputs are written under
`../NeuralUVReparameterization/experiments/` and figures under
`../NeuralUVReparameterization/figures/`. Rust atlas reports are emitted as JSON
from `neuraluv-cli --json` or with `--report PATH`.

For CVPR review, the minimal reproducibility path is: Rust tests and fixture
smokes from the root README, PyTorch `tables-from-cache`, and a clean `latexmk`
build of `main.tex`. Longer runs reproduce the extended benchmarks when the
external datasets and baseline solvers are available.

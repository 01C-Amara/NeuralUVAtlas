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
# PowerShell: .\.venv\Scripts\Activate.ps1
# POSIX shell: source .venv/bin/activate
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

The GeoInt six-arm ablation has a narrower CPython 3.14.3 reference environment:

```bash
cd paper
python -m venv .venv-geoint
# PowerShell: .\.venv-geoint\Scripts\Activate.ps1
# POSIX shell: source .venv-geoint/bin/activate
python -m pip install -r requirements-geoint-lock.txt
```

Use a separate environment for this protocol and do not install
`robust-laplacian`, including through `requirements-optional.txt`. The public
runner deliberately rejects that package so every arm uses the built-in manual
cotangent backend. The lock records the frozen publication environment:
Windows 11, an NVIDIA RTX 5070 Laptop GPU, driver 596.08, PyTorch 2.11 with
cu128, and CUDA 12.8. Exact hashes identify the reviewed evidence; numerical
identity across different GPU, driver, CUDA, or library stacks is not claimed.
Runtime and disk requirements must come from the frozen per-scope reports
rather than estimates from another run.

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

## GeoInt Component Ablation

The public runner is
`paper/experiments/critique_response/run_geoint_component_ablation.py`. Its six
matched arms are:

| Arm | Only declared change from `full` |
|---|---|
| `full` | None |
| `no_lbo` | Set the spectral feature count to zero |
| `no_tutte` | Disable warm-up and use the spectral target |
| `no_barrier` | Set both injectivity-barrier weights to zero |
| `no_rejection` | Disable flip-based step rejection |
| `neither` | Disable both the barrier and step rejection |

Every arm uses seed 17. The clean publication protocol has 9 smoke attempts,
18 compact attempts (Hand, Bob, and Camel x 6), and 282 broader attempts (47
inputs x 6): 309 attempts over 50 unique inputs. The broader inputs contain
1,443 parsed components; those are preprocessing units, not 1,443 independent
benchmark samples. Compact and broader results are reported separately.

### Local CPU check

From `paper/`, run the generated two-triangle fixture through all six arms, then
rebuild and verify its aggregate and TeX rows:

```bash
QUICK_ROOT=/tmp/geoint-quick-check
python experiments/critique_response/run_geoint_component_ablation.py \
  run --quick --device cpu --out-dir "$QUICK_ROOT"
python experiments/critique_response/run_geoint_component_ablation.py \
  aggregate --scope quick --out-dir "$QUICK_ROOT"
python experiments/critique_response/run_geoint_component_ablation.py \
  verify --scope quick --out-dir "$QUICK_ROOT"
```

This checks the public interface on CPU. It is deliberately small and is not a
paper result.

### Paper prepare, run, and aggregate

After a release-cleared input tree is available with `compact/` and `broader/`
matching `geoint_input_manifest.json` exactly, the complete flow from `paper/`
is:

```bash
INPUT_ROOT=path/to/release-cleared-geoint-inputs
OUT_DIR=/path/outside/the/repository/geoint-publication-run
RUNNER=experiments/critique_response/run_geoint_component_ablation.py

python "$RUNNER" prepare --scope all --input-root "$INPUT_ROOT" \
  --out-dir "$OUT_DIR" --device cuda
python "$RUNNER" run --scope all --input-root "$INPUT_ROOT" \
  --out-dir "$OUT_DIR" --device cuda
python "$RUNNER" aggregate --scope all --out-dir "$OUT_DIR"
```

The initial clean command does not use `--resume`; `all` is the exact ordered
9/18/282 matrix. Use `--scope smoke`, `--scope compact`, or `--scope broader`
to run one reviewed phase. `run` revalidates preparation before optimization.
It retains every valid, invalid,
non-finite, and exception attempt so table denominators cannot silently shrink.
Deterministic policy activation occurs inside each durable attempt. A
deterministic-operation or resource-exhaustion failure is recorded with its
stage and category before the controller stops; ordinary mesh/solver failures
remain recorded attempts and the matrix continues.

### Release gates

Paper preparation is intentionally blocked while any selected row in
`geoint_input_licenses.csv` is unresolved. In the current repository evidence,
Hand and Camel still need input-specific rights evidence, and the 47 broader
processed inputs lack the recorded historical xatlas version and options needed
for exact regeneration. The repository license CSV also marks three processed
inputs as non-redistributable. `scripts/cut_mesh_with_xatlas.py` pins and records
a new xatlas protocol for future cuts, but that does not retroactively establish
the historical preprocessing. In particular, repeated fresh
`77948_xatlas_cut` cuts made with pinned xatlas 0.0.11 agree byte-for-byte with
one another, but the fresh result differs from the historical cut in the
manifest. Do not treat the current manifest as permission to distribute its
referenced inputs.

Raw publication evidence must be supplied separately from the source
repository. The `tables` command consumes only a 323-file bundle with a
caller-supplied manifest SHA-256. It verifies the source/audit bindings, all 309
record hashes and denominators, and regenerates compact and broader exports
separately:

```bash
python "$RUNNER" tables \
  --evidence-root "$EVIDENCE_ROOT" \
  --evidence-manifest "$EVIDENCE_MANIFEST" \
  --evidence-manifest-sha256 "$EVIDENCE_MANIFEST_SHA256" \
  --output-dir "$TABLE_OUTPUT_DIR"
```

`TABLE_OUTPUT_DIR` must not already exist. The command writes the eight audited
scope exports and then `sha256sums.txt`; it fails on missing, extra, changed, or
aliased paths and never pools the two benchmark populations. Table tokens are
fixed: `invalid` is a scientifically invalid endpoint, `NF` is a known
non-finite value, `---` is unavailable, and `N/A` is not applicable.

### Reproducibility levels

- Input and artifact identity is byte-exact: manifests, parsed arrays, exact
  typed final-state contracts, aggregate files, TeX rows, and the archive ledger
  use SHA-256.

- Runtime determinism is requested with seed 17, a fixed eigensolver RNG,
  deterministic PyTorch algorithms, deterministic cuDNN settings, and a fixed
  cuBLAS workspace policy. This does not claim bitwise-identical numerical
  results across different GPU, driver, CUDA, or library stacks.

- Exact hashes identify the reviewed frozen artifact. A fresh numerical rerun
  on another stack should be assessed with release-recorded metric tolerances,
  not by claiming cross-stack bitwise identity.

## Matched SIREN vs Direct-UV Control

The matched control is implemented by
`paper/experiments/critique_response/run_matched_direct_uv.py`. It evaluates
Hand, Bob, Camel, and the same 47 stratified xatlas-cut inputs with two arms:
SIREN weights and direct per-vertex UV variables. Both arms start from the exact
same float32 Tutte map and share the area-mean stable Symmetric Dirichlet energy,
determinant barrier, Adam/cosine schedule, clipping, invalid-step rejection,
acceptance rule, 5,000 total iterations (200 schedule-hold + 4,800 energy), and
seed 17. The direct arm has no network fitting or LBO computation.

Use the CPython 3.14.3 environment frozen by
`paper/requirements-geoint-lock.txt` for the publication run. Do not install
`robust-laplacian` (including through `requirements-optional.txt`): the
canonical neural arm uses the manual cotangent LBO backend, and the publication
gate records and checks that backend.

Run the focused contract tests from `paper/`:

```bash
python -m pytest -q experiments/critique_response/test_matched_direct_uv.py
```

With a separately supplied input tree whose bytes and parsed arrays match
`experiments/critique_response/geoint_input_manifest.json`, the canonical CUDA
run is:

```bash
INPUT_ROOT=/path/to/release-cleared-geoint-inputs
OUT_DIR=/path/outside/the/repository/matched-direct-uv
RUNNER=experiments/critique_response/run_matched_direct_uv.py

python "$RUNNER" run --scope all \
  --compact-dir "$INPUT_ROOT/compact" \
  --broader-dir "$INPUT_ROOT/broader" \
  --output-dir "$OUT_DIR" --device cuda
python "$RUNNER" aggregate --output-dir "$OUT_DIR"
```

If an identical run is externally interrupted, repeat the `run` command with
`--resume`. Resume validates every existing record against the input identity,
parsed/solver arrays, protocol, method, and seed before skipping it. It also
requires the pinned requested device, environment fingerprint, and spectral
backend to match, and never overwrites the existing identity files.

The publication gate requires the bundled manifest SHA-256, the canonical
default protocol, seed 17, an available CUDA device, the manual cotangent LBO
backend, exactly 3 compact plus 47 broader inputs, both methods for every input,
and no `--limit` or iteration overrides. Only that 100-attempt matrix can emit
`summary.json` and `matched_direct_uv_table.tex`; reduced, CPU, reseeded, or
altered-protocol runs emit `summary.partial.json` only. Manifest/input-identity
prevalidation is a prerequisite and aborts a run if it fails; afterward,
per-arm errors and non-finite endpoints remain in the attempted denominator.
New runs use schema 2. A narrow schema-1 compatibility path exists only for the
already-started canonical artifact; it infers a manual backend at validation
time without rewriting that artifact.

Each input is checked twice for auditability. The manifest records hashes from
its deterministic OBJ parser; the runner separately records hashes from the
actual first-author solver loader. Vertex indexing can differ between those
parsers, so the hashes need not equal each other, but both contracts must match
their own recorded hashes/counts and both arms must return the same
solver-loaded vertex and face arrays. Publication aggregation rechecks these
fields before writing the table.

The compact table reports valid/attempted, non-positive triangles with their
evaluated-triangle denominators, median and mean ESD, minimum determinant,
median schedule-hold and energy-optimization times, end-to-end time, and
rejected steps. The JSON summary additionally records median stopping
iteration. End-to-end time
includes loading, normalization, Tutte/triangle setup, optimization, and final
metrics; the neural arm additionally includes LBO/features/model construction.
Except for valid/attempted, these summaries use finite completed endpoints;
the non-positive count uses all evaluated triangles among those endpoints.
Manifest/hash prevalidation is outside that timer. The historical input-license
and xatlas-regeneration limitations described above remain unchanged, so this
is a complete execution/audit path once cleared inputs are supplied, not a claim
that the historical processed inputs can currently be redistributed.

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

Write PyTorch experiment outputs outside the repository. Generated results,
manifests, logs, NPZ files, audit transcripts, and table evidence bundles are
not source artifacts and are not committed. Rust atlas reports are emitted as
JSON from `neuraluv-cli --json` or with `--report PATH`.

For paper review, the minimal reproducibility path in this repository is: Rust
tests and fixture smokes from the root README, PyTorch script help/syntax checks,
and the Rust-to-PyTorch adapter smoke. Longer runs reproduce the extended
benchmarks when the external datasets and baseline solvers are available.

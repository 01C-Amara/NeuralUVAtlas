# NeuralUVAtlas

> Validation-first UV atlas construction: a robust neural chart solver wrapped
> in deterministic repair, routing, fallback coverage, packing, and loop-level
> UV validation — so no chart that fails the reported local test silently
> enters the final atlas.

![NeuralUVAtlas — mesh to neural UV atlas](docs/assets/hero.png)

`NeuralUVAtlas` is the Rust atlas-construction artifact accompanying
*Validation-First Neural Reparameterization for Fixed-Chart UV Mapping*. It
provides deterministic mesh loading, repair, chart routing,
fallback coverage, packing, validation, JSON reporting, and C FFI bindings for
the large-scale atlas checks reported in the paper.

### Why local validity matters

A single flipped UV triangle can corrupt downstream texture baking or force
manual repair. The neural chart solver targets zero-flip, positive-determinant
maps under the per-triangle test, and the atlas builder treats every chart as
untrusted until loop-level UV validation and coverage checks pass. These local
tests do not by themselves exclude nonlocal UV overlap or boundary
self-intersection.

![Why robust UVs matter](docs/assets/why_robust_uvs.png)

### End-to-end result

A generated mesh is repaired, charted, solved, and packed into an atlas that
passes the reported loop-local test; the checkerboard transfer has zero flipped
triangles under that test.

![Generated mesh to packed neural atlas to zero-flip checkerboard](docs/assets/paper_teaser.png)

This repository is a unified artifact. The Rust crates provide deterministic
atlas assembly, routing, packing, validation, and FFI. The `paper/` directory
contains the PyTorch research implementation used for the high-fidelity neural
chart solver, manuscript experiments, NTK diagnostics, figure generation, and
paper build scripts. Every chart result is treated as untrusted until loop-level
UV validation and final coverage checks pass.

## Relationship To The Paper

- `paper/` is a curated code-only PyTorch snapshot for the fixed-chart neural
  solver, compact-chart experiments, Thingi10K probes, NTK--LBO diagnostics,
  and figure-generation scripts. It intentionally excludes raw datasets, cached
  generated results, copied paper figures, and LaTeX manuscript sources.
- `crates/` contains the native atlas-construction implementation used for
  validation-first routing, fallback coverage, packing, GLB/OBJ export, and
  machine-readable reports.
- The native `paper-native` backend is a bounded Rust port of the paper solver
  used for atlas checks. The full PyTorch experiments in `paper/` remain the
  source of the paper tables and diagnostics; the Rust CLI can call them through
  the `paper-neural` adapter when a full neural chart solve is desired.

## Unified Artifact Checklist

Rust atlas implementation:

```bash
cargo test
cargo run -q -p neuraluv-cli -- validate fixtures/simple_quad.obj --json --strict
cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_atlas.obj --json --strict
cargo build -p neuraluv-ffi --release
```

PyTorch paper reproducibility smoke check:

```bash
cd paper
python -m pip install -r requirements.txt
python scripts/run_manuscript_results.py --help
python -m compileall -q src scripts experiments/critique_response
```

For the full paper workflow, dataset setup, baselines, and figure regeneration,
see [docs/paper_reproducibility.md](docs/paper_reproducibility.md).

## Quick Start

```bash
git clone https://github.com/01C-Amara/NeuralUVAtlas.git
cd NeuralUVAtlas
cargo build -p neuraluv-cli
cargo test
```

Validate a mesh:

```bash
cargo run -q -p neuraluv-cli -- validate fixtures/simple_quad.obj --json --strict
```

Create a validated atlas:

```bash
cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_atlas.obj \
  --json --strict
```

The unwrap default is the bounded native paper solver. Use `auto`
explicitly when you want the faster harmonic/projection-first path:

```bash
cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_fast_auto.obj \
  --solver auto \
  --json --strict
```

Export to GLB:

```bash
cargo run -q -p neuraluv-cli -- export-glb /tmp/simple_atlas.obj /tmp/simple_atlas.glb
```

## What It Does

- Loads OBJ, glTF, and GLB triangle meshes.
- Validates topology and loop UVs.
- Repairs simple geometry defects such as duplicate/near-duplicate vertices,
  invalid faces, degenerate faces, duplicate faces, and unreferenced vertices.
  Repair evaluates near-weld, exact-weld, and no-weld candidates and keeps the
  topology-safe result, so seam-separated generated meshes are not accidentally
  collapsed into non-manifold fragments.
- Plans connected charts and explicit fallback coverage.
- Opens simple closed components with a deterministic native seam proposal.
- Solves chart UVs with harmonic/Tutte, native paper SIREN, or per-face fallback
  modes.
- Packs islands with deterministic max-rects packing, padding, rotation,
  polygon-derived bounds, texel-density primitives, and UDIM tile planning.
- Writes OBJ/MTL, embedded `.gltf`, and binary `.glb`.
- Emits JSON reports suitable for CI and batch asset experiments.
- Provides a C ABI through `neuraluv-ffi`.

## Visual Overview

The README includes a small subset of paper visuals so readers can quickly see
the atlas flow and diagnostics. These images are curated documentation assets;
the `paper/` snapshot itself remains code-only.

| Validation-first atlas construction |
|---|
| ![Validation-first atlas construction](docs/assets/paper_system_pipeline.png) |

| Compact chart diagnostics |
|---|
| ![Compact checkerboard comparison](docs/assets/paper_checkerboard_compact.png) |

| NTK--LBO diagnostic |
|---|
| ![NTK LBO alignment curves](docs/assets/paper_ntk_alignment.png) |

| Generated-mesh routing and fallback limitation |
|---|
| ![Surface routing, packed atlas, and tiny fallback islands](docs/assets/paper_amara_fallback.png) |

The artifact also includes lightweight scripts for rendering a checkered surface
view and a UV-layout plate from any generated OBJ. Regenerate local diagnostics
after changing packing or writeback:

```bash
./target/release/neuraluv unwrap input.glb \
  --out /tmp/neuraluv_asset.obj --repair --strict
blender --background --python tools/render_mesh_checker_blender.py -- \
  /tmp/neuraluv_asset.obj \
  /tmp/neuraluv_asset_mesh_checker.png --size 1400 --checks 36
python tools/render_uv_checker.py \
  /tmp/neuraluv_asset.obj \
  /tmp/neuraluv_asset_uv_checker.png --size 1400 --grid 32
```

## Installation

Prerequisites:

- Rust stable toolchain with Cargo.
- CUDA toolkit and a compatible NVIDIA driver if you want GPU-backed native
  paper solves.
- No Python dependency is needed for the native Rust path. Python is only needed
  when using the optional `paper-neural` external adapter.

```bash
cd NeuralUVAtlas
cargo build
cargo test
cargo build -p neuraluv-ffi --release
```

CUDA support is enabled in the default Rust feature set. The native paper solver
uses `NEURALUV_PAPER_NATIVE_DEVICE=auto` by default: CUDA-enabled builds try GPU
first and fall back to CPU if a CUDA device cannot be opened. Build normally for
GPU-first auto mode:

```bash
cargo build -p neuraluv-cli
cargo build -p neuraluv-ffi --release
cargo check -p neuraluv-core
```

The explicit `--features cuda` flag is usually redundant because `cuda` is a
default feature. For a portable CPU-only build, use `--no-default-features`. At
runtime, use `NEURALUV_PAPER_NATIVE_DEVICE=cpu` to force CPU or `cuda`/`gpu` to
request CUDA. Select a device with `NEURALUV_PAPER_NATIVE_CUDA_ORDINAL=N`.

CPU-only build:

```bash
cargo build -p neuraluv-cli --no-default-features
cargo build -p neuraluv-ffi --release --no-default-features
```

Release build:

```bash
cargo build -p neuraluv-cli --release
./target/release/neuraluv help
```

## GPU And Performance Controls

The native paper solver is bounded by default so raw generated assets
do not queue hundreds of full SIREN optimizations. It precomputes harmonic/Tutte
targets, scores eligible charts by expected neural benefit, optimizes only the
highest-priority bounded set, then writes the validated harmonic map for the
rest. Tune this behavior with:

- `NEURALUV_PAPER_NATIVE_MAX_OPT_CHARTS=N`: maximum full SIREN chart
  optimizations per unwrap call; default `4`.
- `NEURALUV_PAPER_NATIVE_MAX_OPT_FACES=N`: maximum faces in a chart eligible for
  full SIREN optimization; default `128`.
- `NEURALUV_PAPER_NATIVE_EXHAUSTIVE=1`: disable bounded scheduling and attempt
  full paper-native optimization on every accepted chart within the hard
  autodiff limits.
- `NEURALUV_PAPER_NATIVE_ITERS=N`: override the default optimizer iteration
  budget.
- `NEURALUV_AUTO_HARMONIC_MAX_FACES=N`: maximum chart size that `auto` sends to
  the harmonic/Tutte solver before using the faster projection path; default
  `512`.

Run the CLI from Cargo:

```bash
cargo run -q -p neuraluv-cli -- help
```

Or use the built binary:

```bash
./target/debug/neuraluv help
```

## CLI

```text
neuraluv validate MESH [--json] [--report PATH] [--strict]
neuraluv repair MESH OUT.obj [--json] [--report PATH]
neuraluv plan MESH [--min-chart-faces N] [--atlas-width F] [--atlas-height F]
                [--padding F] [--udim-tiles-u N] [--udim-tiles-v N]
                [--no-rotate] [--no-fallback] [--json] [--report PATH]
neuraluv export-obj MESH OUT.obj
neuraluv export-gltf MESH OUT.gltf
neuraluv export-glb MESH OUT.glb
neuraluv unwrap MESH --out OUT.obj [--solver paper-native|auto|classic|neural-native|per-face|paper-neural]
                [--udim-tiles-u N] [--udim-tiles-v N]
                [--repair] [--paper-runner PATH] [--external-arg VALUE]
                [--json] [--report PATH] [--strict]
```

## Typical Workflows

```bash
cargo run -q -p neuraluv-cli -- validate fixtures/simple_quad.obj --json

cargo run -q -p neuraluv-cli -- plan fixtures/simple_quad.obj \
  --atlas-width 1 --atlas-height 1 --padding 0.004 --json

cargo run -q -p neuraluv-cli -- plan fixtures/closed_tetrahedron.obj \
  --atlas-width 0.018 --atlas-height 0.018 \
  --padding 0 --udim-tiles-u 2 --udim-tiles-v 2 --json

cargo run -q -p neuraluv-cli -- repair fixtures/non_manifold_fragment.obj \
  /tmp/repaired.obj --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_atlas.obj --strict --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_fast_auto.obj --solver auto --strict --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_classic.obj --solver classic --strict --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/non_manifold_fragment.obj \
  --out /tmp/repaired_atlas.obj --solver neural-native --repair --strict --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_neural_native.obj --solver neural-native --strict --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_paper_native.obj --solver paper-native --strict --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/non_manifold_fragment.obj \
  --out /tmp/non_manifold_fallback.obj --solver per-face --strict --json

cargo run -q -p neuraluv-cli -- export-obj input.glb canonical.obj

cargo run -q -p neuraluv-cli -- export-gltf /tmp/simple_atlas.obj /tmp/simple_atlas.gltf

cargo run -q -p neuraluv-cli -- export-glb /tmp/simple_atlas.obj /tmp/simple_atlas.glb
```

`export-obj` also writes a matching `.mtl` sidecar.

## Solver Modes

`auto`

Uses the native harmonic/Tutte chart solve where the chart is suitable. If the
solve is invalid or the chart is a forced fallback chart, it writes per-face UV
fallback cells. This is the fastest validated mode; pass `--solver auto`
when speed is more important than paper-method fidelity.

`classic`, `classic-planar`, `planar`

Uses the native cotangent-weighted harmonic chart solver. Boundary vertices are
mapped to a convex circle by boundary arclength; interior vertices are solved by
positive cotangent-style relaxation with uniform fallback weights. Invalid
results under the reported local test fall back to per-face cells.

`neural-native`, `paper-native`, `native-paper`

Uses the native Rust port of the paper solver for accepted chart sizes. It first
computes the validated Tutte/harmonic chart target, then optimizes a SIREN with
the paper architecture: normalized xyz plus k=16 cotangent LBO/mass-matrix
eigenfeatures, four sinusoidal hidden layers of width 256, omega0=15 folded into
SIREN initialization, and a linear 2D UV output layer. Training uses dfdx
autodiff and Adam over a loss that combines Tutte warm-up, stable Symmetric
Dirichlet, and scheduled injectivity. The output is accepted only if local UV
validation passes and the stable Dirichlet score stays within 5% of the
validated harmonic target; otherwise the harmonic target is kept. Set
`NEURALUV_PAPER_NATIVE_ITERS=N` to override the default 5,000 optimizer steps.
Training evaluates candidate UVs every 50 steps and stops early after the
warm-up phase when the validated objective has not improved for 600 steps.
In CUDA-enabled builds, set `NEURALUV_PAPER_NATIVE_DEVICE=auto` or `cuda` to
run this same autodiff/backprop path on dfdx CUDA tensors. This bounded
paper-native backend is the default for `unwrap`. If full paper-native
optimization is not accepted, the atlas builder keeps the validated harmonic/Tutte
target rather than substituting an older lightweight neural approximation.

Paper-method functionality currently present in native Rust:

- SIREN architecture with 19 inputs, width 256, four sinusoidal hidden layers,
  linear 2D UV head, and omega0=15 SIREN initialization.
- k=16 cotangent LBO/mass-matrix eigenfeatures concatenated with normalized xyz.
- Tutte/harmonic warm-up target and warm-up loss.
- Stable Symmetric Dirichlet loss inside dfdx autodiff.
- Injectivity penalty with exponential schedule.
- Reverse-mode backpropagation through the network and loss.
- Adam optimizer.
- Early stopping based on validated chart objective stagnation.
- GPU-first auto mode in CUDA-enabled builds, with CPU fallback and runtime
  device selection.
- Cached CUDA device reuse and cached per-chart autodiff tensors for lower
  setup overhead in batch runs.
- Priority-scheduled chart selection with exhaustive mode for research
  parity runs.
- Compact parity test hook against the Python paper adapter.

`per-face`

Writes one small UV triangle cell per face. This gives deterministic full
coverage and local validity for pathological fragments, but it creates many
islands and is not intended as a high-quality artist-facing unwrap.

`paper-neural`

Calls an external executable with:

```text
--input INPUT_PATH --output OUTPUT_PATH
```

Repeated `--external-arg VALUE` entries are forwarded before `--input` and
`--output`. The intended adapter is:

```bash
paper/scripts/paper_neural_solver_adapter.py
```

Example:

```bash
cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/paper_neural.obj \
  --solver paper-neural \
  --paper-runner paper/scripts/paper_neural_solver_adapter.py \
  --external-arg --iterations --external-arg 500 \
  --external-arg --device --external-arg cuda \
  --strict --json
```

The child solver output is captured so CLI `--json` remains parseable. If the
child fails, stdout/stderr are printed with the failure.

## Reports

`unwrap --json` returns a single JSON object with:

- `coverage`: input faces, neural/fallback faces, output faces, coverage ratio.
- `pipeline`: stage statuses and notes for topology, components, packing, and
  pack validation.
- `atlas_writeback`: native atlas solver stats for native modes, including
  accepted CUDA and CPU paper-native chart counts.
- `output_uv_metrics`: local loop-UV validity.
- `output_quality_metrics`: geometry-aware distortion metrics.

For `paper-neural`, the report includes `solver`, `external_solver`, and
`external_args` instead of `atlas_writeback`.

Use `--report report.json` to write the same JSON to disk. Use `--strict` for CI
or batch jobs: invalid topology/UVs or failed unwrap validation produce a
non-zero exit code.

## API / FFI

Build the shared library:

```bash
cargo build -p neuraluv-ffi --release
```

The public C header is `include/neuraluv.h`. Every returned `char *` is an
owned UTF-8 JSON string and must be released with `neuraluv_string_free`.

Available functions:

- `neuraluv_version()`
- `neuraluv_validate_file_json(path)`
- `neuraluv_repair_file_json(input_path, output_path)`
- `neuraluv_unwrap_file_json(input_path, output_path, solver, repair)`

The FFI surface exposes native solvers only. The external `paper-neural` Python
adapter is intentionally CLI-only.

## Testing And Benchmarks

Run all native tests:

```bash
cargo test
```

Run a CPU-only compile check:

```bash
cargo check -p neuraluv-cli --no-default-features
```

Run the optional Python-adapter parity hook when the paper repository is
available:

```bash
NEURALUV_PAPER_ADAPTER=paper/scripts/paper_neural_solver_adapter.py \
  cargo test -p neuraluv-core native_paper_solver_matches_python_adapter_validity_when_available
```

The bundled fixtures are intentionally small and redistributable. They cover
valid UVs, missing UVs, flipped UVs, repair cleanup, sliver geometry,
multi-material OBJ, simple closed components, and non-manifold fallback.

## Repository Layout

```text
Cargo.toml
crates/
  neuraluv-core/      Native geometry, IO, topology, UV, chart, pack, and atlas-planning code
  neuraluv-cli/       Batch CLI wrapper around neuraluv-core
  neuraluv-ffi/       C ABI wrapper that returns JSON reports through owned strings
include/
  neuraluv.h          Public C header for the FFI surface
docs/
  artifact_strategy.md
  paper_reproducibility.md
paper/                   Code-only PyTorch paper implementation and experiment scripts
fixtures/
  simple_quad.obj
  non_manifold_fragment.obj
  closed_tetrahedron.obj
  duplicate_degenerate_repair.obj
  sliver_component.obj
  multi_material_quad.obj
  multi_material_quad.mtl
  missing_loop_uv.obj
  flipped_loop_uv.obj
```

The main core modules are:

- `io`: OBJ and GLTF/GLB loading, OBJ/MTL writing.
- `mesh`: basic triangle mesh and vector types.
- `topology`: mesh validity and connected face components.
- `uv`: UV validity and distortion metrics.
- `chart`: chart records and quality summaries.
- `pack`: shelf, max-rects, polygon-bound, texel-density, and UDIM packers.
- `atlas`: solver dispatch, chart UV generation, fallback writeback.
- `pipeline`: atlas planning, coverage accounting, and pack generation.

## Limitations and Future Work

The native atlas path runs end to end for batch artifact generation: load,
repair simple defects, chart, solve, pack, write OBJ/`.gltf`/GLB, validate, and
emit JSON. This is the bounded validation path; it does not run exhaustive
neural optimization on every chart. For full neural solves, use the PyTorch
code in `paper/` or the `paper-neural` adapter.

Future work is concentrated in quality and scale:

- **Seam-network optimization.** Current closed-mesh seam placement uses a
  deterministic geometry-aware heuristic. Future work should add multi-edge seam
  networks for high-genus meshes, visibility-aware seam scoring, recutting
  around poor determinant regions, and chart retry/split logic.
- **Deeper mesh surgery.** Repair now includes topology-safe tolerance welding
  and consistent winding repair. Future work should add hole filling, local
  non-manifold surgery, sliver remeshing, and remeshing invalid neighborhoods
  into cleaner chart candidates.
- **Sparse large-chart paper parity.** Native paper parity covers the SIREN
  architecture, LBO/mass-matrix features, autodiff loss, Adam, injectivity, and
  early stopping. Future work should replace dense large-chart spectral steps
  with a sparse generalized eigensolver and publish broader numeric parity
  tables against the Python research repo.
- **Mip/material-aware packing.** Packing is deterministic and UDIM-capable,
  with source-aware polygon overlap validation when island outlines are
  available. Future work should add mip-safe dilation, material-group scale
  preservation, texel-density policy presets, and richer UDIM metadata.
- **Scene-preserving export.** OBJ/MTL, embedded `.gltf`, and binary `.glb`
  writing work. Future work should preserve richer GLB scene/material structure
  and optionally support USD/FBX through narrow adapters.
- **Benchmark bundles.** The repo includes small redistributable fixtures.
  Future work should add reduced redistributable assets from the paper failure
  cases and representative Amara Spatial categories.

## External Paper Solver Adapter

The external `paper-neural` adapter lets this repo call the Python paper method
as a reference backend. This is the bridge between the Rust atlas layer and the
PyTorch reproducibility code:

```bash
cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/paper_neural.obj \
  --solver paper-neural \
  --paper-runner paper/scripts/paper_neural_solver_adapter.py \
  --external-arg --iterations --external-arg 500 \
  --external-arg --device --external-arg cpu \
  --strict --json
```

The native `neural-native`/`paper-native` backend is the Rust port used by the
large-scale atlas checks; it keeps validation and fallback behavior around the
neural solve so invalid neural outputs do not enter the final atlas silently.

## Citation

If you use this code, please cite:

```bibtex
@misc{salehi2026continuousneuralreparameterizationdeep,
      title={Continuous Neural Reparameterization as a Deep Geometric Prior for Robust Fixed-Chart UV Repair},
      author={Mohammad Sadegh Salehi},
      year={2026},
      eprint={2606.10050},
      archivePrefix={arXiv},
      primaryClass={cs.GR},
      url={https://arxiv.org/abs/2606.10050}, 
}
```

## License

Released under the [MIT License](LICENSE-MIT).

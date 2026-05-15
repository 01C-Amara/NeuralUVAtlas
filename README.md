# NeuralUVAtlas

`NeuralUVAtlas` is the production-oriented UV atlas package derived from the
Neural UV Reparameterization research prototype. The goal of this repository is
not just to reproduce the paper result, but to ship a deterministic batch
pipeline that can ingest real assets, produce UVs, validate them, and report
exactly what happened.

The code is Rust-first. The paper repository remains the high-fidelity research
reference; this repository owns the native production data model, CLI, packing,
validation, fallback behavior, and integration surface.

## Current Status

Implemented today:

- OBJ ingest/export with fan triangulation, material names, loop UVs, loop
  normals, and OBJ/MTL sidecar writing.
- GLTF/GLB ingest for triangle primitives with scene/node transforms, positions,
  first UV set, transformed normals, and material names.
- Topology validation: invalid indices, duplicate-index faces, degenerate faces,
  unreferenced vertices, boundary edges, non-manifold edges, connected
  components.
- Loop-level UV validation: flipped triangles, zero-area UV triangles, missing
  UV faces, invalid UV indices, and non-finite UVs.
- Geometry-aware UV quality metrics: symmetric Dirichlet, conformal distortion,
  area distortion variance, determinant range, and flip counts.
- Component-aware chart planning with explicit fallback accounting.
- Deterministic native repair for exact duplicate vertices, invalid faces,
  duplicate-index faces, degenerate faces, duplicate faces, and unreferenced
  vertices.
- Native closed-component seam proposal: no-boundary components are opened by
  selecting a low-area seam face, solving the remaining disk-like chart, and
  covering the seam face through explicit fallback.
- Deterministic max-rects packing with padding, 90-degree rotation, occupancy,
  overlap checks, out-of-bounds checks, polygon-outline-derived island bounds,
  texel-density scaling primitives, and UDIM tile planning.
- Native atlas writeback to OBJ/MTL with fresh packed loop UVs.
- Embedded-buffer `.gltf` and binary `.glb` export with loop-expanded vertices
  and UVs.
- Native solver modes: `auto`, `classic`, `neural-native`, and `per-face`.
- Native `neural-native` includes low-frequency Laplacian chart features, a
  small-chart analytic-gradient stable-Symmetric-Dirichlet refinement pass, and a finite
  stable-Dirichlet quality gate before accepting the SIREN fit over the
  harmonic target.
- External paper solver mode: `paper-neural`, using the adapter in the research
  repo.
- Strict CI-friendly exits for validation and unwrap commands.
- C ABI scaffold through `neuraluv-ffi` for validation, repair, and native
  unwrap JSON calls.
- Regression fixtures for valid OBJ, non-manifold fallback, closed-manifold
  fallback, repair cleanup, sliver geometry, multi-material OBJ, missing UVs,
  and flipped UVs.

Not production-complete yet:

- Closed/high-genus seam placement is implemented as a deterministic native
  seam proposal, not a global optimum search over all possible seam networks.
  Production can now unwrap simple closed components without blanket fallback;
  richer visibility/distortion-aware seam optimization remains future work.
- No robust mesh repair/remeshing for arbitrary generated fragments beyond
  conservative validation and fallback.
- No exact polygon collision packing, mip dilation, or material-group scale
  constraints yet. UDIM planning and texel-density scaling exist in the native
  core, and `plan`/`unwrap` can request UDIM tile grids.
- `neural-native` is a native SIREN warm-start fitter against the validated
  harmonic target with low-frequency Laplacian features, stable-Dirichlet
  analytic-gradient coordinate refinement, and a stable-Dirichlet acceptance
  gate. Native paper parity is closer, but not full: the native path still uses
  a compact native approximation rather than the full LBO/mass-matrix autodiff
  neural Dirichlet-gradient optimizer from the research repo.
- Output writing is OBJ/MTL, embedded-buffer `.gltf`, and binary `.glb`.
- PLY/STL ingest is not implemented yet.
- The Amara/Thingi regression assets are not bundled in this repo.

## Repository Layout

```text
Cargo.toml
crates/
  neuraluv-core/      Native geometry, IO, topology, UV, chart, pack, atlas, pipeline code
  neuraluv-cli/       Batch CLI wrapper around neuraluv-core
  neuraluv-ffi/       C ABI wrapper that returns JSON reports through owned strings
include/
  neuraluv.h          Public C header for the FFI surface
docs/
  production_strategy.md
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
- `pipeline`: production planning, coverage accounting, pack generation.

## Build And Test

```bash
cd /projects/sadegh/NeuralUVAtlas
cargo build
cargo test
cargo build -p neuraluv-ffi --release
```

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
neuraluv unwrap MESH --out OUT.obj [--solver auto|classic|neural-native|per-face|paper-neural]
                [--udim-tiles-u N] [--udim-tiles-v N]
                [--repair] [--paper-runner PATH] [--external-arg VALUE]
                [--json] [--report PATH] [--strict]
```

Examples:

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
  --out /tmp/simple_atlas.obj --solver classic --strict --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/non_manifold_fragment.obj \
  --out /tmp/repaired_atlas.obj --solver neural-native --repair --strict --json

cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/simple_neural_native.obj --solver neural-native --strict --json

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
fallback cells. This is the default production-safe mode.

`classic`, `classic-planar`, `planar`

Uses the native cotangent-weighted harmonic chart solver. Boundary vertices are
mapped to a convex circle by boundary arclength; interior vertices are solved by
positive cotangent-style relaxation with uniform fallback weights. Invalid
results fall back to per-face cells.

`neural-native`

Uses a native Rust SIREN warm-start fitter. It first computes the validated
harmonic target, then fits a small sinusoidal network over normalized 3D vertex
coordinates plus low-frequency Laplacian chart features when the chart is small
enough for the native dense eigensolver. The neural result is accepted only if
local UV validation passes; the stable Symmetric Dirichlet score must also stay
within 5% of the harmonic target. Otherwise the validated harmonic target is
kept. This is native and dependency light, but it is intentionally conservative.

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
../NeuralUVReparameterization/scripts/paper_neural_solver_adapter.py
```

Example:

```bash
cargo run -q -p neuraluv-cli -- unwrap fixtures/simple_quad.obj \
  --out /tmp/paper_neural.obj \
  --solver paper-neural \
  --paper-runner ../NeuralUVReparameterization/scripts/paper_neural_solver_adapter.py \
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
- `atlas_writeback`: native atlas solver stats for native modes.
- `output_uv_metrics`: local loop-UV validity.
- `output_quality_metrics`: geometry-aware distortion metrics.

For `paper-neural`, the report includes `solver`, `external_solver`, and
`external_args` instead of `atlas_writeback`.

Use `--report report.json` to write the same JSON to disk. Use `--strict` for CI
or batch jobs: invalid topology/UVs or failed unwrap validation produce a
non-zero exit code.

## What Remains To Complete The Pipeline

The remaining work is mostly about chart construction and production polish, not
the basic unwrap/write/validate loop.

1. Robust mesh repair

   The first native repair pass exists. Remaining work: tolerance-based vertex
   welding, sliver simplification, inconsistent winding repair, local
   non-manifold surgery, hole filling, and remeshing invalid neighborhoods into
   better charts instead of simply detecting or falling back.

2. Automatic seam cutting

   A first native seam proposal exists for closed components: the planner
   selects a low-area seam face, solves the remaining opened component as a
   disk-like chart, and keeps the seam face as explicit fallback coverage. This
   replaces blanket fallback on simple closed meshes. Remaining work: richer
   seam networks for high-genus meshes, visibility-aware seam scoring, recutting
   around bad determinant regions, and retry/split logic for low-quality
   charts.

3. Full native paper-method parity

   `neural-native` is native and useful, but a full port of the paper solver
   still needs:

   - generalized cotangent Laplacian/mass-matrix eigenfeature extraction for
     large charts,
   - bandwidth-controlled SIREN with the paper architecture,
   - Adam or equivalent optimizer,
   - neural-weight stable symmetric Dirichlet loss gradients with smooth
     determinant extension,
   - injectivity schedule and flip rejection/backtracking,
   - parity tests against the Python adapter on compact charts.

   Native paper parity is closer, but not full: `neural-native` now has
   small-chart Laplacian features, stable Symmetric Dirichlet coordinate
   refinement with analytic UV gradients, and a stable scoring gate for
   accepting/rejecting the SIREN fit. The missing piece is optimizing that loss
   directly through the full LBO-conditioned paper architecture with autodiff or
   equivalent reverse-mode gradients over neural weights, then matching the
   Python adapter on compact charts.

4. Production packing

   The max-rects packer is deterministic and validated. It now accepts
   polygon-outline-derived island bounds, can rescale islands by texel-density
   targets, and can plan islands across UDIM tiles. `plan` and `unwrap` expose
   `--udim-tiles-u`/`--udim-tiles-v`; native writeback flattens tile-local
   placements into UV space beyond `[0,1]` for UDIM-style layout. Remaining
   work: exact polygon collision tests instead of rectangular collision only,
   mip-safe dilation margins, material-group scale preservation, and richer
   UDIM metadata/export conventions.

5. Output formats

   OBJ/MTL, embedded-buffer `.gltf`, and binary `.glb` export are implemented.
   Remaining work: preserving richer scene/material structure and optional
   USD/FBX integration through narrow adapters.

6. Regression assets and benchmarks

   Synthetic redistributable fixtures now cover closed-manifold fallback,
   repair cleanup, sliver geometry, multi-material OBJ, missing UVs, flipped
   UVs, and non-manifold fallback. Remaining work: add reduced redistributable
   versions of the five xatlas-cut paper failures and representatives from the
   25-asset Amara Spatial pilot categories.

7. API/FFI surface

   The first C ABI exists for validate, repair, and native unwrap JSON calls.
   Remaining work: publish a versioned C header, add examples for C/C++/Python
   callers, provide binary packaging, and stabilize ABI compatibility rules.

## Relationship To The Paper Repo

`NeuralUVReparameterization` answers the research question: does neural
reparameterization provide a useful validity prior for UV charts?

`NeuralUVAtlas` answers the production question: can we build a deterministic,
native, batchable atlas pipeline with strict validation and fallback behavior?

The external `paper-neural` adapter lets this repo call the paper method as a
reference backend. The native `neural-native` backend is a production-oriented
Rust path that keeps dependencies light while the full paper-method parity port
is developed.

## Design Principles

- Prefer native Rust for long-lived pipeline state, validation, reports, and
  deterministic geometry bookkeeping.
- Keep optional C++ kernels behind narrow interfaces if they clearly outperform
  native code for repair, cutting, or packing.
- Treat every solver output as untrusted until loop-level UV validation and
  geometry-aware distortion metrics pass.
- Preserve full coverage through explicit fallback instead of silently dropping
  faces.
- Keep machine-readable reports stable enough for CI and batch asset pipelines.

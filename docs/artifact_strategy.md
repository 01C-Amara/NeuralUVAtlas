# Artifact Strategy

The paper prototype studies neural reparameterization as a validity-oriented
fixed-chart solver. This Rust artifact has a complementary role: deterministic
mesh processing, chart routing, fallback coverage, packing, validation, and
reports for large atlas-construction runs.

## Native Components

- Rust owns mesh topology, chart records, reports, deterministic orchestration,
  the CLI, and the C ABI.
- C++ should only be introduced behind narrow interfaces when a mature geometry
  kernel clearly outperforms native code for repair, cutting, or packing.
- Optional CUDA/Torch or Python adapters stay behind explicit solver modes so
  the native artifact remains reproducible without them.

## Why Rust First

The artifact challenge is less about one optimization loop and more about never
losing track of mesh validity across many malformed inputs. Rust gives strong
defaults for this: explicit ownership for mesh buffers, deterministic APIs, no
implicit nulls, and a straightforward C ABI. The intended boundary is:

1. Rust owns canonical mesh, chart, island, and report types.
2. Rust validates all inputs and outputs crossing FFI or external-solver
   boundaries.
3. External kernels never own long-lived atlas state.
4. Every backend emits the same report schema.

## Packing Requirements

- Polygonal island packing, not only bounding-box shelf packing.
- 90-degree rotation and optional free rotation.
- Configurable padding in pixels and UV units.
- Texel-density normalization across material groups.
- Multi-atlas/UDIM generation.
- Overlap, out-of-bounds, and zero-area UV validation.

## Validation Loop

1. Propose charts.
2. Parameterize charts.
3. Measure determinant, stretch, area, and boundary quality.
4. Split, retry, or route unsuitable charts to explicit fallback coverage.
5. Pack islands.
6. Validate the packed atlas.
7. Emit a machine-readable report.

## Current Scaffold

- `neuraluv-core::io::obj`: dependency-free OBJ loading/writing with fan
  triangulation, material-name tracking, loop-level texture-coordinate/normal
  preservation, and OBJ/MTL export.
- `neuraluv-core::io::gltf`: GLTF/GLB triangle-primitive ingest with scene/node
  transforms, positions, first UV set, inverse-transpose transformed normals,
  and material-name tracking.
- `neuraluv-core::topology`: boundary, non-manifold, degenerate-face, and
  component counts.
- `neuraluv-core::uv`: loop-level signed-area UV validity metrics with separate
  missing, invalid-index, non-finite, zero-area, and flipped-face counts.
- `neuraluv-core::chart`: chart records and quality summaries.
- `neuraluv-core::pack`: deterministic padded max-rects packer with 90-degree
  rotation, occupancy, overlap, and out-of-bounds validation; the older shelf
  packer remains as a simple baseline.
- `neuraluv-core::atlas`: deterministic packed atlas UV generation with
  chart-level harmonic/Tutte or neural solves for valid charts and per-face
  fallback for rejected fragments.
- `neuraluv-core::pipeline`: component-aware atlas planning with fallback
  accounting and packed-island output.
- `fixtures/`: regression fixtures for non-manifold fallback, missing loop UVs,
  flipped loop UVs, and simple valid OBJ smoke tests.
- `neuraluv-cli`: validation, repair, configurable planning, atlas sizing,
  canonical OBJ/MTL export, native unwrap with packed loop-UV writeback, strict
  CI-friendly exits, and machine-readable JSON reports.

## Next Artifact Milestones

1. Add polygon outlines and polygon-aware packing on top of the max-rects
   backend.
2. Broaden redistributable fixtures from compact charts, xatlas-cut failures,
   and representative generated-mesh categories when licenses allow.
3. Add numeric parity tables between the PyTorch chart solver and the bounded
   Rust `paper-native` backend.

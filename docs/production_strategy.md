# Production Strategy

The paper prototype proves that neural reparameterization can be useful as a validity-oriented chart solver. A production system needs a different center of gravity: deterministic mesh processing, fast native geometry kernels, and high-quality packing.

## Native Components

- Rust for mesh topology, reports, deterministic orchestration, CLI, and bindings.
- C++ only where mature geometry libraries are worth wrapping, such as robust boolean/remeshing kernels or existing UV packers.
- Optional CUDA/Torch module for neural refinement, kept behind a feature flag.

## Why Rust First

The production challenge is less about writing one clever optimization loop and more about never losing track of mesh validity across thousands of malformed assets. Rust gives us strong defaults for this: explicit ownership for mesh buffers, deterministic APIs, no implicit nulls, and easy construction of a safe C ABI later. C++ is still appropriate for specialized kernels or host integrations, but making it the whole package would increase memory-safety and build-system risk before we need that power.

The package should therefore be Rust-native at the orchestration layer, with optional C++ acceleration behind narrow interfaces:

1. Rust owns canonical mesh, chart, island, and report types.
2. Rust validates all inputs and outputs crossing FFI boundaries.
3. C++ kernels never own long-lived pipeline state.
4. Every native backend emits the same `PipelineReport` schema.

## Packing Requirements

- Polygonal island packing, not only bounding-box shelf packing.
- 90-degree rotation and optional free rotation.
- Configurable padding in pixels and UV units.
- Texel-density normalization across material groups.
- Multi-atlas/UDIM generation.
- Overlap, out-of-bounds, and zero-area UV validation.

## Quality Loop

1. Propose charts.
2. Parameterize charts.
3. Measure determinant, stretch, area, and boundary quality.
4. Split or repair bad charts.
5. Pack islands.
6. Validate packed atlas.
7. Emit machine-readable report.

## First Milestone

Reproduce the paper's 25-asset Amara pilot with a native packer and the same validity report schema.

## Current Scaffold

- `neuraluv-core::io::obj`: dependency-free OBJ loading/writing with fan triangulation, material-name tracking, loop-level texture-coordinate/normal preservation, and OBJ/MTL export.
- `neuraluv-core::io::gltf`: GLTF/GLB triangle-primitive ingest with scene/node transforms, positions, first UV set, inverse-transpose transformed normals, and material-name tracking.
- `neuraluv-core::topology`: boundary, non-manifold, degenerate-face, and component counts.
- `neuraluv-core::uv`: loop-level signed-area UV validity metrics with separate missing, invalid-index, non-finite, zero-area, and flipped-face counts.
- `neuraluv-core::chart`: chart records and quality summaries.
- `neuraluv-core::pack`: deterministic padded max-rects packer with 90-degree rotation, occupancy, overlap, and out-of-bounds validation; the older shelf packer remains as a simple baseline.
- `neuraluv-core::atlas`: deterministic packed atlas UV generation with chart-level planar projection for valid charts, per-face fallback for charts that fail local projection validity, and writeback diagnostics.
- `neuraluv-core::pipeline`: component-aware production-planning skeleton with fallback accounting and packed-island output.
- `fixtures/`: regression fixtures for non-manifold fallback, missing loop UVs, flipped loop UVs, and simple valid OBJ smoke tests.
- `neuraluv-cli`: demo, validation, configurable planning, atlas sizing, canonical OBJ/MTL export, native unwrap with packed loop-UV writeback, strict CI-friendly exits, and machine-readable JSON reports.

## Next Native Milestones

1. Add polygon outlines and polygon-aware packing on top of the max-rects backend.
2. Replace deterministic planar chart projection with neural/classical per-chart solve backends.
3. Add reduced fixtures from the 25-asset Amara pilot and the five xatlas-cut failures as soon as they can be redistributed safely.

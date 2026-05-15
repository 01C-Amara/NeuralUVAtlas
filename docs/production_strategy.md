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

- `neuraluv-core::io::obj`: dependency-free OBJ loading/writing with fan triangulation, material-name tracking, and loop-level texture-coordinate/normal preservation and export.
- `neuraluv-core::io::gltf`: GLTF/GLB triangle-primitive ingest with scene/node transforms, positions, first UV set, normals, and material-name tracking.
- `neuraluv-core::topology`: boundary, non-manifold, degenerate-face, and component counts.
- `neuraluv-core::uv`: signed-area UV validity metrics.
- `neuraluv-core::chart`: chart records and quality summaries.
- `neuraluv-core::pack`: deterministic padded shelf packer placeholder with overlap/out-of-bounds validation.
- `neuraluv-core::pipeline`: first component-aware production-planning skeleton with fallback accounting.
- `neuraluv-cli`: dependency-free demo and OBJ-backed commands for validation, configurable planning, atlas sizing, and machine-readable JSON reports.

## Next Native Milestones

1. Add robust transformed-normal handling for non-uniform GLTF/GLB scale.
2. Add material-library sidecar writing for OBJ export.
3. Add robust loop-level UV validation matching the paper's Blender evaluation.
4. Upgrade shelf packing to polygonal packing with occupancy and overlap checks.
5. Add regression fixtures from the 25-asset Amara pilot and the five xatlas-cut failures.

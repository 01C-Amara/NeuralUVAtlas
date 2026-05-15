# Production Strategy

The paper prototype proves that neural reparameterization can be useful as a validity-oriented chart solver. A production system needs a different center of gravity: deterministic mesh processing, fast native geometry kernels, and high-quality packing.

## Native Components

- Rust for mesh topology, reports, deterministic orchestration, CLI, and bindings.
- C++ only where mature geometry libraries are worth wrapping, such as robust boolean/remeshing kernels or existing UV packers.
- Optional CUDA/Torch module for neural refinement, kept behind a feature flag.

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

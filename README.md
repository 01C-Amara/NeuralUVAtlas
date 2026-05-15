# NeuralUVAtlas

Production-oriented UV atlas package inspired by the Neural UV Reparameterization research prototype.

This repo is intentionally separate from the paper code. The paper repo should remain reproducible and easy to inspect; this package can be engineered for speed, robust mesh IO, native packing, and application integration.

## Goals

- Full raw-mesh coverage with explicit validity reporting.
- Zero local flipped UV triangles after repair, cutting, solve, fallback, and packing.
- Production-quality atlas packing: padding, rotation, texel density, material groups, UDIMs, overlap checks.
- Fast native implementation in Rust, with C/C++/Python bindings where needed.
- Deterministic command-line behavior suitable for batch asset pipelines.

## Proposed Architecture

- `neuraluv-core`: Rust core geometry library.
- `neuraluv-cli`: command-line tool for batch unwrapping and validation.
- `neuraluv-pack`: future high-performance island packer crate.
- `neuraluv-ffi`: future C ABI for DCC/tool integrations.
- `neuraluv-python`: future Python bindings for research interoperability.

## Rust First, C++ Where It Earns Its Keep

Rust is the default implementation language for the production core because the hardest parts of this package are topology bookkeeping, deterministic validation, and keeping invalid generated meshes from corrupting the pipeline. Those are exactly the places where ownership, explicit error handling, and dependency-light crates pay off. C++ remains useful at the boundaries: wrapping mature geometry kernels, integrating with existing DCC/plugin SDKs, or providing a C ABI for applications that cannot link Rust directly.

The intended split is therefore:

- Rust: mesh/topology model, validation reports, chart orchestration, packing, CLI, regression tests.
- Optional C++: robust remeshing/boolean kernels or third-party packers when they outperform native code.
- Optional Python/Torch: research neural refinement path, kept out of the fast production default.

## Production Roadmap

1. Mesh IO and validation
   - Load OBJ, GLB/GLTF, PLY, STL.
   - Preserve material groups and existing UV metadata.
   - Report non-manifold edges, degenerate faces, tiny components, and boundary loops.

2. Repair and chart proposal
   - Conservative deterministic repair first.
   - Split connected components.
   - Cut closed manifolds to disk candidates.
   - Recut invalid or low-quality charts around bad determinant regions.

3. Parameterization backend
   - Use explicit solver modes instead of hidden fallback behavior.
   - Start with native classical projection/fallback for production throughput.
   - Keep the paper neural chart solver behind an external adapter contract.
   - Always expose per-chart metrics: flips, determinant, conformal stretch, area distortion.

4. Production packing
   - Polygonal island packing with rotation.
   - Texel-density constraints and per-material scale groups.
   - Pixel padding and mip-safe dilation margins.
   - Multi-atlas and UDIM output.
   - Post-pack overlap and degenerate UV checks.

5. Regression suite
   - The five failed xatlas-cut charts from the paper.
   - The 25-asset Amara Spatial pilot.
   - Synthetic non-manifold, sliver, and tiny-component stress cases.

## Initial CLI Sketch

```bash
neuraluv unwrap input.glb --out output.glb --report report.json
neuraluv validate output.glb --strict
neuraluv pack charts/*.obj --texel-density 512 --padding-px 8 --out atlas.obj
```

The current scaffold already includes dependency-free demo commands:

```bash
neuraluv validate-demo
neuraluv plan-demo
neuraluv validate mesh.obj
neuraluv validate mesh.glb --json
neuraluv unwrap mesh.glb --out atlas.obj --json --report report.json
neuraluv unwrap mesh.obj --out atlas.obj --solver classic --strict
neuraluv unwrap mesh.obj --out atlas.obj --solver neural-native --strict
neuraluv unwrap mesh.obj --out atlas.obj --solver per-face --strict
neuraluv unwrap chart.obj --out neural.obj --solver paper-neural \
  --paper-runner ../NeuralUVReparameterization/scripts/paper_neural_solver_adapter.py \
  --external-arg --iterations --external-arg 500 --external-arg --device --external-arg cuda \
  --strict
neuraluv validate atlas.obj --strict
neuraluv plan mesh.obj
neuraluv plan mesh.obj --min-chart-faces 32 --atlas-width 1 --atlas-height 1 --padding 0.004
neuraluv validate mesh.obj --json --report validation.json
neuraluv plan mesh.obj --json --report plan.json
neuraluv export-obj mesh.glb canonical.obj   # also writes canonical.mtl
```

The OBJ path is intentionally minimal at this stage: triangular and polygonal faces are supported, polygons are fan-triangulated, material names are recorded from `usemtl`, and texture coordinates plus normals are preserved per face corner for downstream loop-level validation/export. `export-obj` writes both a canonical OBJ and a simple MTL sidecar. `unwrap` runs topology planning, max-rects packing, and one of the explicit solver modes below, then validates the generated loop UVs before returning.

Solver modes:

- `auto`: native harmonic/Tutte chart solve where valid, per-face fallback where needed.
- `classic` / `planar`: native classical harmonic chart solve with per-face fallback on invalid chart topology or solve failure.
- `neural-native`: native Rust SIREN warm-start fitting against the validated harmonic chart target, accepted only if the generated loop UVs pass local validity checks.
- `per-face`: deterministic full-coverage fallback, useful for validity debugging and pathological fragments.
- `paper-neural`: calls an external executable with `--input` and `--output`; the adapter in `../NeuralUVReparameterization/scripts/paper_neural_solver_adapter.py` runs the SIREN/Tutte paper method and writes an OBJ with UVs. Repeated `--external-arg VALUE` entries are forwarded before `--input/--output`.

GLTF/GLB ingest supports triangle primitives with scene/node transforms, positions, first UV set, normals, and material names.

## Relationship To The Paper Repo

The research repo answers: does neural reparameterization provide a useful validity prior?

This repo should answer: can we ship a fast, robust, production-quality atlas package?

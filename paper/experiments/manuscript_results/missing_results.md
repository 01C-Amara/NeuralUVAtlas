# Missing manuscript results

Implemented reproducibly: Ours, LSCM, ARAP, SLIM, ablations, and NTK alignment.

Not implemented here:
- Blender ABF++: requires driving Blender as an external application.
- NJF zero-shot: requires a separate Neural Jacobian Fields implementation.
- Xatlas distortion metrics: the atlas duplicates seam vertices, so metrics are not directly comparable without a seam-split remapping adapter.
- Full SHREC/Thingi10K tables: require curated pre-cut disk-chart datasets under `data/meshes` or explicit paths.

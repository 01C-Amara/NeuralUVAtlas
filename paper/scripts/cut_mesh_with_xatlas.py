"""Seam-split meshes with xatlas and write cut OBJ charts.

The neural UV optimizer assumes every connected component is a topological disk.
Closed meshes therefore need a seam-cut preprocessing step. xatlas can generate
an atlas by duplicating vertices along seams; the resulting OBJ is geometry-only
compatible with the existing scanner/optimizer and additionally stores the
xatlas UVs as ``vt`` records for inspection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mesh_utils import load_mesh


def main() -> None:
    args = parse_args()
    input_paths = collect_inputs(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for input_path in input_paths:
        try:
            output_path = output_dir / f"{input_path.stem}_xatlas_cut.obj"
            row = cut_one(input_path, output_path)
            rows.append(row)
            print(
                f"[ok] {input_path.name} -> {output_path.name} "
                f"({row['input_vertices']}V/{row['input_faces']}F -> "
                f"{row['output_vertices']}V/{row['output_faces']}F)"
            )
        except Exception as exc:
            row = {
                "input": str(input_path),
                "output": None,
                "status": "failed",
                "error": str(exc),
            }
            rows.append(row)
            print(f"[failed] {input_path}: {exc}")
            if not args.continue_on_error:
                raise

    manifest_path = output_dir / "xatlas_cut_manifest.json"
    manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved manifest: {manifest_path}")
    print("\nNext scan command:")
    print(
        "  python scripts/scan_mesh_topology.py "
        f"--mesh-dir {output_dir} --pattern '*.obj' "
        f"--output-dir {Path(args.scan_output_dir)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", action="append", default=[], help="Input mesh path. May be repeated.")
    parser.add_argument("--mesh-dir", default=None, help="Directory of meshes to cut.")
    parser.add_argument("--pattern", default="*.obj", help="Pattern used with --mesh-dir.")
    parser.add_argument("--manifest", default=None, help="Topology manifest JSON for status filtering.")
    parser.add_argument(
        "--status",
        action="append",
        default=["closed_needs_cut"],
        help="Manifest status to include; default: closed_needs_cut. May be repeated.",
    )
    parser.add_argument("--output-dir", default="data/xatlas_cut_meshes")
    parser.add_argument("--scan-output-dir", default="experiments/xatlas_cut_manifest")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def collect_inputs(args: argparse.Namespace) -> list[Path]:
    paths = [Path(p) for p in args.mesh]
    if args.mesh_dir:
        paths.extend(sorted(Path(args.mesh_dir).glob(args.pattern)))

    if args.manifest:
        wanted = set(args.status)
        manifest_rows = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        paths.extend(Path(row["path"]) for row in manifest_rows if row.get("status") in wanted)

    unique = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    if not unique:
        raise ValueError("No input meshes selected.")
    return unique


def cut_one(input_path: Path, output_path: Path) -> dict:
    import xatlas

    vertices, faces = load_mesh(str(input_path), normalize=False)
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.uint32)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected triangular faces, got shape {faces.shape}")

    vertex_mapping, new_indices, new_uvs = xatlas.parametrize(vertices, faces)
    vertex_mapping = np.asarray(vertex_mapping, dtype=np.int64)
    new_indices = np.asarray(new_indices, dtype=np.uint32).reshape((-1, 3))
    new_uvs = np.asarray(new_uvs, dtype=np.float32)
    cut_vertices = vertices[vertex_mapping]

    write_obj_with_uv(output_path, cut_vertices, new_indices, new_uvs)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "status": "ok",
        "input_vertices": int(vertices.shape[0]),
        "input_faces": int(faces.shape[0]),
        "output_vertices": int(cut_vertices.shape[0]),
        "output_faces": int(new_indices.shape[0]),
        "duplicated_vertices": int(cut_vertices.shape[0] - vertices.shape[0]),
    }


def write_obj_with_uv(path: Path, vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# Seam-split by xatlas for NeuralUVReparameterization\n")
        for v in vertices:
            f.write(f"v {v[0]:.10g} {v[1]:.10g} {v[2]:.10g}\n")
        for uv in uvs:
            f.write(f"vt {uv[0]:.10g} {uv[1]:.10g}\n")
        for tri in faces:
            a, b, c = tri + 1
            f.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")


if __name__ == "__main__":
    main()

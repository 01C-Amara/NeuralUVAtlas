"""Seam-split meshes with xatlas and write cut OBJ charts.

The neural UV optimizer assumes every connected component is a topological disk.
Closed meshes therefore need a seam-cut preprocessing step. xatlas can generate
an atlas by duplicating vertices along seams; the resulting OBJ is geometry-only
compatible with the existing scanner/optimizer and additionally stores the
xatlas UVs as ``vt`` records for inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mesh_utils import load_mesh


EXPECTED_XATLAS_VERSION = "0.0.11"
CHART_OPTIONS = {
    "fix_winding": False,
    "max_boundary_length": 0.0,
    "max_chart_area": 0.0,
    "max_cost": 2.0,
    "max_iterations": 1,
    "normal_deviation_weight": 2.0,
    "normal_seam_weight": 4.0,
    "roundness_weight": 0.01,
    "straightness_weight": 6.0,
    "texture_seam_weight": 0.5,
    "use_input_mesh_uvs": False,
}
PACK_OPTIONS = {
    "bilinear": True,
    "blockAlign": False,
    "bruteForce": False,
    "create_image": False,
    "max_chart_size": 0,
    "padding": 0,
    "resolution": 0,
    "rotate_charts": True,
    "rotate_charts_to_axis": True,
    "texels_per_unit": 0.0,
}


def xatlas_protocol() -> dict:
    """Return the complete pinned seam-cut protocol."""
    return {
        "package": f"xatlas=={EXPECTED_XATLAS_VERSION}",
        "api": "Atlas.add_mesh + Atlas.generate",
        "chart": dict(CHART_OPTIONS),
        "pack": dict(PACK_OPTIONS),
        "vertex_dtype": "float32",
        "face_dtype": "uint32",
        "obj_float_format": ".10g",
    }


def main() -> int:
    args = parse_args()
    source_root = Path(args.source_root).resolve(strict=True)
    input_paths = collect_inputs(args, source_root)
    output_dir = Path(args.output_dir).resolve(strict=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    installed_version = importlib.metadata.version("xatlas")
    if installed_version != args.expected_version:
        raise RuntimeError(
            f"xatlas version mismatch: installed={installed_version}, expected={args.expected_version}"
        )

    rows = []
    for input_path in input_paths:
        relative_input = relative_name(input_path, source_root)
        output_path = output_dir / f"{input_path.stem}_xatlas_cut.obj"
        try:
            row = cut_one(
                input_path,
                output_path,
                input_name=relative_input,
                output_name=output_path.relative_to(output_dir).as_posix(),
            )
            rows.append(row)
            print(
                f"[ok] {input_path.name} -> {output_path.name} "
                f"({row['input_vertices']}V/{row['input_faces']}F -> "
                f"{row['output_vertices']}V/{row['output_faces']}F)"
            )
        except Exception as exc:
            row = {
                "input": relative_input,
                "output": None,
                "status": "failed",
                "error": safe_error(exc, [input_path, output_path, source_root, output_dir]),
            }
            rows.append(row)
            print(f"[failed] {input_path}: {exc}")
            if not args.continue_on_error:
                raise

    manifest_path = output_dir / "xatlas_cut_manifest.json"
    write_json_strict(
        manifest_path,
        {
            "schema_version": 2,
            "kind": "xatlas_cut_manifest",
            "protocol": xatlas_protocol(),
            "protocol_sha256": sha256_bytes(canonical_json_bytes(xatlas_protocol())),
            "rows": rows,
        },
    )
    print(f"Saved manifest: {manifest_path}")
    print("\nNext scan command:")
    print(
        "  python scripts/scan_mesh_topology.py "
        f"--mesh-dir {output_dir} --pattern '*.obj' "
        f"--output-dir {Path(args.scan_output_dir)}"
    )
    return 0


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
    parser.add_argument("--source-root", default=".", help="Root used to store relative source names.")
    parser.add_argument("--expected-version", default=EXPECTED_XATLAS_VERSION)
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def collect_inputs(args: argparse.Namespace, source_root: Path) -> list[Path]:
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
        resolved = path.resolve(strict=True)
        relative_name(resolved, source_root)
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    if not unique:
        raise ValueError("No input meshes selected.")
    return sorted(unique, key=lambda path: relative_name(path, source_root))


def cut_one(
    input_path: Path,
    output_path: Path,
    *,
    input_name: str,
    output_name: str,
) -> dict:
    import xatlas

    if xatlas.__version__ != EXPECTED_XATLAS_VERSION:
        raise RuntimeError(f"xatlas=={EXPECTED_XATLAS_VERSION} is required")
    vertices, faces = load_mesh(str(input_path), normalize=False)
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.uint32)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected triangular faces, got shape {faces.shape}")

    chart_options = xatlas.ChartOptions()
    pack_options = xatlas.PackOptions()
    for name, value in CHART_OPTIONS.items():
        setattr(chart_options, name, value)
    for name, value in PACK_OPTIONS.items():
        setattr(pack_options, name, value)
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices, faces)
    atlas.generate(chart_options=chart_options, pack_options=pack_options, verbose=False)
    vertex_mapping, new_indices, new_uvs = atlas[0]
    vertex_mapping = np.asarray(vertex_mapping, dtype=np.int64)
    new_indices = np.asarray(new_indices, dtype=np.uint32).reshape((-1, 3))
    new_uvs = np.asarray(new_uvs, dtype=np.float32)
    cut_vertices = vertices[vertex_mapping]

    write_obj_with_uv(output_path, cut_vertices, new_indices, new_uvs)
    return {
        "input": input_name,
        "output": output_name,
        "status": "ok",
        "input_sha256": sha256_file(input_path),
        "output_sha256": sha256_file(output_path),
        "input_vertices": int(vertices.shape[0]),
        "input_faces": int(faces.shape[0]),
        "output_vertices": int(cut_vertices.shape[0]),
        "output_faces": int(new_indices.shape[0]),
        "duplicated_vertices": int(cut_vertices.shape[0] - vertices.shape[0]),
    }


def relative_name(path: Path, root: Path) -> str:
    """Return a canonical relative name or reject a root escape."""
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    try:
        relative = resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError("input resolves outside --source-root") from exc
    return relative.as_posix()


def safe_error(exc: Exception, paths: list[Path]) -> str:
    """Remove local paths from a persisted failure message."""
    message = f"{type(exc).__name__}: {exc}".replace("\r", " ").replace("\n", " ")
    for path in sorted(paths, key=lambda value: len(str(value)), reverse=True):
        message = message.replace(str(path), "<path>").replace(path.as_posix(), "<path>")
    return re.sub(r"[A-Za-z]:[\\/][^\s,;]+", "<path>", message)[:500]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_bytes(payload: dict) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def write_json_strict(path: Path, payload: dict) -> None:
    """Write strict JSON atomically in the destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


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
    raise SystemExit(main())

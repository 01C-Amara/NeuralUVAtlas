"""Scan mesh topology and write a dataset manifest.

The neural UV pipeline currently assumes each connected component is already a
pre-cut disk chart. This scanner classifies meshes before large benchmark
sweeps so closed surfaces do not abort the run unexpectedly.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.initialization import _boundary_loops, _euler_characteristic, _face_components, _local_faces
from src.mesh_utils import load_mesh


def main() -> None:
    args = parse_args()
    mesh_paths = sorted(Path(args.mesh_dir).glob(args.pattern))
    rows = [scan_mesh(path, max_faces=args.max_faces) for path in mesh_paths]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "mesh_topology_manifest.json"
    csv_path = out_dir / "mesh_topology_manifest.csv"
    md_path = out_dir / "mesh_topology_manifest.md"

    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)

    print(f"Scanned {len(rows)} meshes")
    for status in sorted({row["status"] for row in rows}):
        count = sum(row["status"] == status for row in rows)
        print(f"  {status}: {count}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-dir", default=str(ROOT / "data" / "meshes"))
    parser.add_argument("--pattern", default="*.obj")
    parser.add_argument("--max-faces", type=int, default=100_000)
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "dataset_manifest"))
    return parser.parse_args()


def scan_mesh(path: Path, max_faces: int) -> dict:
    row = {
        "mesh": path.stem,
        "path": str(path),
        "vertices": None,
        "faces": None,
        "connected_components": None,
        "boundary_loop_count": None,
        "euler_characteristic": None,
        "genus_estimate": None,
        "tutte_allowed": False,
        "status": "invalid",
        "component_summaries": [],
        "error": None,
    }
    try:
        vertices, faces = load_mesh(str(path), normalize=False)
        vertices = np.asarray(vertices)
        faces = np.asarray(faces, dtype=np.int64)
        row["vertices"] = int(vertices.shape[0])
        row["faces"] = int(faces.shape[0])

        if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] == 0:
            row["error"] = "not a non-empty triangular mesh"
            return row
        if faces.shape[0] > max_faces:
            row["status"] = "too_large"

        component_summaries = []
        total_loops = 0
        global_chi = int(vertices.shape[0] - _unique_edge_count(faces) + faces.shape[0])
        for comp_idx, component_faces in enumerate(_face_components(faces)):
            used_vertices, local_faces = _local_faces(faces[component_faces])
            loops = _boundary_loops(local_faces)
            chi = _euler_characteristic(local_faces)
            loop_lengths = [int(len(loop)) for loop in loops]
            total_loops += len(loops)
            component_summaries.append(
                {
                    "component": comp_idx,
                    "vertices": int(used_vertices.size),
                    "faces": int(local_faces.shape[0]),
                    "boundary_loops": int(len(loops)),
                    "boundary_loop_lengths": loop_lengths,
                    "euler_characteristic": int(chi),
                    "disk_chart": bool(len(loops) == 1 and chi == 1 and loop_lengths and loop_lengths[0] >= 3),
                }
            )

        row["connected_components"] = len(component_summaries)
        row["boundary_loop_count"] = int(total_loops)
        row["euler_characteristic"] = int(global_chi)
        row["genus_estimate"] = estimate_genus(global_chi, total_loops, len(component_summaries))
        row["component_summaries"] = component_summaries
        row["tutte_allowed"] = bool(component_summaries and all(comp["disk_chart"] for comp in component_summaries))

        if row["status"] == "too_large":
            return row
        if row["tutte_allowed"]:
            row["status"] = "usable_single_chart"
        elif component_summaries and all(comp["boundary_loops"] == 0 for comp in component_summaries):
            row["status"] = "closed_needs_cut"
        else:
            row["status"] = "invalid"
        return row
    except Exception as exc:
        row["error"] = str(exc)
        return row


def estimate_genus(chi: int, boundary_loops: int, components: int) -> int | None:
    # For orientable surfaces: chi = 2c - 2g - b.
    value = 2 * components - boundary_loops - chi
    if value < 0 or value % 2:
        return None
    return int(value // 2)


def _unique_edge_count(faces: np.ndarray) -> int:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return int(np.unique(np.sort(edges, axis=1), axis=0).shape[0])


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "mesh",
        "status",
        "tutte_allowed",
        "vertices",
        "faces",
        "connected_components",
        "boundary_loop_count",
        "euler_characteristic",
        "genus_estimate",
        "path",
        "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_markdown(path: Path, rows: list[dict]) -> None:
    lines = [
        "# Mesh Topology Manifest",
        "",
        "| Mesh | Status | Tutte | V | F | Components | Boundary loops | Euler | Genus |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['mesh']} | {row['status']} | {str(row['tutte_allowed']).lower()} | "
            f"{row['vertices']} | {row['faces']} | {row['connected_components']} | "
            f"{row['boundary_loop_count']} | {row['euler_characteristic']} | {row['genus_estimate']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

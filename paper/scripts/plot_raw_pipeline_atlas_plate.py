"""Render a compact visual plate for raw/generated-mesh atlas results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


ROOT = Path(__file__).resolve().parents[1]


DEFAULT_RESULTS = [
    ROOT / "experiments/raw_mesh_pipeline_amara_polarbear_atlas_quality_retry/raw_pipeline_results.json",
    ROOT / "experiments/raw_mesh_pipeline_amara_spectacledbear_atlas_quality_retry/raw_pipeline_results.json",
    ROOT / "experiments/raw_mesh_pipeline_amara_basilisk_atlas_quality_retry/raw_pipeline_results.json",
    ROOT / "experiments/raw_mesh_pipeline_amara_boar_atlas_quality_retry/raw_pipeline_results.json",
    ROOT / "experiments/raw_mesh_pipeline_amara_sunbear_atlas_quality_retry/raw_pipeline_results.json",
]


def main() -> None:
    args = parse_args()
    result_paths = [Path(path) for path in (args.results or DEFAULT_RESULTS)]
    rows = []
    for path in result_paths:
        rows.extend(load_results(path))
    if not rows:
        raise SystemExit("No usable raw-pipeline result rows found.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    render_plate(rows, output)
    print(f"Saved: {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="*", help="raw_pipeline_results.json files")
    parser.add_argument(
        "--output",
        default=str(ROOT / "experiments/raw_mesh_pipeline_summary/amara_raw_atlas_plate.png"),
    )
    return parser.parse_args()


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        print(f"Skipping missing result file: {path}")
        return []
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not loaded:
        return []
    usable = []
    for row in loaded:
        atlas_path = ((row.get("solver") or {}).get("atlas") or {}).get("path")
        if not atlas_path:
            print(f"Skipping result row without atlas: {path} :: {row.get('mesh', 'unknown')}")
            continue
        row["_result_path"] = str(path)
        row["_atlas_path"] = atlas_path
        usable.append(row)
    return usable


def render_plate(rows: list[dict], output: Path) -> None:
    setup_style()
    n = len(rows)
    fig = plt.figure(figsize=(10.8, 2.25 * n), dpi=220)
    grid = fig.add_gridspec(n, 3, width_ratios=[1.05, 1.1, 1.35], wspace=0.12, hspace=0.22)

    for idx, row in enumerate(rows):
        mesh_ax = fig.add_subplot(grid[idx, 0], projection="3d")
        atlas_ax = fig.add_subplot(grid[idx, 1])
        text_ax = fig.add_subplot(grid[idx, 2])

        plot_mesh(mesh_ax, Path(row["repaired_path"]))
        plot_atlas(atlas_ax, Path(row["_atlas_path"]))
        write_metrics(text_ax, row)

        if idx == 0:
            mesh_ax.set_title("Repaired mesh", pad=2)
            atlas_ax.set_title("Packed neural atlas", pad=2)
            text_ax.set_title("Pipeline metrics", pad=2)

    fig.suptitle("Raw/generated mesh UV pipeline: full face coverage with zero-flip packed charts", y=0.995, fontsize=13)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.04)
    pdf_path = output.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved: {pdf_path}")


def plot_mesh(ax, mesh_path: Path) -> None:
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if faces.shape[0] > 2500:
        rng = np.random.default_rng(7)
        faces = faces[rng.choice(faces.shape[0], size=2500, replace=False)]
    tri = vertices[faces]
    colors = face_lighting(tri)
    collection = Poly3DCollection(tri, facecolors=colors, edgecolors=(0.12, 0.13, 0.15, 0.08), linewidths=0.08)
    ax.add_collection3d(collection)
    center = vertices.mean(axis=0)
    extent = np.max(vertices.max(axis=0) - vertices.min(axis=0))
    if extent <= 0:
        extent = 1.0
    ax.set_xlim(center[0] - extent / 2, center[0] + extent / 2)
    ax.set_ylim(center[1] - extent / 2, center[1] + extent / 2)
    ax.set_zlim(center[2] - extent / 2, center[2] + extent / 2)
    ax.view_init(elev=18, azim=-55)
    ax.set_axis_off()


def face_lighting(tri: np.ndarray) -> np.ndarray:
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norm, 1.0e-12)
    light = np.asarray([0.25, -0.55, 0.79])
    light = light / np.linalg.norm(light)
    shade = np.clip(0.55 + 0.45 * (normals @ light), 0.28, 1.0)
    base = np.asarray([0.62, 0.69, 0.78])
    return np.c_[base[0] * shade, base[1] * shade, base[2] * shade, np.full_like(shade, 0.95)]


def plot_atlas(ax, atlas_path: Path) -> None:
    uvs, faces, chart_ids = read_obj_uv_faces(atlas_path)
    if len(faces) == 0:
        ax.text(0.5, 0.5, "no atlas", ha="center", va="center")
        ax.set_axis_off()
        return
    triangles = uvs[faces]
    palette = plt.get_cmap("tab20")
    facecolors = [palette((chart_id % 20) / 20.0) for chart_id in chart_ids]
    collection = PolyCollection(
        triangles,
        facecolors=facecolors,
        edgecolors=(0.08, 0.09, 0.1, 0.18),
        linewidths=0.05,
    )
    ax.add_collection(collection)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#444444")


def read_obj_uv_faces(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    uvs: list[tuple[float, float]] = []
    faces: list[list[int]] = []
    chart_ids: list[int] = []
    current_chart = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("o chart_"):
                try:
                    current_chart = int(line.strip().split("_")[-1])
                except ValueError:
                    current_chart += 1
            elif line.startswith("vt "):
                _, u, v, *_ = line.split()
                uvs.append((float(u), float(v)))
            elif line.startswith("f "):
                face = []
                for token in line.split()[1:]:
                    parts = token.split("/")
                    tex_idx = int(parts[1] or parts[0]) - 1
                    face.append(tex_idx)
                if len(face) == 3:
                    faces.append(face)
                    chart_ids.append(current_chart)
    return np.asarray(uvs, dtype=np.float64), np.asarray(faces, dtype=np.int64), np.asarray(chart_ids, dtype=np.int64)


def write_metrics(ax, row: dict) -> None:
    ax.set_axis_off()
    solver = row.get("solver") or {}
    atlas = solver.get("atlas") or {}
    charts = [chart for chart in solver.get("charts", []) if chart.get("status") == "ok"]
    fallback = solver.get("fallback_charts", [])
    coverage = solver.get("coverage", {})
    metrics = [chart.get("metrics", {}) for chart in charts]
    dets = [item["min_det_J"] for item in metrics if "min_det_J" in item]
    esd = [item["E_SD"] for item in metrics if "E_SD" in item]
    name = compact_name(row["mesh"])
    lines = [
        name,
        f"status: {(row.get('chart') or {}).get('status', 'unknown')}",
        f"kept/rejected: {chart_report_value(row, 'kept_count')}/{chart_report_value(row, 'rejected_count')}",
        f"zero-flip neural: {solver.get('zero_flip', 0)}/{solver.get('attempted', 0)}",
        f"zero-flip fallback: {solver.get('fallback_zero_flip', 0)}/{solver.get('fallback_count', 0)}",
        f"face coverage: {coverage.get('coverage_pct', 0.0):.1f}% ({coverage.get('packed_faces', 0):,} faces)",
        f"fallback faces: {coverage.get('fallback_faces', 0):,} in {len(fallback):,} charts",
        f"quality retries: {solver.get('quality_retry_accepted', 0)}/{solver.get('quality_retried', 0)} accepted",
        f"min det / median det: {min(dets):.3g} / {np.median(dets):.3g}" if dets else "min det / median det: -",
        f"max / median E_SD: {max(esd):.2f} / {np.median(esd):.2f}" if esd else "max / median E_SD: -",
        f"atlas: {atlas.get('charts_packed', 0)} charts, occupancy {atlas.get('occupancy', 0.0):.3f}",
    ]
    ax.text(
        0.0,
        0.95,
        "\n".join(lines),
        ha="left",
        va="top",
        linespacing=1.35,
        fontsize=8.2,
        family="DejaVu Sans",
    )


def chart_report_value(row: dict, key: str) -> int:
    return int((row.get("chart_construction") or {}).get(key, 0))


def compact_name(name: str) -> str:
    name = name.replace("Animals_", "").replace("_SM_MeshGen_", " ")
    return name.replace("_", " ")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


if __name__ == "__main__":
    main()

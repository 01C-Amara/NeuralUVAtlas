"""Plot a limitation figure showing fallback atlas island proliferation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection


def main() -> None:
    args = parse_args()
    rows = json.loads(Path(args.raw_results).read_text(encoding="utf-8"))
    row = choose_row(rows, args.mesh)
    if row is None:
        raise SystemExit("No matching raw-pipeline row with an atlas was found.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    render(row, output)
    print(f"Saved: {output}")
    print(f"Saved: {output.with_suffix('.pdf')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-results", required=True)
    parser.add_argument("--mesh", default=None, help="Optional mesh stem. Defaults to the row with the most fallback charts.")
    parser.add_argument(
        "--output",
        default="experiments/amara_spatial_pilot_summary/amara_fallback_limitation.png",
    )
    return parser.parse_args()


def choose_row(rows: list[dict], mesh: str | None) -> dict | None:
    candidates = [row for row in rows if (row.get("solver") or {}).get("atlas")]
    if mesh:
        return next((row for row in candidates if row.get("mesh") == mesh), None)
    return max(candidates, key=lambda row: (row.get("solver") or {}).get("fallback_count", 0), default=None)


def render(row: dict, output: Path) -> None:
    solver = row["solver"]
    atlas_path = Path(solver["atlas"]["path"])
    uvs, faces, chart_ids = read_obj_uv_faces(atlas_path)
    fallback_ids = {int(item["chart_id"]) for item in solver.get("fallback_charts", [])}
    fallback_mask = np.asarray([chart_id in fallback_ids for chart_id in chart_ids], dtype=bool)
    triangles = uvs[faces]

    fig = plt.figure(figsize=(8.8, 4.3), dpi=220)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.9], wspace=0.15)
    ax = fig.add_subplot(grid[0, 0])
    text_ax = fig.add_subplot(grid[0, 1])

    colors = np.empty((len(triangles), 4), dtype=np.float64)
    colors[~fallback_mask] = np.asarray([0.16, 0.42, 0.74, 0.62])
    colors[fallback_mask] = np.asarray([0.88, 0.25, 0.18, 0.72])
    collection = PolyCollection(
        triangles,
        facecolors=colors,
        edgecolors=(0.05, 0.05, 0.05, 0.10),
        linewidths=0.035,
    )
    ax.add_collection(collection)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Packed atlas: neural charts vs fallback fragments")

    text_ax.set_axis_off()
    coverage = solver["coverage"]
    fallback = solver.get("fallback_charts", [])
    pca = sum(item.get("method") == "fallback_pca" for item in fallback)
    per_face = sum(item.get("method") == "fallback_per_face" for item in fallback)
    neural_charts = solver.get("attempted", 0)
    fallback_charts = solver.get("fallback_count", 0)
    fallback_faces = coverage.get("fallback_faces", 0)
    packed_faces = coverage.get("packed_faces", 0)
    lines = [
        compact_name(row["mesh"]),
        "",
        f"face coverage: {coverage.get('coverage_pct', 0.0):.1f}%",
        f"packed faces: {packed_faces:,}",
        f"neural charts: {neural_charts:,}",
        f"fallback charts: {fallback_charts:,}",
        f"fallback faces: {fallback_faces:,}",
        f"PCA fallback: {pca:,}",
        f"per-face fallback: {per_face:,}",
        "",
        "Limitation:",
        "full coverage is achieved, but messy",
        "generated fragments can create many",
        "tiny atlas islands. Production packing",
        "should merge, remesh, or recut these",
        "fragments before final atlas packing.",
    ]
    text_ax.text(0.0, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9, linespacing=1.35)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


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


def compact_name(name: str) -> str:
    return name.replace("Animation-like Characters_", "").replace("Animals_", "").replace("_SM_MeshGen_", " ")


if __name__ == "__main__":
    main()

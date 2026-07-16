#!/usr/bin/env python3
"""Render the ordered 47-input GeoInt benchmark as a 7-by-7 contact sheet."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


PAPER_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = PAPER_ROOT / "experiments" / "critique_response" / "run_geoint_component_ablation.py"
DEFAULT_MANIFEST = PAPER_ROOT / "experiments" / "critique_response" / "geoint_input_manifest.json"
GRID_SIZE = 7
EXPECTED_INPUTS = 47
EXPECTED_COMPONENTS = 1443
TILE_PIXELS = 224
CAMERA_ELEVATION_DEG = 20.0
CAMERA_AZIMUTH_DEG = -35.0


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def load_broader_rows(manifest_path: Path) -> list[dict[str, Any]]:
    """Load the exact ordered broader-input contract."""
    payload = json.loads(
        Path(manifest_path).read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    rows = [dict(row) for row in payload.get("inputs", []) if row.get("scope") == "broader"]
    if len(rows) != EXPECTED_INPUTS:
        raise ValueError(f"expected {EXPECTED_INPUTS} broader inputs, found {len(rows)}")
    ids = [str(row.get("id", "")) for row in rows]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("broader input IDs must be non-empty and unique")
    if sum(int(row.get("num_components", -1)) for row in rows) != EXPECTED_COMPONENTS:
        raise ValueError(f"broader manifest must contain {EXPECTED_COMPONENTS} components")
    for row in rows:
        if int(row.get("num_faces", 0)) <= 0 or not str(row.get("relative_path", "")):
            raise ValueError(f"incomplete broader input row: {row.get('id')}")
    return rows


def layout_cells(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map 47 inputs and two explanations to the fixed 49-cell grid."""
    if len(rows) != EXPECTED_INPUTS:
        raise ValueError(f"expected {EXPECTED_INPUTS} rows")
    cells = [{"kind": "input", **row} for row in rows]
    cells.extend(
        [
            {
                "kind": "legend",
                "title": "Input objects",
                "text": "Each tile is one xatlas-cut Thingi10K input; labels report source ID and face count.",
            },
            {
                "kind": "legend",
                "title": "Evaluation scope",
                "text": "47 inputs contain 1,443 nested connected components; this gallery provides dataset context, not an independent result.",
            },
        ]
    )
    return cells


def _load_runner():
    spec = importlib.util.spec_from_file_location("geoint_gallery_runner", RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load public runner: {RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _camera_rotation() -> np.ndarray:
    elevation = np.deg2rad(CAMERA_ELEVATION_DEG)
    azimuth = np.deg2rad(CAMERA_AZIMUTH_DEG)
    rotate_z = np.array(
        [[np.cos(azimuth), -np.sin(azimuth), 0.0], [np.sin(azimuth), np.cos(azimuth), 0.0], [0.0, 0.0, 1.0]]
    )
    rotate_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(elevation), -np.sin(elevation)], [0.0, np.sin(elevation), np.cos(elevation)]]
    )
    return rotate_x @ rotate_z


def _fit_and_project(vertices: np.ndarray) -> np.ndarray:
    """Apply one bounding-box fit and one orthographic camera to every input."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("gallery vertices must be finite three-dimensional coordinates")
    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)
    extent = float(np.max(bounds_max - bounds_min))
    if extent <= 0.0:
        raise ValueError("gallery input has zero spatial extent")
    fitted = (vertices - 0.5 * (bounds_min + bounds_max)) / extent
    return fitted @ _camera_rotation().T


def _mesh_image(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Rasterize one fixed-camera mesh while keeping final labels vector-based."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    projected = _fit_and_project(vertices)
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        raise ValueError("gallery faces must be a non-empty triangular array")
    if int(faces.min()) < 0 or int(faces.max()) >= projected.shape[0]:
        raise ValueError("gallery face index is outside the vertex array")

    triangles_3d = projected[faces]
    normals = np.cross(triangles_3d[:, 1] - triangles_3d[:, 0], triangles_3d[:, 2] - triangles_3d[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    unit_z = np.divide(normals[:, 2], lengths, out=np.zeros_like(lengths), where=lengths > 0.0)
    shade = 0.48 + 0.42 * np.abs(unit_z)
    base = np.array([0.22, 0.48, 0.64])
    colors = np.clip(shade[:, None] * base[None, :] + 0.10, 0.0, 1.0)
    order = np.argsort(triangles_3d[:, :, 2].mean(axis=1), kind="stable")

    figure = Figure(figsize=(1.0, 1.0), dpi=TILE_PIXELS, facecolor="#fafafa")
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    axis.add_collection(
        PolyCollection(
            triangles_3d[order, :, :2],
            facecolors=colors[order],
            edgecolors="none",
            linewidths=0.0,
        )
    )
    axis.set_xlim(-0.58, 0.58)
    axis.set_ylim(-0.58, 0.58)
    axis.set_aspect("equal")
    axis.axis("off")
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def render_gallery(rows: list[dict[str, Any]], input_root: Path, output_path: Path) -> None:
    """Render the manifest order with fixed styling and anonymous PDF metadata."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runner = _load_runner()
    root = Path(input_root).resolve(strict=True)
    cells = layout_cells(rows)
    figure, axes = plt.subplots(GRID_SIZE, GRID_SIZE, figsize=(12.0, 12.0), facecolor="white")
    for axis, cell in zip(axes.flat, cells, strict=True):
        axis.set_facecolor("#fafafa")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_edgecolor("#d5d9dd")
            spine.set_linewidth(0.5)
        if cell["kind"] == "input":
            path = runner.resolve_input_path(root, str(cell["relative_path"]))
            vertices, faces = runner.parse_obj_indexed(path, normalize=False)
            axis.imshow(_mesh_image(vertices, faces), interpolation="nearest")
            source_id = str(cell.get("source_id") or cell["id"]).replace("_xatlas_cut", "")
            axis.set_title(
                f"Thingi10K {source_id}\n{int(cell['num_faces']):,} faces",
                fontsize=6.2,
                color="#18212a",
                pad=2.0,
            )
        else:
            axis.text(0.06, 0.86, cell["title"], transform=axis.transAxes, fontsize=8.0, weight="bold", va="top")
            axis.text(0.06, 0.70, cell["text"], transform=axis.transAxes, fontsize=6.6, va="top", wrap=True, linespacing=1.35)
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98, wspace=0.08, hspace=0.30)
    output = Path(output_path)
    if output.suffix.lower() != ".pdf":
        raise ValueError("gallery output must be a PDF")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output,
        format="pdf",
        dpi=200,
        metadata={
            "Title": "GeoInt 47-input benchmark gallery",
            "Author": "",
            "Subject": "Dataset context for anonymous review",
            "Creator": "",
            "Producer": "",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="Root containing manifest-relative inputs.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True, help="Output PDF path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    render_gallery(load_broader_rows(args.manifest), args.input_root, args.output)
    print(f"Saved gallery: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

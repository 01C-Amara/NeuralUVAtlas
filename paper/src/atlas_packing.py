"""Simple UV atlas packing for independently solved charts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PackedChart:
    """Packed UV result for one chart."""

    chart_id: int
    packed_uv: np.ndarray
    bbox_min: tuple[float, float]
    bbox_max: tuple[float, float]
    surface_area: float

    def to_report(self) -> dict:
        return {
            "chart_id": int(self.chart_id),
            "bbox_min": [float(v) for v in self.bbox_min],
            "bbox_max": [float(v) for v in self.bbox_max],
            "surface_area": float(self.surface_area),
        }


@dataclass(frozen=True)
class AtlasPackingResult:
    """Packed atlas UVs and lightweight packing diagnostics."""

    packed_charts: list[PackedChart]
    atlas_width: float
    atlas_height: float
    occupancy: float

    @property
    def packed_uvs(self) -> list[np.ndarray]:
        return [chart.packed_uv for chart in self.packed_charts]

    def to_report(self) -> dict:
        return {
            "charts_packed": len(self.packed_charts),
            "atlas_width": float(self.atlas_width),
            "atlas_height": float(self.atlas_height),
            "occupancy": float(self.occupancy),
            "charts": [chart.to_report() for chart in self.packed_charts],
        }


def pack_chart_uvs(
    charts: Sequence[dict],
    padding: float = 0.02,
    shelf_width: float | None = None,
) -> AtlasPackingResult:
    """Pack solved chart UVs into a shared unit-square atlas.

    This is deliberately modest: it preserves each chart's UV aspect ratio,
    scales charts by the square root of their 3D surface area, and shelf-packs
    the boxes. It is good enough for pipeline validation and OBJ inspection.
    """
    if not charts:
        return AtlasPackingResult([], atlas_width=0.0, atlas_height=0.0, occupancy=0.0)

    prepared = [_prepare_chart({**chart, "order": order}) for order, chart in enumerate(charts)]
    prepared.sort(key=lambda item: item["size"][1], reverse=True)

    content_area = sum(float(item["size"][0] * item["size"][1]) for item in prepared)
    padded_area = sum(
        float((item["size"][0] + padding) * (item["size"][1] + padding))
        for item in prepared
    )
    widest = max(float(item["size"][0]) for item in prepared)
    if shelf_width is None:
        shelf_width = max(widest + 2.0 * padding, np.sqrt(max(padded_area, 1.0e-12)) * 1.25)

    placements: dict[int, np.ndarray] = {}
    x = padding
    y = padding
    row_height = 0.0
    max_x = 0.0
    for item in prepared:
        width = float(item["size"][0])
        height = float(item["size"][1])
        if x > padding and x + width + padding > shelf_width:
            y += row_height + padding
            x = padding
            row_height = 0.0
        placements[int(item["order"])] = item["local_uv"] + np.asarray([x, y], dtype=np.float64)
        max_x = max(max_x, x + width)
        x += width + padding
        row_height = max(row_height, height)

    atlas_width = max_x + padding
    atlas_height = y + row_height + padding
    denom = max(atlas_width, atlas_height, 1.0e-12)

    packed_by_order: list[PackedChart | None] = [None] * len(charts)
    for item in prepared:
        order = int(item["order"])
        packed_uv = placements[order] / denom
        bbox_min = tuple(np.min(packed_uv, axis=0).tolist())
        bbox_max = tuple(np.max(packed_uv, axis=0).tolist())
        packed_by_order[order] = PackedChart(
            chart_id=int(item["chart_id"]),
            packed_uv=packed_uv,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            surface_area=float(item["surface_area"]),
        )

    packed_charts = [chart for chart in packed_by_order if chart is not None]
    return AtlasPackingResult(
        packed_charts=packed_charts,
        atlas_width=float(atlas_width / denom),
        atlas_height=float(atlas_height / denom),
        occupancy=float(content_area / (denom * denom)),
    )


def write_packed_atlas_obj(
    path: str | Path,
    charts: Sequence[dict],
    packed_uvs: Sequence[np.ndarray],
) -> None:
    """Write a concatenated OBJ whose texture coordinates are packed UVs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Neural UV Reparameterization packed atlas\n")
        vertex_offset = 0
        vt_offset = 0
        for fallback_id, (chart, uv) in enumerate(zip(charts, packed_uvs)):
            chart_id = int(chart.get("chart_id", fallback_id))
            vertices = np.asarray(chart["vertices"], dtype=np.float64)
            faces = np.asarray(chart["faces"], dtype=np.int64)
            uv = np.asarray(uv, dtype=np.float64)

            handle.write(f"o chart_{chart_id:03d}\n")
            for vertex in vertices:
                handle.write(f"v {vertex[0]:.8f} {vertex[1]:.8f} {vertex[2]:.8f}\n")
            for texcoord in uv:
                handle.write(f"vt {texcoord[0]:.8f} {texcoord[1]:.8f}\n")
            for face in faces:
                entries = []
                for index in face:
                    vi = vertex_offset + int(index) + 1
                    ti = vt_offset + int(index) + 1
                    entries.append(f"{vi}/{ti}")
                handle.write(f"f {' '.join(entries)}\n")

            vertex_offset += vertices.shape[0]
            vt_offset += uv.shape[0]


def _prepare_chart(chart: dict) -> dict:
    vertices = np.asarray(chart["vertices"], dtype=np.float64)
    faces = np.asarray(chart["faces"], dtype=np.int64)
    uv = np.asarray(chart["uv"], dtype=np.float64)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("Each chart UV array must have shape (n, 2).")

    uv_min = np.min(uv, axis=0)
    uv_max = np.max(uv, axis=0)
    uv_size = uv_max - uv_min
    common_scale = max(float(np.max(uv_size)), 1.0e-12)
    local_uv = (uv - uv_min) / common_scale

    surface_area = _surface_area(vertices, faces)
    area_scale = np.sqrt(max(surface_area, 1.0e-12))
    local_uv = local_uv * area_scale
    size = np.maximum(np.max(local_uv, axis=0) - np.min(local_uv, axis=0), 1.0e-9)
    return {
        "order": int(chart.get("order", 0)),
        "chart_id": int(chart.get("chart_id", chart.get("order", 0))),
        "local_uv": local_uv,
        "size": size,
        "surface_area": surface_area,
    }


def _surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    if faces.size == 0:
        return 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    return float(np.sum(areas))

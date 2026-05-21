"""Fallback UV parameterizations for charts rejected by the neural solver gate."""

from __future__ import annotations

import numpy as np

from src.evaluate import compute_metrics


def pca_fallback_uv(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Project a chart/component to a stable two-dimensional PCA plane.

    This fallback is intentionally simple. It gives every rejected component a
    UV assignment so the raw pipeline can report full face coverage. It is not a
    replacement for the neural chart solver and may have overlaps on non-disk
    or highly curved components.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    centered = vertices - np.mean(vertices, axis=0, keepdims=True)
    if vertices.shape[0] == 1:
        return np.zeros((1, 2), dtype=np.float64)

    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        basis = vh[:2].T
    except np.linalg.LinAlgError:
        basis = np.eye(3, 2, dtype=np.float64)
    if basis.shape != (3, 2):
        padded = np.eye(3, 2, dtype=np.float64)
        padded[:, : basis.shape[1]] = basis
        basis = padded

    uv = centered @ basis
    if np.max(np.ptp(uv, axis=0)) <= 1.0e-12:
        uv = centered[:, :2].copy()
    if uv.shape[1] != 2:
        uv = np.pad(uv, ((0, 0), (0, 2 - uv.shape[1])), mode="constant")
    uv = _orient_to_reduce_flips(vertices, faces, uv)
    return uv.astype(np.float64, copy=False)


def fallback_chart_payload(
    chart,
    chart_id: int,
    method: str = "fallback_pca",
) -> tuple[dict, dict]:
    """Create a report and atlas payload for a rejected chart."""
    uv = pca_fallback_uv(chart.vertices, chart.faces)
    metrics = compute_metrics(uv, chart.vertices, chart.faces)
    report = {
        "chart_id": int(chart_id),
        "component_id": int(chart.component_id),
        "method": method,
        "source_faces": int(chart.source_faces),
        "source_vertices": int(chart.source_vertices),
        "reasons": list(chart.reasons),
        "metrics": {
            "E_SD": float(metrics["E_SD"]),
            "conformal": float(metrics["conformal_distortion"]),
            "area_var": float(metrics["area_distortion_var"]),
            "pct_flipped": float(metrics["pct_flipped"]),
            "min_det_J": float(metrics["min_det_J"]),
            "num_flipped": int(metrics["num_flipped"]),
            "num_triangles": int(metrics["num_triangles"]),
        },
    }
    payload = {
        "chart_id": int(chart_id),
        "vertices": chart.vertices,
        "faces": chart.faces,
        "uv": uv,
        "kind": method,
        "source_face_ids": chart.source_face_ids,
    }
    return report, payload


def fallback_chart_payloads(
    chart,
    start_chart_id: int,
    mode: str = "auto",
) -> list[tuple[dict, dict]]:
    """Create one or more fallback payloads for a rejected chart.

    ``auto`` first tries one PCA chart. If that chart contains flipped
    triangles, it falls back to one local chart per face, which maximizes
    coverage and local validity at the cost of more atlas islands.
    """
    if mode == "pca":
        return [fallback_chart_payload(chart, start_chart_id, "fallback_pca")]
    if mode == "per_face":
        return per_face_fallback_payloads(chart, start_chart_id)
    if mode != "auto":
        raise ValueError(f"Unknown fallback mode: {mode}")
    report, payload = fallback_chart_payload(chart, start_chart_id, "fallback_pca")
    if report["metrics"]["num_flipped"] == 0:
        return [(report, payload)]
    return per_face_fallback_payloads(chart, start_chart_id)


def per_face_fallback_payloads(chart, start_chart_id: int) -> list[tuple[dict, dict]]:
    payloads = []
    for offset, face in enumerate(np.asarray(chart.faces, dtype=np.int64)):
        vertices = np.asarray(chart.vertices[face], dtype=np.float64)
        faces = np.asarray([[0, 1, 2]], dtype=np.int64)
        uv = triangle_local_uv(vertices)
        metrics = compute_metrics(uv, vertices, faces)
        chart_id = int(start_chart_id + offset)
        source_face_id = int(chart.source_face_ids[offset]) if offset < chart.source_face_ids.size else -1
        report = {
            "chart_id": chart_id,
            "component_id": int(chart.component_id),
            "method": "fallback_per_face",
            "source_faces": 1,
            "source_vertices": int(vertices.shape[0]),
            "source_face_id": source_face_id,
            "reasons": list(chart.reasons),
            "metrics": {
                "E_SD": float(metrics["E_SD"]),
                "conformal": float(metrics["conformal_distortion"]),
                "area_var": float(metrics["area_distortion_var"]),
                "pct_flipped": float(metrics["pct_flipped"]),
                "min_det_J": float(metrics["min_det_J"]),
                "num_flipped": int(metrics["num_flipped"]),
                "num_triangles": int(metrics["num_triangles"]),
            },
        }
        payload = {
            "chart_id": chart_id,
            "vertices": vertices,
            "faces": faces,
            "uv": uv,
            "kind": "fallback_per_face",
            "source_face_ids": np.asarray([source_face_id], dtype=np.int64),
        }
        payloads.append((report, payload))
    return payloads


def triangle_local_uv(vertices: np.ndarray) -> np.ndarray:
    e1 = vertices[1] - vertices[0]
    e2 = vertices[2] - vertices[0]
    x_len = float(np.linalg.norm(e1))
    if x_len <= 1.0e-12:
        return np.asarray([[0.0, 0.0], [1.0e-6, 0.0], [0.0, 1.0e-6]], dtype=np.float64)
    x_axis = e1 / x_len
    e2x = float(np.dot(e2, x_axis))
    e2y = float(np.sqrt(max(np.dot(e2, e2) - e2x * e2x, 0.0)))
    if e2y <= 1.0e-12:
        e2y = 1.0e-6
    return np.asarray([[0.0, 0.0], [x_len, 0.0], [e2x, e2y]], dtype=np.float64)


def _orient_to_reduce_flips(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> np.ndarray:
    if faces.size == 0:
        return uv
    det = _triangle_det(vertices, faces, uv)
    flipped = int(np.sum(det <= 0.0))
    flipped_reflected = int(np.sum((-det) <= 0.0))
    if flipped_reflected < flipped:
        uv = uv.copy()
        uv[:, 1] *= -1.0
    return uv


def _triangle_det(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    u0 = uv[faces[:, 0]]
    u1 = uv[faces[:, 1]]
    u2 = uv[faces[:, 2]]
    uv_det = (u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1]) - (
        u1[:, 1] - u0[:, 1]
    ) * (u2[:, 0] - u0[:, 0])
    return uv_det / np.maximum(area2, 1.0e-12)

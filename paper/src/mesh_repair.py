"""Conservative mesh cleanup before chart construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.chart_validation import face_components, local_faces_from_global


@dataclass(frozen=True)
class MeshRepairReport:
    """Summary of conservative repair operations."""

    input_vertices: int
    input_faces: int
    output_vertices: int
    output_faces: int
    removed_invalid_vertex_faces: int
    removed_repeated_index_faces: int
    removed_degenerate_faces: int
    removed_duplicate_faces: int
    removed_unreferenced_vertices: int
    dropped_components: int
    dropped_component_faces: int

    def to_dict(self) -> dict:
        return asdict(self)


def repair_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    area_eps: float = 1.0e-12,
    min_component_faces: int = 1,
) -> tuple[np.ndarray, np.ndarray, MeshRepairReport]:
    """Apply deterministic low-risk mesh cleanup.

    This pass intentionally avoids aggressive topology editing. Non-manifold
    splitting and seam construction are chart-construction responsibilities.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    input_vertices = int(vertices.shape[0])
    input_faces = int(faces.shape[0])

    finite_vertices = np.isfinite(vertices).all(axis=1)
    valid_face_indices = np.all(finite_vertices[np.clip(faces, 0, max(input_vertices - 1, 0))], axis=1)
    in_range = np.all((faces >= 0) & (faces < input_vertices), axis=1)
    valid_face_indices &= in_range
    removed_invalid_vertex_faces = int(np.count_nonzero(~valid_face_indices))
    faces = faces[valid_face_indices]

    repeated = np.any(
        np.column_stack(
            [
                faces[:, 0] == faces[:, 1],
                faces[:, 1] == faces[:, 2],
                faces[:, 2] == faces[:, 0],
            ]
        ),
        axis=1,
    )
    removed_repeated = int(np.count_nonzero(repeated))
    faces = faces[~repeated]

    areas = _triangle_areas(vertices, faces)
    degenerate = areas <= area_eps
    removed_degenerate = int(np.count_nonzero(degenerate))
    faces = faces[~degenerate]

    faces, removed_duplicates = _remove_duplicate_faces(faces)
    faces, dropped_components, dropped_component_faces = _drop_small_components(
        faces,
        min_component_faces=min_component_faces,
    )
    vertices, faces, removed_unreferenced = _remove_unreferenced_vertices(vertices, faces)

    report = MeshRepairReport(
        input_vertices=input_vertices,
        input_faces=input_faces,
        output_vertices=int(vertices.shape[0]),
        output_faces=int(faces.shape[0]),
        removed_invalid_vertex_faces=removed_invalid_vertex_faces,
        removed_repeated_index_faces=removed_repeated,
        removed_degenerate_faces=removed_degenerate,
        removed_duplicate_faces=removed_duplicates,
        removed_unreferenced_vertices=removed_unreferenced,
        dropped_components=dropped_components,
        dropped_component_faces=dropped_component_faces,
    )
    return vertices, faces, report


def _triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    if faces.size == 0:
        return np.zeros(0, dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def _remove_duplicate_faces(faces: np.ndarray) -> tuple[np.ndarray, int]:
    if faces.size == 0:
        return faces, 0
    canonical = np.sort(faces, axis=1)
    _, keep = np.unique(canonical, axis=0, return_index=True)
    keep = np.sort(keep)
    return faces[keep], int(faces.shape[0] - keep.size)


def _drop_small_components(
    faces: np.ndarray,
    *,
    min_component_faces: int,
) -> tuple[np.ndarray, int, int]:
    if faces.size == 0 or min_component_faces <= 1:
        return faces, 0, 0
    keep_components = []
    dropped_components = 0
    dropped_faces = 0
    for component in face_components(faces):
        if component.size < min_component_faces:
            dropped_components += 1
            dropped_faces += int(component.size)
            continue
        keep_components.append(component)
    if not keep_components:
        return np.zeros((0, 3), dtype=np.int64), dropped_components, dropped_faces
    keep = np.sort(np.concatenate(keep_components))
    return faces[keep], dropped_components, dropped_faces


def _remove_unreferenced_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    if faces.size == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), int(vertices.shape[0])
    used_vertices, local_faces = local_faces_from_global(faces)
    removed = int(vertices.shape[0] - used_vertices.size)
    return vertices[used_vertices], local_faces, removed

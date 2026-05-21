"""UV initialization targets."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as splinalg


def build_warmup_target(
    target: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    eigenvectors: np.ndarray,
    require_disk: bool = True,
) -> np.ndarray:
    """Build the UV target used by the neural warm-up stage."""
    if require_disk:
        validate_disk_topology(faces)

    if target == "spectral":
        return spectral_initialization(eigenvectors)
    if target == "tutte":
        return tutte_initialization(vertices, faces)
    raise ValueError(f"Unknown warm-up target: {target}")


def spectral_initialization(eigenvectors: np.ndarray) -> np.ndarray:
    """Return the first two non-trivial LBO eigenvectors as UVs."""
    if eigenvectors.shape[1] < 2:
        raise ValueError("Spectral warm-up requires at least two eigenvectors.")
    return np.asarray(eigenvectors[:, :2], dtype=np.float64).copy()


def tutte_initialization(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute a uniform-weight Tutte embedding for disk components."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    uv = np.zeros((vertices.shape[0], 2), dtype=np.float64)

    components = _vertex_components(faces, vertices.shape[0])
    for chart_idx, component_vertices in enumerate(components):
        face_mask = np.all(np.isin(faces, component_vertices), axis=1)
        chart_faces_global = faces[face_mask]
        if chart_faces_global.size == 0:
            continue

        used_vertices, chart_faces = _local_faces(chart_faces_global)
        chart_vertices = vertices[used_vertices]
        boundary = validate_disk_topology(chart_faces, component_index=chart_idx)[0]

        chart_uv = _solve_uniform_tutte(chart_vertices, chart_faces, boundary)
        det = triangle_jacobian_determinants(chart_vertices, chart_faces, chart_uv)
        if np.median(det) < 0:
            chart_uv[:, 1] *= -1.0
            det = triangle_jacobian_determinants(chart_vertices, chart_faces, chart_uv)
        if np.any(det <= 0.0):
            min_det = float(det.min())
            raise ValueError(
                f"Tutte initialization folded chart {chart_idx}; min det={min_det:.6g}."
            )

        chart_uv[:, 0] += 2.5 * chart_idx
        uv[used_vertices] = chart_uv

    return uv


def validate_disk_topology(
    faces: np.ndarray,
    component_index: int | None = None,
) -> list[np.ndarray]:
    """Require each connected component to be one topological disk."""
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Disk validation requires triangular faces.")

    loops_by_component = []
    for chart_idx, component_faces in enumerate(_face_components(faces)):
        used_vertices, local_faces = _local_faces(faces[component_faces])
        del used_vertices
        loops = _boundary_loops(local_faces)
        chi = _euler_characteristic(local_faces)
        label = component_index if component_index is not None else chart_idx

        if len(loops) != 1 or chi != 1 or len(loops[0]) < 3:
            raise ValueError(
                "Input must be a pre-cut disk chart; "
                f"component {label} has {len(loops)} boundary loops and chi={chi}."
            )
        loops_by_component.append(loops[0])
    return loops_by_component


def triangle_jacobian_determinants(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
) -> np.ndarray:
    """Compute signed per-triangle UV Jacobian determinants."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    u0 = uv[faces[:, 0]]
    u1 = uv[faces[:, 1]]
    u2 = uv[faces[:, 2]]

    uv_det = _cross2(u1 - u0, u2 - u0)
    area2 = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    return uv_det / np.maximum(area2, 1e-12)


def _solve_uniform_tutte(
    vertices: np.ndarray,
    faces: np.ndarray,
    boundary: np.ndarray,
) -> np.ndarray:
    boundary = np.asarray(boundary, dtype=np.int64)
    n = vertices.shape[0]
    uv = np.zeros((n, 2), dtype=np.float64)
    uv[boundary] = _boundary_circle(vertices, boundary)

    boundary_mask = np.zeros(n, dtype=bool)
    boundary_mask[boundary] = True
    interior = np.flatnonzero(~boundary_mask)
    if interior.size == 0:
        return uv

    laplacian = _uniform_laplacian(faces, n)
    Lii = laplacian[interior][:, interior]
    Lib = laplacian[interior][:, boundary]
    uv[interior] = splinalg.spsolve(Lii, -Lib @ uv[boundary])
    return uv


def _boundary_circle(vertices: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    loop_vertices = vertices[boundary]
    edge_lengths = np.linalg.norm(
        np.roll(loop_vertices, -1, axis=0) - loop_vertices,
        axis=1,
    )
    perimeter = edge_lengths.sum()
    if perimeter <= 1e-12:
        raise ValueError("Boundary loop has zero perimeter.")

    angles = 2.0 * np.pi * np.r_[0.0, np.cumsum(edge_lengths[:-1])] / perimeter
    return np.column_stack([np.cos(angles), np.sin(angles)])


def _uniform_laplacian(faces: np.ndarray, n: int) -> sp.csr_matrix:
    edges = _unique_edges(faces)
    rows = np.r_[edges[:, 0], edges[:, 1]]
    cols = np.r_[edges[:, 1], edges[:, 0]]
    adjacency = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    return sp.diags(degree, format="csr") - adjacency


def _boundary_loops(faces: np.ndarray) -> list[np.ndarray]:
    edge_counts: dict[tuple[int, int], int] = {}
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (min(int(a), int(b)), max(int(a), int(b)))
            edge_counts[key] = edge_counts.get(key, 0) + 1

    boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
    if not boundary_edges:
        return []

    adjacency: dict[int, list[int]] = {}
    for a, b in boundary_edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)

    unused = {tuple(edge) for edge in boundary_edges}
    loops = []
    while unused:
        start_a, start_b = next(iter(unused))
        loop = [start_a, start_b]
        unused.remove((start_a, start_b))
        prev, current = start_a, start_b

        while current != start_a:
            neighbors = adjacency.get(current, [])
            candidates = [n for n in neighbors if n != prev]
            if not candidates:
                break
            nxt = candidates[0]
            edge = (min(current, nxt), max(current, nxt))
            if edge not in unused:
                if nxt == start_a:
                    current = start_a
                break
            unused.remove(edge)
            loop.append(nxt)
            prev, current = current, nxt

        if len(loop) >= 3:
            loops.append(np.asarray(loop[:-1] if loop[-1] == loop[0] else loop, dtype=np.int64))

    return loops


def _face_components(faces: np.ndarray) -> list[np.ndarray]:
    face_sets = [set(face.tolist()) for face in faces]
    vertex_to_faces: dict[int, list[int]] = {}
    for face_idx, face in enumerate(faces):
        for vertex_idx in face:
            vertex_to_faces.setdefault(int(vertex_idx), []).append(face_idx)

    seen = np.zeros(faces.shape[0], dtype=bool)
    components = []
    for start in range(faces.shape[0]):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        component = []
        while stack:
            face_idx = stack.pop()
            component.append(face_idx)
            for vertex_idx in face_sets[face_idx]:
                for neighbor in vertex_to_faces[vertex_idx]:
                    if not seen[neighbor]:
                        seen[neighbor] = True
                        stack.append(neighbor)
        components.append(np.asarray(component, dtype=np.int64))
    return components


def _vertex_components(faces: np.ndarray, n_vertices: int) -> list[np.ndarray]:
    adjacency: list[list[int]] = [[] for _ in range(n_vertices)]
    for a, b in _unique_edges(faces):
        adjacency[int(a)].append(int(b))
        adjacency[int(b)].append(int(a))

    used = np.unique(faces)
    used_mask = np.zeros(n_vertices, dtype=bool)
    used_mask[used] = True
    seen = np.zeros(n_vertices, dtype=bool)
    components = []
    for start in used:
        if seen[start]:
            continue
        stack = [int(start)]
        seen[start] = True
        component = []
        while stack:
            vertex_idx = stack.pop()
            component.append(vertex_idx)
            for neighbor in adjacency[vertex_idx]:
                if used_mask[neighbor] and not seen[neighbor]:
                    seen[neighbor] = True
                    stack.append(neighbor)
        components.append(np.asarray(component, dtype=np.int64))
    return components


def _local_faces(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used_vertices, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return used_vertices, inverse.reshape(faces.shape)


def _unique_edges(faces: np.ndarray) -> np.ndarray:
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def _euler_characteristic(faces: np.ndarray) -> int:
    return int(np.unique(faces).size - _unique_edges(faces).shape[0] + faces.shape[0])


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

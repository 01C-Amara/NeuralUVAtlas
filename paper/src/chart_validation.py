"""Chart topology and geometry validation utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


VALID_DISK = "valid_disk"
MULTI_COMPONENT_DISK_COLLECTION = "multi_component_disk_collection"
CLOSED_NEEDS_CUT = "closed_needs_cut"
NON_DISK_BOUNDARY = "non_disk_boundary"
NON_MANIFOLD = "non_manifold"
DEGENERATE = "degenerate"
TOO_SMALL = "too_small"


@dataclass(frozen=True)
class ComponentAnalysis:
    """Topology and basic geometry stats for one face-connected component."""

    component_id: int
    faces: int
    vertices: int
    euler_characteristic: int
    boundary_loops: int
    boundary_vertices: int
    non_manifold_edges: int
    degenerate_faces: int
    min_area: float
    max_aspect_ratio: float
    boundary_perimeter: float
    is_disk: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ChartAnalysis:
    """Validation report for a candidate UV chart or chart collection."""

    status: str
    vertices: int
    faces: int
    components: list[ComponentAnalysis]
    non_manifold_edges: int
    degenerate_faces: int
    min_area: float
    max_aspect_ratio: float
    quality_flags: list[str]

    @property
    def is_valid_for_tutte(self) -> bool:
        return self.status in {VALID_DISK, MULTI_COMPONENT_DISK_COLLECTION}

    def to_dict(self) -> dict:
        data = asdict(self)
        data["is_valid_for_tutte"] = self.is_valid_for_tutte
        return data


def analyze_chart(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    area_eps: float = 1.0e-12,
    min_faces: int = 1,
    tiny_component_faces: int = 16,
    sliver_aspect_threshold: float = 1000.0,
    small_area_threshold: float = 1.0e-8,
) -> ChartAnalysis:
    """Analyze whether a mesh is a disk chart or disk-chart collection."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Chart validation requires triangular faces.")

    if vertices.shape[0] < 3 or faces.shape[0] < min_faces:
        return ChartAnalysis(
            status=TOO_SMALL,
            vertices=int(vertices.shape[0]),
            faces=int(faces.shape[0]),
            components=[],
            non_manifold_edges=0,
            degenerate_faces=0,
            min_area=0.0,
            max_aspect_ratio=0.0,
            quality_flags=["too_few_faces"],
        )

    components = []
    total_non_manifold = 0
    total_degenerate = 0
    min_area = float("inf")
    max_aspect = 0.0

    for component_id, component_face_indices in enumerate(face_components(faces)):
        used_vertices, local_faces = local_faces_from_global(faces[component_face_indices])
        component_vertices = vertices[used_vertices]
        stats = _component_stats(component_vertices, local_faces, area_eps)
        component = ComponentAnalysis(component_id=component_id, **stats)
        components.append(component)
        total_non_manifold += component.non_manifold_edges
        total_degenerate += component.degenerate_faces
        min_area = min(min_area, component.min_area)
        max_aspect = max(max_aspect, component.max_aspect_ratio)

    status = _status_from_components(components, total_non_manifold, total_degenerate)
    quality_flags = _quality_flags(
        components,
        tiny_component_faces=tiny_component_faces,
        sliver_aspect_threshold=sliver_aspect_threshold,
        small_area_threshold=small_area_threshold,
    )
    return ChartAnalysis(
        status=status,
        vertices=int(vertices.shape[0]),
        faces=int(faces.shape[0]),
        components=components,
        non_manifold_edges=int(total_non_manifold),
        degenerate_faces=int(total_degenerate),
        min_area=0.0 if min_area == float("inf") else float(min_area),
        max_aspect_ratio=float(max_aspect),
        quality_flags=quality_flags,
    )


def require_tutte_valid(vertices: np.ndarray, faces: np.ndarray) -> ChartAnalysis:
    """Return chart analysis or raise a ValueError if Tutte warm-up is invalid."""
    analysis = analyze_chart(vertices, faces)
    if not analysis.is_valid_for_tutte:
        raise ValueError(
            "Input must be a pre-cut disk chart or disk-chart collection; "
            f"status={analysis.status}."
        )
    return analysis


def face_components(faces: np.ndarray) -> list[np.ndarray]:
    """Return face-connected components using shared vertices."""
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


def local_faces_from_global(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compact global face indices into local indexing."""
    used_vertices, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return used_vertices, inverse.reshape(faces.shape)


def unique_edges(faces: np.ndarray) -> np.ndarray:
    """Return sorted unique undirected edges."""
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def boundary_loops(faces: np.ndarray) -> list[np.ndarray]:
    """Return boundary loops for a triangular mesh component."""
    edge_counts = _edge_counts(faces)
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
            candidates = [idx for idx in adjacency.get(current, []) if idx != prev]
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


def _component_stats(vertices: np.ndarray, faces: np.ndarray, area_eps: float) -> dict:
    areas, max_aspect = _triangle_geometry(vertices, faces)
    loops = boundary_loops(faces)
    edge_counts = _edge_counts(faces)
    boundary_degree = _boundary_degree(edge_counts)
    boundary_is_cycle_collection = all(degree == 2 for degree in boundary_degree.values())
    non_manifold_edges = sum(count > 2 for count in edge_counts.values())
    degenerate_faces = int(np.count_nonzero(areas <= area_eps))
    chi = int(np.unique(faces).size - len(edge_counts) + faces.shape[0])
    boundary_vertices = int(sum(len(loop) for loop in loops))
    perimeter = float(sum(_loop_perimeter(vertices, loop) for loop in loops))
    is_disk = (
        len(loops) == 1
        and chi == 1
        and boundary_is_cycle_collection
        and non_manifold_edges == 0
        and degenerate_faces == 0
        and len(loops[0]) >= 3
    )
    return {
        "faces": int(faces.shape[0]),
        "vertices": int(np.unique(faces).size),
        "euler_characteristic": chi,
        "boundary_loops": int(len(loops)),
        "boundary_vertices": boundary_vertices,
        "non_manifold_edges": int(non_manifold_edges),
        "degenerate_faces": degenerate_faces,
        "min_area": float(areas.min()) if areas.size else 0.0,
        "max_aspect_ratio": float(max_aspect),
        "boundary_perimeter": perimeter,
        "is_disk": is_disk,
    }


def _status_from_components(
    components: list[ComponentAnalysis],
    non_manifold_edges: int,
    degenerate_faces: int,
) -> str:
    if not components:
        return TOO_SMALL
    if degenerate_faces > 0:
        return DEGENERATE
    if non_manifold_edges > 0:
        return NON_MANIFOLD
    if all(component.is_disk for component in components):
        return VALID_DISK if len(components) == 1 else MULTI_COMPONENT_DISK_COLLECTION
    if all(component.boundary_loops == 0 for component in components):
        return CLOSED_NEEDS_CUT
    return NON_DISK_BOUNDARY


def _quality_flags(
    components: list[ComponentAnalysis],
    *,
    tiny_component_faces: int,
    sliver_aspect_threshold: float,
    small_area_threshold: float,
) -> list[str]:
    flags = []
    tiny_components = sum(component.faces < tiny_component_faces for component in components)
    if tiny_components:
        flags.append(f"tiny_components:{tiny_components}")
    if any(component.max_aspect_ratio > sliver_aspect_threshold for component in components):
        flags.append("extreme_slivers")
    if any(0.0 < component.min_area < small_area_threshold for component in components):
        flags.append("near_zero_area_faces")
    if len(components) > 1:
        flags.append(f"component_count:{len(components)}")
    return flags


def _edge_counts(faces: np.ndarray) -> dict[tuple[int, int], int]:
    edge_counts: dict[tuple[int, int], int] = {}
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (min(int(a), int(b)), max(int(a), int(b)))
            edge_counts[key] = edge_counts.get(key, 0) + 1
    return edge_counts


def _boundary_degree(edge_counts: dict[tuple[int, int], int]) -> dict[int, int]:
    degree: dict[int, int] = {}
    for (a, b), count in edge_counts.items():
        if count != 1:
            continue
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    return degree


def _triangle_geometry(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, float]:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    e01 = np.linalg.norm(v1 - v0, axis=1)
    e12 = np.linalg.norm(v2 - v1, axis=1)
    e20 = np.linalg.norm(v0 - v2, axis=1)
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    longest = np.maximum(e01, np.maximum(e12, e20))
    shortest = np.maximum(np.minimum(e01, np.minimum(e12, e20)), 1.0e-12)
    return areas, float(np.max(longest / shortest)) if faces.size else 0.0


def _loop_perimeter(vertices: np.ndarray, loop: np.ndarray) -> float:
    if loop.size < 2:
        return 0.0
    points = vertices[loop]
    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())

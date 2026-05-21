"""General mesh ingestion for raw OBJ/PLY/STL/OFF/GLB inputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh

from src.mesh_utils import normalize_mesh


@dataclass(frozen=True)
class MeshIngestReport:
    """Metadata collected while loading a raw mesh asset."""

    path: str
    extension: str
    source_type: str
    geometries: int
    has_visual_uv: bool
    original_vertices: int
    original_faces: int
    vertices: int
    faces: int
    normalized: bool

    def to_dict(self) -> dict:
        return asdict(self)


def load_any_mesh(path: str | Path, normalize: bool = True) -> tuple[np.ndarray, np.ndarray, MeshIngestReport]:
    """Load a mesh or scene and return one concatenated triangular mesh.

    GLB/GLTF files commonly load as ``trimesh.Scene`` objects. For the first
    raw-mesh pipeline pass, we concatenate all mesh geometries into one asset
    mesh after applying scene transforms where trimesh exposes them.
    """
    path = Path(path)
    loaded = trimesh.load(path, process=False)
    mesh, source_type, geometry_count, has_visual_uv = _coerce_to_mesh(loaded)

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    original_vertices = int(vertices.shape[0])
    original_faces = int(faces.shape[0])

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Expected triangular faces after loading {path}; got shape {faces.shape}.")

    if normalize:
        vertices = normalize_mesh(vertices)

    report = MeshIngestReport(
        path=str(path),
        extension=path.suffix.lower(),
        source_type=source_type,
        geometries=geometry_count,
        has_visual_uv=has_visual_uv,
        original_vertices=original_vertices,
        original_faces=original_faces,
        vertices=int(vertices.shape[0]),
        faces=int(faces.shape[0]),
        normalized=normalize,
    )
    return vertices, faces, report


def _coerce_to_mesh(loaded) -> tuple[trimesh.Trimesh, str, int, bool]:
    if isinstance(loaded, trimesh.Scene):
        geometries = []
        has_uv = False
        for node_name in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node_name]
            geometry = loaded.geometry[geometry_name]
            if not isinstance(geometry, trimesh.Trimesh):
                continue
            mesh = geometry.copy()
            mesh.apply_transform(transform)
            geometries.append(mesh)
            has_uv = has_uv or _has_uv(mesh)
        if not geometries:
            raise ValueError("Scene contains no mesh geometries.")
        return trimesh.util.concatenate(geometries), "scene", len(geometries), has_uv

    if isinstance(loaded, trimesh.Trimesh):
        return loaded, "mesh", 1, _has_uv(loaded)

    raise TypeError(f"Unsupported trimesh load result: {type(loaded)!r}")


def _has_uv(mesh: trimesh.Trimesh) -> bool:
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    return uv is not None and len(uv) > 0

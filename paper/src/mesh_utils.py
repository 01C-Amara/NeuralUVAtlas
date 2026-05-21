"""Mesh I/O and geometry utilities."""

import numpy as np
import trimesh


def load_mesh(path: str, normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Load a triangulated mesh from file.

    Supports OBJ, PLY, STL, OFF, and other formats via trimesh.

    Args:
        path: Path to mesh file.
        normalize: If True, center and scale to unit bounding box.

    Returns:
        vertices: (n, 3) vertex positions.
        faces: (m, 3) triangle indices.
    """
    mesh = trimesh.load(path, process=False, force="mesh")

    vertices = np.array(mesh.vertices, dtype=np.float64)
    faces = np.array(mesh.faces, dtype=np.int64)

    if normalize:
        vertices = normalize_mesh(vertices)

    return vertices, faces


def normalize_mesh(vertices: np.ndarray) -> np.ndarray:
    """Center mesh at origin and scale to unit bounding box."""
    centroid = vertices.mean(axis=0)
    vertices = vertices - centroid
    scale = np.abs(vertices).max()
    if scale > 1e-12:
        vertices = vertices / scale
    return vertices


def compute_mesh_stats(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Compute basic mesh statistics."""
    # Edge lengths
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e01 = np.linalg.norm(v1 - v0, axis=1)
    e12 = np.linalg.norm(v2 - v1, axis=1)
    e20 = np.linalg.norm(v0 - v2, axis=1)
    all_edges = np.concatenate([e01, e12, e20])

    # Triangle areas
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)

    # Aspect ratios (longest edge / shortest edge per triangle)
    longest = np.maximum(e01, np.maximum(e12, e20))
    shortest = np.minimum(e01, np.minimum(e12, e20))
    shortest = np.maximum(shortest, 1e-12)
    aspect_ratios = longest / shortest

    # Genus estimation via Euler characteristic: V - E + F = 2 - 2g
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    euler = mesh.euler_number
    genus = (2 - euler) // 2

    return {
        "num_vertices": vertices.shape[0],
        "num_faces": faces.shape[0],
        "genus": genus,
        "euler_characteristic": euler,
        "total_area": areas.sum(),
        "min_area": areas.min(),
        "max_area": areas.max(),
        "mean_edge_length": all_edges.mean(),
        "min_edge_length": all_edges.min(),
        "max_edge_length": all_edges.max(),
        "mean_aspect_ratio": aspect_ratios.mean(),
        "max_aspect_ratio": aspect_ratios.max(),
    }


def cut_mesh_to_disk(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut a closed mesh to a topological disk using igl.cut_to_disk.

    The paper (Sec 1, line 69) assumes the input is a pre-cut mesh
    (topological disk or collection of disks). This function handles
    the cutting automatically for closed meshes.

    Args:
        vertices: (n, 3) vertex positions.
        faces: (m, 3) triangle indices.

    Returns:
        vertices_cut: (n', 3) vertices after cutting (n' >= n due to seam splits).
        faces_cut: (m, 3) updated face indices.
    """
    import igl

    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)

    bnd = igl.boundary_loop(f)
    if len(bnd) > 0:
        return v, f  # Already has boundary

    # Find cut edges to create a topological disk
    cuts_loops = igl.cut_to_disk(f)
    if not cuts_loops:
        return v, f

    cut_set = set()
    for loop in cuts_loops:
        for i in range(len(loop)):
            a, b = loop[i], loop[(i + 1) % len(loop)]
            cut_set.add((min(a, b), max(a, b)))

    # Build per-face, per-edge boolean cut mask
    C = np.zeros((f.shape[0], 3), dtype=bool)
    for fi in range(f.shape[0]):
        for ei in range(3):
            a, b = f[fi, ei], f[fi, (ei + 1) % 3]
            if (min(a, b), max(a, b)) in cut_set:
                C[fi, ei] = True

    v_cut, f_cut, _ = igl.cut_mesh(v, f, C)

    return np.asarray(v_cut, dtype=np.float64), np.asarray(f_cut, dtype=np.int64)


def save_uv_to_obj(
    path: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
):
    """Save mesh with UV coordinates to OBJ file.

    Args:
        path: Output OBJ file path.
        vertices: (n, 3) vertex positions.
        faces: (m, 3) face indices (0-indexed).
        uv: (n, 2) UV coordinates per vertex.
    """
    with open(path, "w") as f:
        f.write("# Neural UV Reparameterization output\n")

        # Vertices
        for v in vertices:
            f.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")

        # Texture coordinates
        for u in uv:
            f.write(f"vt {u[0]:.8f} {u[1]:.8f}\n")

        # Faces (1-indexed, with texture coords)
        for face in faces:
            i, j, k = face + 1  # OBJ is 1-indexed
            f.write(f"f {i}/{i} {j}/{j} {k}/{k}\n")

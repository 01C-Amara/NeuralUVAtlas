"""Spectral preprocessing: cotangent Laplacian and LBO eigenfunctions.

Implements Sec 3.2 (Input Representation) and Sec 5 (Spectral Preprocessing)
of the paper. Constructs per-vertex features x_i = [p_i || psi_1..k(v_i)].
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as splinalg
import torch


def compute_cotangent_laplacian(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[sp.csc_matrix, sp.csc_matrix]:
    """Build cotangent stiffness matrix S and lumped mass matrix M.

    Uses robust cotangent weights (Meyer et al. 2003). For meshes with
    degenerate triangles, clamps cotangent values to avoid negative weights.

    Args:
        vertices: (n, 3) vertex positions.
        faces: (m, 3) triangle indices.

    Returns:
        S: (n, n) sparse cotangent stiffness matrix.
        M: (n, n) sparse diagonal lumped mass matrix.
    """
    # Ensure numpy arrays with correct dtypes for robust_laplacian
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    try:
        import robust_laplacian
        L, M = robust_laplacian.mesh_laplacian(vertices, faces)
        # robust_laplacian returns positive semi-definite Laplacian directly
        return L, M
    except ImportError:
        pass

    # Fallback: manual cotangent Laplacian
    n = vertices.shape[0]
    m = faces.shape[0]

    # Edge vectors per triangle
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    e01 = v1 - v0  # (m, 3)
    e12 = v2 - v1
    e20 = v0 - v2

    # Cotangent of angle at each vertex of each triangle
    # angle at v0: between edges e01 and -e20
    def _cot(a, b):
        dot = np.sum(a * b, axis=1)
        cross_norm = np.linalg.norm(np.cross(a, b), axis=1)
        cross_norm = np.maximum(cross_norm, 1e-12)
        return dot / cross_norm

    cot0 = _cot(e01, -e20)  # angle at vertex 0
    cot1 = _cot(e12, -e01)  # angle at vertex 1
    cot2 = _cot(e20, -e12)  # angle at vertex 2

    # Clamp to avoid negative weights on degenerate triangles
    cot0 = np.maximum(cot0, 0.0)
    cot1 = np.maximum(cot1, 0.0)
    cot2 = np.maximum(cot2, 0.0)

    # Build stiffness matrix (symmetric)
    i_idx = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 1], faces[:, 2], faces[:, 2], faces[:, 0]])
    j_idx = np.concatenate([faces[:, 1], faces[:, 0], faces[:, 2], faces[:, 1], faces[:, 0], faces[:, 2]])
    vals = np.concatenate([cot2, cot2, cot0, cot0, cot1, cot1]) * 0.5

    S_off = sp.csc_matrix((vals, (i_idx, j_idx)), shape=(n, n))
    S_diag = sp.diags(-np.array(S_off.sum(axis=1)).flatten())
    S = S_off + S_diag

    # Lumped mass matrix: 1/3 of incident triangle areas
    cross = np.cross(e01, -e20)
    areas = 0.5 * np.linalg.norm(cross, axis=1)  # (m,)
    mass = np.zeros(n)
    for k in range(3):
        np.add.at(mass, faces[:, k], areas / 3.0)
    M = sp.diags(mass)

    # S_off has positive off-diagonal, S_diag has negative diagonal
    # The result S = S_off + S_diag is negative semi-definite; negate for positive
    return -(S_off + S_diag), M


def compute_lbo_eigenfunctions(
    S: sp.csc_matrix,
    M: sp.csc_matrix,
    k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract first k non-trivial LBO eigenfunctions.

    Solves generalized eigenvalue problem: S psi = lambda M psi
    using the implicitly restarted Lanczos method.

    Args:
        S: (n, n) stiffness matrix.
        M: (n, n) mass matrix.
        k: Number of non-trivial eigenfunctions to extract.

    Returns:
        eigenvalues: (k,) sorted eigenvalues (ascending, excluding trivial).
        eigenvectors: (n, k) corresponding eigenvectors.
    """
    # Request extra eigenvalues: meshes with C connected components have
    # C trivial (zero) eigenvalues that we must skip to get k non-trivial ones.
    # We over-request and filter, with a fallback if we still don't have enough.
    num_request = min(k + 20, S.shape[0] - 1)

    try:
        eigenvalues, eigenvectors = splinalg.eigsh(
            S, k=num_request, M=M, sigma=1e-5, which="LM"
        )
    except Exception:
        eigenvalues, eigenvectors = splinalg.eigsh(
            S, k=num_request, M=M, which="SM", maxiter=10000
        )

    # Sort ascending by eigenvalue
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Skip ALL trivial (near-zero) eigenvalues.
    # One zero eigenvalue exists per connected component.
    threshold = max(1e-7, np.abs(eigenvalues).max() * 1e-8)
    nontrivial = eigenvalues > threshold
    eigenvalues = eigenvalues[nontrivial]
    eigenvectors = eigenvectors[:, nontrivial]

    # Take first k non-trivial
    eigenvalues = eigenvalues[:k]
    eigenvectors = eigenvectors[:, :k]

    # Zero-pad if mesh has fewer than k non-trivial eigenvalues
    if eigenvectors.shape[1] < k:
        pad = k - eigenvectors.shape[1]
        eigenvectors = np.hstack([
            eigenvectors, np.zeros((eigenvectors.shape[0], pad))
        ])
        eigenvalues = np.concatenate([eigenvalues, np.zeros(pad)])

    return eigenvalues, eigenvectors


def compute_lbo_multicomponent(
    vertices: np.ndarray,
    faces: np.ndarray,
    k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute LBO eigenfunctions handling multi-component meshes.

    For meshes with multiple connected components, computes eigenvectors
    per component and assembles them into a global matrix.

    Args:
        vertices: (n, 3) vertex positions.
        faces: (m, 3) triangle indices.
        k: Number of eigenfunctions.

    Returns:
        eigenvalues: (k,) eigenvalues.
        eigenvectors: (n, k) eigenvectors.
    """
    if k <= 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((vertices.shape[0], 0), dtype=np.float64)

    import trimesh

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    components = mesh.split(only_watertight=False)

    if len(components) <= 1:
        S, M = compute_cotangent_laplacian(
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int64),
        )
        return compute_lbo_eigenfunctions(S, M, k)

    # Multi-component: compute per component, assemble
    global_eigvecs = np.zeros((vertices.shape[0], k))

    # Build vertex index mapping for each component
    for comp in components:
        comp_verts = np.asarray(comp.vertices, dtype=np.float64)
        comp_faces = np.asarray(comp.faces, dtype=np.int64)

        comp_S, comp_M = compute_cotangent_laplacian(
            comp_verts, comp_faces
        )
        comp_k = min(k, comp.vertices.shape[0] - 2)
        if comp_k < 1:
            continue

        comp_evals, comp_evecs = compute_lbo_eigenfunctions(
            comp_S, comp_M, comp_k
        )

        # Map back to global indices (nearest vertex matching)
        from scipy.spatial import cKDTree
        tree = cKDTree(vertices)
        _, global_idx = tree.query(comp.vertices)

        global_eigvecs[global_idx, :comp_k] = comp_evecs[:, :comp_k]

    # Compute eigenvalues from full mesh for consistency
    S, M = compute_cotangent_laplacian(vertices, faces)
    eigenvalues, _ = compute_lbo_eigenfunctions(S, M, k)

    return eigenvalues, global_eigvecs


def normalize_spectral_coords(eigenvectors: np.ndarray) -> np.ndarray:
    """Normalize each eigenvector to [-1, 1] range.

    Per Sec 5: "Spectral coordinates are normalized to [-1, 1]
    per eigenvector to match the SIREN input distribution."
    """
    for j in range(eigenvectors.shape[1]):
        col = eigenvectors[:, j]
        max_abs = np.abs(col).max()
        if max_abs > 1e-12:
            eigenvectors[:, j] = col / max_abs
    return eigenvectors


def build_vertex_features(
    vertices: np.ndarray,
    faces: np.ndarray,
    k: int = 16,
    normalize: bool = True,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Build per-vertex feature vectors x_i = [p_i || psi_1..k(v_i)].

    This is the main entry point for spectral preprocessing.

    Args:
        vertices: (n, 3) vertex positions.
        faces: (m, 3) triangle indices.
        k: Number of LBO eigenfunctions.
        normalize: Whether to normalize spectral coordinates to [-1, 1].
        device: Target torch device.

    Returns:
        features: (n, 3+k) tensor of per-vertex features.
        eigenvalues: (k,) LBO eigenvalues.
        eigenvectors: (n, k) LBO eigenvectors.
    """
    eigenvalues, eigenvectors = compute_lbo_multicomponent(vertices, faces, k)

    if normalize:
        eigenvectors = normalize_spectral_coords(eigenvectors)

    # Concatenate: [p_i || psi_1(v_i), ..., psi_k(v_i)]
    features = np.concatenate([vertices, eigenvectors], axis=1)  # (n, 3+k)
    features = torch.tensor(features, dtype=torch.float32, device=device)

    return features, eigenvalues, eigenvectors

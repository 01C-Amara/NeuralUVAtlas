"""Empirical NTK analysis (Sec 4.4 of paper).

Computes the Neural Tangent Kernel at initialization and measures
alignment between NTK eigenvectors and LBO eigenfunctions.
"""

import numpy as np
import torch
from torch.func import jacrev, vmap


def compute_ntk_subsampled(
    model: torch.nn.Module,
    features: torch.Tensor,
    num_samples: int = 2048,
    seed: int = 42,
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Compute subsampled NTK matrix at current model parameters.

    Uses farthest-point sampling to select m vertices, then computes
    the m x m NTK matrix via batched Jacobian computation.

    Args:
        model: SIREN network.
        features: (n, d) input features.
        num_samples: Number of vertices to subsample.
        seed: Random seed for reproducibility.

    Returns:
        ntk: (m, m) NTK matrix where m = min(num_samples, n).
    """
    n = features.shape[0]
    m = min(num_samples, n)

    # Farthest-point sampling, unless the caller provides a shared sample set
    # for apples-to-apples comparisons across feature variants.
    if indices is None:
        indices = _farthest_point_sampling(features.cpu().numpy(), m, seed)
    else:
        indices = np.asarray(indices, dtype=np.int64)
        m = min(m, indices.shape[0])
        indices = indices[:m]
    sub_features = features[indices]  # (m, d)

    # Compute per-sample Jacobians: d(output) / d(params)
    # Output is (2,) per sample, params is flat vector
    params = {name: p for name, p in model.named_parameters()}
    param_shapes = {name: p.shape for name, p in params.items()}

    def fnet_single(params_flat, x):
        """Functional forward pass for a single input."""
        # Reconstruct params dict from flat vector
        offset = 0
        param_dict = {}
        for name, shape in param_shapes.items():
            numel = 1
            for s in shape:
                numel *= s
            param_dict[name] = params_flat[offset:offset+numel].reshape(shape)
            offset += numel

        # Manual forward pass through SIREN layers
        h = x.unsqueeze(0)  # (1, d)
        layer_idx = 0
        for name in param_shapes:
            if "linear.weight" in name:
                w_name = name
                b_name = name.replace("weight", "bias")
                w = param_dict[w_name]
                b = param_dict[b_name]
                h = h @ w.T + b
                if layer_idx < len(model.layers) - 1:
                    h = torch.sin(model.omega_0 * h)
                layer_idx += 1
        return h.squeeze(0)  # (2,)

    # Flatten parameters
    params_flat = torch.cat([p.flatten() for p in model.parameters()])

    # Compute Jacobians for all subsampled points
    jacobians = []
    for i in range(m):
        x = sub_features[i]
        jac = torch.autograd.functional.jacobian(
            lambda p: fnet_single(p, x), params_flat
        )
        jacobians.append(jac)  # (2, num_params)

    # Stack: (m, 2, num_params) -> reshape to (m*2, num_params)
    J = torch.stack(jacobians, dim=0)  # (m, 2, num_params)
    J_flat = J.reshape(m * 2, -1)  # (m*2, num_params)

    # NTK = J @ J^T, but we want per-vertex (not per-output-dim)
    # Compute (m, m) by summing over output dimensions
    ntk = torch.zeros(m, m, device=J.device, dtype=J.dtype)
    for d in range(2):
        J_d = J[:, d, :]  # (m, num_params)
        ntk += J_d @ J_d.T

    return ntk.detach().cpu().numpy(), indices


def compute_alignment_matrix(
    ntk: np.ndarray,
    eigenvectors: np.ndarray,
    indices: np.ndarray,
    k: int = 16,
) -> np.ndarray:
    """Compute NTK-LBO alignment matrix A (Sec 4.4).

    A[i,j] = |<q_i, psi_j>|^2 where q_i are NTK eigenvectors
    and psi_j are LBO eigenfunctions restricted to sampled vertices.

    Approximately diagonal structure validates Proposition 1.

    Args:
        ntk: (m, m) NTK matrix.
        eigenvectors: (n, k) LBO eigenvectors (full mesh).
        indices: (m,) sampled vertex indices.
        k: Number of eigenpairs to compare.

    Returns:
        A: (k, k) alignment matrix.
    """
    # NTK eigendecomposition
    ntk_eigenvalues, ntk_eigenvectors = np.linalg.eigh(ntk)

    # Sort descending (largest eigenvalue first)
    order = np.argsort(-ntk_eigenvalues)
    ntk_eigenvalues = ntk_eigenvalues[order]
    ntk_eigenvectors = ntk_eigenvectors[:, order]

    # Restrict LBO eigenvectors to sampled vertices
    lbo_sub = eigenvectors[indices, :k]  # (m, k)

    # Normalize columns
    for j in range(k):
        norm = np.linalg.norm(lbo_sub[:, j])
        if norm > 1e-12:
            lbo_sub[:, j] /= norm

    # Compute alignment: A[i,j] = |<q_i, psi_j>|^2
    A = np.zeros((k, k))
    for i in range(k):
        q_i = ntk_eigenvectors[:, i]
        q_i = q_i / (np.linalg.norm(q_i) + 1e-12)
        for j in range(k):
            A[i, j] = np.abs(np.dot(q_i, lbo_sub[:, j])) ** 2

    return A


def diagonal_dominance_score(A: np.ndarray) -> float:
    """Compute mean diagonal dominance of alignment matrix.

    Returns the average ratio of diagonal to row sum.
    A perfectly aligned matrix has score 1.0.
    """
    row_sums = A.sum(axis=1)
    row_sums = np.maximum(row_sums, 1e-12)
    return float(np.mean(np.diag(A) / row_sums))


def _farthest_point_sampling(
    points: np.ndarray,
    num_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """Farthest-point sampling for uniform coverage."""
    rng = np.random.RandomState(seed)
    n = points.shape[0]
    if num_samples >= n:
        return np.arange(n)

    selected = [rng.randint(n)]
    distances = np.full(n, np.inf)

    for _ in range(num_samples - 1):
        last = points[selected[-1]]
        dist_to_last = np.linalg.norm(points - last, axis=1)
        distances = np.minimum(distances, dist_to_last)
        selected.append(np.argmax(distances))

    return np.array(selected, dtype=np.int64)

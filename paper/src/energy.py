"""Distortion and injectivity losses."""

import numpy as np
import torch


def precompute_triangle_data(
    vertices: np.ndarray,
    faces: np.ndarray,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Precompute the geometry terms used by every loss evaluation."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    e1 = v1 - v0
    e2 = v2 - v0

    cross = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)

    e1_norm = np.linalg.norm(e1, axis=1, keepdims=True)
    e1_norm = np.maximum(e1_norm, 1e-12)
    t1 = e1 / e1_norm

    e2_dot_t1 = np.sum(e2 * t1, axis=1, keepdims=True)
    t2_unnorm = e2 - e2_dot_t1 * t1
    t2_norm = np.linalg.norm(t2_unnorm, axis=1, keepdims=True)
    t2_norm = np.maximum(t2_norm, 1e-12)
    t2 = t2_unnorm / t2_norm

    c2 = np.stack([np.sum(e1 * t1, axis=1), np.sum(e1 * t2, axis=1)], axis=1)
    c3 = np.stack([np.sum(e2 * t1, axis=1), np.sum(e2 * t2, axis=1)], axis=1)
    delta_C = np.stack([c2, c3], axis=2)
    det = delta_C[:, 0, 0] * delta_C[:, 1, 1] - delta_C[:, 0, 1] * delta_C[:, 1, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12 * np.sign(det + 1e-20), det)

    delta_C_inv = np.zeros_like(delta_C)
    delta_C_inv[:, 0, 0] = delta_C[:, 1, 1] / det
    delta_C_inv[:, 0, 1] = -delta_C[:, 0, 1] / det
    delta_C_inv[:, 1, 0] = -delta_C[:, 1, 0] / det
    delta_C_inv[:, 1, 1] = delta_C[:, 0, 0] / det

    return {
        "delta_C_inv": torch.tensor(delta_C_inv, dtype=torch.float32, device=device),
        "areas": torch.tensor(areas, dtype=torch.float32, device=device),
        "face_tensor": torch.tensor(faces, dtype=torch.long, device=device),
    }


def compute_jacobians(
    uv: torch.Tensor,
    tri_data: dict,
) -> torch.Tensor:
    """Compute the affine UV Jacobian for each triangle."""
    faces = tri_data["face_tensor"]
    delta_C_inv = tri_data["delta_C_inv"]

    u0 = uv[faces[:, 0]]
    u1 = uv[faces[:, 1]]
    u2 = uv[faces[:, 2]]

    delta_U = torch.stack([u1 - u0, u2 - u0], dim=2)
    return torch.bmm(delta_U, delta_C_inv)


def symmetric_dirichlet_energy(
    J: torch.Tensor,
    areas: torch.Tensor,
    reduction: str = "sum",
) -> torch.Tensor:
    """Compute the symmetric Dirichlet distortion."""
    J_fro_sq = (J ** 2).sum(dim=(1, 2))
    det_J = jacobian_determinants(J)
    J_inv_fro_sq = J_fro_sq / torch.clamp(det_J ** 2, min=1e-12)
    energy = (areas * (J_fro_sq + J_inv_fro_sq)).sum()
    return _reduce_energy(energy, areas, reduction)


def stable_symmetric_dirichlet_energy(
    J: torch.Tensor,
    areas: torch.Tensor,
    epsilon_j: float = 1e-4,
    reduction: str = "sum",
) -> torch.Tensor:
    """Compute the smooth-extension Symmetric Dirichlet objective.

    This matches the standard 2D Symmetric Dirichlet energy when
    det(J) > epsilon_j. Below the threshold it replaces 1 / det(J)^2
    by the second-order Taylor extension described in the paper, keeping
    the forward and backward passes finite for near-degenerate or flipped
    triangles.
    """
    J_fro_sq = (J ** 2).sum(dim=(1, 2))
    det_J = jacobian_determinants(J)
    eps = torch.as_tensor(epsilon_j, dtype=J.dtype, device=J.device)
    shifted = det_J - eps
    inv_det_sq = torch.where(
        det_J > eps,
        1.0 / torch.clamp(det_J ** 2, min=1e-30),
        1.0 / eps**2 - 2.0 * shifted / eps**3 + 3.0 * shifted**2 / eps**4,
    )
    energy = (areas * (J_fro_sq + J_fro_sq * inv_det_sq)).sum()
    return _reduce_energy(energy, areas, reduction)


def _reduce_energy(
    energy: torch.Tensor,
    areas: torch.Tensor,
    reduction: str,
) -> torch.Tensor:
    if reduction == "sum":
        return energy
    if reduction == "area_mean":
        return energy / torch.clamp(areas.sum(), min=1e-12)
    raise ValueError(f"Unknown loss reduction: {reduction}")


def injectivity_energy(
    J: torch.Tensor,
    epsilon: float = 1e-3,
    reduction: str = "sum",
) -> torch.Tensor:
    """Penalize triangles near or past the foldover boundary."""
    violation = torch.clamp(epsilon - jacobian_determinants(J), min=0.0)
    energy = (violation ** 2).sum()
    if reduction == "sum":
        return energy
    if reduction == "area_mean":
        return energy / max(J.shape[0], 1)
    raise ValueError(f"Unknown loss reduction: {reduction}")


def jacobian_determinants(J: torch.Tensor) -> torch.Tensor:
    """Return the signed determinant of each 2x2 Jacobian."""
    return J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]


def compute_alpha(
    iteration: int,
    num_iterations: int,
    alpha_0: float = 10.0,
    alpha_min: float = 0.1,
    decay_rate: float = 5.0,
) -> float:
    """Compute the exponential injectivity-weight schedule."""
    t_frac = iteration / num_iterations
    alpha = alpha_min + (alpha_0 - alpha_min) * np.exp(-decay_rate * t_frac)
    return float(alpha)


def total_loss(
    uv: torch.Tensor,
    tri_data: dict,
    alpha: float,
    epsilon: float = 1e-3,
    stable: bool = True,
    epsilon_j: float = 1e-4,
    reduction: str = "sum",
) -> tuple[torch.Tensor, dict]:
    """Compute distortion, injectivity, and foldover diagnostics."""
    J = compute_jacobians(uv, tri_data)
    areas = tri_data["areas"]

    if stable:
        E_SD = stable_symmetric_dirichlet_energy(
            J,
            areas,
            epsilon_j=epsilon_j,
            reduction=reduction,
        )
    else:
        E_SD = symmetric_dirichlet_energy(J, areas, reduction=reduction)
    E_inj = injectivity_energy(J, epsilon, reduction=reduction)

    loss = E_SD + alpha * E_inj

    with torch.no_grad():
        det_J = jacobian_determinants(J)
        min_det = det_J.min().item()
        num_flipped = (det_J <= 0).sum().item()
        pct_flipped = 100.0 * num_flipped / det_J.shape[0]

    metrics = {
        "loss": loss.item(),
        "E_SD": E_SD.item(),
        "E_inj": E_inj.item(),
        "alpha": alpha,
        "stable_energy": stable,
        "epsilon_J": epsilon_j,
        "min_det_J": min_det,
        "num_flipped": num_flipped,
        "pct_flipped": pct_flipped,
    }

    return loss, metrics

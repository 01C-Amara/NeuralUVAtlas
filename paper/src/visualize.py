"""Visualization utilities for UV unwrapping results.

Generates standard figures used in mesh parameterization papers:
1. Checkerboard texture renders (3D mesh with UV-mapped checker pattern)
2. UV layout plots (2D wireframe of triangles in UV space)
3. Distortion heatmaps (per-triangle E_SD coloring on 3D mesh)
4. Convergence plots (energy & min det(J) vs iteration)
5. NTK-LBO alignment heatmaps
6. Jacobian determinant histograms
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import PolyCollection
import matplotlib.colors as mcolors


def plot_convergence(
    history: list[dict],
    save_path: str = None,
    show: bool = True,
):
    """Plot E_SD, E_inj, min(det(J)), and %flipped vs iteration.

    Standard convergence figure for parameterization papers.
    """
    iterations = [h["iteration"] for h in history]
    E_SD = [h["E_SD"] for h in history]
    E_inj = [h["E_inj"] for h in history]
    min_det = [h["min_det_J"] for h in history]
    pct_flip = [h["pct_flipped"] for h in history]
    alpha = [h["alpha"] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Optimization Convergence", fontsize=14, fontweight="bold")

    # E_SD
    ax = axes[0, 0]
    ax.semilogy(iterations, E_SD, "b-", linewidth=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("$E_{SD}$")
    ax.set_title("Symmetric Dirichlet Energy")
    ax.grid(True, alpha=0.3)

    # min(det(J))
    ax = axes[0, 1]
    ax.plot(iterations, min_det, "r-", linewidth=1.5)
    ax.axhline(y=0, color="k", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("min det($J_t$)")
    ax.set_title("Minimum Jacobian Determinant")
    ax.grid(True, alpha=0.3)

    # % Flipped
    ax = axes[1, 0]
    ax.plot(iterations, pct_flip, "g-", linewidth=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("% Flipped Triangles")
    ax.set_title("Foldover Rate")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=-0.1)

    # Alpha schedule + E_inj
    ax = axes[1, 1]
    ax2 = ax.twinx()
    l1 = ax.semilogy(iterations, E_inj, "m-", linewidth=1.5, label="$E_{inj}$")
    l2 = ax2.plot(iterations, alpha, "k--", linewidth=1.0, alpha=0.5, label=r"$\alpha(t)$")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("$E_{inj}$", color="m")
    ax2.set_ylabel(r"$\alpha(t)$", color="k")
    ax.set_title("Injectivity Energy & Schedule")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_uv_layout(
    uv: np.ndarray,
    faces: np.ndarray,
    save_path: str = None,
    show: bool = True,
    highlight_flipped: bool = True,
):
    """Plot 2D UV layout with triangle wireframe.

    Standard UV space visualization showing the flattened mesh.
    Flipped triangles are highlighted in red.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # Compute per-triangle signed area in UV space to detect flips
    u0 = uv[faces[:, 0]]
    u1 = uv[faces[:, 1]]
    u2 = uv[faces[:, 2]]
    signed_areas = (
        (u1[:, 0] - u0[:, 0]) * (u2[:, 1] - u0[:, 1])
        - (u2[:, 0] - u0[:, 0]) * (u1[:, 1] - u0[:, 1])
    )

    # Draw triangles
    triangles = uv[faces]  # (m, 3, 2)

    # Normal triangles
    normal_mask = signed_areas > 0
    if normal_mask.any():
        normal_polys = PolyCollection(
            triangles[normal_mask],
            facecolors="lightblue",
            edgecolors="steelblue",
            linewidths=0.3,
            alpha=0.6,
        )
        ax.add_collection(normal_polys)

    # Flipped triangles
    if highlight_flipped:
        flipped_mask = signed_areas <= 0
        if flipped_mask.any():
            flipped_polys = PolyCollection(
                triangles[flipped_mask],
                facecolors="red",
                edgecolors="darkred",
                linewidths=0.5,
                alpha=0.7,
            )
            ax.add_collection(flipped_polys)

    num_flipped = (signed_areas <= 0).sum()
    ax.set_title(
        f"UV Layout ({faces.shape[0]} triangles, "
        f"{num_flipped} flipped)",
        fontsize=12,
    )
    ax.set_xlabel("u")
    ax.set_ylabel("v")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_distortion_heatmap(
    uv: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    save_path: str = None,
    show: bool = True,
    metric: str = "symmetric_dirichlet",
):
    """Plot per-triangle distortion as a heatmap on the UV layout.

    Args:
        metric: One of 'symmetric_dirichlet', 'conformal', 'area', 'det'.
    """
    from .energy import precompute_triangle_data, compute_jacobians
    import torch

    tri_data = precompute_triangle_data(vertices, faces)
    uv_t = torch.tensor(uv, dtype=torch.float32)
    J = compute_jacobians(uv_t, tri_data).numpy()

    # Compute singular values of each 2x2 Jacobian
    # For 2x2: sigma1, sigma2 via closed form
    a = J[:, 0, 0]
    b = J[:, 0, 1]
    c = J[:, 1, 0]
    d = J[:, 1, 1]

    s1_sq = 0.5 * ((a**2 + b**2 + c**2 + d**2)
                    + np.sqrt(np.maximum((a**2 + b**2 - c**2 - d**2)**2
                                         + 4*(a*c + b*d)**2, 0)))
    s2_sq = 0.5 * ((a**2 + b**2 + c**2 + d**2)
                    - np.sqrt(np.maximum((a**2 + b**2 - c**2 - d**2)**2
                                         + 4*(a*c + b*d)**2, 0)))
    s1 = np.sqrt(np.maximum(s1_sq, 1e-12))
    s2 = np.sqrt(np.maximum(s2_sq, 1e-12))

    if metric == "symmetric_dirichlet":
        values = s1**2 + 1/np.maximum(s1**2, 1e-12) + s2**2 + 1/np.maximum(s2**2, 1e-12)
        title = "Symmetric Dirichlet Distortion"
    elif metric == "conformal":
        values = s1 / np.maximum(s2, 1e-12)
        title = "Conformal Distortion ($\\sigma_{max}/\\sigma_{min}$)"
    elif metric == "area":
        values = np.abs(np.log(np.maximum(s1 * s2, 1e-12)))
        title = "Area Distortion ($|\\log(\\sigma_1 \\sigma_2)|$)"
    elif metric == "det":
        values = a * d - b * c
        title = "Jacobian Determinant"
    else:
        raise ValueError(f"Unknown metric: {metric}")

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    triangles = uv[faces]  # (m, 3, 2)

    # Use log scale for SD energy
    if metric == "symmetric_dirichlet":
        norm = mcolors.LogNorm(
            vmin=max(values.min(), 4.0),  # Minimum for isometric mapping is 4
            vmax=np.percentile(values, 98),
        )
    else:
        norm = mcolors.Normalize(
            vmin=np.percentile(values, 2),
            vmax=np.percentile(values, 98),
        )

    polys = PolyCollection(
        triangles,
        array=values,
        cmap="viridis",
        norm=norm,
        edgecolors="none",
    )
    ax.add_collection(polys)
    plt.colorbar(polys, ax=ax, shrink=0.8, label=title)

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("u")
    ax.set_ylabel("v")
    ax.set_aspect("equal")
    ax.autoscale()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_det_histogram(
    uv: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    save_path: str = None,
    show: bool = True,
):
    """Plot histogram of Jacobian determinants across all triangles."""
    from .energy import precompute_triangle_data, compute_jacobians
    import torch

    tri_data = precompute_triangle_data(vertices, faces)
    uv_t = torch.tensor(uv, dtype=torch.float32)
    J = compute_jacobians(uv_t, tri_data).numpy()

    det_J = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    ax.hist(det_J, bins=100, color="steelblue", edgecolor="white", linewidth=0.5)
    ax.axvline(x=0, color="red", linestyle="--", linewidth=1.5, label="Foldover boundary")
    ax.set_xlabel("det($J_t$)")
    ax.set_ylabel("Count")
    ax.set_title(
        f"Jacobian Determinant Distribution\n"
        f"min={det_J.min():.6f}, flipped={np.sum(det_J <= 0)}/{len(det_J)}"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_ntk_alignment(
    alignment_matrix: np.ndarray,
    save_path: str = None,
    show: bool = True,
):
    """Plot NTK-LBO eigenvector alignment heatmap (Sec 4.4).

    The alignment matrix A[i,j] = |<q_i, psi_j>|^2 should be
    approximately diagonal for the first k indices.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))

    image = ax.imshow(alignment_matrix, cmap="viridis", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(np.arange(alignment_matrix.shape[1]))
    ax.set_yticks(np.arange(alignment_matrix.shape[0]))
    ax.set_xticklabels([f"$\\psi_{{{j+1}}}$" for j in range(alignment_matrix.shape[1])])
    ax.set_yticklabels([f"$q_{{{i+1}}}$" for i in range(alignment_matrix.shape[0])])
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xlabel("LBO Eigenfunction Index")
    ax.set_ylabel("NTK Eigenvector Index")
    ax.set_title("NTK-LBO Alignment Matrix $|\\langle q_i, \\psi_j \\rangle|^2$")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_checkerboard_uv(
    uv: np.ndarray,
    faces: np.ndarray,
    resolution: int = 16,
    save_path: str = None,
    show: bool = True,
):
    """Plot UV layout colored by a checkerboard pattern.

    The classic quality visualization: a perfect isometric mapping produces
    uniform squares; distortion shows as stretched/compressed rectangles.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # Compute per-triangle checkerboard color from UV centroid
    centroids = uv[faces].mean(axis=1)  # (m, 2)
    checker = (
        (np.floor(centroids[:, 0] * resolution) % 2).astype(int)
        ^ (np.floor(centroids[:, 1] * resolution) % 2).astype(int)
    )

    triangles = uv[faces]

    colors = np.where(checker[:, None], [0.9, 0.9, 0.9], [0.3, 0.3, 0.3])
    colors = np.broadcast_to(colors, (len(faces), 3)).copy()

    polys = PolyCollection(
        triangles,
        facecolors=colors,
        edgecolors="none",
    )
    ax.add_collection(polys)

    ax.set_title(f"Checkerboard Pattern ({resolution}x{resolution})", fontsize=12)
    ax.set_xlabel("u")
    ax.set_ylabel("v")
    ax.set_aspect("equal")
    ax.autoscale()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def generate_all_figures(
    result: dict,
    output_dir: str = "figures",
    show: bool = False,
):
    """Generate all standard paper figures from optimization result.

    Args:
        result: Output dictionary from UVOptimizer.run().
        output_dir: Directory to save figures.
        show: Whether to display figures interactively.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    uv = result["uv"]
    vertices = result["vertices"]
    faces = result["faces"]
    history = result["history"]

    print("Generating figures...")

    plot_convergence(
        history, save_path=str(out / "convergence.png"), show=show,
    )
    plot_uv_layout(
        uv, faces, save_path=str(out / "uv_layout.png"), show=show,
    )
    plot_checkerboard_uv(
        uv, faces, save_path=str(out / "checkerboard.png"), show=show,
    )
    plot_distortion_heatmap(
        uv, vertices, faces,
        save_path=str(out / "distortion_sd.png"), show=show,
        metric="symmetric_dirichlet",
    )
    plot_distortion_heatmap(
        uv, vertices, faces,
        save_path=str(out / "distortion_conformal.png"), show=show,
        metric="conformal",
    )
    plot_distortion_heatmap(
        uv, vertices, faces,
        save_path=str(out / "distortion_area.png"), show=show,
        metric="area",
    )
    plot_det_histogram(
        uv, vertices, faces,
        save_path=str(out / "det_histogram.png"), show=show,
    )

    print(f"All figures saved to: {out}")

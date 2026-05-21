"""Render qualitative UV comparison plates for the benchmark meshes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.energy import compute_jacobians, jacobian_determinants, precompute_triangle_data
from src.evaluate import compute_metrics, run_arap, run_lscm, run_slim
from src.initialization import triangle_jacobian_determinants
from src.mesh_utils import load_mesh
from src.optimize import UVOptimizer


MESHES = ("hand", "camel")
METHODS = ("Ours", "SLIM", "ARAP", "LSCM")
BRAND = {
    "black": "#0e0e0e",
    "gold": "#d7d99f",
    "blue": "#02409e",
}
METHOD_COLORS = {
    "Ours": BRAND["gold"],
    "SLIM": "#7b8491",
    "ARAP": BRAND["blue"],
    "LSCM": "#686868",
}
BASELINES = {"SLIM": run_slim, "ARAP": run_arap, "LSCM": run_lscm}
OUTPUT_DIR = ROOT / "experiments" / "academic_benchmark"
CACHE_DIR = OUTPUT_DIR / "uv_cache"


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = collect_results()

    layout_png = OUTPUT_DIR / "neural_uv_layout_comparison.png"
    layout_pdf = OUTPUT_DIR / "neural_uv_layout_comparison.pdf"
    checker_png = OUTPUT_DIR / "neural_uv_checkerboard_comparison.png"
    checker_pdf = OUTPUT_DIR / "neural_uv_checkerboard_comparison.pdf"
    det_png = OUTPUT_DIR / "neural_uv_det_heatmap_comparison.png"
    det_pdf = OUTPUT_DIR / "neural_uv_det_heatmap_comparison.pdf"
    distortion_png = OUTPUT_DIR / "neural_uv_distortion_heatmap_comparison.png"
    distortion_pdf = OUTPUT_DIR / "neural_uv_distortion_heatmap_comparison.pdf"

    plot_uv_layout_plate(results, layout_png, layout_pdf)
    plot_checkerboard_plate(results, checker_png, checker_pdf)
    plot_metric_heatmap_plate(results, det_png, det_pdf, metric="det")
    plot_metric_heatmap_plate(results, distortion_png, distortion_pdf, metric="distortion")
    print(f"Saved UV layout plate: {layout_png}")
    print(f"Saved checkerboard plate: {checker_png}")
    print(f"Saved determinant heatmap plate: {det_png}")
    print(f"Saved distortion heatmap plate: {distortion_png}")


def collect_results() -> dict[str, dict[str, dict]]:
    results = {}
    for mesh_name in MESHES:
        mesh_path = ROOT / "data" / "meshes" / f"{mesh_name}.obj"
        vertices, faces = load_mesh(str(mesh_path))
        results[mesh_name] = {
            "_mesh": {"vertices": vertices, "faces": faces},
        }
        for method in METHODS:
            print(f"{mesh_name}: {method}")
            results[mesh_name][method] = load_or_compute(mesh_name, mesh_path, vertices, faces, method)
    return results


def load_or_compute(
    mesh_name: str,
    mesh_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    method: str,
) -> dict:
    slug = method.lower().replace("-", "_")
    uv_path = CACHE_DIR / f"{mesh_name}_{slug}.npy"
    metrics_path = CACHE_DIR / f"{mesh_name}_{slug}.json"
    if uv_path.exists() and metrics_path.exists():
        return {
            "uv": np.load(uv_path),
            "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
            "failed": False,
        }

    try:
        if method == "Ours":
            uv = run_neural(mesh_path, method, seed=18)
            runtime = None
        else:
            uv, runtime = BASELINES[method](vertices, faces)

        metrics = compute_metrics(uv, vertices, faces)
        if runtime is not None:
            metrics["runtime"] = float(runtime)
        if not np.isfinite(uv).all() or not np.isfinite(metrics["E_SD"]):
            raise ValueError("method returned non-finite UVs or metrics")

        np.save(uv_path, uv)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return {"uv": uv, "metrics": metrics, "failed": False}
    except Exception as exc:
        return {"uv": None, "metrics": None, "failed": True, "error": str(exc)}


def run_neural(mesh_path: Path, method: str, seed: int) -> np.ndarray:
    if method != "Ours":
        raise ValueError(f"Unknown neural method: {method}")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    override = OmegaConf.create(
        {
            "mesh": {"path": str(mesh_path), "require_disk": True},
            "logging": {"output_dir": None},
            "visualization": {"save_figures": False},
        }
    )
    cfg = OmegaConf.merge(cfg, override)
    return UVOptimizer(cfg, torch.device("cuda" if torch.cuda.is_available() else "cpu")).run()["uv"]


def plot_uv_layout_plate(results: dict[str, dict[str, dict]], png_path: Path, pdf_path: Path):
    setup_matplotlib()
    fig = plt.figure(figsize=(12.8, 5.7), dpi=220, facecolor="white")
    grid = fig.add_gridspec(
        len(MESHES),
        len(METHODS) + 1,
        left=0.045,
        right=0.99,
        top=0.79,
        bottom=0.08,
        wspace=0.08,
        hspace=0.18,
        width_ratios=[0.85] + [1] * len(METHODS),
    )

    fig.text(0.045, 0.945, "Qualitative UV comparison", fontsize=16, fontweight="bold", color=BRAND["black"])
    fig.text(
        0.045,
        0.905,
        "Representative pre-cut chart inputs compared against classical parameterization baselines; red triangles are flipped.",
        fontsize=9.5,
        color="#333333",
    )

    headers = ("Input",) + METHODS
    header_step = 0.9 / max(len(headers), 1)
    for col, header in enumerate(headers):
        fig.text(0.07 + col * header_step, 0.825, header, fontsize=10, fontweight="semibold", color=BRAND["black"])

    for row_idx, mesh_name in enumerate(MESHES):
        vertices = results[mesh_name]["_mesh"]["vertices"]
        faces = results[mesh_name]["_mesh"]["faces"]

        mesh_ax = fig.add_subplot(grid[row_idx, 0], projection="3d")
        plot_mesh_thumbnail(mesh_ax, vertices, faces)
        mesh_ax.text2D(-0.1, 0.5, mesh_name.title(), transform=mesh_ax.transAxes, rotation=90, va="center", fontsize=10)

        for col_idx, method in enumerate(METHODS, start=1):
            ax = fig.add_subplot(grid[row_idx, col_idx])
            plot_uv_cell(ax, vertices, faces, results[mesh_name][method], METHOD_COLORS[method])

    fig.text(0.045, 0.035, "This plate tests chart parameterization only; seam generation for closed meshes is outside the current implementation.", fontsize=8, color="#555555")
    fig.savefig(png_path, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_checkerboard_plate(results: dict[str, dict[str, dict]], png_path: Path, pdf_path: Path):
    setup_matplotlib()
    fig = plt.figure(figsize=(12.8, 5.3), dpi=220, facecolor="white")
    grid = fig.add_gridspec(
        len(MESHES),
        len(METHODS),
        left=0.055,
        right=0.99,
        top=0.80,
        bottom=0.09,
        wspace=0.03,
        hspace=0.02,
    )

    fig.text(0.055, 0.945, "Checkerboard transfer", fontsize=16, fontweight="bold", color=BRAND["black"])
    fig.text(
        0.055,
        0.905,
        "Texture coordinates are sampled on the 3D mesh; flipped faces are overpainted in red.",
        fontsize=9.5,
        color="#333333",
    )

    for col, method in enumerate(METHODS):
        fig.text(0.085 + col * (0.86 / max(len(METHODS), 1)), 0.825, method, fontsize=10, fontweight="semibold", color=BRAND["black"])

    for row_idx, mesh_name in enumerate(MESHES):
        vertices = results[mesh_name]["_mesh"]["vertices"]
        faces = results[mesh_name]["_mesh"]["faces"]
        for col_idx, method in enumerate(METHODS):
            ax = fig.add_subplot(grid[row_idx, col_idx], projection="3d")
            plot_checkerboard_cell(ax, vertices, faces, results[mesh_name][method])
            if col_idx == 0:
                ax.text2D(-0.08, 0.5, mesh_name.title(), transform=ax.transAxes, rotation=90, va="center", fontsize=10)

    fig.text(0.055, 0.035, "The checker pattern is normalized per chart, so the figure emphasizes foldovers and visible texture irregularity rather than atlas packing scale.", fontsize=8, color="#555555")
    fig.savefig(png_path, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_metric_heatmap_plate(
    results: dict[str, dict[str, dict]],
    png_path: Path,
    pdf_path: Path,
    metric: str,
):
    setup_matplotlib()
    title = "Jacobian determinant heatmap" if metric == "det" else "Conformal distortion heatmap"
    subtitle = (
        "Blue/green/yellow show log positive determinant; red indicates flipped or non-positive triangles."
        if metric == "det"
        else "Color shows log conformal stretch per triangle; red indicates flipped triangles."
    )
    fig = plt.figure(figsize=(12.8, 5.3), dpi=220, facecolor="white")
    grid = fig.add_gridspec(
        len(MESHES),
        len(METHODS),
        left=0.055,
        right=0.99,
        top=0.80,
        bottom=0.09,
        wspace=0.03,
        hspace=0.02,
    )

    fig.text(0.055, 0.945, title, fontsize=16, fontweight="bold", color=BRAND["black"])
    fig.text(0.055, 0.905, subtitle, fontsize=9.5, color="#333333")

    ranges = metric_ranges(results, metric)
    for col, method in enumerate(METHODS):
        fig.text(0.085 + col * (0.86 / max(len(METHODS), 1)), 0.825, method, fontsize=10, fontweight="semibold", color=BRAND["black"])

    for row_idx, mesh_name in enumerate(MESHES):
        vertices = results[mesh_name]["_mesh"]["vertices"]
        faces = results[mesh_name]["_mesh"]["faces"]
        for col_idx, method in enumerate(METHODS):
            ax = fig.add_subplot(grid[row_idx, col_idx], projection="3d")
            plot_heatmap_cell(ax, vertices, faces, results[mesh_name][method], metric, ranges)
            if col_idx == 0:
                ax.text2D(-0.08, 0.5, mesh_name.title(), transform=ax.transAxes, rotation=90, va="center", fontsize=10)

    footer = "Heatmaps use a shared robust range across this plate; values are computed from the final UV map, not the smoothed training objective."
    fig.text(0.055, 0.035, footer, fontsize=8, color="#555555")
    fig.savefig(png_path, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_uv_cell(ax, vertices: np.ndarray, faces: np.ndarray, result: dict, color: str):
    ax.set_aspect("equal")
    ax.axis("off")
    if result["failed"]:
        ax.text(0.5, 0.52, "failed", ha="center", va="center", fontsize=9, color="#9a241f", transform=ax.transAxes)
        ax.text(0.5, 0.42, shorten(result.get("error", "")), ha="center", va="center", fontsize=6.5, color="#555555", transform=ax.transAxes)
        return

    uv = normalize_uv(result["uv"])
    det = triangle_jacobian_determinants(vertices, faces, result["uv"])
    triangles = uv[faces]
    valid = np.isfinite(triangles).all(axis=(1, 2)) & np.isfinite(det)
    flipped = valid & (det <= 0.0)
    normal = valid & ~flipped

    if normal.any():
        ax.add_collection(PolyCollection(triangles[normal], facecolors=color, edgecolors=color, linewidths=0.18, alpha=0.24))
    if flipped.any():
        ax.add_collection(PolyCollection(triangles[flipped], facecolors="#d24b3f", edgecolors="#8d1e18", linewidths=0.18, alpha=0.82))

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    metrics = result["metrics"]
    ax.text(
        0.02,
        0.02,
        f"E={format_energy(metrics['E_SD'])}\nflip={metrics['pct_flipped']:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.7,
        color="#222222",
    )


def plot_checkerboard_cell(ax, vertices: np.ndarray, faces: np.ndarray, result: dict):
    ax.axis("off")
    if result["failed"]:
        ax.text2D(0.5, 0.52, "failed", ha="center", va="center", fontsize=9, color="#9a241f", transform=ax.transAxes)
        ax.text2D(0.5, 0.42, shorten(result.get("error", "")), ha="center", va="center", fontsize=6.5, color="#555555", transform=ax.transAxes)
        return

    uv = normalize_uv(result["uv"])
    det = triangle_jacobian_determinants(vertices, faces, result["uv"])
    facecolors = checkerboard_facecolors(vertices, faces, uv, det)
    add_mesh_collection(ax, vertices, faces, facecolors=facecolors, edge_alpha=0.0)
    orient_mesh_axes(ax, vertices)


def plot_heatmap_cell(
    ax,
    vertices: np.ndarray,
    faces: np.ndarray,
    result: dict,
    metric: str,
    ranges: tuple[float, float],
):
    ax.axis("off")
    if result["failed"]:
        ax.text2D(0.5, 0.52, "failed", ha="center", va="center", fontsize=9, color="#9a241f", transform=ax.transAxes)
        ax.text2D(0.5, 0.42, shorten(result.get("error", "")), ha="center", va="center", fontsize=6.5, color="#555555", transform=ax.transAxes)
        return

    values = face_metric_values(vertices, faces, result["uv"], metric)
    det = triangle_jacobian_determinants(vertices, faces, result["uv"])
    facecolors = metric_facecolors(values, det, ranges)
    add_mesh_collection(ax, vertices, faces, facecolors=facecolors, edge_alpha=0.0)
    orient_mesh_axes(ax, vertices)


def plot_mesh_thumbnail(ax, vertices: np.ndarray, faces: np.ndarray):
    colors = shaded_mesh_colors(vertices, faces, np.array([0.78, 0.78, 0.74]))
    add_mesh_collection(ax, vertices, faces, facecolors=colors, edge_alpha=0.08)
    orient_mesh_axes(ax, vertices)


def add_mesh_collection(ax, vertices: np.ndarray, faces: np.ndarray, facecolors: np.ndarray, edge_alpha: float):
    collection = Poly3DCollection(
        vertices[faces],
        facecolors=facecolors,
        edgecolors=(0.0, 0.0, 0.0, edge_alpha),
        linewidths=0.08,
    )
    ax.add_collection3d(collection)


def checkerboard_facecolors(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray, det: np.ndarray) -> np.ndarray:
    centroids = uv[faces].mean(axis=1)
    checker = (
        np.floor(centroids[:, 0] * 14).astype(int)
        ^ np.floor(centroids[:, 1] * 14).astype(int)
    ) & 1
    light = np.array([0.95, 0.95, 0.91])
    dark = np.array([0.13, 0.14, 0.14])
    colors = np.where(checker[:, None] == 1, light, dark)
    shade = face_shading(vertices, faces)[:, None]
    colors = colors * shade + 0.08
    colors[det <= 0.0] = np.array([0.82, 0.18, 0.14])
    return np.clip(colors, 0.0, 1.0)


def metric_ranges(results: dict[str, dict[str, dict]], metric: str) -> tuple[float, float]:
    values = []
    for mesh_name in MESHES:
        vertices = results[mesh_name]["_mesh"]["vertices"]
        faces = results[mesh_name]["_mesh"]["faces"]
        for method in METHODS:
            result = results[mesh_name][method]
            if result["failed"]:
                continue
            vals = face_metric_values(vertices, faces, result["uv"], metric)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                values.append(vals)
    if not values:
        return 0.0, 1.0
    values = np.concatenate(values)
    lo, hi = np.percentile(values, [5, 95])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def face_metric_values(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray, metric: str) -> np.ndarray:
    tri_data = precompute_triangle_data(vertices, faces)
    uv_t = torch.tensor(uv, dtype=torch.float32)
    J = compute_jacobians(uv_t, tri_data)
    det = jacobian_determinants(J).detach().cpu().numpy()
    if metric == "det":
        values = np.full_like(det, np.nan, dtype=np.float64)
        positive = det > 0.0
        values[positive] = np.log10(np.maximum(det[positive], 1e-8))
        return values

    J_np = J.detach().cpu().numpy()
    a, b, c, d = J_np[:, 0, 0], J_np[:, 0, 1], J_np[:, 1, 0], J_np[:, 1, 1]
    trace = a**2 + b**2 + c**2 + d**2
    disc = np.sqrt(np.maximum((a**2 + b**2 - c**2 - d**2) ** 2 + 4 * (a * c + b * d) ** 2, 0.0))
    s1 = np.sqrt(np.maximum(0.5 * (trace + disc), 1e-12))
    s2 = np.sqrt(np.maximum(0.5 * (trace - disc), 1e-12))
    return np.log10(np.maximum(s1 / np.maximum(s2, 1e-12), 1.0))


def metric_facecolors(values: np.ndarray, det: np.ndarray, ranges: tuple[float, float]) -> np.ndarray:
    lo, hi = ranges
    norm = np.clip((values - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    cmap = plt.get_cmap("viridis")
    colors = cmap(norm)[:, :3]
    shade = face_shading_for_count(len(values))[:, None]
    colors = colors * shade + 0.05
    colors[~np.isfinite(values)] = np.array([0.45, 0.45, 0.45])
    colors[det <= 0.0] = np.array([0.82, 0.18, 0.14])
    return np.clip(colors, 0.0, 1.0)


def face_shading_for_count(count: int) -> np.ndarray:
    return np.ones(count) * 0.94


def shaded_mesh_colors(vertices: np.ndarray, faces: np.ndarray, base: np.ndarray) -> np.ndarray:
    return np.clip(base * face_shading(vertices, faces)[:, None] + 0.08, 0.0, 1.0)


def face_shading(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = np.array([-0.35, -0.45, 0.82])
    light /= np.linalg.norm(light)
    return 0.42 + 0.58 * np.maximum(normals @ light, 0.0)


def orient_mesh_axes(ax, vertices: np.ndarray):
    center = vertices.mean(axis=0)
    span = np.max(np.ptp(vertices, axis=0)) * 0.48
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.view_init(elev=18, azim=-62)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    try:
        ax.set_proj_type("ortho")
    except AttributeError:
        pass


def normalize_uv(uv: np.ndarray) -> np.ndarray:
    uv = np.asarray(uv, dtype=np.float64)
    finite = np.isfinite(uv).all(axis=1)
    out = np.zeros_like(uv)
    if not finite.any():
        return out
    values = uv[finite]
    lo = values.min(axis=0)
    hi = values.max(axis=0)
    scale = max(float(np.max(hi - lo)), 1e-12)
    out[finite] = (values - lo) / scale
    center = 0.5 * (out[finite].min(axis=0) + out[finite].max(axis=0))
    out[finite] += np.array([0.5, 0.5]) - center
    return out


def shorten(message: str, limit: int = 42) -> str:
    message = message.replace("\n", " ").strip()
    return message if len(message) <= limit else message[: limit - 3] + "..."


def format_energy(value: float) -> str:
    if abs(value) >= 1e4:
        return f"{value:.1e}"
    return f"{value:.1f}"


def setup_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"],
            "font.size": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


if __name__ == "__main__":
    main()

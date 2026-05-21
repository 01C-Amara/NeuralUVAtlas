"""Evaluation metrics and baseline wrappers."""

import time

import numpy as np
import torch

from .energy import compute_jacobians, jacobian_determinants, precompute_triangle_data


def compute_metrics(
    uv: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> dict:
    """Compute the parameterization metrics used by the paper."""
    tri_data = precompute_triangle_data(vertices, faces)
    uv_t = torch.tensor(uv, dtype=torch.float32)
    J = compute_jacobians(uv_t, tri_data)
    det_J = jacobian_determinants(J).numpy()
    J = J.numpy()

    a, b, c, d = J[:, 0, 0], J[:, 0, 1], J[:, 1, 0], J[:, 1, 1]
    trace = a**2 + b**2 + c**2 + d**2
    disc = np.sqrt(np.maximum((a**2 + b**2 - c**2 - d**2) ** 2 + 4 * (a * c + b * d) ** 2, 0))
    s1 = np.sqrt(np.maximum(0.5 * (trace + disc), 1e-12))
    s2 = np.sqrt(np.maximum(0.5 * (trace - disc), 1e-12))

    areas = tri_data["areas"].numpy()
    sd_per_tri = s1**2 + 1 / np.maximum(s1**2, 1e-12) + s2**2 + 1 / np.maximum(s2**2, 1e-12)
    area_sum = np.maximum(areas.sum(), 1e-12)
    conformal = s1 / np.maximum(s2, 1e-12)
    log_area = np.log(np.maximum(np.abs(s1 * s2), 1e-12))
    num_flipped = int(np.sum(det_J <= 0))

    return {
        "E_SD": float(np.sum(areas * sd_per_tri) / area_sum),
        "conformal_distortion": float(np.sum(areas * conformal) / area_sum),
        "area_distortion_var": float(np.var(log_area)),
        "pct_flipped": float(100.0 * num_flipped / len(det_J)),
        "num_flipped": num_flipped,
        "num_triangles": int(len(det_J)),
        "min_det_J": float(det_J.min()),
        "max_det_J": float(det_J.max()),
        "mean_det_J": float(det_J.mean()),
    }


def run_lscm(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, float]:
    """Run the libigl LSCM baseline."""
    import igl

    V, F, bnd = _igl_inputs(vertices, faces)
    if len(bnd) < 2:
        raise ValueError("LSCM requires a pre-cut mesh with a boundary.")

    pins = np.asarray([bnd[0], bnd[len(bnd) // 2]], dtype=np.int64)
    pin_uv = np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)

    t0 = time.time()
    uv, _ = igl.lscm(V, F.astype(np.int64), pins, pin_uv)
    return np.asarray(uv, dtype=np.float64), time.time() - t0


def run_arap(vertices: np.ndarray, faces: np.ndarray, max_iter: int = 30) -> tuple[np.ndarray, float]:
    """Run the libigl ARAP parameterization baseline."""
    import igl

    V, F, bnd = _igl_inputs(vertices, faces)
    if len(bnd) < 3:
        raise ValueError("ARAP requires a pre-cut mesh with a boundary.")

    bnd_uv = _boundary_circle(igl, V, bnd)
    uv_init = np.asfortranarray(igl.harmonic(V, F.astype(np.int64), bnd.astype(np.int64), bnd_uv, 1))

    t0 = time.time()
    data = igl.ARAPData()
    data.max_iter = int(max_iter)
    igl.arap_precomputation(V, F, 2, bnd, data)
    uv = igl.arap_solve(bnd_uv, data, uv_init)
    return np.asarray(uv, dtype=np.float64), time.time() - t0


def run_slim(vertices: np.ndarray, faces: np.ndarray, num_iter: int = 20) -> tuple[np.ndarray, float]:
    """Run the libigl SLIM symmetric-Dirichlet baseline."""
    import igl

    V, F, bnd = _igl_inputs(vertices, faces)
    if len(bnd) < 3:
        raise ValueError("SLIM requires a pre-cut mesh with a boundary.")

    bnd_uv = _boundary_circle(igl, V, bnd)
    uv_init = np.asfortranarray(igl.harmonic(V, F.astype(np.int64), bnd.astype(np.int64), bnd_uv, 1))

    t0 = time.time()
    data = igl.slim_precompute(
        V,
        F,
        uv_init,
        igl.MappingEnergyType.SYMMETRIC_DIRICHLET,
        bnd,
        bnd_uv,
        0.0,
    )
    uv = igl.slim_solve(data, int(num_iter))
    return np.asarray(uv, dtype=np.float64), time.time() - t0


def run_xatlas(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, float]:
    """Run the optional Xatlas baseline."""
    import xatlas

    t0 = time.time()
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices, faces)
    atlas.generate()
    _, _, new_uv = atlas[0]
    return np.asarray(new_uv, dtype=np.float64), time.time() - t0


def run_all_baselines(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> dict:
    """Run available baselines and return comparable metrics where possible."""
    results = {}

    for name, runner in (("LSCM", run_lscm), ("ARAP", run_arap), ("SLIM", run_slim)):
        try:
            uv, runtime = runner(vertices, faces)
            metrics = compute_metrics(uv, vertices, faces)
            metrics["runtime"] = runtime
            results[name] = metrics
            print(f"  {name}: E_SD={metrics['E_SD']:.4f}, flip={metrics['pct_flipped']:.1f}%, time={runtime:.3f}s")
        except Exception as exc:
            print(f"  {name} failed: {exc}")

    try:
        _, runtime = run_xatlas(vertices, faces)
        results["Xatlas"] = {"runtime": runtime, "note": "vertex count differs due to seam splits"}
        print(f"  Xatlas: time={runtime:.3f}s (seam-split mesh)")
    except ModuleNotFoundError:
        print("  Xatlas skipped: package not installed")
    except Exception as exc:
        print(f"  Xatlas failed: {exc}")

    return results


def format_results_table(
    ours_metrics: dict,
    baseline_results: dict,
    ours_runtime: float,
) -> str:
    """Format a compact markdown results table."""
    rows = [
        "| Method | E_SD | Conf. | Area | %Flip | Runtime (s) |",
        "|--------|------|-------|------|-------|-------------|",
    ]

    for name, metrics in baseline_results.items():
        if "E_SD" in metrics:
            rows.append(
                f"| {name} | {metrics['E_SD']:.4f} | {metrics['conformal_distortion']:.4f} | "
                f"{metrics['area_distortion_var']:.4f} | {metrics['pct_flipped']:.1f}% | "
                f"{metrics.get('runtime', 0):.3f} |"
            )

    rows.append(
        f"| **Ours** | {ours_metrics['E_SD']:.4f} | "
        f"{ours_metrics['conformal_distortion']:.4f} | "
        f"{ours_metrics['area_distortion_var']:.4f} | "
        f"{ours_metrics['pct_flipped']:.1f}% | {ours_runtime:.3f} |"
    )
    return "\n".join(rows)


def _igl_inputs(vertices: np.ndarray, faces: np.ndarray):
    import igl

    V = np.asfortranarray(vertices, dtype=np.float64)
    F = np.asfortranarray(faces, dtype=np.int32)
    bnd = np.asarray(igl.boundary_loop(F.astype(np.int64)), dtype=np.int32)
    return V, F, bnd


def _boundary_circle(igl, vertices: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    return np.asfortranarray(igl.map_vertices_to_circle(vertices, boundary), dtype=np.float64)

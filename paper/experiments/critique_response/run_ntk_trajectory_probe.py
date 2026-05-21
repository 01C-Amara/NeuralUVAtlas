#!/usr/bin/env python3
"""A3: NTK-LBO trajectory probe on stratified Thingi charts.

This runner follows one optimization path per chart and measures NTK/LBO
subspace alignment at fixed iterations. It is intentionally diagnostic: the
output asks whether early alignment trajectories predict final flip rate.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.energy import compute_alpha, precompute_triangle_data, total_loss  # noqa: E402
from src.initialization import build_warmup_target  # noqa: E402
from src.mesh_utils import compute_mesh_stats, load_mesh  # noqa: E402
from src.model import SIREN  # noqa: E402
from src.ntk_analysis import compute_ntk_subsampled, diagonal_dominance_score  # noqa: E402
from src.spectral import build_vertex_features  # noqa: E402


def load_a4_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    rows = data.get("rows", data if isinstance(data, list) else [])
    return [r for r in rows if int(r.get("spectral_k", -1)) == 16 and r.get("ok") and r.get("metrics")]


def chart_path(mesh: str) -> Path:
    path = ROOT / "data" / "thingi10k_xatlas_cut_stratified_paper" / f"{mesh}.obj"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def is_valid(row: dict) -> bool:
    metrics = row["metrics"]
    return int(metrics.get("num_flipped", 0)) == 0 and float(metrics.get("min_det_J", -1.0)) > 0


def choose_charts(rows: list[dict], target: int) -> list[dict]:
    failed = sorted([r for r in rows if not is_valid(r)], key=lambda r: (int(r["faces"]), r["mesh"]))
    valid = sorted([r for r in rows if is_valid(r)], key=lambda r: (int(r["faces"]), r["mesh"]))
    remaining = max(0, target - len(failed))
    if remaining >= len(valid):
        chosen_valid = valid
    else:
        # Even face-count spread, de-duplicating rounded quantile indices.
        raw = np.linspace(0, len(valid) - 1, remaining)
        idxs = []
        for value in raw:
            idx = int(round(float(value)))
            if idx not in idxs:
                idxs.append(idx)
        cursor = 0
        while len(idxs) < remaining:
            if cursor not in idxs:
                idxs.append(cursor)
            cursor += 1
        chosen_valid = [valid[i] for i in sorted(idxs[:remaining])]
    chosen = failed + chosen_valid
    chosen.sort(key=lambda r: (int(r["faces"]), r["mesh"]))
    return chosen


def farthest_point_indices(points: np.ndarray, num_samples: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    n = points.shape[0]
    if num_samples >= n:
        return np.arange(n, dtype=np.int64)
    selected = [int(rng.randint(n))]
    distances = np.full(n, np.inf)
    for _ in range(num_samples - 1):
        last = points[selected[-1]]
        distances = np.minimum(distances, np.linalg.norm(points - last, axis=1))
        selected.append(int(np.argmax(distances)))
    return np.asarray(selected, dtype=np.int64)


def orthonormal_columns(matrix: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(matrix)
    return q[:, : matrix.shape[1]]


def subspace_scores(ntk: np.ndarray, lbo_basis: np.ndarray, indices: np.ndarray, ranks: list[int]) -> dict[str, float]:
    eigenvalues, eigenvectors = np.linalg.eigh(ntk)
    q = eigenvectors[:, np.argsort(-eigenvalues)]
    psi = lbo_basis[indices, :]
    scores = {}
    for rank in ranks:
        q_r = q[:, :rank]
        psi_r = orthonormal_columns(psi[:, :rank])
        scores[f"S{rank}"] = float(np.linalg.norm(q_r.T @ psi_r, ord="fro") ** 2 / rank)
    return scores


def diagonal_alignment_matrix(ntk: np.ndarray, lbo_basis: np.ndarray, indices: np.ndarray, k: int) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(ntk)
    q = eigenvectors[:, np.argsort(-eigenvalues)]
    psi = lbo_basis[indices, :k].copy()
    for j in range(k):
        norm = np.linalg.norm(psi[:, j])
        if norm > 1e-12:
            psi[:, j] /= norm
    alignment = np.zeros((k, k))
    for i in range(k):
        q_i = q[:, i] / (np.linalg.norm(q[:, i]) + 1e-12)
        for j in range(k):
            alignment[i, j] = abs(np.dot(q_i, psi[:, j])) ** 2
    return alignment


def zero_output_layer(model: SIREN) -> None:
    with torch.no_grad():
        last = model.layers[-1].linear
        last.weight.zero_()
        last.bias.zero_()


def model_uv(model: SIREN, features: torch.Tensor, target: torch.Tensor, residual_target: bool) -> torch.Tensor:
    pred = model(features)
    return target + pred if residual_target else pred


def restore_model_state(model: SIREN, state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(state[name])


def measure_ntk(model: SIREN, features: torch.Tensor, lbo_basis: np.ndarray, indices: np.ndarray, samples: int, seed: int, ranks: list[int]) -> dict:
    t0 = time.time()
    ntk, used = compute_ntk_subsampled(model, features, num_samples=samples, seed=seed, indices=indices)
    scores = subspace_scores(ntk, lbo_basis, used, ranks)
    diag = diagonal_dominance_score(diagonal_alignment_matrix(ntk, lbo_basis, used, max(ranks)))
    return {"samples": int(len(used)), "diagonal_dominance": float(diag), "ntk_time": time.time() - t0, **scores}


def run_chart(chart: dict, args: argparse.Namespace, device: torch.device) -> dict:
    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    cfg.mesh.path = str(chart_path(chart["mesh"]))
    cfg.mesh.require_disk = True
    cfg.spectral.k = 16
    cfg.optimization.num_iterations = int(max(args.milestones))
    cfg.optimization.warmup_iterations = int(args.warmup)
    cfg.logging.output_dir = None
    cfg.logging.log_interval = max(50, int(max(args.milestones)) // 5)
    cfg.visualization.save_figures = False

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    vertices, faces = load_mesh(cfg.mesh.path, normalize=cfg.mesh.normalize)
    stats = compute_mesh_stats(vertices, faces)
    features, _, eigenvectors = build_vertex_features(vertices, faces, k=16, normalize=cfg.spectral.normalize, device=device)
    tri_data = precompute_triangle_data(vertices, faces, device)
    warmup_target_np = build_warmup_target(cfg.warmup.target, vertices, faces, eigenvectors, require_disk=True)
    warmup_target = torch.tensor(warmup_target_np, dtype=torch.float32, device=device)
    residual_target = bool(cfg.warmup.get("residual_target", False))

    model = SIREN(
        in_features=19,
        hidden_dim=int(cfg.model.hidden_dim),
        num_layers=int(cfg.model.num_layers),
        out_features=int(cfg.model.output_dim),
        omega_0=float(cfg.model.omega_0),
    ).to(device)
    if residual_target:
        zero_output_layer(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.optimization.lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(cfg.optimization.num_iterations),
        eta_min=float(cfg.optimization.lr_min),
    )

    sample_indices = farthest_point_indices(vertices, int(args.samples), int(args.seed))
    milestones = set(int(m) for m in args.milestones)
    trajectory = []
    history = []
    max_iter = max(milestones)
    t_opt = time.time()

    for iteration in range(1, max_iter + 1):
        optimizer.zero_grad()
        uv = model_uv(model, features, warmup_target, residual_target)
        alpha = compute_alpha(
            iteration,
            max_iter,
            alpha_0=float(cfg.optimization.alpha_0),
            alpha_min=float(cfg.optimization.alpha_min),
            decay_rate=float(cfg.optimization.alpha_decay_rate),
        )
        loss, metrics = total_loss(
            uv,
            tri_data,
            alpha,
            epsilon=float(cfg.optimization.epsilon),
            stable=bool(cfg.loss.stable),
            epsilon_j=float(cfg.loss.epsilon_j),
            reduction=cfg.loss.reduction,
        )
        in_warmup = int(cfg.optimization.warmup_iterations) > 0 and iteration <= int(cfg.optimization.warmup_iterations)
        warmup_loss = torch.tensor(0.0, device=device)
        if in_warmup:
            warmup_loss = ((uv - warmup_target) ** 2).mean()
            total = warmup_loss
            phase = "warmup"
        else:
            total = loss
            phase = "energy"

        model_state = {name: p.detach().clone() for name, p in model.named_parameters()}
        opt_state = copy.deepcopy(optimizer.state_dict())
        total.backward()
        max_grad_norm = cfg.optimization.get("max_grad_norm", None)
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
        optimizer.step()

        step_rejected = False
        with torch.no_grad():
            checked_uv = model_uv(model, features, warmup_target, residual_target)
            _, checked_metrics = total_loss(
                checked_uv,
                tri_data,
                alpha,
                epsilon=float(cfg.optimization.epsilon),
                stable=bool(cfg.loss.stable),
                epsilon_j=float(cfg.loss.epsilon_j),
                reduction=cfg.loss.reduction,
            )
        if checked_metrics["num_flipped"] > 0:
            restore_model_state(model, model_state)
            optimizer.load_state_dict(opt_state)
            for group in optimizer.param_groups:
                group["lr"] = max(group["lr"] * float(cfg.optimization.backtrack_factor), float(cfg.optimization.min_lr))
            step_rejected = True
        else:
            metrics = checked_metrics
            scheduler.step()

        row_metrics = {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()}
        row_metrics.update({"iteration": iteration, "phase": phase, "step_rejected": bool(step_rejected), "lr": float(optimizer.param_groups[0]["lr"])})
        history.append(row_metrics)

        if iteration in milestones:
            ntk_row = measure_ntk(model, features, eigenvectors, sample_indices, int(args.samples), int(args.seed), [4, 8, 16])
            ntk_row.update({
                "iteration": iteration,
                "phase": phase,
                "E_SD": float(metrics["E_SD"]),
                "num_flipped": int(metrics["num_flipped"]),
                "pct_flipped": float(metrics["pct_flipped"]),
                "min_det_J": float(metrics["min_det_J"]),
                "lr": float(optimizer.param_groups[0]["lr"]),
            })
            ntk_row["S16_minus_S4"] = float(ntk_row["S16"] - ntk_row["S4"])
            trajectory.append(ntk_row)
            print(
                f"  {chart['mesh']} iter={iteration}: "
                f"S4={ntk_row['S4']:.3f} S8={ntk_row['S8']:.3f} S16={ntk_row['S16']:.3f} "
                f"flip={ntk_row['pct_flipped']:.4f}% det={ntk_row['min_det_J']:.4g}",
                flush=True,
            )

    final = history[-1]
    return {
        "mesh": chart["mesh"],
        "path": str(chart_path(chart["mesh"])),
        "faces": int(chart["faces"]),
        "vertices": int(stats["num_vertices"]),
        "target_group": "valid" if is_valid(chart) else "failed",
        "a4_metrics": chart["metrics"],
        "final_metrics": final,
        "valid_final": int(final["num_flipped"]) == 0 and float(final["min_det_J"]) > 0,
        "trajectory": trajectory,
        "runtime_total": time.time() - t_opt,
    }


def flatten_feature_rows(results: list[dict]) -> list[dict]:
    rows = []
    for result in results:
        final = result["final_metrics"]
        for point in result["trajectory"]:
            row = {
                "mesh": result["mesh"],
                "faces": result["faces"],
                "target_group": result["target_group"],
                "valid_final": int(result["valid_final"]),
                "final_pct_flipped": float(final["pct_flipped"]),
                "final_min_det_J": float(final["min_det_J"]),
                "final_E_SD": float(final["E_SD"]),
                **point,
            }
            rows.append(row)
    return rows


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
        return None
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def summarize(results: list[dict], milestones: list[int]) -> dict:
    flat = flatten_feature_rows(results)
    correlations = []
    for iteration in milestones:
        rows = [r for r in flat if int(r["iteration"]) == int(iteration)]
        for feature in ["S4", "S8", "S16", "S16_minus_S4", "diagonal_dominance"]:
            correlations.append({
                "iteration": int(iteration),
                "feature": feature,
                "n": len(rows),
                "corr_final_flip": pearson([r[feature] for r in rows], [r["final_pct_flipped"] for r in rows]),
                "corr_final_min_det": pearson([r[feature] for r in rows], [r["final_min_det_J"] for r in rows]),
                "corr_valid_final": pearson([r[feature] for r in rows], [r["valid_final"] for r in rows]),
            })

    by_group = {}
    for result in results:
        by_group.setdefault(result["target_group"], []).append(result)
    group_summary = {
        group: {
            "n": len(vals),
            "valid_final": sum(1 for v in vals if v["valid_final"]),
            "mean_final_flip": float(np.mean([v["final_metrics"]["pct_flipped"] for v in vals])),
            "median_final_E_SD": float(np.median([v["final_metrics"]["E_SD"] for v in vals])),
        }
        for group, vals in by_group.items()
    }
    return {"group_summary": group_summary, "correlations": correlations, "flat_rows": flat}


def write_outputs(results: list[dict], out_dir: Path, milestones: list[int]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary = summarize(results, milestones)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    flat = summary["flat_rows"]
    if flat:
        keys = sorted({k for row in flat for k in row.keys()})
        with (out_dir / "trajectory_rows.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for row in flat:
                writer.writerow(row)

    lines = [
        "# NTK Trajectory Validity Probe",
        "",
        "Trajectory NTK-LBO scores on selected stratified Thingi charts. The chart set includes all available 1k-budget failures from the 47-chart A4 run plus a face-count spread of valid charts.",
        "",
        "## Group Summary",
        "",
        "| Group | n | Final valid | Mean final flip | Median final E_SD |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, row in sorted(summary["group_summary"].items()):
        lines.append(f"| {group} | {row['n']} | {row['valid_final']} | {row['mean_final_flip']:.4f}% | {row['median_final_E_SD']:.3f} |")
    lines.extend([
        "",
        "## Correlations",
        "",
        "Pearson correlations are exploratory; positive `corr_valid_final` means larger feature values are associated with valid final solves.",
        "",
        "| Iter | Feature | n | Corr flip | Corr min det | Corr valid |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for row in summary["correlations"]:
        def fmt(v):
            return "---" if v is None else f"{v:.3f}"
        lines.append(
            f"| {row['iteration']} | {row['feature']} | {row['n']} | "
            f"{fmt(row['corr_final_flip'])} | {fmt(row['corr_final_min_det'])} | {fmt(row['corr_valid_final'])} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a4-summary", default="experiments/critique_response/thingi_spectral_ablation_47_i1000/summary.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target", type=int, default=25)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--milestones", nargs="+", type=int, default=[50, 100, 200, 500, 1000])
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir)
    rows = load_a4_rows(ROOT / args.a4_summary)
    charts = choose_charts(rows, args.target)
    if args.limit is not None:
        charts = charts[: args.limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "chart_set.json").write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")

    results = []
    for chart in charts:
        path = out_dir / f"{chart['mesh']}_trajectory.json"
        if args.resume and path.exists():
            result = json.loads(path.read_text())
            print(f"\n=== Resuming cached {chart['mesh']} ===", flush=True)
        else:
            print(f"\n=== NTK trajectory {chart['mesh']} faces={chart['faces']} group={'valid' if is_valid(chart) else 'failed'} ===", flush=True)
            try:
                result = run_chart(chart, args, device)
            except Exception as exc:
                result = {
                    "mesh": chart["mesh"],
                    "faces": int(chart["faces"]),
                    "target_group": "valid" if is_valid(chart) else "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "trajectory": [],
                    "valid_final": False,
                }
            path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        results.append(result)
        write_outputs(results, out_dir, args.milestones)
    print((out_dir / "summary.md").read_text(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

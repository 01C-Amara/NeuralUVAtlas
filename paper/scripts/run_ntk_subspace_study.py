"""Run NTK/LBO subspace-alignment controls for the manuscript.

The older NTK diagnostic measured strict diagonal alignment between ordered NTK
and LBO eigenvectors. This script measures the more robust subspace score

    || Q_r^T Psi_r ||_F^2 / r

where Q_r spans the first r NTK eigenvectors and Psi_r spans the first r LBO
eigenfunctions restricted to the same sampled vertices.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.initialization import build_warmup_target
from src.mesh_utils import load_mesh
from src.model import SIREN
from src.ntk_analysis import compute_ntk_subsampled, diagonal_dominance_score
from src.optimize import UVOptimizer
from src.spectral import build_vertex_features


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for mesh_name in args.meshes:
        mesh_path = resolve_mesh(args.mesh_dir, mesh_name)
        print(f"\n=== NTK subspace study: {mesh_name} ===")
        rows.extend(run_mesh(mesh_path, args))

        write_outputs(rows, out_dir)

    write_outputs(rows, out_dir)
    plot_summary(rows, out_dir / "ntk_subspace_alignment.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh-dir", default=str(ROOT / "data" / "meshes"))
    parser.add_argument("--meshes", nargs="+", default=["hand", "bob", "camel"])
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--spectral-ks", nargs="+", type=int, default=[0, 8, 16, 32])
    parser.add_argument("--omegas", nargs="+", type=float, default=[5.0, 15.0, 30.0])
    parser.add_argument(
        "--states",
        nargs="+",
        choices=("init", "warmup", "final"),
        default=["init"],
        help="Use init for fast controls; warmup/final run optimization.",
    )
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--warmup-iterations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "ntk_subspace_study"))
    return parser.parse_args()


def run_mesh(mesh_path: Path, args: argparse.Namespace) -> list[dict]:
    device = choose_device(args.device)
    vertices, faces = load_mesh(str(mesh_path), normalize=True)
    max_rank = max(args.ranks)
    max_feature_k = max(args.spectral_ks)
    basis_k = max(max_rank, max_feature_k)

    print(f"  Loading basis with {basis_k} LBO eigenfunctions")
    _, _, lbo_basis = build_vertex_features(
        vertices,
        faces,
        k=basis_k,
        normalize=True,
        device=device,
    )

    sample_indices = farthest_point_indices(vertices, args.samples, args.seed)
    rows = []
    for spectral_k in args.spectral_ks:
        print(f"  k={spectral_k}")
        features = build_features_for_k(vertices, faces, spectral_k, device)
        for omega in args.omegas:
            for state in args.states:
                t0 = time.time()
                print(f"    omega={omega:g}, state={state}")
                model = model_for_state(mesh_path, spectral_k, omega, state, args, device)
                ntk, indices = compute_ntk_subsampled(
                    model,
                    features,
                    num_samples=args.samples,
                    seed=args.seed,
                    indices=sample_indices,
                )
                scores = subspace_scores(ntk, lbo_basis, indices, args.ranks)
                diag = diagonal_dominance_score(
                    diagonal_alignment_matrix(ntk, lbo_basis, indices, max_rank)
                )
                elapsed = time.time() - t0
                row = {
                    "mesh": mesh_path.stem,
                    "spectral_k": spectral_k,
                    "omega_0": omega,
                    "state": state,
                    "samples": int(len(indices)),
                    "diagonal_dominance": diag,
                    "runtime": elapsed,
                    "scores": scores,
                }
                for rank, score in scores.items():
                    row[f"subspace_r{rank}"] = score
                rows.append(row)
                print(
                    "      "
                    + ", ".join(f"S({rank})={score:.3f}" for rank, score in scores.items())
                    + f", diag={diag:.3f}"
                )
    return rows


def build_features_for_k(
    vertices: np.ndarray,
    faces: np.ndarray,
    spectral_k: int,
    device: torch.device,
) -> torch.Tensor:
    if spectral_k == 0:
        return torch.tensor(vertices, dtype=torch.float32, device=device)
    features, _, _ = build_vertex_features(
        vertices,
        faces,
        k=spectral_k,
        normalize=True,
        device=device,
    )
    return features


def model_for_state(
    mesh_path: Path,
    spectral_k: int,
    omega: float,
    state: str,
    args: argparse.Namespace,
    device: torch.device,
) -> SIREN:
    cfg = make_config(mesh_path, spectral_k, omega, args)
    if state == "init":
        vertices, faces = load_mesh(str(mesh_path), normalize=cfg.mesh.normalize)
        features = build_features_for_k(vertices, faces, spectral_k, device)
        _, _, eigenvectors = build_vertex_features(
            vertices,
            faces,
            k=max(spectral_k, 1),
            normalize=cfg.spectral.normalize,
            device=device,
        )
        model = SIREN(
            in_features=3 + spectral_k,
            hidden_dim=int(cfg.model.hidden_dim),
            num_layers=int(cfg.model.num_layers),
            out_features=int(cfg.model.output_dim),
            omega_0=omega,
        ).to(device)
        if bool(cfg.warmup.get("residual_target", False)):
            warmup_target = build_warmup_target(
                cfg.warmup.get("target", "tutte"),
                vertices,
                faces,
                eigenvectors,
                require_disk=bool(cfg.mesh.get("require_disk", True)),
            )
            _ = torch.tensor(warmup_target, dtype=torch.float32, device=device)
            zero_output_layer(model)
        # Touch features so shape mismatches fail here, close to construction.
        with torch.no_grad():
            model(features[:1])
        return model

    run_cfg = cfg.copy()
    if state == "warmup":
        warmup_iters = int(run_cfg.optimization.warmup_iterations)
        if args.warmup_iterations is not None:
            warmup_iters = int(args.warmup_iterations)
            run_cfg.optimization.warmup_iterations = warmup_iters
        run_cfg.optimization.num_iterations = warmup_iters
    elif args.iterations is not None:
        run_cfg.optimization.num_iterations = int(args.iterations)

    run_cfg.logging.output_dir = None
    run_cfg.visualization.save_figures = False
    result = UVOptimizer(run_cfg, device).run()
    return result["model"]


def make_config(mesh_path: Path, spectral_k: int, omega: float, args: argparse.Namespace):
    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    cfg.mesh.path = str(mesh_path)
    cfg.spectral.k = int(spectral_k)
    cfg.model.omega_0 = float(omega)
    cfg.logging.output_dir = None
    cfg.visualization.save_figures = False
    if args.iterations is not None:
        cfg.optimization.num_iterations = int(args.iterations)
    if args.warmup_iterations is not None:
        cfg.optimization.warmup_iterations = int(args.warmup_iterations)
    return cfg


def subspace_scores(
    ntk: np.ndarray,
    lbo_basis: np.ndarray,
    indices: np.ndarray,
    ranks: list[int],
) -> dict[int, float]:
    eigenvalues, eigenvectors = np.linalg.eigh(ntk)
    order = np.argsort(-eigenvalues)
    q = eigenvectors[:, order]
    psi = lbo_basis[indices, :]

    scores = {}
    for rank in ranks:
        q_r = q[:, :rank]
        psi_r = orthonormal_columns(psi[:, :rank])
        scores[int(rank)] = float(np.linalg.norm(q_r.T @ psi_r, ord="fro") ** 2 / rank)
    return scores


def diagonal_alignment_matrix(
    ntk: np.ndarray,
    lbo_basis: np.ndarray,
    indices: np.ndarray,
    k: int,
) -> np.ndarray:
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


def orthonormal_columns(matrix: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(matrix)
    return q[:, : matrix.shape[1]]


def farthest_point_indices(points: np.ndarray, num_samples: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    n = points.shape[0]
    if num_samples >= n:
        return np.arange(n, dtype=np.int64)

    selected = [rng.randint(n)]
    distances = np.full(n, np.inf)
    for _ in range(num_samples - 1):
        last = points[selected[-1]]
        dist_to_last = np.linalg.norm(points - last, axis=1)
        distances = np.minimum(distances, dist_to_last)
        selected.append(int(np.argmax(distances)))
    return np.asarray(selected, dtype=np.int64)


def zero_output_layer(model: SIREN) -> None:
    with torch.no_grad():
        last = model.layers[-1].linear
        last.weight.zero_()
        last.bias.zero_()


def write_outputs(rows: list[dict], out_dir: Path) -> None:
    json_rows = []
    for row in rows:
        fixed = dict(row)
        fixed["scores"] = {str(k): v for k, v in row["scores"].items()}
        json_rows.append(fixed)

    json_path = out_dir / "ntk_subspace_results.json"
    json_path.write_text(json.dumps(json_rows, indent=2), encoding="utf-8")

    csv_path = out_dir / "ntk_subspace_results.csv"
    fieldnames = sorted({key for row in rows for key in row.keys() if key != "scores"})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    write_summary_tables(rows, out_dir)


def plot_summary(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    rank_keys = sorted(
        [key for key in rows[0].keys() if key.startswith("subspace_r")],
        key=lambda value: int(value.replace("subspace_r", "")),
    )
    labels = sorted({(row["spectral_k"], row["omega_0"], row["state"]) for row in rows})

    fig, ax = plt.subplots(figsize=(9, 5))
    x = [int(key.replace("subspace_r", "")) for key in rank_keys]
    for spectral_k, omega, state in labels:
        subset = [
            row for row in rows
            if row["spectral_k"] == spectral_k and row["omega_0"] == omega and row["state"] == state
        ]
        y = [float(np.mean([row[key] for row in subset])) for key in rank_keys]
        ax.plot(x, y, marker="o", label=f"k={spectral_k}, w={omega:g}, {state}")

    ax.set_xlabel("Subspace rank r")
    ax.set_ylabel(r"$||Q_r^T \Psi_r||_F^2 / r$")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def write_summary_tables(rows: list[dict], out_dir: Path) -> None:
    if not rows:
        return
    rank_keys = sorted(
        [key for key in rows[0].keys() if key.startswith("subspace_r")],
        key=lambda value: int(value.replace("subspace_r", "")),
    )
    groups = {}
    for row in rows:
        key = (row["state"], row["spectral_k"], row["omega_0"])
        groups.setdefault(key, []).append(row)

    md_lines = [
        "# NTK Subspace Summary",
        "",
        "| State | k | omega0 | diag | " + " | ".join(key.replace("subspace_r", "S(") + ")" for key in rank_keys) + " |",
        "|---|---:|---:|---:|" + "---:|" * len(rank_keys),
    ]
    tex_lines = [
        "% Generated by scripts/run_ntk_subspace_study.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{NTK--LBO subspace alignment averaged over available meshes.}",
        "\\label{tab:ntk_subspace}",
        "\\begin{tabular}{@{}lrr" + "r" * (len(rank_keys) + 1) + "@{}}",
        "\\toprule",
        "State & $k$ & $\\omega_0$ & Diag. & "
        + " & ".join(f"$S({key.replace('subspace_r', '')})$" for key in rank_keys)
        + " \\\\",
        "\\midrule",
    ]
    for (state, spectral_k, omega), vals in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])):
        diag = float(np.mean([row["diagonal_dominance"] for row in vals]))
        scores = [float(np.mean([row[key] for row in vals])) for key in rank_keys]
        md_lines.append(
            f"| {state} | {spectral_k} | {omega:g} | {diag:.3f} | "
            + " | ".join(f"{score:.3f}" for score in scores)
            + " |"
        )
        tex_lines.append(
            f"{state} & {spectral_k} & {omega:g} & {diag:.3f} & "
            + " & ".join(f"{score:.3f}" for score in scores)
            + " \\\\"
        )

    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])

    md_path = out_dir / "ntk_subspace_summary.md"
    tex_path = out_dir / "ntk_subspace_table.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Saved: {md_path}")
    print(f"Saved: {tex_path}")


def resolve_mesh(mesh_dir: str, mesh_name: str) -> Path:
    path = Path(mesh_name)
    if path.exists():
        return path
    path = Path(mesh_dir) / f"{mesh_name}.obj"
    if not path.exists():
        raise FileNotFoundError(f"Could not find mesh: {mesh_name}")
    return path


def choose_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()

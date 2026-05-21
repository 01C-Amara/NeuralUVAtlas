"""Generate numerical artifacts for the manuscript.

This script is the reproducible path from meshes to the tables/figures that
replace the TODO placeholders in ``main.tex``. It intentionally reports only
implemented, apples-to-apples single-chart metrics. Baselines that require
external applications or seam-split atlases are listed in a missing-results
report instead of silently fabricating numbers.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import torch
    from omegaconf import OmegaConf
except ModuleNotFoundError as exc:
    missing = exc.name or "a required package"
    print(
        "\nMissing Python dependency: "
        f"{missing}\n\n"
        "Install the project requirements with the same interpreter used to run this script:\n"
        f"  {sys.executable} -m pip install -r requirements.txt\n\n"
        "If you created the local virtual environment, activate it first:\n"
        "  source .venv/bin/activate\n",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.energy import compute_alpha, precompute_triangle_data, total_loss
from src.evaluate import compute_metrics, run_all_baselines
from src.initialization import tutte_initialization
from src.mesh_utils import load_mesh
from src.model import SIREN
from src.ntk_analysis import (
    compute_alignment_matrix,
    compute_ntk_subsampled,
    diagonal_dominance_score,
)
from src.optimize import UVOptimizer
from src.spectral import build_vertex_features
from src.visualize import plot_ntk_alignment


COMPACT_MESHES = ("hand", "bob", "camel")
BASELINES = ("LSCM", "ARAP", "SLIM")
LATEX_PERCENT = "\\%"
LEGACY_METHODS = {"Paper-literal"}
PAPER_ABLATION_KEYS = (
    "full",
    "no_spectral",
    "k8",
    "k32",
    "spectral_warmup",
    "no_warmup",
)

ABLATIONS = {
    "full": {
        "label": "Full model ($\\omega_0=15$)",
        "kind": "neural",
        "overrides": {},
    },
    "no_smooth": {
        "label": "No smooth extension",
        "kind": "neural",
        "overrides": {"loss": {"stable": False}},
    },
    "no_inj": {
        "label": "No $E_{\\text{inj}}$",
        "kind": "neural",
        "overrides": {"optimization": {"alpha_0": 0.0, "alpha_min": 0.0}},
    },
    "raw_esd": {
        "label": "Both removed (raw $E_{SD}$)",
        "kind": "neural",
        "overrides": {
            "loss": {"stable": False},
            "optimization": {"alpha_0": 0.0, "alpha_min": 0.0},
        },
    },
    "no_spectral": {
        "label": "No spectral ($k=0$)",
        "kind": "neural",
        "overrides": {"spectral": {"k": 0}},
    },
    "k8": {
        "label": "$k = 8$",
        "kind": "neural",
        "overrides": {"spectral": {"k": 8}},
    },
    "k32": {
        "label": "$k = 32$",
        "kind": "neural",
        "overrides": {"spectral": {"k": 32}},
    },
    "omega5": {
        "label": "$\\omega_0 = 5$",
        "kind": "neural",
        "overrides": {"model": {"omega_0": 5.0}},
    },
    "omega10": {
        "label": "$\\omega_0 = 10$",
        "kind": "neural",
        "overrides": {"model": {"omega_0": 10.0}},
    },
    "omega20": {
        "label": "$\\omega_0 = 20$",
        "kind": "neural",
        "overrides": {"model": {"omega_0": 20.0}},
    },
    "omega30": {
        "label": "$\\omega_0 = 30$",
        "kind": "neural",
        "overrides": {"model": {"omega_0": 30.0}},
    },
    "spectral_warmup": {
        "label": "$(\\psi_1, \\psi_2)$ warm-up (no Tutte)",
        "kind": "neural",
        "overrides": {
            "warmup": {
                "target": "spectral",
                "mode": "additive",
                "residual_target": False,
            },
            "optimization": {"warmup_iterations": 200, "reject_flips": False},
            "loss": {"reduction": "sum"},
        },
    },
    "no_warmup": {
        "label": "No warm-up (random init)",
        "kind": "neural",
        "overrides": {
            "warmup": {"target": "tutte", "mode": "additive", "residual_target": False},
            "optimization": {"warmup_iterations": 0, "reject_flips": False},
        },
    },
    "slim_tutte": {
        "label": "SLIM w/ Tutte init (default)",
        "kind": "baseline",
        "method": "SLIM",
        "overrides": {},
    },
    "direct_tutte": {
        "label": "Direct optim.\\ w/ Tutte init",
        "kind": "direct",
        "overrides": {},
    },
}


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "tables-from-cache":
        rows = load_rows(Path(args.cache))
        ablation_rows = load_rows(Path(args.ablation_cache)) if Path(args.ablation_cache).exists() else []
        write_all_tables(rows, ablation_rows, out_dir)
        write_missing_report(out_dir)
        return

    rows = []
    ablation_rows = []
    if args.mode in {"benchmark", "all"}:
        rows = run_benchmark(args, out_dir)
    if args.mode in {"ablation", "all"}:
        ablation_rows = run_ablation(args, out_dir)
    if args.mode in {"ntk", "all"}:
        run_ntk(args, out_dir)

    write_all_tables(rows, ablation_rows, out_dir)
    write_missing_report(out_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("benchmark", "ablation", "ntk", "all", "tables-from-cache"),
        default="tables-from-cache",
    )
    parser.add_argument("--mesh-dir", default=str(ROOT / "data" / "meshes"))
    parser.add_argument("--meshes", nargs="+", default=list(COMPACT_MESHES))
    parser.add_argument("--ablation-meshes", nargs="+", default=list(COMPACT_MESHES))
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "manuscript_results"))
    parser.add_argument(
        "--cache",
        default=str(ROOT / "experiments" / "manuscript_results" / "benchmark_results.json"),
    )
    parser.add_argument(
        "--ablation-cache",
        default=str(ROOT / "experiments" / "manuscript_results" / "ablation_results.json"),
    )
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="Use 500 iterations for a smoke-test pass.")
    parser.add_argument("--early-stop", action="store_true", help="Enable relative-loss early stopping.")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true", help="Record per-mesh failures and continue benchmark sweeps.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--ntk-mesh", default="camel")
    parser.add_argument("--ntk-samples", type=int, default=256)
    parser.add_argument("--ntk-k", type=int, default=16)
    return parser.parse_args()


def run_benchmark(args: argparse.Namespace, out_dir: Path) -> list[dict]:
    rows = []
    for mesh_path in resolve_meshes(args.mesh_dir, args.meshes):
        mesh_name = mesh_path.stem
        print(f"\n=== Benchmark: {mesh_name} ===")
        try:
            ours = run_neural(mesh_path, args, variant="ours", overrides={})
            rows.append(make_row(mesh_name, "Ours", ours["metrics"], ours["result"]))
        except Exception as exc:
            if not args.continue_on_error:
                raise
            print(f"  Ours failed: {exc}")
            rows.append(make_error_row(mesh_name, "Ours", exc))
            continue

        if args.skip_baselines:
            continue
        try:
            baselines = run_all_baselines(ours["result"]["vertices"], ours["result"]["faces"])
            for method in BASELINES:
                if method in baselines and "E_SD" in baselines[method]:
                    rows.append(make_row(mesh_name, method, baselines[method], ours["result"]))
        except Exception as exc:
            if not args.continue_on_error:
                raise
            print(f"  Baselines failed: {exc}")
            rows.append(make_error_row(mesh_name, "Baselines", exc))

    save_json(out_dir / "benchmark_results.json", rows)
    return rows


def run_ablation(args: argparse.Namespace, out_dir: Path) -> list[dict]:
    rows = []
    for mesh_path in resolve_meshes(args.mesh_dir, args.ablation_meshes):
        mesh_name = mesh_path.stem
        print(f"\n=== Ablations: {mesh_name} ===")
        baseline_cache = None
        for key, spec in ABLATIONS.items():
            print(f"--- {spec['label']} ---")
            try:
                if spec["kind"] == "neural":
                    run = run_neural(mesh_path, args, variant=key, overrides=spec["overrides"])
                    row = make_row(mesh_name, spec["label"], run["metrics"], run["result"])
                elif spec["kind"] == "direct":
                    metrics, runtime, vertices, faces = run_direct_optimization(mesh_path, args, spec["overrides"])
                    row = make_row(mesh_name, spec["label"], metrics, {"vertices": vertices, "faces": faces, "timing": {"total": runtime}})
                else:
                    if baseline_cache is None:
                        vertices, faces = load_mesh(str(mesh_path), normalize=True)
                        baseline_cache = run_all_baselines(vertices, faces)
                    metrics = baseline_cache.get(spec["method"])
                    if metrics is None:
                        raise RuntimeError(f"{spec['method']} did not produce metrics")
                    row = make_row(mesh_name, spec["label"], metrics, {"vertices": vertices, "faces": faces, "timing": {"total": metrics.get("runtime", 0.0)}})
                row["variant_key"] = key
            except Exception as exc:
                row = {
                    "mesh": mesh_name,
                    "method": spec["label"],
                    "variant_key": key,
                    "error": str(exc),
                }
                print(f"  failed: {exc}")
            rows.append(row)

    save_json(out_dir / "ablation_results.json", rows)
    return rows


def run_ntk(args: argparse.Namespace, out_dir: Path) -> None:
    mesh_path = resolve_meshes(args.mesh_dir, [args.ntk_mesh])[0]
    cfg = make_config(mesh_path, args, {})
    device = choose_device(args.device)
    vertices, faces = load_mesh(str(mesh_path), normalize=cfg.mesh.normalize)
    features, _, eigenvectors = build_vertex_features(
        vertices,
        faces,
        k=max(args.ntk_k, int(cfg.spectral.k)),
        normalize=cfg.spectral.normalize,
        device=device,
    )
    model = SIREN(
        in_features=3 + int(cfg.spectral.k),
        hidden_dim=int(cfg.model.hidden_dim),
        num_layers=int(cfg.model.num_layers),
        out_features=int(cfg.model.output_dim),
        omega_0=float(cfg.model.omega_0),
    ).to(device)

    ntk, indices = compute_ntk_subsampled(model, features, num_samples=args.ntk_samples, seed=args.seed)
    alignment = compute_alignment_matrix(ntk, eigenvectors, indices, k=args.ntk_k)
    score = diagonal_dominance_score(alignment)

    np.save(out_dir / "ntk_alignment.npy", alignment)
    save_json(
        out_dir / "ntk_alignment.json",
        {"mesh": mesh_path.stem, "samples": args.ntk_samples, "k": args.ntk_k, "diagonal_dominance": score},
    )
    plot_ntk_alignment(alignment, save_path=str(out_dir / "ntk_alignment.png"), show=False)
    print(f"NTK diagonal dominance: {score:.4f}")


def run_neural(
    mesh_path: Path,
    args: argparse.Namespace,
    variant: str,
    overrides: dict,
) -> dict:
    set_seed(args.seed)
    cfg = make_config(mesh_path, args, overrides)
    cfg.logging.output_dir = None
    cfg.logging.variant = variant
    cfg.visualization.save_figures = False
    device = choose_device(args.device)
    result = UVOptimizer(cfg, device).run()
    metrics = compute_metrics(result["uv"], result["vertices"], result["faces"])
    metrics["runtime"] = float(result["timing"]["total"])
    return {"result": result, "metrics": metrics}


def run_direct_optimization(
    mesh_path: Path,
    args: argparse.Namespace,
    overrides: dict,
) -> tuple[dict, float, np.ndarray, np.ndarray]:
    set_seed(args.seed)
    cfg = make_config(mesh_path, args, overrides)
    device = choose_device(args.device)
    vertices, faces = load_mesh(str(mesh_path), normalize=cfg.mesh.normalize)
    uv0 = tutte_initialization(vertices, faces)
    uv = torch.tensor(uv0, dtype=torch.float32, device=device, requires_grad=True)
    tri_data = precompute_triangle_data(vertices, faces, device)
    optimizer = torch.optim.Adam([uv], lr=float(cfg.optimization.lr))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(cfg.optimization.num_iterations),
        eta_min=float(cfg.optimization.lr_min),
    )

    t0 = time.time()
    for iteration in range(1, int(cfg.optimization.num_iterations) + 1):
        optimizer.zero_grad()
        alpha = compute_alpha(
            iteration,
            int(cfg.optimization.num_iterations),
            alpha_0=float(cfg.optimization.alpha_0),
            alpha_min=float(cfg.optimization.alpha_min),
            decay_rate=float(cfg.optimization.alpha_decay_rate),
        )
        loss, _ = total_loss(
            uv,
            tri_data,
            alpha,
            epsilon=float(cfg.optimization.epsilon),
            stable=bool(cfg.loss.stable),
            epsilon_j=float(cfg.loss.epsilon_j),
            reduction=str(cfg.loss.reduction),
        )
        loss.backward()
        optimizer.step()
        scheduler.step()

    runtime = time.time() - t0
    metrics = compute_metrics(uv.detach().cpu().numpy(), vertices, faces)
    metrics["runtime"] = runtime
    return metrics, runtime, vertices, faces


def make_config(mesh_path: Path, args: argparse.Namespace, overrides: dict):
    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    run_overrides = {
        "mesh": {"path": str(mesh_path), "require_disk": True},
    }
    num_iterations = 500 if args.quick else args.iterations
    if num_iterations is not None:
        run_overrides["optimization"] = {"num_iterations": int(num_iterations)}
    if args.early_stop:
        run_overrides.setdefault("optimization", {})
        run_overrides["optimization"]["early_stop"] = {"enabled": True}
    return OmegaConf.merge(cfg, OmegaConf.create(run_overrides), OmegaConf.create(overrides))


def resolve_meshes(mesh_dir: str, meshes: list[str]) -> list[Path]:
    root = Path(mesh_dir)
    resolved = []
    missing = []
    for mesh in meshes:
        path = Path(mesh)
        if not path.suffix:
            path = root / f"{mesh}.obj"
        if not path.exists():
            missing.append(str(path))
        else:
            resolved.append(path)
    if missing:
        raise FileNotFoundError(
            "Missing mesh files:\n  "
            + "\n  ".join(missing)
            + "\nRun `python scripts/download_meshes.py` or pass explicit mesh paths."
        )
    return resolved


def make_row(mesh_name: str, method: str, metrics: dict, result: dict) -> dict:
    vertices = result.get("vertices")
    faces = result.get("faces")
    return {
        "mesh": mesh_name,
        "method": method,
        "vertices": int(vertices.shape[0]) if vertices is not None else None,
        "faces": int(faces.shape[0]) if faces is not None else None,
        "E_SD": finite_float(metrics.get("E_SD")),
        "conformal": finite_float(metrics.get("conformal_distortion", metrics.get("conformal"))),
        "area_var": finite_float(metrics.get("area_distortion_var", metrics.get("area_var"))),
        "pct_flipped": finite_float(metrics.get("pct_flipped")),
        "min_det_J": finite_float(metrics.get("min_det_J")),
        "runtime": finite_float(metrics.get("runtime", result.get("timing", {}).get("total", 0.0))),
    }


def make_error_row(mesh_name: str, method: str, exc: Exception) -> dict:
    return {
        "mesh": mesh_name,
        "method": method,
        "error": str(exc),
    }


def write_all_tables(rows: list[dict], ablation_rows: list[dict], out_dir: Path) -> None:
    table_path = out_dir / "paper_tables.tex"
    with table_path.open("w", encoding="utf-8") as f:
        f.write("% Generated by scripts/run_manuscript_results.py\n\n")
        if rows:
            f.write(latex_metric_table(rows, "Compact benchmark", "tab:compact_results"))
            f.write("\n\n")
            f.write(latex_runtime_table(rows))
            f.write("\n\n")
        if ablation_rows:
            f.write(latex_ablation_table(ablation_rows))
            f.write("\n")
    print(f"Saved LaTeX tables: {table_path}")


def latex_metric_table(rows: list[dict], caption: str, label: str) -> str:
    methods = list(dict.fromkeys(row["method"] for row in rows if "error" not in row))
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption} (means over available meshes).}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "Method & $E_{SD}\\!\\downarrow$ & Conf.$\\downarrow$ & Area$\\downarrow$ & \\%Flip$\\downarrow$ \\\\",
        "\\midrule",
    ]
    for method in methods:
        agg = aggregate([row for row in rows if row["method"] == method])
        lines.append(
            f"{method} & {fmt_mean_std(agg, 'E_SD')} & {fmt_mean_std(agg, 'conformal')} & "
            f"{fmt_mean_std(agg, 'area_var')} & {fmt_mean_std(agg, 'pct_flipped', suffix=LATEX_PERCENT)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def latex_runtime_table(rows: list[dict]) -> str:
    methods = list(dict.fromkeys(row["method"] for row in rows if "error" not in row))
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Runtime comparison on available compact benchmark meshes.}",
        "\\label{tab:runtime_compact}",
        "\\begin{tabular}{@{}lccc@{}}",
        "\\toprule",
        "Method & min faces & max faces & Runtime (s) \\\\",
        "\\midrule",
    ]
    for method in methods:
        subset = [row for row in rows if row["method"] == method and is_finite(row.get("runtime"))]
        faces = [row["faces"] for row in subset if row.get("faces")]
        agg = aggregate(subset)
        min_faces = min(faces) if faces else "---"
        max_faces = max(faces) if faces else "---"
        lines.append(f"{method} & {min_faces} & {max_faces} & {fmt_mean_std(agg, 'runtime')} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def latex_ablation_table(rows: list[dict]) -> str:
    ordered = [ABLATIONS[key]["label"] for key in PAPER_ABLATION_KEYS]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Ablation study on available compact benchmark meshes.}",
        "\\label{tab:ablation_compact}",
        "\\begin{tabular}{@{}lccc@{}}",
        "\\toprule",
        "Variant & $E_{SD}\\!\\downarrow$ & \\%Flip$\\downarrow$ & $\\min(\\det J)\\!\\uparrow$ \\\\",
        "\\midrule",
    ]
    for label in ordered:
        subset = [row for row in rows if row["method"] == label]
        if not subset:
            continue
        if any("error" in row for row in subset):
            lines.append(f"{label} & failed & --- & --- \\\\")
            continue
        valid_rows = [row for row in subset if "error" not in row]
        if any(
            not (
                is_finite(row.get("E_SD"))
                and is_finite(row.get("pct_flipped"))
                and is_finite(row.get("min_det_J"))
            )
            for row in valid_rows
        ):
            lines.append(f"{label} & diverged & --- & --- \\\\")
            continue
        agg = aggregate(valid_rows)
        lines.append(
            f"{label} & {fmt_mean_std(agg, 'E_SD')} & "
            f"{fmt_mean_std(agg, 'pct_flipped', suffix=LATEX_PERCENT)} & {fmt_mean_std(agg, 'min_det_J')} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def aggregate(rows: list[dict]) -> dict:
    agg = {}
    for key in ("E_SD", "conformal", "area_var", "pct_flipped", "min_det_J", "runtime"):
        values = [row[key] for row in rows if is_finite(row.get(key))]
        if values:
            agg[key] = (float(np.mean(values)), float(np.std(values)))
    return agg


def fmt_mean_std(agg: dict, key: str, suffix: str = "") -> str:
    if key not in agg:
        return "---"
    mean, std = agg[key]
    if abs(mean) >= 1000:
        text = f"{mean:.2e} $\\pm$ {std:.1e}"
    else:
        text = f"{mean:.2f} $\\pm$ {std:.2f}"
    return text + suffix


def write_missing_report(out_dir: Path) -> None:
    report = out_dir / "missing_results.md"
    report.write_text(
        "\n".join(
            [
                "# Missing manuscript results",
                "",
                "Implemented reproducibly: Ours, LSCM, ARAP, SLIM, ablations, and NTK alignment.",
                "",
                "Not implemented here:",
                "- Blender ABF++: requires driving Blender as an external application.",
                "- NJF zero-shot: requires a separate Neural Jacobian Fields implementation.",
                "- Xatlas distortion metrics: the atlas duplicates seam vertices, so metrics are not directly comparable without a seam-split remapping adapter.",
                "- Full SHREC/Thingi10K tables: require curated pre-cut disk-chart datasets under `data/meshes` or explicit paths.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved missing-results report: {report}")


def load_rows(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in data:
        fixed = copy.deepcopy(row)
        if fixed.get("method") == "Modified":
            fixed["method"] = "Ours"
        if fixed.get("method") in LEGACY_METHODS:
            continue
        fixed["conformal"] = fixed.get("conformal", fixed.get("conformal_distortion"))
        fixed["area_var"] = fixed.get("area_var", fixed.get("area_distortion_var"))
        rows.append(fixed)
    return rows


def save_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved: {path}")


def finite_float(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    if math.isfinite(value):
        return value
    return None


def is_finite(value) -> bool:
    return value is not None and math.isfinite(float(value))


def choose_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()

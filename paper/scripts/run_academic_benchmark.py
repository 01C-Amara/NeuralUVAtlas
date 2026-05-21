"""Run a compact paper-style benchmark and render a branded summary figure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import compute_metrics, run_all_baselines
from src.optimize import UVOptimizer


MESHES = ("hand", "bob", "camel")
BRAND = {
    "black": "#0e0e0e",
    "white": "#fffcef",
    "gold": "#d7d99f",
    "purple": "#800193",
    "blue": "#02409e",
    "grid": "#3c3c3c",
}


def main():
    output_dir = ROOT / "experiments" / "academic_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for mesh_name in MESHES:
        mesh_path = ROOT / "data" / "meshes" / f"{mesh_name}.obj"
        results.extend(run_mesh(mesh_name, mesh_path))

    json_path = output_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    plot_path = output_dir / "neural_uv_benchmark_summary.png"
    pdf_path = output_dir / "neural_uv_benchmark_summary.pdf"
    plot_results(results, plot_path, pdf_path)
    print(f"Saved results: {json_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved PDF: {pdf_path}")


def run_mesh(mesh_name: str, mesh_path: Path) -> list[dict]:
    strict_cfg = make_config(
        mesh_path,
        warmup={"target": "spectral", "mode": "additive", "weight": 1.0, "fit_output_layer": False},
        loss={"reduction": "sum"},
        optimization={"num_iterations": 500, "warmup_iterations": 200, "reject_flips": False},
    )
    modified_cfg = make_config(
        mesh_path,
        warmup={
            "target": "tutte",
            "mode": "pretrain",
            "weight": 1.0,
            "fit_output_layer": False,
            "residual_target": True,
        },
        loss={"reduction": "area_mean"},
        optimization={
            "num_iterations": 500,
            "warmup_iterations": 50,
            "reject_flips": True,
            "max_grad_norm": 1.0,
        },
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed, (label, cfg) in enumerate((("Paper-literal", strict_cfg), ("Modified", modified_cfg)), start=17):
        print(f"\n=== {mesh_name}: {label} ===")
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        result = UVOptimizer(cfg, device).run()
        metrics = compute_metrics(result["uv"], result["vertices"], result["faces"])
        rows.append(row(mesh_name, label, metrics, result))

    print(f"\n=== {mesh_name}: baselines ===")
    baselines = run_all_baselines(result["vertices"], result["faces"])
    for label in ("LSCM", "ARAP", "SLIM"):
        if label in baselines and "E_SD" in baselines[label]:
            rows.append(row(mesh_name, label, baselines[label], result))
    return rows


def make_config(mesh_path: Path, warmup: dict, loss: dict, optimization: dict):
    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    override = OmegaConf.create(
        {
            "mesh": {"path": str(mesh_path), "require_disk": True},
            "warmup": warmup,
            "loss": loss,
            "optimization": optimization,
            "logging": {"output_dir": None},
            "visualization": {"save_figures": False},
        }
    )
    return OmegaConf.merge(cfg, override)


def row(mesh_name: str, method: str, metrics: dict, result: dict) -> dict:
    return {
        "mesh": mesh_name,
        "method": method,
        "vertices": int(result["vertices"].shape[0]),
        "faces": int(result["faces"].shape[0]),
        "E_SD": float(metrics["E_SD"]),
        "conformal": float(metrics["conformal_distortion"]),
        "area_var": float(metrics["area_distortion_var"]),
        "pct_flipped": float(metrics["pct_flipped"]),
        "min_det_J": float(metrics["min_det_J"]),
        "runtime": float(metrics.get("runtime", result.get("timing", {}).get("total", 0.0))),
    }


def plot_results(results: list[dict], png_path: Path, pdf_path: Path):
    paper_bg = "#ffffff"
    methods = ["Paper-literal", "Modified", "ARAP", "SLIM", "LSCM"]
    colors = {
        "Paper-literal": BRAND["purple"],
        "Modified": BRAND["gold"],
        "ARAP": BRAND["blue"],
        "SLIM": "#7b8491",
        "LSCM": "#686868",
    }
    meshes = list(dict.fromkeys(row["mesh"] for row in results))
    x = np.arange(len(meshes))
    width = 0.14

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"],
            "font.size": 9,
            "axes.titleweight": "semibold",
            "axes.labelcolor": BRAND["black"],
            "xtick.color": BRAND["black"],
            "ytick.color": BRAND["black"],
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.6), dpi=220)
    fig.patch.set_facecolor(paper_bg)
    for ax in axes:
        ax.set_facecolor(paper_bg)
        ax.grid(False)
        ax.grid(False, axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#363636")
        ax.spines["bottom"].set_color("#363636")
        ax.tick_params(labelsize=9, length=3, width=0.8)

    for method_idx, method in enumerate(methods):
        offset = (method_idx - (len(methods) - 1) / 2) * width
        values = values_for(results, meshes, method)
        bar_kwargs = {"width": width, "color": colors[method], "edgecolor": BRAND["black"], "linewidth": 0.35}
        axes[0].bar(x + offset, finite_values(values, "E_SD"), label=method, **bar_kwargs)
        axes[1].bar(x + offset, finite_values(values, "pct_flipped"), **bar_kwargs)
        axes[2].bar(x + offset, finite_values(values, "runtime"), **bar_kwargs)

    axes[0].set_yscale("log")
    axes[0].set_title("Distortion", loc="left", fontsize=11, color=BRAND["black"])
    axes[1].set_title("Foldovers", loc="left", fontsize=11, color=BRAND["black"])
    axes[2].set_title("Runtime", loc="left", fontsize=11, color=BRAND["black"])
    axes[0].set_ylabel("Symmetric Dirichlet, area mean (log)")
    axes[1].set_ylabel("Flipped triangles (%)")
    axes[2].set_ylabel("Wall time (s)")
    axes[1].set_ylim(0, max(55, axes[1].get_ylim()[1]))

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([m.title() for m in meshes])

    annotate_modified(axes, results, meshes)
    fig.text(0.055, 0.945, "Neural UV benchmark", color=BRAND["black"], fontsize=16, fontweight="bold")
    fig.text(
        0.055,
        0.897,
        "Strict spectral warm-up compared with a Tutte-initialized residual solver on valid pre-cut disk charts; lower is better.",
        color="#353535",
        fontsize=9.5,
    )
    fig.text(
        0.055,
        0.055,
        "Metrics are computed on bundled OBJ meshes. Seam placement is intentionally outside this implementation pass.",
        color="#555555",
        fontsize=8,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.825), ncols=5, frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(BRAND["black"])

    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.19, top=0.735, wspace=0.42)
    fig.savefig(png_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    fig.savefig(pdf_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def values_for(results: list[dict], meshes: list[str], method: str) -> list[dict | None]:
    return [next((row for row in results if row["mesh"] == mesh and row["method"] == method), None) for mesh in meshes]


def finite_values(values: list[dict | None], key: str) -> list[float]:
    return [float(row[key]) if row is not None and np.isfinite(float(row[key])) else np.nan for row in values]


def annotate_modified(axes, results: list[dict], meshes: list[str]):
    modified = values_for(results, meshes, "Modified")
    for ax_idx, key in enumerate(("E_SD", "pct_flipped", "runtime")):
        for mesh_idx, row in enumerate(modified):
            if row is None:
                continue
            value = row[key]
            label = "0%" if key == "pct_flipped" and value == 0 else f"{value:.1f}"
            y = value * (1.18 if key != "pct_flipped" else 1.0) + (0.9 if key == "pct_flipped" else 0)
            axes[ax_idx].text(mesh_idx - 0.02, y, label, color="#6f710f", fontsize=8, ha="center", fontweight="semibold")


if __name__ == "__main__":
    main()

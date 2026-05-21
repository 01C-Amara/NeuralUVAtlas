#!/usr/bin/env python3
"""Compact runtime-quality Pareto sweep for the paper neural solver."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluate import compute_metrics  # noqa: E402
from src.optimize import UVOptimizer  # noqa: E402


def run_one(mesh_name: str, budget: int, seed: int, out_dir: Path, device: torch.device) -> dict:
    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    overrides = OmegaConf.create(
        {
            "mesh": {"path": str(ROOT / "data" / "meshes" / f"{mesh_name}.obj"), "require_disk": True},
            "optimization": {"num_iterations": int(budget), "warmup_iterations": min(200, max(0, int(budget) // 2))},
            "logging": {"output_dir": None, "log_interval": max(50, int(budget) // 5)},
            "visualization": {"save_figures": False},
        }
    )
    cfg = OmegaConf.merge(cfg, overrides)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    result = UVOptimizer(cfg, device).run()
    metrics = compute_metrics(result["uv"], result["vertices"], result["faces"])
    row = {
        "mesh": mesh_name,
        "budget": int(budget),
        "warmup_iterations": int(cfg.optimization.warmup_iterations),
        "seed": int(seed),
        "runtime_total": float(result["timing"]["total"]),
        "runtime_optimization": float(result["timing"]["optimization"]),
        "runtime_spectral": float(result["timing"]["spectral"]),
        "stop_reason": result.get("stop_reason", "max_iterations"),
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{mesh_name}_i{budget}_seed{seed}.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return row


def summarize(rows: list[dict]) -> dict:
    by_budget = {}
    for row in rows:
        by_budget.setdefault(row["budget"], []).append(row)
    summary_rows = []
    for budget in sorted(by_budget):
        rs = by_budget[budget]
        valid = [r for r in rs if r["metrics"]["num_flipped"] == 0 and r["metrics"]["min_det_J"] > 0]
        summary_rows.append(
            {
                "budget": budget,
                "warmup_iterations": int(np.median([r["warmup_iterations"] for r in rs])),
                "valid": len(valid),
                "tried": len(rs),
                "mean_E_SD": float(np.mean([r["metrics"]["E_SD"] for r in rs])),
                "median_E_SD": float(np.median([r["metrics"]["E_SD"] for r in rs])),
                "mean_min_det_J": float(np.mean([r["metrics"]["min_det_J"] for r in rs])),
                "mean_pct_flipped": float(np.mean([r["metrics"]["pct_flipped"] for r in rs])),
                "mean_total_time": float(np.mean([r["runtime_total"] for r in rs])),
                "median_total_time": float(np.median([r["runtime_total"] for r in rs])),
                "mean_optimization_time": float(np.mean([r["runtime_optimization"] for r in rs])),
            }
        )
    return {"rows": rows, "summary": summary_rows}


def write_markdown(summary: dict, out_path: Path) -> None:
    lines = [
        "# Compact Runtime Pareto Sweep",
        "",
        "Same compact charts (Hand, Bob, Camel), same neural solver, same spectral features and determinant-aware rejection. Only the fixed optimization budget is varied; warm-up is capped at 200 iterations and shortened for budgets below 400.",
        "",
        "| Iterations | Warm-up | Valid | Median E_SD | Mean min det | Mean flips | Median time |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["summary"]:
        lines.append(
            f"| {r['budget']} | {r['warmup_iterations']} | {r['valid']}/{r['tried']} | "
            f"{r['median_E_SD']:.2f} | {r['mean_min_det_J']:.3f} | {r['mean_pct_flipped']:.2f}% | {r['median_total_time']:.2f}s |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", nargs="+", default=["hand", "bob", "camel"])
    ap.add_argument("--budgets", nargs="+", type=int, default=[250, 500, 750, 1000, 1500, 2500, 5000])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default="experiments/critique_response/compact_runtime_pareto")
    args = ap.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir)
    rows = []
    for budget in args.budgets:
        for mesh in args.meshes:
            print(f"\n=== Pareto {mesh} budget={budget} ===", flush=True)
            rows.append(run_one(mesh, budget, args.seed, out_dir, device))
            partial = summarize(rows)
            (out_dir / "summary.json").write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
            write_markdown(partial, out_dir / "summary.md")
    final = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    write_markdown(final, out_dir / "summary.md")
    print((out_dir / "summary.md").read_text(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

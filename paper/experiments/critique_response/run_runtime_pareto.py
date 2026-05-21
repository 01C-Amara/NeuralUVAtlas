#!/usr/bin/env python3
"""Runtime-quality Pareto sweep for arbitrary chart meshes."""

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


def mesh_label(path: Path) -> str:
    return path.stem.replace(".obj", "")


def run_one(mesh_path: Path, budget: int, warmup: int, seed: int, out_dir: Path, device: torch.device) -> dict:
    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    overrides = OmegaConf.create(
        {
            "mesh": {"path": str(mesh_path), "require_disk": True},
            "optimization": {"num_iterations": int(budget), "warmup_iterations": int(warmup)},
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
        "mesh": mesh_label(mesh_path),
        "path": str(mesh_path),
        "budget": int(budget),
        "warmup_iterations": int(warmup),
        "seed": int(seed),
        "runtime_total": float(result["timing"]["total"]),
        "runtime_optimization": float(result["timing"]["optimization"]),
        "runtime_spectral": float(result["timing"]["spectral"]),
        "stop_reason": result.get("stop_reason", "max_iterations"),
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{mesh_label(mesh_path)}_i{budget}_w{warmup}_seed{seed}.json").write_text(
        json.dumps(row, indent=2) + "\n",
        encoding="utf-8",
    )
    return row


def summarize(rows: list[dict]) -> dict:
    by_budget: dict[int, list[dict]] = {}
    for row in rows:
        by_budget.setdefault(int(row["budget"]), []).append(row)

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


def write_markdown(summary: dict, out_path: Path, title: str, note: str) -> None:
    lines = [
        f"# {title}",
        "",
        note,
        "",
        "| Iterations | Warm-up | Valid | Median E_SD | Mean min det | Mean flips | Median time |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["summary"]:
        lines.append(
            f"| {r['budget']} | {r['warmup_iterations']} | {r['valid']}/{r['tried']} | "
            f"{r['median_E_SD']:.2f} | {r['mean_min_det_J']:.3f} | "
            f"{r['mean_pct_flipped']:.2f}% | {r['median_total_time']:.2f}s |"
        )
    lines.extend(["", "## Per-run rows", ""])
    for row in summary["rows"]:
        m = row["metrics"]
        lines.append(
            f"- `{row['mesh']}` i={row['budget']} w={row['warmup_iterations']}: "
            f"E_SD={m['E_SD']:.4g}, flip={m['pct_flipped']:.4f}%, "
            f"min_det={m['min_det_J']:.4g}, time={row['runtime_total']:.2f}s"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-paths", nargs="+", required=True)
    ap.add_argument("--budgets", nargs="+", type=int, default=[500, 1000, 5000])
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--title", default="Runtime Pareto Sweep")
    ap.add_argument("--note", default="Same solver; only the fixed optimization budget changes.")
    args = ap.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir)
    rows: list[dict] = []
    for budget in args.budgets:
        warmup = min(int(args.warmup), int(budget))
        for raw_path in args.mesh_paths:
            mesh_path = Path(raw_path)
            if not mesh_path.is_absolute():
                mesh_path = ROOT / mesh_path
            print(f"\n=== Pareto {mesh_path.stem} budget={budget} warmup={warmup} ===", flush=True)
            rows.append(run_one(mesh_path, budget, warmup, args.seed, out_dir, device))
            partial = summarize(rows)
            (out_dir / "summary.json").write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
            write_markdown(partial, out_dir / "summary.md", args.title, args.note)

    final = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    write_markdown(final, out_dir / "summary.md", args.title, args.note)
    print((out_dir / "summary.md").read_text(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

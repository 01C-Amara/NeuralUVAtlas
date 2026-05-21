#!/usr/bin/env python3
"""Run k=0 vs k=16 spectral-feature ablations on Thingi xatlas-cut charts."""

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


def load_chart_set(results_path: Path, limit: int | None = None) -> list[dict]:
    rows = json.loads(results_path.read_text())
    ours = [r for r in rows if r.get("method") == "Ours"]
    seen = set()
    charts = []
    for r in ours:
        mesh = r["mesh"]
        if mesh in seen:
            continue
        seen.add(mesh)
        path = ROOT / "data" / "thingi10k_xatlas_cut_stratified_paper" / f"{mesh}.obj"
        if not path.exists():
            raise FileNotFoundError(path)
        charts.append({"mesh": mesh, "path": str(path), "faces": int(r.get("faces", 0)), "vertices": int(r.get("vertices", 0))})
    charts.sort(key=lambda r: (r["faces"], r["mesh"]))
    if limit is not None:
        charts = charts[:limit]
    return charts


def result_path(out_dir: Path, mesh: str, k: int, budget: int, seed: int) -> Path:
    return out_dir / f"{mesh}_k{k}_i{budget}_seed{seed}.json"


def run_one(chart: dict, k: int, args: argparse.Namespace, device: torch.device) -> dict:
    out_path = result_path(Path(args.out_dir), chart["mesh"], k, args.budget, args.seed)
    if args.resume and out_path.exists():
        return json.loads(out_path.read_text())

    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    overrides = OmegaConf.create(
        {
            "mesh": {"path": chart["path"], "require_disk": True},
            "spectral": {"k": int(k)},
            "optimization": {
                "num_iterations": int(args.budget),
                "warmup_iterations": int(min(args.warmup, args.budget)),
            },
            "logging": {"output_dir": None, "log_interval": max(50, int(args.budget) // 5)},
            "visualization": {"save_figures": False},
        }
    )
    cfg = OmegaConf.merge(cfg, overrides)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    row = {
        "mesh": chart["mesh"],
        "path": chart["path"],
        "faces": chart["faces"],
        "vertices": chart["vertices"],
        "spectral_k": int(k),
        "budget": int(args.budget),
        "warmup_iterations": int(min(args.warmup, args.budget)),
        "seed": int(args.seed),
    }
    try:
        result = UVOptimizer(cfg, device).run()
        metrics = compute_metrics(result["uv"], result["vertices"], result["faces"])
        row.update(
            {
                "ok": True,
                "runtime_total": float(result["timing"]["total"]),
                "runtime_optimization": float(result["timing"]["optimization"]),
                "runtime_spectral": float(result["timing"]["spectral"]),
                "stop_reason": result.get("stop_reason", "max_iterations"),
                "metrics": metrics,
            }
        )
    except Exception as exc:
        row.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "metrics": None})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return row


def summarize(rows: list[dict]) -> dict:
    summary = []
    for k in sorted({r["spectral_k"] for r in rows}):
        rs = [r for r in rows if r["spectral_k"] == k]
        oks = [r for r in rs if r.get("ok") and r.get("metrics")]
        finite = [r for r in oks if np.isfinite(r["metrics"].get("E_SD", np.nan))]
        valid = [r for r in finite if r["metrics"]["num_flipped"] == 0 and r["metrics"]["min_det_J"] > 0]
        summary.append(
            {
                "spectral_k": k,
                "tried": len(rs),
                "ok": len(oks),
                "finite": len(finite),
                "valid": len(valid),
                "median_E_SD": float(np.median([r["metrics"]["E_SD"] for r in finite])) if finite else None,
                "median_min_det_J": float(np.median([r["metrics"]["min_det_J"] for r in finite])) if finite else None,
                "mean_pct_flipped": float(np.mean([r["metrics"]["pct_flipped"] for r in finite])) if finite else None,
                "median_total_time": float(np.median([r["runtime_total"] for r in finite])) if finite else None,
                "mean_total_time": float(np.mean([r["runtime_total"] for r in finite])) if finite else None,
            }
        )
    paired = []
    by_mesh = {}
    for r in rows:
        by_mesh.setdefault(r["mesh"], {})[r["spectral_k"]] = r
    for mesh, d in sorted(by_mesh.items()):
        if 0 not in d or 16 not in d:
            continue
        r0, r16 = d[0], d[16]
        if not (r0.get("ok") and r16.get("ok") and r0.get("metrics") and r16.get("metrics")):
            continue
        paired.append(
            {
                "mesh": mesh,
                "faces": r16["faces"],
                "valid_k0": r0["metrics"]["num_flipped"] == 0 and r0["metrics"]["min_det_J"] > 0,
                "valid_k16": r16["metrics"]["num_flipped"] == 0 and r16["metrics"]["min_det_J"] > 0,
                "delta_E_SD_k16_minus_k0": float(r16["metrics"]["E_SD"] - r0["metrics"]["E_SD"]),
                "delta_min_det_k16_minus_k0": float(r16["metrics"]["min_det_J"] - r0["metrics"]["min_det_J"]),
            }
        )
    return {"summary": summary, "paired": paired, "rows": rows}


def write_markdown(summary: dict, out_dir: Path, title: str) -> None:
    lines = [
        f"# {title}",
        "",
        "Same chart set, seed, warm-up, optimizer, and budget; only `spectral.k` changes.",
        "",
        "| k | Tried | OK | Finite | Valid | Median E_SD | Median min det | Mean flips | Median time |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["summary"]:
        lines.append(
            f"| {r['spectral_k']} | {r['tried']} | {r['ok']} | {r['finite']} | {r['valid']} | "
            f"{r['median_E_SD'] if r['median_E_SD'] is not None else '---'} | "
            f"{r['median_min_det_J'] if r['median_min_det_J'] is not None else '---'} | "
            f"{(str(round(r['mean_pct_flipped'], 4)) + '%') if r['mean_pct_flipped'] is not None else '---'} | "
            f"{(str(round(r['median_total_time'], 2)) + 's') if r['median_total_time'] is not None else '---'} |"
        )
    if summary["paired"]:
        better_e = sum(1 for r in summary["paired"] if r["delta_E_SD_k16_minus_k0"] < 0)
        better_det = sum(1 for r in summary["paired"] if r["delta_min_det_k16_minus_k0"] > 0)
        lines.extend(
            [
                "",
                "## Paired deltas",
                "",
                f"Paired meshes completed: {len(summary['paired'])}.",
                f"k=16 lower E_SD than k=0 on {better_e}/{len(summary['paired'])} paired meshes.",
                f"k=16 higher min det than k=0 on {better_det}/{len(summary['paired'])} paired meshes.",
                "",
                "| Mesh | Faces | k=0 valid | k=16 valid | Delta E_SD | Delta min det |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in summary["paired"]:
            lines.append(
                f"| `{r['mesh']}` | {r['faces']} | {int(r['valid_k0'])} | {int(r['valid_k16'])} | "
                f"{r['delta_E_SD_k16_minus_k0']:.4g} | {r['delta_min_det_k16_minus_k0']:.4g} |"
            )
    out_dir.joinpath("summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-results", default="experiments/thingi10k_xatlas_cut_stratified_paper_benchmark/benchmark_results.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k-values", nargs="+", type=int, default=[0, 16])
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    charts = load_chart_set(ROOT / args.source_results, args.limit)
    out_dir.joinpath("chart_set.json").write_text(json.dumps(charts, indent=2) + "\n", encoding="utf-8")

    rows = []
    for chart in charts:
        for k in args.k_values:
            print(f"\n=== Spectral ablation {chart['mesh']} faces={chart['faces']} k={k} ===", flush=True)
            rows.append(run_one(chart, k, args, device))
            partial = summarize(rows)
            out_dir.joinpath("summary.json").write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")
            write_markdown(partial, out_dir, "Thingi Stratified Spectral Ablation")
    final = summarize(rows)
    out_dir.joinpath("summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    write_markdown(final, out_dir, "Thingi Stratified Spectral Ablation")
    print(out_dir.joinpath("summary.md").read_text(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

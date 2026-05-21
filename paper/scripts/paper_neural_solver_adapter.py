#!/usr/bin/env python3
"""Command-line adapter for the paper neural UV solver.

This script is intentionally small: production code can call it with
``--input mesh.obj --output solved.obj`` and then validate the resulting OBJ
without importing PyTorch into the Rust binary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from omegaconf import OmegaConf

from src.evaluate import compute_metrics
from src.mesh_utils import save_uv_to_obj
from src.optimize import UVOptimizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solve a chart with the NeuralUV paper method.")
    parser.add_argument("--input", required=True, help="Input OBJ mesh path.")
    parser.add_argument("--output", required=True, help="Output OBJ path with UV coordinates.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--spectral-k", type=int, default=None)
    parser.add_argument("--omega0", type=float, default=None)
    parser.add_argument("--allow-nondisk", action="store_true")
    parser.add_argument("--report", default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = OmegaConf.load(args.config)

    overrides: dict = {
        "mesh": {
            "path": str(Path(args.input)),
            "require_disk": not args.allow_nondisk,
        },
        "logging": {"output_dir": None},
        "visualization": {"save_figures": False},
    }
    if args.iterations is not None:
        overrides.setdefault("optimization", {})["num_iterations"] = args.iterations
    if args.spectral_k is not None:
        overrides.setdefault("spectral", {})["k"] = args.spectral_k
    if args.omega0 is not None:
        overrides.setdefault("model", {})["omega_0"] = args.omega0

    cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    result = UVOptimizer(cfg, device).run()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_uv_to_obj(str(output), result["vertices"], result["faces"], result["uv"])

    metrics = compute_metrics(result["uv"], result["vertices"], result["faces"])
    report = {
        "solver": "paper-neural",
        "input": str(Path(args.input)),
        "output": str(output),
        "device": str(device),
        "metrics": metrics,
        "timing": result.get("timing", {}),
    }
    text = json.dumps(report, indent=2)
    if args.report:
        Path(args.report).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

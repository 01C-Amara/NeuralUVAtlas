#!/usr/bin/env python3
"""Small fixed-chart Nuvo-style feasibility probe.

This is not an official Nuvo benchmark. The local Nuvo repo is an unofficial
whole-surface atlas implementation that subdivides meshes and exports a
seam-split atlas. For a chart-level sanity check, this adapter keeps the input
triangles fixed, trains the Nuvo architecture/loss with one chart, exports
per-vertex UVs on the original mesh, and evaluates with the paper metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import trimesh
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
NUVO_ROOT = ROOT.parent / "external_baselines" / "Nuvo_unofficial"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NUVO_ROOT))

from src.evaluate import compute_metrics  # noqa: E402
from src.mesh_utils import save_uv_to_obj  # noqa: E402
from loss import compute_loss  # noqa: E402
from network import Nuvo  # noqa: E402
from utils import normalize_mesh, sample_points_on_mesh, sample_uv_points, set_all_seeds  # noqa: E402


def make_conf(args: argparse.Namespace) -> OmegaConf:
    return OmegaConf.create(
        {
            "model": {
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "num_charts": args.num_charts,
                "c_pe_degree": args.c_pe_degree,
                "t_pe_degree": args.t_pe_degree,
                "s_pe_degree": args.s_pe_degree,
            },
            "train": {
                "G_num": args.samples,
                "seed": args.seed,
            },
            "loss": {
                "three_two_three": args.w_three_two_three,
                "two_three_two": args.w_two_three_two,
                "entropy": args.w_entropy,
                "surface": args.w_surface,
                "cluster": args.w_cluster,
                "conformal": args.w_conformal,
                "stretch": args.w_stretch,
            },
        }
    )


def train_one(mesh_path: Path, args: argparse.Namespace, out_dir: Path) -> dict:
    set_all_seeds(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    conf = make_conf(args)

    mesh_raw = trimesh.load_mesh(mesh_path, process=False)
    if not isinstance(mesh_raw, trimesh.Trimesh):
        mesh_raw = trimesh.util.concatenate(tuple(mesh_raw.geometry.values()))
    vertices_raw = np.asarray(mesh_raw.vertices, dtype=np.float64)
    faces = np.asarray(mesh_raw.faces, dtype=np.int64)

    mesh_train = trimesh.Trimesh(vertices=vertices_raw.copy(), faces=faces.copy(), process=False)
    mesh_train = normalize_mesh(mesh_train)
    vertices_train = np.asarray(mesh_train.vertices, dtype=np.float32)

    model = Nuvo(**conf.model).to(device)
    sigma = nn.Parameter(torch.tensor(1.0, device=device))
    texture_map_res = int(256 * ((2 / conf.model.num_charts) ** 0.5))
    normal_maps = nn.Parameter(torch.zeros(conf.model.num_charts, texture_map_res, texture_map_res, 3, device=device))

    optimizer = torch.optim.Adam(
        list(model.parameters()) + [sigma, normal_maps],
        lr=args.lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.iters))

    t0 = time.time()
    history = []
    for i in range(args.iters):
        optimizer.zero_grad(set_to_none=True)
        points, normals = sample_points_on_mesh(mesh_train, args.samples)
        uvs = sample_uv_points(args.samples)
        points_t = torch.tensor(points, dtype=torch.float32, device=device)
        normals_t = torch.tensor(normals, dtype=torch.float32, device=device)
        uvs_t = torch.tensor(uvs, dtype=torch.float32, device=device)
        loss_dict = compute_loss(conf, points_t, normals_t, uvs_t, model, sigma, normal_maps)
        loss = loss_dict["loss_combined"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [sigma, normal_maps], args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        if (i + 1) % args.log_every == 0 or i == 0 or i + 1 == args.iters:
            history.append({k: float(v.detach().cpu()) for k, v in loss_dict.items()})
            print(f"{mesh_path.stem} iter {i+1}/{args.iters}: loss={float(loss.detach().cpu()):.6f}", flush=True)

    with torch.no_grad():
        v_t = torch.tensor(vertices_train, dtype=torch.float32, device=device)
        if args.num_charts == 1:
            chart_idx = torch.zeros(v_t.shape[0], dtype=torch.long, device=device)
        else:
            chart_idx = model.chart_assignment_mlp(v_t).argmax(dim=1)
        uv = model.texture_coordinate_mlp(v_t, chart_idx).detach().cpu().numpy()
        if args.tile_charts and args.num_charts > 1:
            ci = chart_idx.detach().cpu().numpy()
            uv[:, 0] = (uv[:, 0] + ci) / args.num_charts

    metrics = compute_metrics(uv, vertices_raw, faces)
    runtime = time.time() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    out_obj = out_dir / f"{mesh_path.stem}_nuvo_fixed_chart.obj"
    save_uv_to_obj(str(out_obj), vertices_raw, faces, uv)

    report = {
        "baseline": "nuvo-style-fixed-chart-adapter",
        "official_nuvo": False,
        "input": str(mesh_path),
        "output_obj": str(out_obj),
        "device": str(device),
        "iters": args.iters,
        "samples": args.samples,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_charts": args.num_charts,
        "runtime": runtime,
        "metrics": metrics,
        "history_tail": history[-5:],
        "note": "Unofficial Nuvo-style adapter: fixed input triangles, no subdivision, per-vertex UV metrics.",
    }
    (out_dir / f"{mesh_path.stem}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mesh": mesh_path.stem, "runtime": runtime, **metrics}, indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meshes", nargs="+", default=["data/meshes/hand.obj", "data/meshes/bob.obj", "data/meshes/camel.obj"])
    parser.add_argument("--out-dir", default="experiments/critique_response/nuvo_fixed_chart_probe")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-charts", type=int, default=1)
    parser.add_argument("--tile-charts", action="store_true")
    parser.add_argument("--c-pe-degree", type=int, default=1)
    parser.add_argument("--t-pe-degree", type=int, default=4)
    parser.add_argument("--s-pe-degree", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--w-three-two-three", type=float, default=1.0)
    parser.add_argument("--w-two-three-two", type=float, default=1.0)
    parser.add_argument("--w-entropy", type=float, default=0.04)
    parser.add_argument("--w-surface", type=float, default=10.0)
    parser.add_argument("--w-cluster", type=float, default=0.5)
    parser.add_argument("--w-conformal", type=float, default=0.4)
    parser.add_argument("--w-stretch", type=float, default=0.1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    reports = []
    for mesh in args.meshes:
        reports.append(train_one((ROOT / mesh) if not Path(mesh).is_absolute() else Path(mesh), args, out_dir))
    summary = {
        "reports": reports,
        "mean_E_SD": float(np.mean([r["metrics"]["E_SD"] for r in reports])),
        "zero_flip": int(sum(r["metrics"]["num_flipped"] == 0 for r in reports)),
        "num_meshes": len(reports),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

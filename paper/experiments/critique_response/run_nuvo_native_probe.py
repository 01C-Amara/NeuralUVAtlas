#!/usr/bin/env python3
"""Native-ish Nuvo atlas feasibility probe.

This script exercises the local Nuvo implementation closer to its intended use
than the fixed-chart probe: it trains a multi-chart surface/texture network,
assigns each vertex to its most likely chart, creates a seam-split atlas by
duplicating vertices per chart, and evaluates the exported atlas with the
paper's UV metrics.

It is still not an official Nuvo benchmark. The available repository is an
unofficial implementation, and its seam export duplicates faces when a triangle
spans multiple learned charts. We therefore report the exported/original face
ratio explicitly and keep these results as feasibility evidence unless a proper
official adapter is added.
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
            "train": {"G_num": args.samples, "seed": args.seed},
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


def load_as_trimesh(mesh_path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(mesh_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected a triangle mesh at {mesh_path}, got {type(mesh)}")
    return mesh


def build_seam_split_arrays(mesh: trimesh.Trimesh, model: Nuvo, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices_t = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    num_charts = int(model.num_charts)

    with torch.no_grad():
        chart_indices = model.chart_assignment_mlp(vertices_t).argmax(dim=1).detach().cpu().numpy()

    vertex_chart_to_index: dict[tuple[int, int], int] = {}
    new_vertices: list[np.ndarray] = []
    new_uvs: list[np.ndarray] = []
    new_faces: list[list[int]] = []
    new_face_charts: list[int] = []

    for face in faces:
        unique_charts = np.unique(chart_indices[face])
        for chart_int in unique_charts:
            face_indices = []
            for vi in face:
                key = (int(vi), int(chart_int))
                if key not in vertex_chart_to_index:
                    with torch.no_grad():
                        uv = (
                            model.texture_coordinate_mlp(vertices_t[int(vi)].unsqueeze(0), int(chart_int))
                            .detach()
                            .cpu()
                            .numpy()[0]
                        )
                    uv = uv.astype(np.float64, copy=True)
                    uv[0] = (uv[0] + int(chart_int)) / num_charts
                    vertex_chart_to_index[key] = len(new_vertices)
                    new_vertices.append(np.asarray(mesh.vertices[int(vi)], dtype=np.float64))
                    new_uvs.append(uv)
                face_indices.append(vertex_chart_to_index[key])
            new_faces.append(face_indices)
            new_face_charts.append(int(chart_int))

    return (
        np.asarray(new_vertices, dtype=np.float64),
        np.asarray(new_faces, dtype=np.int64),
        np.asarray(new_uvs, dtype=np.float64),
        np.asarray(new_face_charts, dtype=np.int64),
        chart_indices,
    )


def canonicalize_chart_orientation(
    uv: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    face_charts: np.ndarray,
    num_charts: int,
) -> tuple[np.ndarray, dict, list[int]]:
    """Reflect each chart's V coordinate if that reduces determinant flips.

    Nuvo's learned charts have no absolute orientation convention. A whole chart
    can be mirrored without changing its reconstruction objective, so we test the
    two orientation choices per chart before counting local foldovers.
    """
    best_uv = uv.copy()
    best_metrics = compute_metrics(best_uv, vertices, faces)
    best_flips: list[int] = []

    for mask in range(1 << num_charts):
        candidate = uv.copy()
        flips: list[int] = []
        for chart in range(num_charts):
            if mask & (1 << chart):
                used_vertices = np.unique(faces[face_charts == chart].reshape(-1))
                candidate[used_vertices, 1] = 1.0 - candidate[used_vertices, 1]
                flips.append(chart)
        metrics = compute_metrics(candidate, vertices, faces)
        current_key = (metrics["num_flipped"], -metrics["min_det_J"], metrics["E_SD"])
        best_key = (best_metrics["num_flipped"], -best_metrics["min_det_J"], best_metrics["E_SD"])
        if current_key < best_key:
            best_uv = candidate
            best_metrics = metrics
            best_flips = flips
    return best_uv, best_metrics, best_flips


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Nuvo native-ish seam-split probe\n")
        for v in vertices:
            handle.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
        for u in uv:
            handle.write(f"vt {u[0]:.9g} {u[1]:.9g}\n")
        for face in faces:
            a, b, c = face + 1
            handle.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")


def train_one(mesh_path: Path, args: argparse.Namespace, out_dir: Path) -> dict:
    set_all_seeds(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    conf = make_conf(args)

    raw_mesh = load_as_trimesh(mesh_path)
    original_faces = int(len(raw_mesh.faces))
    train_mesh = trimesh.Trimesh(
        vertices=np.asarray(raw_mesh.vertices, dtype=np.float64).copy(),
        faces=np.asarray(raw_mesh.faces, dtype=np.int64).copy(),
        process=False,
    )
    train_mesh = normalize_mesh(train_mesh)
    if args.subdivide:
        train_mesh = train_mesh.subdivide()

    model = Nuvo(**conf.model).to(device)
    sigma = nn.Parameter(torch.tensor(1.0, device=device))
    texture_map_res = int(256 * ((2 / conf.model.num_charts) ** 0.5))
    normal_maps = nn.Parameter(torch.zeros(conf.model.num_charts, texture_map_res, texture_map_res, 3, device=device))

    optimizer = torch.optim.Adam(list(model.parameters()) + [sigma, normal_maps], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.iters))

    t0 = time.time()
    history = []
    for step in range(args.iters):
        optimizer.zero_grad(set_to_none=True)
        points, normals = sample_points_on_mesh(train_mesh, args.samples)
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

        if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.iters:
            history.append({k: float(v.detach().cpu()) for k, v in loss_dict.items()})
            print(f"{mesh_path.stem} native Nuvo {step + 1}/{args.iters}: loss={float(loss.detach().cpu()):.6f}", flush=True)

    runtime = time.time() - t0
    vertices, faces, uv_raw, face_charts, chart_indices = build_seam_split_arrays(train_mesh, model, device)
    raw_metrics = compute_metrics(uv_raw, vertices, faces)
    if args.canonicalize_chart_orientation:
        uv, metrics, reflected_charts = canonicalize_chart_orientation(
            uv_raw, vertices, faces, face_charts, args.num_charts
        )
    else:
        uv = uv_raw
        metrics = raw_metrics
        reflected_charts = []

    out_dir.mkdir(parents=True, exist_ok=True)
    out_obj = out_dir / f"{mesh_path.stem}_nuvo_native_probe.obj"
    write_obj(out_obj, vertices, faces, uv)

    chart_counts = np.bincount(chart_indices, minlength=args.num_charts).astype(int).tolist()
    report = {
        "baseline": "nuvo-native-ish-seam-split-adapter",
        "official_nuvo": False,
        "input": str(mesh_path),
        "output_obj": str(out_obj),
        "device": str(device),
        "seed": args.seed,
        "iters": args.iters,
        "samples": args.samples,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_charts": args.num_charts,
        "subdivide": args.subdivide,
        "runtime": runtime,
        "original_faces": original_faces,
        "train_faces": int(len(train_mesh.faces)),
        "exported_faces": int(len(faces)),
        "exported_to_original_face_ratio": float(len(faces) / max(original_faces, 1)),
        "exported_to_train_face_ratio": float(len(faces) / max(len(train_mesh.faces), 1)),
        "chart_vertex_counts": chart_counts,
        "metrics": metrics,
        "raw_metrics": raw_metrics,
        "reflected_charts": reflected_charts,
        "history_tail": history[-5:],
        "note": "Unofficial Nuvo adapter. Seam export duplicates faces when input triangles span multiple learned charts.",
    }
    (out_dir / f"{mesh_path.stem}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "mesh": mesh_path.stem,
                "runtime": runtime,
                "face_ratio": report["exported_to_original_face_ratio"],
                "raw_pct_flipped": raw_metrics["pct_flipped"],
                "reflected_charts": reflected_charts,
                **metrics,
            },
            indent=2,
        ),
        flush=True,
    )
    return report


def write_summary(out_dir: Path, reports: list[dict]) -> None:
    rows = [
        "# Native-ish Nuvo seam-split feasibility probe",
        "",
        "This is not an official Nuvo benchmark. It uses the local unofficial implementation, trains a multi-chart atlas network, exports a seam-split mesh, and reports the exported/original face ratio because the adapter duplicates faces across chart boundaries.",
        "",
        "| Mesh | Valid | E_SD | %Flip | Min det | Runtime (s) | Face ratio | Exported/orig faces |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        m = report["metrics"]
        valid = m["num_flipped"] == 0 and m["min_det_J"] > 0 and np.isfinite(m["E_SD"])
        rows.append(
            f"| {Path(report['input']).stem} | {int(valid)} | {m['E_SD']:.4g} | "
            f"{m['pct_flipped']:.2f}% | {m['min_det_J']:.4g} | {report['runtime']:.2f} | "
            f"{report['exported_to_original_face_ratio']:.2f} | {report['exported_faces']}/{report['original_faces']} |"
        )
    valid_count = sum(
        r["metrics"]["num_flipped"] == 0 and r["metrics"]["min_det_J"] > 0 and np.isfinite(r["metrics"]["E_SD"])
        for r in reports
    )
    rows.extend(
        [
            "",
            f"Valid zero-flip outputs: {valid_count}/{len(reports)}.",
            f"Median runtime: {np.median([r['runtime'] for r in reports]):.2f}s.",
            f"Median face ratio: {np.median([r['exported_to_original_face_ratio'] for r in reports]):.2f}x.",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"reports": reports}, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meshes", nargs="+", default=["data/meshes/hand.obj", "data/meshes/bob.obj", "data/meshes/camel.obj"])
    parser.add_argument("--out-dir", default="experiments/critique_response/nuvo_native_probe")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-charts", type=int, default=4)
    parser.add_argument("--subdivide", action="store_true")
    parser.add_argument("--no-canonicalize-chart-orientation", dest="canonicalize_chart_orientation", action="store_false")
    parser.add_argument("--c-pe-degree", type=int, default=1)
    parser.add_argument("--t-pe-degree", type=int, default=4)
    parser.add_argument("--s-pe-degree", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--log-every", type=int, default=250)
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
        mesh_path = Path(mesh)
        if not mesh_path.is_absolute():
            mesh_path = ROOT / mesh_path
        reports.append(train_one(mesh_path, args, out_dir))
    write_summary(out_dir, reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

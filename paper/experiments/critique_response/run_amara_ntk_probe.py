"""Run an Amara chart-scale NTK/LBO probe.

This wrapper reuses the manuscript NTK diagnostic but samples many small chart
components from the saved Amara pilot.  Accepted neural-chart OBJs are copied
from the raw pipeline export.  Fallback-routed components are reconstructed
from repaired meshes so that the probe compares solver-ready charts with
rejected chart fragments under the same NTK measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts import run_ntk_subspace_study as ntk
from src.chart_construction import ChartQualityGate, construct_disk_charts
from src.mesh_utils import load_mesh
from src.model import SIREN
from src.spectral import build_vertex_features


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    mesh_dir = out_dir / "meshes"
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = json.loads(Path(args.raw_results).read_text(encoding="utf-8"))
    labels = sample_probe_meshes(raw_rows, mesh_dir, args)
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

    ntk_args = argparse.Namespace(
        samples=args.samples,
        ranks=args.ranks,
        spectral_ks=args.spectral_ks,
        omegas=args.omegas,
        states=["init"],
        iterations=None,
        warmup_iterations=None,
        seed=args.seed,
        device=args.device,
    )

    rows = []
    failures = []
    for label in labels:
        mesh_path = mesh_dir / f"{label['name']}.obj"
        try:
            probe_rows = run_init_probe(mesh_path, ntk_args)
        except Exception as exc:  # noqa: BLE001 - keep the chart sweep alive.
            failures.append({**label, "error": repr(exc)})
            continue
        for row in probe_rows:
            row.update(
                {
                    "group": label["group"],
                    "faces": label["faces"],
                    "vertices": label["vertices"],
                    "status": label.get("status", ""),
                    "reason": ";".join(label.get("reasons", [])),
                }
            )
        rows.extend(probe_rows)
        ntk.write_outputs(rows, out_dir)

    ntk.write_outputs(rows, out_dir)
    write_group_summary(rows, failures, out_dir)
    plot_group_summary(rows, out_dir / "amara_ntk_probe.png")


def run_init_probe(mesh_path: Path, args: argparse.Namespace) -> list[dict]:
    """Run the init-state NTK diagnostic without requiring a disk warm-up target."""
    device = ntk.choose_device(args.device)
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
    sample_indices = ntk.farthest_point_indices(vertices, args.samples, args.seed)
    rows = []
    for spectral_k in args.spectral_ks:
        print(f"  k={spectral_k}")
        features = ntk.build_features_for_k(vertices, faces, spectral_k, device)
        for omega in args.omegas:
            print(f"    omega={omega:g}, state=init")
            model = SIREN(
                in_features=3 + spectral_k,
                hidden_dim=256,
                num_layers=5,
                out_features=2,
                omega_0=float(omega),
            ).to(device)
            ntk.zero_output_layer(model)
            with torch.no_grad():
                model(features[:1])
            kernel, indices = ntk.compute_ntk_subsampled(
                model,
                features,
                num_samples=args.samples,
                seed=args.seed,
                indices=sample_indices,
            )
            scores = ntk.subspace_scores(kernel, lbo_basis, indices, args.ranks)
            diag = ntk.diagonal_dominance_score(
                ntk.diagonal_alignment_matrix(kernel, lbo_basis, indices, max_rank)
            )
            row = {
                "mesh": mesh_path.stem,
                "spectral_k": spectral_k,
                "omega_0": omega,
                "state": "init",
                "samples": int(len(indices)),
                "diagonal_dominance": diag,
                "runtime": 0.0,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-results",
        default=str(
            ROOT
            / "experiments"
            / "raw_mesh_pipeline_amara_25_full_coverage_auto"
            / "raw_pipeline_results.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "experiments" / "critique_response" / "ntk_amara_chart_probe"),
    )
    parser.add_argument("--accepted", type=int, default=48)
    parser.add_argument("--rejected", type=int, default=48)
    parser.add_argument("--min-faces", type=int, default=24)
    parser.add_argument("--max-faces", type=int, default=512)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--spectral-ks", nargs="+", type=int, default=[0, 16])
    parser.add_argument("--omegas", nargs="+", type=float, default=[15.0, 30.0])
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def sample_probe_meshes(raw_rows: list[dict], mesh_dir: Path, args: argparse.Namespace) -> list[dict]:
    accepted = collect_accepted(raw_rows, args)
    rejected = collect_rejected(raw_rows, args)
    accepted = stratified_pick(accepted, args.accepted, args.seed)
    rejected = stratified_pick(rejected, args.rejected, args.seed + 1)

    labels = []
    for group, items in (("accepted", accepted), ("fallback_routed", rejected)):
        for idx, item in enumerate(items):
            name = f"{group}_{idx:03d}"
            target = mesh_dir / f"{name}.obj"
            if item["kind"] == "copy":
                shutil.copyfile(item["path"], target)
            else:
                trimesh.Trimesh(
                    vertices=item["vertices"],
                    faces=item["faces"],
                    process=False,
                ).export(target)
            labels.append(
                {
                    "name": name,
                    "group": group,
                    "faces": int(item["faces_count"]),
                    "vertices": int(item["vertices_count"]),
                    "status": item.get("status", ""),
                    "reasons": item.get("reasons", []),
                    "metric_E_SD": item.get("metric_E_SD"),
                    "metric_min_det": item.get("metric_min_det"),
                    "source_path": str(item.get("path", "")),
                }
            )
    return labels


def collect_accepted(raw_rows: list[dict], args: argparse.Namespace) -> list[dict]:
    items = []
    for asset in raw_rows:
        chart_reports = asset.get("chart_construction", {}).get("kept", [])
        solver_charts = asset.get("solver", {}).get("charts", [])
        chart_paths = asset.get("chart_paths", [])
        count = min(len(chart_reports), len(chart_paths))
        for i in range(count):
            report = chart_reports[i]
            faces = int(report["faces"])
            vertices = int(report["vertices"])
            if not within_size(faces, vertices, args):
                continue
            metrics = solver_charts[i].get("metrics", {}) if i < len(solver_charts) else {}
            items.append(
                {
                    "kind": "copy",
                    "path": ROOT / chart_paths[i],
                    "faces_count": faces,
                    "vertices_count": vertices,
                    "status": report.get("analysis", {}).get("status", ""),
                    "reasons": [],
                    "metric_E_SD": metrics.get("E_SD"),
                    "metric_min_det": metrics.get("min_det_J"),
                }
            )
    return items


def collect_rejected(raw_rows: list[dict], args: argparse.Namespace) -> list[dict]:
    items = []
    for asset in raw_rows:
        repaired_path = asset.get("repaired_path")
        if not repaired_path:
            continue
        gate_data = asset.get("chart_construction", {}).get("gate", {})
        gate = ChartQualityGate(**{**asdict(ChartQualityGate()), **gate_data})
        vertices, faces = load_mesh(str(ROOT / repaired_path), normalize=False)
        result = construct_disk_charts(vertices, faces, gate)
        for rejected in result.rejected:
            faces_count = int(rejected.faces.shape[0])
            vertices_count = int(rejected.vertices.shape[0])
            if not within_size(faces_count, vertices_count, args):
                continue
            items.append(
                {
                    "kind": "mesh",
                    "vertices": rejected.vertices,
                    "faces": rejected.faces,
                    "faces_count": faces_count,
                    "vertices_count": vertices_count,
                    "status": rejected.analysis.get("status", ""),
                    "reasons": rejected.reasons,
                }
            )
    return items


def within_size(faces: int, vertices: int, args: argparse.Namespace) -> bool:
    return faces >= args.min_faces and faces <= args.max_faces and vertices >= 24


def stratified_pick(items: list[dict], count: int, seed: int) -> list[dict]:
    if len(items) <= count:
        return list(items)
    rng = np.random.RandomState(seed)
    ordered = sorted(items, key=lambda item: (item["faces_count"], item["vertices_count"]))
    bins = np.array_split(np.arange(len(ordered)), count)
    selected = []
    for bin_indices in bins:
        selected.append(ordered[int(rng.choice(bin_indices))])
    return selected


def write_group_summary(rows: list[dict], failures: list[dict], out_dir: Path) -> None:
    rank_keys = sorted(
        [key for key in rows[0].keys() if key.startswith("subspace_r")],
        key=lambda value: int(value.replace("subspace_r", "")),
    ) if rows else []

    groups: dict[tuple[str, int, float], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["group"], row["spectral_k"], row["omega_0"]), []).append(row)

    summary_rows = []
    for (group, spectral_k, omega), vals in sorted(groups.items()):
        out = {
            "group": group,
            "spectral_k": spectral_k,
            "omega_0": omega,
            "charts": len({row["mesh"] for row in vals}),
            "mean_faces": mean(row["faces"] for row in vals),
            "mean_vertices": mean(row["vertices"] for row in vals),
            "diag": mean(row["diagonal_dominance"] for row in vals),
        }
        for key in rank_keys:
            out[key] = mean(row[key] for row in vals)
        summary_rows.append(out)

    csv_path = out_dir / "amara_ntk_group_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["group", "spectral_k", "omega_0", "charts", "mean_faces", "mean_vertices", "diag", *rank_keys]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    md_lines = [
        "# Amara NTK Chart Probe",
        "",
        f"Successful chart probes: {len({row['mesh'] for row in rows})}",
        f"Failed chart probes: {len(failures)}",
        "",
        "| Group | k | omega0 | charts | mean faces | diag | "
        + " | ".join(key.replace("subspace_r", "S(") + ")" for key in rank_keys)
        + " |",
        "|---|---:|---:|---:|---:|---:|" + "---:|" * len(rank_keys),
    ]
    for row in summary_rows:
        md_lines.append(
            f"| {row['group']} | {row['spectral_k']} | {row['omega_0']:g} | "
            f"{row['charts']} | {row['mean_faces']:.1f} | {row['diag']:.3f} | "
            + " | ".join(f"{row[key]:.3f}" for key in rank_keys)
            + " |"
        )

    md_lines.extend(["", "## Spectral deltas", ""])
    for group in sorted({row["group"] for row in summary_rows}):
        for omega in sorted({row["omega_0"] for row in summary_rows}):
            base = next((row for row in summary_rows if row["group"] == group and row["omega_0"] == omega and row["spectral_k"] == 0), None)
            spectral = next((row for row in summary_rows if row["group"] == group and row["omega_0"] == omega and row["spectral_k"] == 16), None)
            if not base or not spectral:
                continue
            delta = ", ".join(f"{key}: {spectral[key] - base[key]:+.3f}" for key in rank_keys)
            md_lines.append(f"- {group}, omega0={omega:g}: {delta}")

    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    md_path = out_dir / "amara_ntk_probe_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


def plot_group_summary(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    groups = sorted({row["group"] for row in rows})
    rank_keys = sorted(
        [key for key in rows[0].keys() if key.startswith("subspace_r")],
        key=lambda value: int(value.replace("subspace_r", "")),
    )
    fig, axes = plt.subplots(1, len(groups), figsize=(9, 3.2), sharey=True)
    if len(groups) == 1:
        axes = [axes]
    x = [int(key.replace("subspace_r", "")) for key in rank_keys]
    for ax, group in zip(axes, groups):
        subset = [row for row in rows if row["group"] == group and row["omega_0"] == 15.0]
        for spectral_k in sorted({row["spectral_k"] for row in subset}):
            vals = [row for row in subset if row["spectral_k"] == spectral_k]
            y = [mean(row[key] for row in vals) for key in rank_keys]
            ax.plot(x, y, marker="o", label=f"k={spectral_k}")
        ax.set_title(group.replace("_", " "))
        ax.set_xlabel("rank r")
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$||Q_r^T \Psi_r||_F^2 / r$")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()

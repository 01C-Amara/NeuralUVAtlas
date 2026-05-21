"""Run the first raw/generated-mesh ingestion and validation pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chart_validation import analyze_chart
from src.chart_construction import ChartQualityGate, construct_disk_charts
from src.atlas_packing import pack_chart_uvs, write_packed_atlas_obj
from src.evaluate import compute_metrics
from src.fallback_uv import fallback_chart_payloads
from src.mesh_ingest import load_any_mesh
from src.mesh_repair import repair_mesh
from src.optimize import UVOptimizer


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    repaired_dir = out_dir / "repaired_meshes"
    chart_dir = out_dir / "charts"
    atlas_dir = out_dir / "atlases"
    out_dir.mkdir(parents=True, exist_ok=True)
    repaired_dir.mkdir(parents=True, exist_ok=True)
    chart_dir.mkdir(parents=True, exist_ok=True)
    atlas_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path_str in args.meshes:
        path = Path(path_str)
        print(f"\n=== Raw pipeline: {path.name} ===")
        row = run_one(path, repaired_dir, chart_dir, atlas_dir, args)
        rows.append(row)
        print(f"  status: {row.get('chart', {}).get('status', row.get('error'))}")
        if "chart_construction" in row:
            charts = row["chart_construction"]
            print(f"  kept/rejected charts: {charts['kept_count']}/{charts['rejected_count']}")

    result_path = out_dir / "raw_pipeline_results.json"
    result_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved: {result_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("meshes", nargs="+", help="OBJ/PLY/STL/OFF/GLB/GLTF paths")
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "raw_mesh_pipeline"))
    parser.add_argument("--run-solver", action="store_true", help="Run current neural solver when repaired mesh is Tutte-valid.")
    parser.add_argument("--iterations", type=int, default=500, help="Solver iterations for smoke tests.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--min-component-faces", type=int, default=1)
    parser.add_argument("--min-chart-faces", type=int, default=16)
    parser.add_argument("--max-chart-aspect", type=float, default=1000.0)
    parser.add_argument("--min-chart-area", type=float, default=1.0e-8)
    parser.add_argument("--max-solve-charts", type=int, default=None)
    parser.add_argument(
        "--full-coverage-fallback",
        action="store_true",
        help="Pack rejected components with PCA fallback UVs so every repaired face is covered.",
    )
    parser.add_argument(
        "--fallback-mode",
        choices=("auto", "pca", "per_face"),
        default="auto",
        help="Fallback UV mode for rejected components. auto splits only fallback components that would flip.",
    )
    parser.add_argument("--quality-retry", action="store_true", help="Rerun zero-flip but low-quality charts with stricter settings.")
    parser.add_argument("--retry-min-det", type=float, default=1.0e-2)
    parser.add_argument("--retry-max-esd", type=float, default=None)
    parser.add_argument("--retry-iterations", type=int, default=None)
    parser.add_argument("--retry-alpha0", type=float, default=25.0)
    parser.add_argument("--retry-alpha-min", type=float, default=1.0)
    parser.add_argument("--retry-epsilon", type=float, default=1.0e-2)
    return parser.parse_args()


def run_one(
    path: Path,
    repaired_dir: Path,
    chart_dir: Path,
    atlas_dir: Path,
    args: argparse.Namespace,
) -> dict:
    t0 = time.time()
    try:
        vertices, faces, ingest_report = load_any_mesh(path, normalize=True)
        repaired_vertices, repaired_faces, repair_report = repair_mesh(
            vertices,
            faces,
            min_component_faces=args.min_component_faces,
        )
        chart_report = analyze_chart(repaired_vertices, repaired_faces)
        chart_construction = construct_disk_charts(
            repaired_vertices,
            repaired_faces,
            ChartQualityGate(
                min_faces=args.min_chart_faces,
                max_aspect_ratio=args.max_chart_aspect,
                min_area=args.min_chart_area,
            ),
        )

        repaired_path = repaired_dir / f"{path.stem}_repaired.obj"
        trimesh.Trimesh(
            vertices=repaired_vertices,
            faces=repaired_faces,
            process=False,
        ).export(repaired_path)

        row = {
            "mesh": path.stem,
            "path": str(path),
            "repaired_path": str(repaired_path),
            "ingest": ingest_report.to_dict(),
            "repair": repair_report.to_dict(),
            "chart": chart_report.to_dict(),
            "chart_construction": chart_construction.to_report(),
            "timing": {"preprocess": time.time() - t0},
        }
        chart_paths = export_charts(path.stem, chart_construction, chart_dir)
        if chart_paths:
            row["chart_paths"] = [str(chart_path) for chart_path in chart_paths]
        if args.run_solver:
            fallback_payloads = []
            if args.full_coverage_fallback:
                fallback_payloads = build_fallback_payloads(
                    chart_construction,
                    start_chart_id=len(chart_paths),
                    mode=args.fallback_mode,
                )
            row["solver"] = run_chart_solvers(chart_paths, atlas_dir, path.stem, args, fallback_payloads)
        return row
    except Exception as exc:
        return {
            "mesh": path.stem,
            "path": str(path),
            "error": str(exc),
            "timing": {"preprocess": time.time() - t0},
        }


def export_charts(mesh_stem: str, construction, chart_dir: Path) -> list[Path]:
    paths = []
    mesh_chart_dir = chart_dir / mesh_stem
    mesh_chart_dir.mkdir(parents=True, exist_ok=True)
    for chart in construction.kept:
        path = mesh_chart_dir / f"chart_{chart.chart_id:03d}.obj"
        trimesh.Trimesh(
            vertices=chart.vertices,
            faces=chart.faces,
            process=False,
        ).export(path)
        paths.append(path)
    return paths


def run_chart_solvers(
    chart_paths: list[Path],
    atlas_dir: Path,
    mesh_stem: str,
    args: argparse.Namespace,
    fallback_payloads: list[tuple[dict, dict]] | None = None,
) -> dict:
    limit = args.max_solve_charts if args.max_solve_charts is not None else len(chart_paths)
    rows = []
    solved_charts = []
    for chart_index, chart_path in enumerate(chart_paths[:limit]):
        try:
            report, payload = solve_chart(chart_path, chart_index, args, retry=False)
            row = {"path": str(chart_path), "status": "ok", **report}
            if args.quality_retry:
                retry_result = maybe_retry_chart(chart_path, chart_index, report, payload, args)
                if retry_result is not None:
                    report, payload, retry_report = retry_result
                    row = {"path": str(chart_path), "status": "ok", **report}
                    row["quality_retry"] = retry_report
            rows.append(row)
            if report["metrics"]["pct_flipped"] == 0.0:
                solved_charts.append(payload)
        except Exception as exc:
            rows.append({"path": str(chart_path), "status": "error", "error": str(exc)})
    fallback_payloads = fallback_payloads or []
    fallback_rows = []
    fallback_charts = []
    if args.full_coverage_fallback and args.max_solve_charts is None:
        for report, payload in fallback_payloads:
            fallback_rows.append({"status": "fallback", **report})
            fallback_charts.append(payload)
    packable_charts = solved_charts + fallback_charts
    atlas_report = None
    if packable_charts:
        packing = pack_chart_uvs(packable_charts)
        atlas_path = atlas_dir / f"{mesh_stem}_packed.obj"
        write_packed_atlas_obj(atlas_path, packable_charts, packing.packed_uvs)
        atlas_report = {
            "path": str(atlas_path),
            "vertices": int(sum(chart["vertices"].shape[0] for chart in packable_charts)),
            "faces": int(sum(chart["faces"].shape[0] for chart in packable_charts)),
            **packing.to_report(),
        }
    neural_faces = int(sum(payload["faces"].shape[0] for payload in solved_charts))
    fallback_faces = int(sum(payload["faces"].shape[0] for payload in fallback_charts))
    total_available_faces = neural_faces + fallback_faces
    if args.full_coverage_fallback and args.max_solve_charts is None:
        total_available_faces = int(
            sum(chart.get("metrics", {}).get("num_triangles", 0) for chart in rows if chart.get("status") == "ok")
            + sum(row.get("source_faces", 0) for row in fallback_rows)
        )
    return {
        "attempted": len(rows),
        "available": len(chart_paths),
        "zero_flip": sum(
            row.get("status") == "ok" and row.get("metrics", {}).get("pct_flipped") == 0.0
            for row in rows
        ),
        "quality_retried": sum("quality_retry" in row for row in rows),
        "quality_retry_accepted": sum(
            row.get("quality_retry", {}).get("accepted", False) for row in rows
        ),
        "fallback_count": len(fallback_rows),
        "fallback_zero_flip": sum(
            row.get("metrics", {}).get("pct_flipped") == 0.0 for row in fallback_rows
        ),
        "fallback_flipped_triangles": int(
            sum(row.get("metrics", {}).get("num_flipped", 0) for row in fallback_rows)
        ),
        "coverage": {
            "neural_faces": neural_faces,
            "fallback_faces": fallback_faces,
            "packed_faces": int(atlas_report["faces"]) if atlas_report else 0,
            "available_faces": total_available_faces,
            "coverage_pct": float(
                100.0 * (neural_faces + fallback_faces) / max(total_available_faces, 1)
            ),
        },
        "charts": rows,
        "fallback_charts": fallback_rows,
        "atlas": atlas_report,
    }


def build_fallback_payloads(
    construction,
    start_chart_id: int = 0,
    mode: str = "auto",
) -> list[tuple[dict, dict]]:
    payloads = []
    next_chart_id = int(start_chart_id)
    for chart in construction.rejected:
        chart_payloads = fallback_chart_payloads(chart, start_chart_id=next_chart_id, mode=mode)
        payloads.extend(chart_payloads)
        next_chart_id += len(chart_payloads)
    return payloads


def solve_chart(
    mesh_path: Path,
    chart_index: int,
    args: argparse.Namespace,
    retry: bool = False,
) -> tuple[dict, dict]:
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    optimization = {"num_iterations": int(args.iterations)}
    variant = "initial"
    if retry:
        optimization = {
            "num_iterations": int(args.retry_iterations or max(args.iterations, 500)),
            "alpha_0": float(args.retry_alpha0),
            "alpha_min": float(args.retry_alpha_min),
            "epsilon": float(args.retry_epsilon),
        }
        variant = "quality_retry"
    overrides = {
        "mesh": {"path": str(mesh_path), "require_disk": True},
        "optimization": optimization,
        "logging": {"output_dir": None},
        "visualization": {"save_figures": False},
    }
    cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    result = UVOptimizer(cfg, args.device).run()
    metrics = compute_metrics(result["uv"], result["vertices"], result["faces"])
    report = {
        "metrics": {
            "E_SD": float(metrics["E_SD"]),
            "conformal": float(metrics["conformal_distortion"]),
            "area_var": float(metrics["area_distortion_var"]),
            "pct_flipped": float(metrics["pct_flipped"]),
            "min_det_J": float(metrics["min_det_J"]),
            "num_flipped": int(metrics["num_flipped"]),
            "num_triangles": int(metrics["num_triangles"]),
        },
        "runtime": float(result["timing"]["total"]),
        "stop_reason": str(result.get("stop_reason", "unknown")),
        "variant": variant,
    }
    payload = {
        "chart_id": chart_index,
        "vertices": result["vertices"],
        "faces": result["faces"],
        "uv": result["uv"],
    }
    return report, payload


def maybe_retry_chart(
    mesh_path: Path,
    chart_index: int,
    report: dict,
    payload: dict,
    args: argparse.Namespace,
) -> tuple[dict, dict, dict] | None:
    trigger = quality_retry_trigger(report, args)
    if trigger is None:
        return None
    try:
        retry_report, retry_payload = solve_chart(mesh_path, chart_index, args, retry=True)
    except Exception as exc:
        return (
            report,
            payload,
            {
                "trigger": trigger,
                "accepted": False,
                "status": "error",
                "error": str(exc),
                "initial_metrics": report["metrics"],
            },
        )

    accepted = is_better_quality(report, retry_report, args.retry_min_det)
    chosen_report = retry_report if accepted else report
    chosen_payload = retry_payload if accepted else payload
    return (
        chosen_report,
        chosen_payload,
        {
            "trigger": trigger,
            "accepted": accepted,
            "status": "ok",
            "initial_metrics": report["metrics"],
            "retry_metrics": retry_report["metrics"],
            "retry_runtime": retry_report["runtime"],
        },
    )


def quality_retry_trigger(report: dict, args: argparse.Namespace) -> str | None:
    metrics = report["metrics"]
    if metrics["pct_flipped"] > 0.0:
        return f"flipped:{metrics['pct_flipped']:.6g}"
    if metrics["min_det_J"] < args.retry_min_det:
        return f"low_det:{metrics['min_det_J']:.6g}<{args.retry_min_det:.6g}"
    if args.retry_max_esd is not None and metrics["E_SD"] > args.retry_max_esd:
        return f"high_E_SD:{metrics['E_SD']:.6g}>{args.retry_max_esd:.6g}"
    return None


def is_better_quality(
    current: dict,
    candidate: dict,
    min_det_target: float = 1.0e-2,
) -> bool:
    return quality_key(candidate, min_det_target) > quality_key(current, min_det_target)


def quality_key(report: dict, min_det_target: float = 1.0e-2) -> tuple[float, float, float, float]:
    metrics = report["metrics"]
    min_det = float(metrics["min_det_J"])
    det_valid = min_det >= min_det_target
    return (
        -float(metrics["pct_flipped"]),
        float(det_valid),
        -float(metrics["E_SD"]),
        min_det,
    )


if __name__ == "__main__":
    main()

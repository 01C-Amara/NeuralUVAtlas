"""Summarize Amara pilot raw-pipeline and Blender baseline results."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def main() -> None:
    args = parse_args()
    raw_rows = load_json(Path(args.raw_results))
    blender_rows = load_json(Path(args.blender_results))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "raw_pipeline": summarize_raw(raw_rows),
        "coverage_validity": coverage_validity_rows(raw_rows, blender_rows),
        "blender_methods": summarize_blender(blender_rows),
        "reproducibility": {
            "raw_pipeline_command": args.raw_command,
            "blender_command": args.blender_command,
            "raw_parameters": {
                "iterations": 100,
                "min_chart_faces": 16,
                "max_chart_aspect": 1000,
                "min_chart_area": 1.0e-8,
                "quality_retry": True,
                "retry_min_det": 0.01,
                "retry_max_esd": 100,
                "retry_iterations": 500,
                "retry_alpha0": 25,
                "retry_alpha_min": 1,
                "retry_epsilon": 0.01,
                "fallback_mode": "auto",
            },
            "blender_parameters": {
                "version": blender_version(blender_rows),
                "methods": sorted({row.get("method") for row in blender_rows}),
                "smart_angle_limit_degrees": 66.0,
                "smart_island_margin": 0.02,
                "unwrap_margin": 0.001,
            },
        },
    }

    (output_dir / "amara_pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "amara_pilot_summary.md").write_text(render_markdown(summary), encoding="utf-8")
    (output_dir / "amara_coverage_validity_table.tex").write_text(render_coverage_tex(summary), encoding="utf-8")
    (output_dir / "amara_blender_methods_table.tex").write_text(render_blender_tex(summary), encoding="utf-8")
    print(f"Saved summaries to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-results", required=True)
    parser.add_argument("--blender-results", required=True)
    parser.add_argument("--output-dir", default="experiments/amara_spatial_pilot_summary")
    parser.add_argument("--raw-command", default="")
    parser.add_argument("--blender-command", default="")
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_raw(rows: list[dict]) -> dict:
    ok_rows = [row for row in rows if row.get("solver")]
    neural_charts = sum(row["solver"].get("attempted", 0) for row in ok_rows)
    neural_zero = sum(row["solver"].get("zero_flip", 0) for row in ok_rows)
    fallback_charts = sum(row["solver"].get("fallback_count", 0) for row in ok_rows)
    fallback_zero = sum(row["solver"].get("fallback_zero_flip", 0) for row in ok_rows)
    fallback_flipped = sum(row["solver"].get("fallback_flipped_triangles", 0) for row in ok_rows)
    neural_faces = sum(row["solver"]["coverage"].get("neural_faces", 0) for row in ok_rows)
    fallback_faces = sum(row["solver"]["coverage"].get("fallback_faces", 0) for row in ok_rows)
    available_faces = sum(row["solver"]["coverage"].get("available_faces", 0) for row in ok_rows)
    packed_faces = sum(row["solver"]["coverage"].get("packed_faces", 0) for row in ok_rows)
    atlas_charts = [row["solver"]["atlas"]["charts_packed"] for row in ok_rows if row["solver"].get("atlas")]
    occupancy = [row["solver"]["atlas"]["occupancy"] for row in ok_rows if row["solver"].get("atlas")]
    return {
        "assets": len(rows),
        "assets_with_solver": len(ok_rows),
        "neural_charts": neural_charts,
        "neural_zero_flip": neural_zero,
        "fallback_charts": fallback_charts,
        "fallback_zero_flip": fallback_zero,
        "fallback_flipped_triangles": fallback_flipped,
        "neural_faces": neural_faces,
        "fallback_faces": fallback_faces,
        "available_faces": available_faces,
        "packed_faces": packed_faces,
        "neural_face_coverage_pct": percent(neural_faces, available_faces),
        "full_face_coverage_pct": percent(packed_faces, available_faces),
        "median_atlas_charts": median(atlas_charts),
        "median_occupancy": median(occupancy),
    }


def coverage_validity_rows(raw_rows: list[dict], blender_rows: list[dict]) -> list[dict]:
    raw = summarize_raw(raw_rows)
    smart = [row for row in blender_rows if row.get("method") == "Blender-SMART" and row.get("status") == "ok"]
    smart_triangles = sum(row["metrics"]["num_triangles"] for row in smart)
    smart_flipped = sum(row["metrics"]["num_flipped"] for row in smart)
    smart_assets_zero = sum(row["metrics"]["num_flipped"] == 0 for row in smart)
    return [
        {
            "method": "Ours neural-only",
            "assets": raw["assets_with_solver"],
            "coverage_pct": raw["neural_face_coverage_pct"],
            "validity": f'{raw["neural_zero_flip"]}/{raw["neural_charts"]} charts',
            "flipped": "0 neural charts" if raw["neural_zero_flip"] == raw["neural_charts"] else "nonzero",
        },
        {
            "method": "Ours full-coverage fallback",
            "assets": raw["assets_with_solver"],
            "coverage_pct": raw["full_face_coverage_pct"],
            "validity": f'{raw["neural_zero_flip"]}/{raw["neural_charts"]} neural, {raw["fallback_zero_flip"]}/{raw["fallback_charts"]} fallback',
            "flipped": f'{raw["fallback_flipped_triangles"]} fallback triangles',
        },
        {
            "method": "Blender Smart UV",
            "assets": len(smart),
            "coverage_pct": 100.0,
            "validity": f"{smart_assets_zero}/{len(smart)} assets zero-flip",
            "flipped": f"{smart_flipped}/{smart_triangles} triangles",
        },
    ]


def summarize_blender(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row.get("method", "unknown")].append(row)
    out = []
    for method, items in sorted(grouped.items()):
        ok = [row for row in items if row.get("status") == "ok"]
        triangles = sum(row["metrics"]["num_triangles"] for row in ok)
        flipped = sum(row["metrics"]["num_flipped"] for row in ok)
        out.append(
            {
                "method": method.replace("Blender-", ""),
                "assets": len(items),
                "ok": len(ok),
                "zero_flip_assets": sum(row["metrics"]["num_flipped"] == 0 for row in ok),
                "flipped_triangles": flipped,
                "triangles": triangles,
                "median_conformal": median([row["metrics"]["conformal_distortion"] for row in ok]),
                "median_runtime": median([row["runtime"] for row in ok]),
                "median_scale_normalized_esd": median([row["metrics"]["E_SD_scale_normalized"] for row in ok]),
            }
        )
    return out


def render_markdown(summary: dict) -> str:
    lines = ["# Amara Pilot Summary", "", "## Coverage vs Validity", ""]
    lines.append("| Method | Assets | Coverage | Validity | Flipped |")
    lines.append("|---|---:|---:|---|---:|")
    for row in summary["coverage_validity"]:
        lines.append(
            f"| {row['method']} | {row['assets']} | {row['coverage_pct']:.1f}% | {row['validity']} | {row['flipped']} |"
        )
    lines.extend(["", "## Blender Methods", ""])
    lines.append("| Method | OK | Zero-Flip Assets | Flipped Triangles | Median Conf. | Median Runtime (s) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in summary["blender_methods"]:
        lines.append(
            f"| {row['method']} | {row['ok']}/{row['assets']} | {row['zero_flip_assets']}/{row['ok']} | "
            f"{row['flipped_triangles']}/{row['triangles']} | {row['median_conformal']:.2f} | {row['median_runtime']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def render_coverage_tex(summary: dict) -> str:
    lines = [
        "\\begin{tabular}{@{}lrl l@{}}",
        "\\toprule",
        "Method & Assets & Coverage & Validity / flips \\\\",
        "\\midrule",
    ]
    for row in summary["coverage_validity"]:
        lines.append(
            f"{escape_tex(row['method'])} & {row['assets']} & {row['coverage_pct']:.1f}\\% & "
            f"{escape_tex(row['validity'])}; {escape_tex(row['flipped'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def render_blender_tex(summary: dict) -> str:
    lines = [
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Blender method & OK & Zero-flip assets & Flips & Median conf. \\\\",
        "\\midrule",
    ]
    for row in summary["blender_methods"]:
        lines.append(
            f"{escape_tex(row['method'])} & {row['ok']}/{row['assets']} & {row['zero_flip_assets']}/{row['ok']} & "
            f"{row['flipped_triangles']}/{row['triangles']} & {row['median_conformal']:.2f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def escape_tex(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%")


def blender_version(rows: list[dict]) -> str | None:
    versions = [row.get("blender_version") for row in rows if row.get("blender_version")]
    return versions[0] if versions else None


def median(values: list[float | int]) -> float:
    return float(statistics.median(values)) if values else 0.0


def percent(num: int | float, den: int | float) -> float:
    return float(100.0 * num / den) if den else 0.0


if __name__ == "__main__":
    main()

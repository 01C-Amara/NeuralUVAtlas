"""Run Blender UV unwrap baselines and write per-face distortion metrics.

This script is intended to run inside Blender:

    blender --background --python scripts/blender_uv_baseline_worker.py -- ...

Blender stores UVs per face corner rather than per vertex. The metrics here
therefore evaluate each triangle from its loop UVs directly, which is the fair
way to compare seam-generating Blender operators against a packed atlas.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np


def main() -> None:
    args = parse_args()
    unwrap_objects.smart_angle_limit_rad = args.smart_angle_limit_rad
    unwrap_objects.island_margin = args.island_margin
    rows = []
    for mesh_path in args.meshes:
        for method in args.methods:
            rows.append(run_one(Path(mesh_path), method))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved: {output}")


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("meshes", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("SMART", "ANGLE_BASED", "CONFORMAL"),
        default=["SMART"],
    )
    parser.add_argument("--smart-angle-limit", type=float, default=66.0)
    parser.add_argument("--island-margin", type=float, default=0.02)
    args = parser.parse_args(argv)
    args.smart_angle_limit_rad = math.radians(args.smart_angle_limit)
    return args


def run_one(path: Path, method: str) -> dict:
    t0 = time.time()
    try:
        clear_scene()
        import_mesh(path)
        objects = mesh_objects()
        if not objects:
            raise RuntimeError("No mesh objects imported.")
        triangulate_objects(objects)
        unwrap_objects(objects, method)
        metrics = compute_scene_metrics(objects)
        return {
            "mesh": path.stem,
            "path": str(path),
            "method": f"Blender-{method}",
            "status": "ok",
            "runtime": float(time.time() - t0),
            "metrics": metrics,
            "blender_version": bpy.app.version_string,
        }
    except Exception as exc:  # pragma: no cover - runs inside Blender.
        return {
            "mesh": path.stem,
            "path": str(path),
            "method": f"Blender-{method}",
            "status": "error",
            "runtime": float(time.time() - t0),
            "error": str(exc),
            "blender_version": bpy.app.version_string,
        }


def clear_scene() -> None:
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.ops.object.mode_set.poll() else None
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_mesh(path: Path) -> None:
    ext = path.suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    elif ext == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(path))
        else:
            bpy.ops.import_mesh.stl(filepath=str(path))
    else:
        raise ValueError(f"Unsupported Blender baseline input extension: {ext}")


def mesh_objects() -> list[bpy.types.Object]:
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def triangulate_objects(objects: list[bpy.types.Object]) -> None:
    for obj in objects:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        modifier = obj.modifiers.new("baseline_triangulate", "TRIANGULATE")
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        obj.select_set(False)


def unwrap_objects(objects: list[bpy.types.Object], method: str) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    if method == "SMART":
        bpy.ops.uv.smart_project(
            angle_limit=unwrap_objects.smart_angle_limit_rad,
            island_margin=unwrap_objects.island_margin,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=True,
        )
    else:
        bpy.ops.uv.unwrap(
            method=method,
            fill_holes=True,
            correct_aspect=True,
            margin=0.001,
        )
    bpy.ops.object.mode_set(mode="OBJECT")


unwrap_objects.smart_angle_limit_rad = math.radians(66.0)
unwrap_objects.island_margin = 0.02


def compute_scene_metrics(objects: list[bpy.types.Object]) -> dict:
    weighted_esd = 0.0
    weighted_frobenius = 0.0
    weighted_inverse = 0.0
    weighted_conf = 0.0
    areas = []
    log_area = []
    dets = []
    skipped = 0
    triangle_count = 0
    uv_area = 0.0
    for obj in objects:
        mesh = obj.data
        uv_layer = mesh.uv_layers.active
        if uv_layer is None:
            raise RuntimeError(f"Object {obj.name} has no UV layer after unwrap.")
        world = obj.matrix_world
        for poly in mesh.polygons:
            if len(poly.vertices) != 3:
                skipped += 1
                continue
            triangle_count += 1
            p = [np.asarray(world @ mesh.vertices[idx].co, dtype=np.float64) for idx in poly.vertices]
            uv = [np.asarray(uv_layer.data[loop_idx].uv, dtype=np.float64) for loop_idx in poly.loop_indices]
            item = triangle_metrics(np.asarray(p), np.asarray(uv))
            if item is None:
                skipped += 1
                continue
            weighted_esd += item["area"] * item["esd"]
            weighted_frobenius += item["area"] * item["frobenius"]
            weighted_inverse += item["area"] * item["inverse"]
            weighted_conf += item["area"] * item["conformal"]
            areas.append(item["area"])
            log_area.append(item["log_area"])
            dets.append(item["det"])
            uv_area += item["uv_area"]
    if not dets:
        raise RuntimeError("No valid triangle UV metrics computed.")
    dets_np = np.asarray(dets, dtype=np.float64)
    # A global UV reflection is not a foldover. Use the orientation that
    # minimizes the flipped-triangle count.
    flipped_pos = int(np.sum(dets_np <= 0.0))
    flipped_neg = int(np.sum((-dets_np) <= 0.0))
    if flipped_neg < flipped_pos:
        dets_np = -dets_np
    area_sum = max(float(np.sum(areas)), 1.0e-12)
    optimal_scale = float((weighted_inverse / max(weighted_frobenius, 1.0e-12)) ** 0.25)
    scale_normalized_esd = (
        optimal_scale * optimal_scale * weighted_frobenius
        + weighted_inverse / max(optimal_scale * optimal_scale, 1.0e-12)
    ) / area_sum
    num_flipped = int(np.sum(dets_np <= 0.0))
    return {
        "E_SD": float(weighted_esd / area_sum),
        "E_SD_scale_normalized": float(scale_normalized_esd),
        "optimal_global_uv_scale": optimal_scale,
        "conformal_distortion": float(weighted_conf / area_sum),
        "area_distortion_var": float(np.var(log_area)),
        "pct_flipped": float(100.0 * num_flipped / len(dets_np)),
        "num_flipped": num_flipped,
        "num_triangles": int(len(dets_np)),
        "num_skipped": int(skipped),
        "min_det_J": float(np.min(dets_np)),
        "median_det_J": float(np.median(dets_np)),
        "mean_det_J": float(np.mean(dets_np)),
        "uv_area": float(uv_area),
        "raw_triangle_count": int(triangle_count),
    }


def triangle_metrics(points: np.ndarray, uv: np.ndarray) -> dict | None:
    e1 = points[1] - points[0]
    e2 = points[2] - points[0]
    area = 0.5 * float(np.linalg.norm(np.cross(e1, e2)))
    if area <= 1.0e-14:
        return None
    x_axis = e1 / max(float(np.linalg.norm(e1)), 1.0e-14)
    c2 = np.asarray([float(np.linalg.norm(e1)), 0.0])
    e2x = float(np.dot(e2, x_axis))
    e2y_sq = max(float(np.dot(e2, e2) - e2x * e2x), 0.0)
    c3 = np.asarray([e2x, math.sqrt(e2y_sq)])
    d_c = np.column_stack([c2, c3])
    if abs(float(np.linalg.det(d_c))) <= 1.0e-14:
        return None
    d_u = np.column_stack([uv[1] - uv[0], uv[2] - uv[0]])
    j = d_u @ np.linalg.inv(d_c)
    det = float(np.linalg.det(j))
    s = np.linalg.svd(j, compute_uv=False)
    s1 = max(float(s[0]), 1.0e-12)
    s2 = max(float(s[1]), 1.0e-12)
    uv_e1 = uv[1] - uv[0]
    uv_e2 = uv[2] - uv[0]
    uv_area = 0.5 * abs(float(uv_e1[0] * uv_e2[1] - uv_e1[1] * uv_e2[0]))
    frobenius = s1 * s1 + s2 * s2
    inverse = 1.0 / (s1 * s1) + 1.0 / (s2 * s2)
    return {
        "area": area,
        "det": det,
        "frobenius": frobenius,
        "inverse": inverse,
        "esd": frobenius + inverse,
        "conformal": s1 / s2,
        "log_area": math.log(max(abs(s1 * s2), 1.0e-12)),
        "uv_area": uv_area,
    }


if __name__ == "__main__":
    main()

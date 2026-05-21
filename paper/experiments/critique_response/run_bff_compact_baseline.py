#!/usr/bin/env python3
"""Run BFF command-line baseline in Docker and evaluate loop-level UV metrics."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MESHES = [
    ROOT / "data/meshes/hand.obj",
    ROOT / "data/meshes/bob.obj",
    ROOT / "data/meshes/camel.obj",
]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mesh in args.meshes:
        rows.append(run_one(Path(mesh), out_dir, args.image, ["--normalizeUVs"] if args.normalize else []))
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_markdown(out_dir / "summary.md", rows)
    print(f"Saved {out_dir / 'summary.md'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="experiments/critique_response/bff_compact_baseline")
    p.add_argument("--image", default="bff-baseline:local")
    p.add_argument("--normalize", action="store_true", help="Pass --normalizeUVs to BFF.")
    p.add_argument("meshes", nargs="*", default=[str(p) for p in DEFAULT_MESHES])
    return p.parse_args()


def run_one(mesh_path: Path, out_dir: Path, image: str, flags: list[str]) -> dict:
    name = mesh_path.stem
    output = (out_dir / f"{name}_bff.obj").resolve()
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{ROOT}:/work",
        image,
        "/root/boundary-first-flattening/build/bff-command-line",
        f"/work/{mesh_path.relative_to(ROOT)}",
        f"/work/{output.relative_to(ROOT)}",
        *flags,
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, text=True, capture_output=True)
    runtime = time.time() - t0
    row = {
        "mesh": name,
        "input": str(mesh_path),
        "output": str(output),
        "method": "BFF",
        "runtime": runtime,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "flags": flags,
    }
    if proc.returncode != 0:
        row["status"] = "error"
        row["error"] = proc.stderr.strip() or proc.stdout.strip()
        return row
    try:
        row["metrics"] = compute_obj_loop_metrics(output)
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "metric_error"
        row["error"] = str(exc)
    return row


def compute_obj_loop_metrics(path: Path) -> dict:
    vertices: list[list[float]] = []
    texcoords: list[list[float]] = []
    faces: list[tuple[list[int], list[int]]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            parts = line.split()
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("vt "):
            parts = line.split()
            texcoords.append([float(parts[1]), float(parts[2])])
        elif line.startswith("f "):
            v_idx: list[int] = []
            vt_idx: list[int] = []
            for token in line.split()[1:]:
                bits = token.split("/")
                v_idx.append(int(bits[0]) - 1)
                if len(bits) < 2 or bits[1] == "":
                    raise ValueError(f"Face without UV index in {path}: {line}")
                vt_idx.append(int(bits[1]) - 1)
            if len(v_idx) == 3:
                faces.append((v_idx, vt_idx))
            else:
                # Fan triangulate only if BFF ever emits polygons.
                for i in range(1, len(v_idx) - 1):
                    faces.append(([v_idx[0], v_idx[i], v_idx[i + 1]], [vt_idx[0], vt_idx[i], vt_idx[i + 1]]))
    if not vertices or not texcoords or not faces:
        raise ValueError(f"Missing vertices, UVs, or faces in {path}")
    v = np.asarray(vertices, dtype=np.float64)
    vt = np.asarray(texcoords, dtype=np.float64)
    return compute_loop_metrics(v, vt, faces)


def compute_loop_metrics(vertices: np.ndarray, texcoords: np.ndarray, faces: list[tuple[list[int], list[int]]]) -> dict:
    weighted_esd = 0.0
    weighted_frobenius = 0.0
    weighted_inverse = 0.0
    weighted_conf = 0.0
    areas = []
    log_area = []
    dets = []
    skipped = 0
    uv_area = 0.0
    for v_idx, vt_idx in faces:
        item = triangle_metrics(vertices[np.asarray(v_idx)], texcoords[np.asarray(vt_idx)])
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
        raise ValueError("No valid triangle metrics computed")
    dets_np = np.asarray(dets, dtype=np.float64)
    # Treat a global reflection as equivalent by choosing the orientation with fewer flips.
    if int(np.sum((-dets_np) <= 0.0)) < int(np.sum(dets_np <= 0.0)):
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
        "raw_triangle_count": int(len(faces)),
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


def write_markdown(path: Path, rows: list[dict]) -> None:
    lines = ["# BFF Compact Baseline", "", "| Mesh | Status | E_SD | E_SD scale-norm | Conf. | Area | %Flip | min det | Time (s) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row.get("status") == "ok":
            m = row["metrics"]
            lines.append(
                f"| {row['mesh']} | ok | {m['E_SD']:.4g} | {m['E_SD_scale_normalized']:.4g} | "
                f"{m['conformal_distortion']:.4g} | {m['area_distortion_var']:.4g} | "
                f"{m['pct_flipped']:.3g} | {m['min_det_J']:.4g} | {row['runtime']:.3f} |"
            )
        else:
            err = str(row.get("error", ""))[:120].replace("|", "/")
            lines.append(f"| {row['mesh']} | {row.get('status')} | -- | -- | -- | -- | -- | -- | {row['runtime']:.3f} |")
            if err:
                lines.append(f"\n`{row['mesh']}` error: {err}\n")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

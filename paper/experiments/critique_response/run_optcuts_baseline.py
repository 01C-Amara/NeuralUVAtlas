#!/usr/bin/env python3
"""Run OptCuts baseline and evaluate loop-level UV metrics."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from run_bff_compact_baseline import compute_obj_loop_metrics

ROOT = Path(__file__).resolve().parents[2]
OPTCUTS_ROOT = ROOT.parent / "external_baselines" / "OptCuts"
DEFAULT_MESHES = [
    ROOT / "data/meshes/hand.obj",
    ROOT / "data/meshes/bob.obj",
    ROOT / "data/meshes/camel.obj",
]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [run_one(Path(m), out_dir, args.timeout) for m in args.meshes]
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_markdown(out_dir / "summary.md", rows)
    print(f"Saved {out_dir / 'summary.md'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="experiments/critique_response/optcuts_compact_baseline")
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("meshes", nargs="*", default=[str(p) for p in DEFAULT_MESHES])
    return p.parse_args()


def run_one(mesh_path: Path, out_dir: Path, timeout: float) -> dict:
    name = mesh_path.stem
    tag = f"paper_{name}_{int(time.time() * 1000)}"
    cmd = [
        str(OPTCUTS_ROOT / "build" / "OptCuts_bin"),
        "100",  # headless mode
        str(mesh_path.resolve()),
        "0.999",
        "1",
        "0",  # methodType OptCuts
        "4.1",
        "1",  # enforce bijectivity
        "0",
        tag,
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=OPTCUTS_ROOT, text=True, capture_output=True, timeout=timeout)
        runtime = time.time() - t0
    except subprocess.TimeoutExpired as exc:
        return {
            "mesh": name,
            "input": str(mesh_path),
            "method": "OptCuts",
            "status": "timeout",
            "runtime": time.time() - t0,
            "stdout": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
            "stderr": (exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else "",
        }
    row = {
        "mesh": name,
        "input": str(mesh_path),
        "method": "OptCuts",
        "runtime": runtime,
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "cmd": cmd,
    }
    output_root = OPTCUTS_ROOT / "output"
    candidates = sorted(output_root.glob(f"{name}_input_*_{tag}"), key=lambda p: p.stat().st_mtime, reverse=True)
    if proc.returncode != 0:
        row["status"] = "error"
        row["error"] = proc.stderr.strip() or proc.stdout.strip()
        return row
    if not candidates:
        row["status"] = "missing_output"
        row["error"] = f"No OptCuts output folder matching tag {tag}"
        return row
    produced = candidates[0] / "finalResult_mesh.obj"
    if not produced.exists():
        row["status"] = "missing_output"
        row["error"] = f"Missing {produced}"
        return row
    copied = out_dir / f"{name}_optcuts.obj"
    shutil.copy2(produced, copied)
    row["output"] = str(copied)
    try:
        row["metrics"] = compute_obj_loop_metrics(copied)
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "metric_error"
        row["error"] = str(exc)
    return row


def write_markdown(path: Path, rows: list[dict]) -> None:
    lines = [
        "# OptCuts Baseline",
        "",
        "Headless OptCuts mode 100, lambda_init=0.999, distortion bound 4.1, bijectivity enabled.",
        "",
        "| Mesh | Status | E_SD | E_SD scale-norm | Conf. | Area | %Flip | min det | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row.get("status") == "ok":
            m = row["metrics"]
            lines.append(
                f"| {row['mesh']} | ok | {m['E_SD']:.4g} | {m['E_SD_scale_normalized']:.4g} | "
                f"{m['conformal_distortion']:.4g} | {m['area_distortion_var']:.4g} | "
                f"{m['pct_flipped']:.3g} | {m['min_det_J']:.4g} | {row['runtime']:.3f} |"
            )
        else:
            err = str(row.get("error", ""))[:160].replace("|", "/")
            lines.append(f"| {row['mesh']} | {row.get('status')} | -- | -- | -- | -- | -- | -- | {row.get('runtime', 0.0):.3f} |")
            if err:
                lines.append(f"\n`{row['mesh']}` error: {err}\n")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

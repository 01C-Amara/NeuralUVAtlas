#!/usr/bin/env python3
"""Batch-run the Rust NeuralUVAtlas CLI over local Amara GLB assets.

The script keeps compact JSON reports and deletes generated OBJ/MTL payloads by
 default so large sweeps do not duplicate the whole dataset on disk.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import statistics as stats
import subprocess
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input-root', default='/projects/sadegh/student3d/data/raw')
    p.add_argument('--binary', default='/projects/sadegh/NeuralUVAtlas/target/release/neuraluv')
    p.add_argument('--output-dir', default='experiments/critique_response/amara10k_rust_auto')
    p.add_argument('--solver', default='auto', choices=['auto','paper-native','classic','neural-native','per-face','paper-neural'])
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--timeout', type=float, default=180.0)
    p.add_argument('--paper-iters', type=int, default=None)
    p.add_argument('--keep-objs', action='store_true')
    p.add_argument('--no-strict', action='store_true')
    return p.parse_args()


def slug(path: Path, idx: int) -> str:
    stem = path.parent.name or path.stem
    stem = re.sub(r'[^A-Za-z0-9_.-]+', '_', stem).strip('_')[:90]
    return f'{idx:05d}_{stem}'


def run_one(task):
    idx, path, args = task
    out_dir = Path(args.output_dir)
    reports = out_dir / 'reports'
    objs = out_dir / 'objs'
    reports.mkdir(parents=True, exist_ok=True)
    objs.mkdir(parents=True, exist_ok=True)
    name = slug(path, idx)
    out_obj = objs / f'{name}.obj'
    report = reports / f'{name}.json'
    env = os.environ.copy()
    if args.paper_iters is not None:
        env['NEURALUV_PAPER_NATIVE_ITERS'] = str(args.paper_iters)
    cmd = [
        args.binary,
        'unwrap',
        str(path),
        '--out',
        str(out_obj),
        '--solver',
        args.solver,
        '--repair',
        '--json',
        '--report',
        str(report),
    ]
    if not args.no_strict:
        cmd.append('--strict')
    t0 = time.time()
    rec = {'index': idx, 'path': str(path), 'solver': args.solver, 'report': str(report)}
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=args.timeout, env=env)
        rec['duration_sec'] = time.time() - t0
        rec['returncode'] = proc.returncode
        rec['stdout_tail'] = proc.stdout[-4000:]
        rec['stderr_tail'] = proc.stderr[-4000:]
        payload = None
        if report.exists():
            payload = json.loads(report.read_text())
        elif proc.stdout.strip():
            payload = json.loads(proc.stdout)
        if payload is not None:
            rec.update(extract_metrics(payload))
        rec['pipeline_warning'] = rec.get('pipeline_status') == 'warning'
        if proc.returncode != 0:
            rec['status'] = 'error'
        else:
            rec['status'] = 'ok'
    except subprocess.TimeoutExpired as exc:
        rec['duration_sec'] = time.time() - t0
        rec['returncode'] = None
        rec['status'] = 'timeout'
        rec['stdout_tail'] = (exc.stdout or '')[-4000:] if isinstance(exc.stdout, str) else ''
        rec['stderr_tail'] = (exc.stderr or '')[-4000:] if isinstance(exc.stderr, str) else ''
    except Exception as exc:
        rec['duration_sec'] = time.time() - t0
        rec['returncode'] = None
        rec['status'] = 'exception'
        rec['error'] = repr(exc)
    finally:
        if not args.keep_objs:
            for p in (out_obj, out_obj.with_suffix('.mtl')):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
    return rec


def extract_metrics(payload: dict) -> dict:
    pipe = payload.get('pipeline') or {}
    cov = payload.get('coverage') or {}
    write = payload.get('atlas_writeback') or {}
    uvm = payload.get('output_uv_metrics') or {}
    qual = payload.get('output_quality_metrics') or {}
    repair = payload.get('repair') or {}
    return {
        'pipeline_status': pipe.get('status'),
        'charts': payload.get('charts'),
        'neural_charts': payload.get('neural_charts'),
        'fallback_charts': payload.get('fallback_charts'),
        'input_faces': cov.get('input_faces', pipe.get('input_faces')),
        'neural_faces': cov.get('neural_faces'),
        'fallback_faces': cov.get('fallback_faces'),
        'coverage_ratio': cov.get('coverage_ratio', pipe.get('coverage_ratio')),
        'flipped_uv_triangles': pipe.get('flipped_uv_triangles', uvm.get('flipped_triangles')),
        'locally_valid': uvm.get('locally_valid'),
        'missing_uv_faces': uvm.get('missing_uv_faces'),
        'zero_area_triangles': uvm.get('zero_area_triangles'),
        'symmetric_dirichlet': qual.get('symmetric_dirichlet'),
        'conformal_distortion': qual.get('conformal_distortion'),
        'area_distortion_var': qual.get('area_distortion_var'),
        'min_det': qual.get('min_det'),
        'finite_quality': qual.get('finite'),
        'projected_charts': write.get('projected_charts'),
        'neural_optimized_charts': write.get('neural_optimized_charts'),
        'paper_native_cuda_charts': write.get('paper_native_cuda_charts'),
        'paper_native_cpu_charts': write.get('paper_native_cpu_charts'),
        'per_face_fallback_charts': write.get('per_face_fallback_charts'),
        'neural_target_fallback_charts': write.get('neural_target_fallback_charts'),
        'projection_failed_charts': write.get('projection_failed_charts'),
        'repair_changed': repair.get('changed'),
    }


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    idx = min(len(values)-1, max(0, int(round((len(values)-1)*q))))
    return values[idx]


def summarize(rows, args, assets):
    ok = [r for r in rows if r.get('status') == 'ok']
    non_ok = [r for r in rows if r.get('status') != 'ok']
    warnings = [r for r in ok if r.get('pipeline_warning')]
    vals = lambda key, subset=ok: [r[key] for r in subset if isinstance(r.get(key), (int, float))]
    total_faces = sum(vals('input_faces'))
    total_flips = sum(vals('flipped_uv_triangles'))
    neural_faces = sum(vals('neural_faces'))
    fallback_faces = sum(vals('fallback_faces'))
    durations = vals('duration_sec', rows)
    summary = {
        'input_root': args.input_root,
        'solver': args.solver,
        'offset': args.offset,
        'limit': args.limit,
        'assets_discovered': len(assets),
        'assets_attempted': len(rows),
        'assets_ok': len(ok),
        'assets_failed': len(non_ok),
        'assets_pipeline_warning': len(warnings),
        'total_input_faces_ok': total_faces,
        'total_flipped_uv_triangles_ok': total_flips,
        'zero_flip_assets_ok': sum(1 for r in ok if r.get('flipped_uv_triangles') == 0),
        'full_coverage_assets_ok': sum(1 for r in ok if abs(float(r.get('coverage_ratio', 0.0)) - 1.0) < 1e-9),
        'locally_valid_assets_ok': sum(1 for r in ok if r.get('locally_valid') is True),
        'neural_faces_ok': neural_faces,
        'fallback_faces_ok': fallback_faces,
        'neural_face_ratio_ok': (neural_faces / total_faces) if total_faces else None,
        'fallback_face_ratio_ok': (fallback_faces / total_faces) if total_faces else None,
        'charts_ok': sum(vals('charts')),
        'neural_charts_ok': sum(vals('neural_charts')),
        'fallback_charts_ok': sum(vals('fallback_charts')),
        'neural_optimized_charts_ok': sum(vals('neural_optimized_charts')),
        'projected_charts_ok': sum(vals('projected_charts')),
        'per_face_fallback_charts_ok': sum(vals('per_face_fallback_charts')),
        'projection_failed_charts_ok': sum(vals('projection_failed_charts')),
        'duration_median_sec': stats.median(durations) if durations else None,
        'duration_mean_sec': stats.mean(durations) if durations else None,
        'duration_p95_sec': percentile(durations, 0.95),
        'failed_examples': non_ok[:20],
    }
    return summary


def write_summary_md(summary, out_dir):
    def fmt(x, nd=3):
        if x is None:
            return '---'
        if isinstance(x, float):
            return f'{x:.{nd}f}'
        return str(x)
    lines = [
        '# Rust Amara Sweep Summary',
        '',
        f"Solver: `{summary['solver']}`",
        '',
        '| Metric | Value |',
        '|---|---:|',
        f"| Assets attempted | {summary['assets_attempted']} |",
        f"| Assets OK / failed | {summary['assets_ok']} / {summary['assets_failed']} |",
        f"| OK assets with pipeline warnings | {summary['assets_pipeline_warning']} |",
        f"| OK input faces | {summary['total_input_faces_ok']:,} |",
        f"| Zero-flip OK assets | {summary['zero_flip_assets_ok']} |",
        f"| Total flipped UV triangles | {summary['total_flipped_uv_triangles_ok']} |",
        f"| Full-coverage OK assets | {summary['full_coverage_assets_ok']} |",
        f"| Locally valid OK assets | {summary['locally_valid_assets_ok']} |",
        f"| Neural face ratio | {fmt(summary['neural_face_ratio_ok'] * 100 if summary['neural_face_ratio_ok'] is not None else None, 2)}% |",
        f"| Fallback face ratio | {fmt(summary['fallback_face_ratio_ok'] * 100 if summary['fallback_face_ratio_ok'] is not None else None, 2)}% |",
        f"| Charts / neural / fallback | {summary['charts_ok']:,} / {summary['neural_charts_ok']:,} / {summary['fallback_charts_ok']:,} |",
        f"| Optimized neural charts | {summary['neural_optimized_charts_ok']:,} |",
        f"| Projected charts | {summary['projected_charts_ok']:,} |",
        f"| Per-face fallback charts | {summary['per_face_fallback_charts_ok']:,} |",
        f"| Runtime median / mean / p95 | {fmt(summary['duration_median_sec'])} / {fmt(summary['duration_mean_sec'])} / {fmt(summary['duration_p95_sec'])} s |",
    ]
    if summary['failed_examples']:
        lines += ['', '## Failed Examples', '']
        for row in summary['failed_examples'][:10]:
            lines.append(f"- `{row.get('path')}`: {row.get('status')} rc={row.get('returncode')} {row.get('stderr_tail','')[:200]}")
    Path(out_dir, 'summary.md').write_text('\n'.join(lines) + '\n')


def main():
    args = parse_args()
    root = Path(args.input_root)
    assets = sorted(root.rglob('*.glb'))
    chosen = assets[args.offset:]
    if args.limit is not None:
        chosen = chosen[:args.limit]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'assets.txt').write_text('\n'.join(str(p) for p in chosen) + '\n')
    tasks = [(i + args.offset, p, args) for i, p in enumerate(chosen)]
    rows = []
    t0 = time.time()
    print(f'Running {len(tasks)} assets with solver={args.solver}, jobs={args.jobs}')
    with cf.ThreadPoolExecutor(max_workers=max(args.jobs, 1)) as ex:
        futs = [ex.submit(run_one, task) for task in tasks]
        for n, fut in enumerate(cf.as_completed(futs), 1):
            row = fut.result()
            rows.append(row)
            if n % 25 == 0 or n == len(futs):
                ok = sum(1 for r in rows if r.get('status') == 'ok')
                print(f'  {n}/{len(futs)} done, ok={ok}, elapsed={time.time()-t0:.1f}s')
                Path(out_dir, 'results_partial.json').write_text(json.dumps(rows, indent=2))
    rows.sort(key=lambda r: r.get('index', -1))
    summary = summarize(rows, args, assets)
    summary['wall_time_sec'] = time.time() - t0
    Path(out_dir, 'results.json').write_text(json.dumps(rows, indent=2))
    Path(out_dir, 'summary.json').write_text(json.dumps(summary, indent=2))
    write_summary_md(summary, out_dir)
    print(json.dumps(summary, indent=2)[:6000])


if __name__ == '__main__':
    main()

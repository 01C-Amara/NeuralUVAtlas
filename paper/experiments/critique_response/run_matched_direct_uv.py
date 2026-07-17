"""Run and aggregate the matched neural-versus-direct UV control."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.direct_optimize import DirectUVOptimizer
from src.evaluate import compute_metrics
from src.mesh_utils import load_mesh, normalize_mesh
from src.optimize import UVOptimizer


METHODS = ("neural", "direct")
DEFAULT_MANIFEST = Path(__file__).with_name("geoint_input_manifest.json")
PUBLICATION_MANIFEST_SHA256 = "407f87df37ea5751a844c1a7fe1664114abef54dd919b35727943b08aed13418"
PUBLICATION_PROTOCOL_SHA256 = "0cc4c55761e47f9fc0d518ef404e51167aabd410baef74f266d2999eb8b1f274"
ENVIRONMENT_FINGERPRINT_KEYS = (
    "python",
    "platform",
    "torch",
    "numpy",
    "device_request",
    "cuda_available",
    "cuda_runtime",
    "gpu",
    "spectral_backend",
)


def protocol_from_config(cfg) -> dict:
    """Return the settings that must match between the two control arms."""
    early = cfg.optimization.get("early_stop", {})
    warmup = cfg.get("warmup", {})
    return {
        "normalization": bool(cfg.mesh.normalize),
        "require_disk": bool(cfg.mesh.require_disk),
        "warmup_target": str(warmup.get("target", "tutte")),
        "warmup_mode": str(warmup.get("mode", "pretrain")),
        "warmup_weight": float(warmup.get("weight", 1.0)),
        "fit_output_layer": bool(warmup.get("fit_output_layer", False)),
        "residual_target": bool(warmup.get("residual_target", False)),
        "spectral_k": int(cfg.spectral.k),
        "spectral_normalize": bool(cfg.spectral.normalize),
        "model_hidden_dim": int(cfg.model.hidden_dim),
        "model_num_layers": int(cfg.model.num_layers),
        "model_omega_0": float(cfg.model.omega_0),
        "loss_reduction": str(cfg.loss.reduction),
        "stable_energy": bool(cfg.loss.stable),
        "epsilon_j": float(cfg.loss.epsilon_j),
        "num_iterations": int(cfg.optimization.num_iterations),
        "warmup_iterations": int(cfg.optimization.warmup_iterations),
        "lr": float(cfg.optimization.lr),
        "lr_min": float(cfg.optimization.lr_min),
        "alpha_0": float(cfg.optimization.alpha_0),
        "alpha_min": float(cfg.optimization.alpha_min),
        "alpha_decay_rate": float(cfg.optimization.alpha_decay_rate),
        "determinant_margin": float(cfg.optimization.epsilon),
        "reject_flips": bool(cfg.optimization.reject_flips),
        "backtrack_factor": float(cfg.optimization.backtrack_factor),
        "min_lr": float(cfg.optimization.min_lr),
        "max_grad_norm": float(cfg.optimization.max_grad_norm),
        "early_stop_enabled": bool(early.get("enabled", False)),
        "early_stop_monitor": str(early.get("monitor", "E_SD")),
        "early_stop_min_iterations": int(early.get("min_iterations", 1000)),
        "early_stop_patience": int(early.get("patience", 500)),
        "early_stop_rel_delta": float(early.get("rel_delta", 1e-5)),
        "early_stop_check_every": int(early.get("check_every", 50)),
        "early_stop_require_valid": bool(early.get("require_valid", True)),
    }


def _protocol_sha256(protocol: dict) -> str:
    payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def environment_fingerprint(environment: dict) -> str:
    """Hash the stable execution-environment fields pinned by a run."""
    missing = [key for key in ENVIRONMENT_FINGERPRINT_KEYS if key not in environment]
    if missing:
        raise ValueError(f"environment metadata is missing fingerprint fields: {missing}")
    identity = {key: environment[key] for key in ENVIRONMENT_FINGERPRINT_KEYS}
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def spectral_backend_identity() -> str:
    """Mirror the backend selection currently implemented by src.spectral."""
    try:
        import robust_laplacian  # noqa: F401
    except ImportError:
        return "manual_cotangent"
    return "robust_laplacian"


def publication_ready_requested(
    args: argparse.Namespace,
    *,
    manifest_sha256: str,
    protocol: dict,
) -> bool:
    """Return true only for the frozen 100-attempt publication protocol."""
    return bool(
        torch.device(args.device).type == "cuda"
        and torch.cuda.is_available()
        and spectral_backend_identity() == "manual_cotangent"
        and args.scope == "all"
        and args.limit is None
        and int(args.seed) == 17
        and args.iterations is None
        and args.warmup_iterations is None
        and manifest_sha256 == PUBLICATION_MANIFEST_SHA256
        and _protocol_sha256(protocol) == PUBLICATION_PROTOCOL_SHA256
    )


def _validate_publication_run_manifest(run_manifest: dict, environment: dict) -> None:
    if run_manifest.get("manifest_sha256") != PUBLICATION_MANIFEST_SHA256:
        raise ValueError("publication run uses a non-canonical input manifest")
    if int(run_manifest.get("seed", -1)) != 17:
        raise ValueError("publication run must use seed 17")
    if _protocol_sha256(run_manifest.get("protocol", {})) != PUBLICATION_PROTOCOL_SHA256:
        raise ValueError("publication run uses a non-canonical optimization protocol")
    manifest_device = run_manifest.get("device_request")
    if manifest_device is None and int(run_manifest.get("schema_version", -1)) == 1:
        # Transitional support for an already-running schema-1 artifact. Its
        # immutable environment.json remains the only recorded device identity.
        manifest_device = environment.get("device_request")
    if manifest_device is None:
        raise ValueError("publication run does not pin its requested device")
    if environment.get("device_request") != manifest_device:
        raise ValueError("publication run device does not match environment metadata")
    if torch.device(manifest_device).type != "cuda" or not environment.get(
        "cuda_available", False
    ):
        raise ValueError("publication run must record an available CUDA device")
    if environment.get("spectral_backend") != "manual_cotangent":
        raise ValueError("publication run must use the manual-cotangent spectral backend")
    observed_fingerprint = environment_fingerprint(environment)
    expected_fingerprint = run_manifest.get("environment_fingerprint")
    if expected_fingerprint is None:
        if int(run_manifest.get("schema_version", -1)) != 1:
            raise ValueError("publication run does not pin its environment fingerprint")
    elif observed_fingerprint != expected_fingerprint:
        raise ValueError("publication run environment fingerprint mismatch")


def _environment_with_legacy_backend(run_manifest: dict, environment: dict) -> dict:
    """Validate the one pre-pin canonical artifact without rewriting it."""
    if "spectral_backend" in environment:
        return environment
    is_pre_pin_canonical = bool(
        int(run_manifest.get("schema_version", -1)) == 1
        and run_manifest.get("publication_ready_expected", False)
        and run_manifest.get("manifest_sha256") == PUBLICATION_MANIFEST_SHA256
        and int(run_manifest.get("seed", -1)) == 17
        and _protocol_sha256(run_manifest.get("protocol", {}))
        == PUBLICATION_PROTOCOL_SHA256
    )
    backend = spectral_backend_identity()
    if not is_pre_pin_canonical or backend != "manual_cotangent":
        raise ValueError(
            "legacy run lacks a recorded spectral backend; refusing validation"
        )
    return {**environment, "spectral_backend": backend}


def validate_publication_records(
    records: list[dict],
    expected_inputs: list[dict],
    protocol: dict,
    *,
    seed: int,
) -> None:
    """Reject incomplete, duplicate, or mixed-protocol publication records."""
    expected = {
        (row["scope"], row["id"], method): row
        for row in expected_inputs
        for method in METHODS
    }
    observed: dict[tuple[str, str, str], dict] = {}
    for record in records:
        key = (record.get("scope"), record.get("input_id"), record.get("method"))
        if key in observed:
            raise ValueError(f"duplicate publication record: {key}")
        observed[key] = record

    if set(observed) != set(expected):
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        raise ValueError(
            f"publication record set is incomplete or unexpected: "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    for key, record in observed.items():
        input_row = expected[key]
        if record.get("input_sha256") != input_row["sha256"]:
            raise ValueError(f"input hash mismatch in publication record: {key}")
        if record.get("protocol") != protocol:
            raise ValueError(f"mixed protocol in publication record: {key}")
        if int(record.get("seed", -1)) != int(seed):
            raise ValueError(f"mixed seed in publication record: {key}")

        prepared_expected = {
            "prepared_vertices_sha256": input_row["parsed_vertices_sha256"],
            "prepared_faces_sha256": input_row["parsed_faces_sha256"],
            "prepared_num_vertices": int(input_row["num_vertices"]),
            "prepared_num_faces": int(input_row["num_faces"]),
        }
        for field, value in prepared_expected.items():
            if field not in record and int(record.get("schema_version", -1)) == 1:
                # Schema 1 records predate explicit prepared counts. Their
                # array hashes include shape, so only the two count fields may
                # use this narrow compatibility path.
                if field in {"prepared_num_vertices", "prepared_num_faces"}:
                    continue
            if record.get(field) != value:
                raise ValueError(f"prepared input provenance mismatch for {key}: {field}")

    solver_fields = (
        "solver_vertices_sha256",
        "solver_faces_sha256",
        "solver_num_vertices",
        "solver_num_faces",
    )
    for input_row in expected_inputs:
        input_key = (input_row["scope"], input_row["id"])
        arm_provenance = []
        for method in METHODS:
            record = observed[(*input_key, method)]
            provenance = tuple(record.get(field) for field in solver_fields)
            if any(value is None for value in provenance):
                raise ValueError(
                    f"missing solver provenance for {(*input_key, method)}"
                )
            arm_provenance.append(provenance)
        if arm_provenance[0] != arm_provenance[1]:
            raise ValueError(f"solver provenance differs between arms for {input_key}")


def aggregate_records(records: list[dict]) -> dict:
    """Aggregate complete denominators and finite endpoint statistics."""
    summary: dict[str, dict[str, dict]] = {}
    for scope in sorted({record["scope"] for record in records}):
        summary[scope] = {}
        for method in METHODS:
            selected = [
                record
                for record in records
                if record["scope"] == scope and record["method"] == method
            ]
            completed = [record for record in selected if record["status"] == "completed"]
            finite = [record for record in completed if record.get("finite", False)]

            def values(path: tuple[str, ...]) -> list[float]:
                output = []
                for record in finite:
                    current = record
                    for key in path:
                        current = current.get(key) if isinstance(current, dict) else None
                    if current is not None and math.isfinite(float(current)):
                        output.append(float(current))
                return output

            def statistic(items: list[float], kind: str) -> float | None:
                if not items:
                    return None
                if kind == "mean":
                    return float(statistics.fmean(items))
                if kind == "median":
                    return float(statistics.median(items))
                if kind == "min":
                    return float(min(items))
                raise ValueError(kind)

            esd = values(("metrics", "E_SD"))
            min_det = values(("metrics", "min_det_J"))
            opt_time = values(("timing", "optimization"))
            end_time = values(("timing", "end_to_end"))
            warmup_time = values(("timing", "warmup"))
            energy_time = values(("timing", "energy"))
            rejected = values(("rejected_steps",))
            final_iterations = values(("final_iteration",))
            non_positive = sum(
                int(record.get("metrics", {}).get("num_flipped", 0))
                for record in finite
            )
            evaluated_triangles = sum(
                int(record.get("evaluated_triangles", 0)) for record in finite
            )
            summary[scope][method] = {
                "attempted": len(selected),
                "completed": len(completed),
                "finite": len(finite),
                "valid": sum(bool(record.get("valid", False)) for record in completed),
                "non_positive_triangles": non_positive,
                "evaluated_triangles": evaluated_triangles,
                "E_SD_median": statistic(esd, "median"),
                "E_SD_mean": statistic(esd, "mean"),
                "min_det_J": statistic(min_det, "min"),
                "optimization_seconds_median": statistic(opt_time, "median"),
                "end_to_end_seconds_median": statistic(end_time, "median"),
                "warmup_seconds_median": statistic(warmup_time, "median"),
                "energy_seconds_median": statistic(energy_time, "median"),
                "rejected_steps_median": statistic(rejected, "median"),
                "final_iterations_median": statistic(final_iterations, "median"),
            }
    return summary


def latex_table(summary: dict) -> str:
    """Render the compact publication table for the matched control."""
    denominator_rows: list[tuple[str, list[int | None]]] = []
    for scope in ("compact", "broader"):
        if scope not in summary:
            continue
        denominator_rows.append(
            (
                scope,
                [
                    (
                        int(summary[scope][method]["evaluated_triangles"])
                        if method in summary[scope]
                        else None
                    )
                    for method in METHODS
                ],
            )
        )

    shared_denominators = bool(denominator_rows) and all(
        values[0] is not None and values[0] == values[1]
        for _, values in denominator_rows
    )
    if shared_denominators:
        denominator_text = " and ".join(
            f"{int(values[0]):,} {scope}" for scope, values in denominator_rows
        ).replace(",", "{,}")
        non_positive_note = f"Non-pos. counts {denominator_text} triangles"
    else:
        denominator_text = "; ".join(
            f"{scope} "
            + "/".join("---" if value is None else f"{value:,}" for value in values)
            for scope, values in denominator_rows
        ).replace(",", "{,}")
        non_positive_note = (
            "Non-pos. counts use finite completed endpoints "
            f"(evaluated triangles, SIREN/direct: {denominator_text})"
        )

    lines = [
        r"\begin{table}[!b]",
        r"\centering",
        r"\caption{Matched neural/direct control (seed 17; 5{,}000 steps; full protocol in Supp.~D). Only the optimized variables differ. Valid = charts/attempts; "
        + non_positive_note
        + r"; $E_{SD}$ = median/mean; times = median hold/optimization/end-to-end seconds.}",
        r"\label{tab:matched_direct_uv}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}",
        r"\toprule",
        r"Scope & Method & Valid & Non-pos. & \shortstack{$E_{SD}$\\med./mean} & Min det. & \shortstack{Time (s)\\hold/opt./end} & Rej. \\",
        r"\midrule",
    ]
    for scope in ("compact", "broader"):
        if scope not in summary:
            continue
        for method in METHODS:
            row = summary[scope].get(method)
            if row is None:
                continue
            label = "SIREN" if method == "neural" else "Direct UV"
            lines.append(
                f"{scope.title()} & {label} & {row['valid']}/{row['attempted']} & "
                f"{row['non_positive_triangles']} & "
                f"{_fmt(row['E_SD_median'])}/{_fmt(row['E_SD_mean'])} & "
                f"{_fmt(row['min_det_J'], 4)} & "
                f"{_fmt(row['warmup_seconds_median'], 2)}/"
                f"{_fmt(row['energy_seconds_median'], 1)}/"
                f"{_fmt(row['end_to_end_seconds_median'], 1)} & "
                f"{_fmt(row['rejected_steps_median'], 0)} \\\\"
            )
        if scope == "compact" and "broader" in summary:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if args.command == "run":
        run_command(args)
    else:
        aggregate_command(Path(args.output_dir))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run the matched two-arm experiment.")
    run.add_argument("--scope", choices=("compact", "broader", "all"), default="all")
    run.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    run.add_argument("--compact-dir", required=True)
    run.add_argument("--broader-dir", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--iterations", type=int, default=None)
    run.add_argument("--warmup-iterations", type=int, default=None)
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--resume", action="store_true")

    aggregate = subparsers.add_parser("aggregate", help="Rebuild summary and TeX outputs.")
    aggregate.add_argument("--output-dir", required=True)
    return parser.parse_args()


def run_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    records_dir = output_dir / "records"
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scopes = {"compact", "broader"} if args.scope == "all" else {args.scope}
    inputs = [row for row in manifest["inputs"] if row["scope"] in scopes]
    if args.limit is not None:
        inputs = inputs[: args.limit]

    config_template = OmegaConf.load(ROOT / "configs" / "default.yaml")
    if args.iterations is not None:
        config_template.optimization.num_iterations = int(args.iterations)
    if args.warmup_iterations is not None:
        config_template.optimization.warmup_iterations = int(args.warmup_iterations)
    config_template.logging.output_dir = None
    config_template.visualization.save_figures = False
    protocol = protocol_from_config(config_template)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    environment = _environment(args.device, args.seed)
    run_manifest = {
        "schema_version": 2,
        "publication_ready_expected": publication_ready_requested(
            args, manifest_sha256=manifest_sha256, protocol=protocol
        ),
        "scope": args.scope,
        "limit": args.limit,
        "seed": int(args.seed),
        "device_request": environment["device_request"],
        "environment_fingerprint": environment_fingerprint(environment),
        "method_order": "alternating_by_input",
        "manifest_sha256": manifest_sha256,
        "inputs": [
            {
                key: row[key]
                for key in (
                    "scope",
                    "id",
                    "sha256",
                    "parsed_vertices_sha256",
                    "parsed_faces_sha256",
                    "num_vertices",
                    "num_faces",
                )
            }
            for row in inputs
        ],
        "protocol": protocol,
    }
    existing_resume = _prepare_output(
        output_dir,
        run_manifest,
        environment,
        resume=bool(args.resume),
    )
    records_dir.mkdir(parents=True, exist_ok=True)
    if not existing_resume:
        _write_json(output_dir / "protocol.json", protocol)
        _write_json(output_dir / "environment.json", environment)
        _write_json(output_dir / "run_manifest.json", run_manifest)

    for input_index, input_row in enumerate(inputs):
        base_dir = Path(args.compact_dir if input_row["scope"] == "compact" else args.broader_dir)
        mesh_path = base_dir / f"{input_row['id']}.obj"
        parsed_provenance = _verify_input(mesh_path, input_row)
        method_order = METHODS if input_index % 2 == 0 else tuple(reversed(METHODS))
        for order_position, method in enumerate(method_order):
            record_path = records_dir / f"{input_row['scope']}__{input_row['id']}__{method}.json"
            if record_path.exists():
                if args.resume:
                    _validate_resumed_record(
                        record_path,
                        input_row=input_row,
                        method=method,
                        protocol=protocol,
                        seed=args.seed,
                        parsed_provenance=parsed_provenance,
                    )
                    continue
                raise FileExistsError(f"Record already exists: {record_path}")
            record = _run_attempt(
                method=method,
                input_row=input_row,
                mesh_path=mesh_path,
                config_template=config_template,
                device=torch.device(args.device),
                seed=args.seed,
                protocol=protocol,
                parsed_provenance=parsed_provenance,
                order_position=order_position,
            )
            _write_json(record_path, record)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    aggregate_command(output_dir)


def aggregate_command(output_dir: Path) -> None:
    run_manifest_path = output_dir / "run_manifest.json"
    if not run_manifest_path.is_file():
        raise FileNotFoundError(f"Missing run manifest: {run_manifest_path}")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    record_paths = sorted((output_dir / "records").glob("*.json"))
    if not record_paths:
        raise FileNotFoundError(f"No records found under {output_dir / 'records'}")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in record_paths]
    summary = aggregate_records(records)
    if run_manifest.get("publication_ready_expected", False):
        environment_path = output_dir / "environment.json"
        if not environment_path.is_file():
            raise FileNotFoundError(f"Missing environment metadata: {environment_path}")
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        environment = _environment_with_legacy_backend(run_manifest, environment)
        _validate_publication_run_manifest(run_manifest, environment)
        expected_inputs = run_manifest["inputs"]
        counts = {
            scope: sum(row["scope"] == scope for row in expected_inputs)
            for scope in ("compact", "broader")
        }
        if counts != {"compact": 3, "broader": 47}:
            raise ValueError(f"publication input profile must be 3 compact + 47 broader, got {counts}")
        validate_publication_records(
            records,
            expected_inputs,
            run_manifest["protocol"],
            seed=int(run_manifest["seed"]),
        )
        _write_json(output_dir / "summary.json", summary)
        (output_dir / "matched_direct_uv_table.tex").write_text(
            latex_table(summary), encoding="utf-8"
        )
    else:
        _write_json(output_dir / "summary.partial.json", summary)


def _run_attempt(
    *,
    method: str,
    input_row: dict,
    mesh_path: Path,
    config_template,
    device: torch.device,
    seed: int,
    protocol: dict,
    parsed_provenance: dict,
    order_position: int,
) -> dict:
    cfg = OmegaConf.merge(
        config_template,
        {"mesh": {"path": str(mesh_path), "require_disk": True}},
    )
    _set_seed(seed)
    _synchronize(device)
    wall_started = time.perf_counter()
    try:
        optimizer = UVOptimizer(cfg, device) if method == "neural" else DirectUVOptimizer(cfg, device)
        result = optimizer.run()
        if _array_sha256(result["vertices"]) != parsed_provenance["solver_vertices_sha256"]:
            raise ValueError("Solver-loaded vertices changed after input validation")
        if _array_sha256(result["faces"]) != parsed_provenance["solver_faces_sha256"]:
            raise ValueError("Solver-loaded faces changed after input validation")
        metrics = compute_metrics(result["uv"], result["vertices"], result["faces"])
        _synchronize(device)
        finite = bool(np.isfinite(result["uv"]).all()) and all(
            math.isfinite(float(value)) for value in metrics.values()
        )
        valid = bool(
            finite and metrics["num_flipped"] == 0 and metrics["min_det_J"] > 0.0
        )
        history = result["history"]
        rejected = int(sum(bool(row.get("step_rejected", False)) for row in history))
        final_iteration = int(history[-1]["iteration"])
        timing = result.get("timing", {})
        return {
            "schema_version": 2,
            "scope": input_row["scope"],
            "input_id": input_row["id"],
            "input_sha256": input_row["sha256"],
            **parsed_provenance,
            "method": method,
            "order_position": int(order_position),
            "status": "completed",
            "finite": finite,
            "valid": valid,
            "metrics": _strict(metrics),
            "evaluated_triangles": int(len(result["faces"])),
            "timing": {
                "initialization": _number(timing.get("initialization")),
                "spectral": _number(timing.get("spectral")),
                "warmup": _number(timing.get("warmup")),
                "energy": _number(timing.get("energy")),
                "optimization": _number(timing.get("optimization")),
                "end_to_end": time.perf_counter() - wall_started,
            },
            "accepted_steps": int(final_iteration - rejected),
            "rejected_steps": rejected,
            "final_iteration": final_iteration,
            "stop_reason": str(result.get("stop_reason", "max_iterations")),
            "protocol": protocol,
            "seed": seed,
        }
    except Exception as exc:
        _synchronize(device)
        message = str(exc).replace(str(mesh_path), "<input>")
        return {
            "schema_version": 2,
            "scope": input_row["scope"],
            "input_id": input_row["id"],
            "input_sha256": input_row["sha256"],
            **parsed_provenance,
            "method": method,
            "order_position": int(order_position),
            "status": "error",
            "finite": False,
            "valid": False,
            "error": {"type": type(exc).__name__, "message": message},
            "timing": {"end_to_end": time.perf_counter() - wall_started},
            "protocol": protocol,
            "seed": seed,
        }


def _verify_input(path: Path, row: dict) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != row["sha256"]:
        raise ValueError(f"Input hash mismatch for {row['id']}")
    prepared_vertices, prepared_faces = _parse_obj_indexed(path, normalize=True)
    prepared = {
        "parsed_vertices_sha256": _array_sha256(prepared_vertices),
        "parsed_faces_sha256": _array_sha256(prepared_faces),
        "num_vertices": int(len(prepared_vertices)),
        "num_faces": int(len(prepared_faces)),
    }
    for key, value in prepared.items():
        if value != row[key]:
            raise ValueError(f"Prepared-manifest input mismatch for {row['id']}: {key}")

    solver_vertices, solver_faces = load_mesh(str(path), normalize=True)
    return {
        "prepared_vertices_sha256": prepared["parsed_vertices_sha256"],
        "prepared_faces_sha256": prepared["parsed_faces_sha256"],
        "prepared_num_vertices": prepared["num_vertices"],
        "prepared_num_faces": prepared["num_faces"],
        "solver_vertices_sha256": _array_sha256(solver_vertices),
        "solver_faces_sha256": _array_sha256(solver_faces),
        "solver_num_vertices": int(len(solver_vertices)),
        "solver_num_faces": int(len(solver_faces)),
    }


def _parse_obj_indexed(path: Path, *, normalize: bool) -> tuple[np.ndarray, np.ndarray]:
    """Match the deterministic parser used to prepare the public input manifest."""
    positions: list[list[float]] = []
    texcoord_count = 0
    raw_faces: list[list[str]] = []
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("v "):
                parts = stripped.split()
                if len(parts) < 4:
                    raise ValueError(f"invalid OBJ vertex at line {line_number}")
                positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif stripped.startswith("vt "):
                texcoord_count += 1
            elif stripped.startswith("f "):
                tokens = stripped.split()[1:]
                if len(tokens) < 3:
                    raise ValueError(f"OBJ face has fewer than three vertices at line {line_number}")
                raw_faces.extend(
                    [tokens[0], tokens[index], tokens[index + 1]]
                    for index in range(1, len(tokens) - 1)
                )
    if not positions or not raw_faces:
        raise ValueError("OBJ contains no vertices or triangular faces")

    def resolve_index(raw: str, length: int, label: str) -> int:
        if not raw:
            raise ValueError(f"missing OBJ {label} index")
        index = int(raw)
        resolved = length + index if index < 0 else index - 1
        if resolved < 0 or resolved >= length:
            raise ValueError(f"out-of-range OBJ {label} index")
        return resolved

    token_info: dict[str, tuple[int, int | None]] = {}
    all_have_texture = texcoord_count > 0
    texture_to_position: dict[int, int] = {}
    for triangle in raw_faces:
        for token in triangle:
            parts = token.split("/")
            position_index = resolve_index(parts[0], len(positions), "position")
            texture_index = None
            if len(parts) > 1 and parts[1]:
                texture_index = resolve_index(parts[1], texcoord_count, "texture")
            else:
                all_have_texture = False
            token_info[token] = (position_index, texture_index)
            if texture_index is not None:
                previous = texture_to_position.setdefault(texture_index, position_index)
                if previous != position_index:
                    all_have_texture = False

    if all_have_texture and len(texture_to_position) == texcoord_count:
        vertices = np.zeros((texcoord_count, 3), dtype=np.float64)
        for texture_index, position_index in texture_to_position.items():
            vertices[texture_index] = positions[position_index]
        faces = [
            [int(token_info[token][1]) for token in triangle]
            for triangle in raw_faces
        ]
    else:
        token_to_index: dict[str, int] = {}
        vertex_rows: list[list[float]] = []
        faces = []
        for triangle in raw_faces:
            face = []
            for token in triangle:
                if token not in token_to_index:
                    token_to_index[token] = len(vertex_rows)
                    vertex_rows.append(positions[token_info[token][0]])
                face.append(token_to_index[token])
            faces.append(face)
        vertices = np.asarray(vertex_rows, dtype=np.float64)

    vertex_array = np.ascontiguousarray(vertices, dtype=np.float64)
    if normalize:
        vertex_array = np.ascontiguousarray(normalize_mesh(vertex_array), dtype=np.float64)
    return vertex_array, np.ascontiguousarray(faces, dtype=np.int64)


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    shape = json.dumps(list(contiguous.shape), separators=(",", ":")).encode("utf-8")
    digest.update(shape)
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _prepare_output(
    output_dir: Path,
    run_manifest: dict,
    environment: dict,
    *,
    resume: bool,
) -> bool:
    """Validate resume identity and report whether an existing run is resumed."""
    existing_files = list(output_dir.rglob("*")) if output_dir.exists() else []
    existing_files = [path for path in existing_files if path.is_file()]
    if not existing_files:
        return False
    if not resume:
        raise FileExistsError(
            f"Output directory already contains files; use --resume only for the identical run: {output_dir}"
        )
    previous_path = output_dir / "run_manifest.json"
    if not previous_path.is_file():
        raise ValueError("Cannot resume without run_manifest.json")
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    environment_path = output_dir / "environment.json"
    if not environment_path.is_file():
        raise ValueError("Cannot resume without environment.json")
    previous_environment = json.loads(environment_path.read_text(encoding="utf-8"))
    previous_environment_identity = _environment_with_legacy_backend(
        previous, previous_environment
    )

    requested_device = run_manifest["device_request"]
    previous_device = previous.get(
        "device_request", previous_environment.get("device_request")
    )
    if previous_device != requested_device:
        raise ValueError(
            f"Refusing to resume with a different requested device: "
            f"{previous_device!r} != {requested_device!r}"
        )
    if previous_environment.get("device_request") != requested_device:
        raise ValueError("Refusing to resume: environment.json records a different device")

    current_fingerprint = environment_fingerprint(environment)
    previous_fingerprint = environment_fingerprint(previous_environment_identity)
    if previous_fingerprint != current_fingerprint:
        raise ValueError("Refusing to resume with a different execution environment")
    pinned_fingerprint = previous.get("environment_fingerprint")
    if pinned_fingerprint is not None and pinned_fingerprint != previous_fingerprint:
        raise ValueError("Refusing to resume: stored environment fingerprint mismatch")

    legacy_manifest = dict(run_manifest)
    legacy_manifest["schema_version"] = 1
    legacy_manifest.pop("device_request")
    legacy_manifest.pop("environment_fingerprint")
    if previous != run_manifest and previous != legacy_manifest:
        raise ValueError("Refusing to resume with a different run manifest or protocol")
    # Identity files are immutable on resume. This also permits a verified
    # schema-1 run to finish without silently upgrading its live provenance.
    return True


def _validate_resumed_record(
    path: Path,
    *,
    input_row: dict,
    method: str,
    protocol: dict,
    seed: int,
    parsed_provenance: dict,
) -> None:
    record = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "scope": input_row["scope"],
        "input_id": input_row["id"],
        "input_sha256": input_row["sha256"],
        "method": method,
        "protocol": protocol,
        "seed": int(seed),
        **parsed_provenance,
    }
    for key, value in expected.items():
        if (
            key in {"prepared_num_vertices", "prepared_num_faces"}
            and key not in record
            and int(record.get("schema_version", -1)) == 1
        ):
            continue
        if record.get(key) != value:
            raise ValueError(f"Refusing mixed resume record {path.name}: {key}")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _environment(device: str, seed: int) -> dict:
    requested = torch.device(device)
    device_request = str(requested)
    gpu = None
    if torch.cuda.is_available() and requested.type == "cuda":
        gpu = torch.cuda.get_device_name(requested)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device_request": device_request,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu": gpu,
        "spectral_backend": spectral_backend_identity(),
        "seed": seed,
    }


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _strict(value):
    if isinstance(value, dict):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_strict(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return _number(value)
    return value


def _number(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_strict(payload), indent=2, allow_nan=False), encoding="utf-8")


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "---"
    number = float(value)
    if number != 0.0 and abs(number) >= 1.0e5:
        exponent = int(math.floor(math.log10(abs(number))))
        coefficient = number / (10.0**exponent)
        return rf"${coefficient:.{digits}f}{{\times}}10^{{{exponent}}}$"
    return f"{number:.{digits}f}"


if __name__ == "__main__":
    main()

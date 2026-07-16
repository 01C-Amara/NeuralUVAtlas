"""Adversarial contracts for GeoInt evidence and terminal-record integrity."""

from __future__ import annotations

import copy
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT_DIR = Path(__file__).resolve().parent
RUNNER_PATH = SCRIPT_DIR / "run_geoint_component_ablation.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("geoint_hardening_runner", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_job(runner, arm: str = "full", *, scope: str = "compact") -> dict:
    quick = scope == "quick"
    row = {"id": "mesh", "scope": scope, "relative_path": f"{scope}/mesh.obj"}
    jobs = runner.build_jobs([row], scope, device="cpu" if quick else "cuda")
    return next(job.to_dict() for job in jobs if job.arm == arm)


def make_provenance(config_sha256: str = "1" * 64) -> dict:
    return {
        "input_sha256": "2" * 64,
        "parsed_vertices_sha256": "3" * 64,
        "parsed_faces_sha256": "4" * 64,
        "config_sha256": config_sha256,
        "core_sha256": "5" * 64,
        "runner_sha256": "6" * 64,
        "environment_sha256": "7" * 64,
        "preprocessing_sha256": "8" * 64,
    }


def make_record(runner, job: dict, *, status: str = "valid", energy: float = 4.0) -> dict:
    finite = status in {"valid", "invalid"}
    completed = status != "exception"
    valid = status == "valid"
    flips = 0 if valid else (1 if status == "invalid" else None)
    min_det = 0.25 if valid else (-0.25 if status == "invalid" else None)
    metrics = {
        "E_SD": energy if finite else None,
        "conformal": 1.0 if finite else None,
        "area_var": 0.1 if finite else None,
        "min_det": min_det,
        "max_det": 1.0 if finite else None,
        "mean_det": 0.5 if finite else None,
    }
    return {
        "schema_version": runner.RECORD_SCHEMA_VERSION,
        "job": copy.deepcopy(job),
        "provenance": make_provenance(job["config_sha256"]),
        "outcome": "exception" if status == "exception" else "completed",
        "result_status": status,
        "completed": completed,
        "finite": finite,
        "valid": valid,
        "counts": {
            "input_faces": 10,
            "flips": flips,
            "determinant_population": 10 if finite else 0,
        },
        "metrics": metrics,
        "failure": (
            {
                "category": "execution",
                "stage": "optimization",
                "type": "RuntimeError",
                "message": "synthetic",
            }
            if status == "exception"
            else None
        ),
        "preprocessing": {
            "backend": "manual_cotangent",
            "warmup_target_kind": "spectral" if job["arm"] == "no_tutte" else "tutte",
            "observed_sha256": "9" * 64 if completed else None,
        },
        "final_state": (
            {
                "relative_path": f"{job['scope']}/states/{job['input_id']}__{job['arm']}.npz",
                "sha256": "a" * 64,
                "arrays": [
                    "vertices",
                    "faces",
                    "uv",
                    "features",
                    "eigenvalues",
                    "eigenvectors",
                    "warmup_target",
                ],
            }
            if completed
            else None
        ),
        "timing": {
            "preprocessing_seconds": 0.1 if completed else None,
            "optimization_seconds": 1.0 if completed else None,
            "wall_seconds": 1.2,
        },
    }



def make_expected_document(runner) -> dict:
    manifest = runner.read_json(runner.DEFAULT_MANIFEST_PATH)
    inputs = {
        scope: [row for row in manifest["inputs"] if row["scope"] == scope]
        for scope in ("compact", "broader")
    }
    scopes = {}
    all_files = {}
    for scope, rows in inputs.items():
        jobs = [job.to_dict() for job in runner.build_jobs(rows, scope, device="cuda")]
        records = [make_record(runner, job, energy=4.0) for job in jobs]
        aggregate = runner.aggregate_records(records, jobs, scope)
        contract = runner.table_contract(aggregate, records)
        tex = runner.format_tex(contract)
        record_hashes = {
            f"{scope}/records/{job['input_id']}__{job['arm']}.json": "b" * 64
            for job in jobs
        }
        state_hashes = {
            f"{scope}/states/{job['input_id']}__{job['arm']}.npz": "c" * 64
            for job in jobs
        }
        all_files.update(record_hashes)
        all_files.update(state_hashes)
        scopes[scope] = {
            "expected_attempts": len(jobs),
            "jobs": {
                "content": jobs,
                "sha256": runner.sha256_bytes(runner.canonical_json_bytes(jobs)),
            },
            "record_sha256s": record_hashes,
            "state_sha256s": state_hashes,
            "scientific_payload_sha256s": {
                f"{job['input_id']}/{job['arm']}": "d" * 64 for job in jobs
            },
            "aggregate": {
                "content": aggregate,
                "sha256": runner.sha256_bytes(runner.canonical_json_bytes(aggregate)),
            },
            "table_contract": {
                "content": contract,
                "sha256": runner.sha256_bytes(runner.canonical_json_bytes(contract)),
            },
            "tex": {"content": tex, "sha256": runner.sha256_bytes(tex.encode("utf-8"))},
        }
    return {
        "schema_version": runner.EXPECTED_SCHEMA_VERSION,
        "kind": "geoint_component_ablation_expected_results",
        "manifest_sha256": runner.sha256_file(runner.DEFAULT_MANIFEST_PATH),
        "inputs_sha256": manifest["inputs_sha256"],
        "protocol_sha256": runner.protocol_contract()["sha256"],
        "research_evidence_runner_sha256": "e" * 64,
        "public_runner_sha256": runner.sha256_file(runner.RUNNER_PATH),
        "formatter_contract": copy.deepcopy(runner.FORMATTER_CONTRACT),
        "rerun_tolerances": {
            name: {"atol": 1.0e-6, "rtol": 1.0e-5} for name in runner.METRIC_FIELDS
        },
        "scopes": scopes,
        "frozen_artifacts": {
            "files": all_files,
            "ledger_sha256": runner.sha256_bytes(runner.canonical_json_bytes(all_files)),
        },
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 23),
        ("iterations", 4999),
        ("warmup_iterations", 199),
        ("device", "cuda:1"),
        ("config_sha256", "f" * 64),
    ],
)
def test_matching_rejects_same_key_with_wrong_full_job_identity(field: str, value) -> None:
    runner = load_runner()
    expected_job = make_job(runner)
    observed_job = {**expected_job, field: value}
    record = make_record(runner, observed_job)
    with pytest.raises(ValueError, match="job"):
        runner.match_records_to_jobs([record], [expected_job])


@pytest.mark.parametrize(
    "mutation",
    [
        {"result_status": "valid", "valid": True, "counts.flips": 1},
        {"result_status": "valid", "valid": True, "metrics.min_det": -0.1},
        {"result_status": "invalid", "valid": True},
        {"result_status": "exception", "outcome": "completed", "completed": True},
        {"result_status": "non_finite", "finite": False, "counts.flips": 0},
    ],
)
def test_aggregation_rejects_contradictory_terminal_truth(mutation: dict) -> None:
    runner = load_runner()
    job = make_job(runner)
    record = make_record(runner, job)
    for dotted, value in mutation.items():
        current = record
        parts = dotted.split(".")
        for part in parts[:-1]:
            current = current[part]
        current[parts[-1]] = value
    with pytest.raises(ValueError, match="terminal record"):
        runner.aggregate_records([record], [job], "compact")


def test_aggregate_separates_four_arm_factorial_from_component_deltas() -> None:
    runner = load_runner()
    energy = {
        "full": 4.0,
        "no_lbo": 6.0,
        "no_tutte": 8.0,
        "no_barrier": 5.0,
        "no_rejection": 7.0,
        "neither": 10.0,
    }
    jobs = [make_job(runner, arm) for arm in runner.ARM_ORDER]
    records = [make_record(runner, job, energy=energy[job["arm"]]) for job in jobs]
    records[3] = make_record(runner, jobs[3], status="invalid", energy=energy["no_barrier"])
    aggregate = runner.aggregate_records(records, jobs, "compact")

    factorial = aggregate["safety_factorial"]
    assert factorial["arm_set"] == list(runner.SAFETY_ARMS)
    assert set(factorial["valid_rate"]["arm_values"]) == set(runner.SAFETY_ARMS)
    assert set(factorial["valid_rate"]["effects"]) == {
        "barrier_main_effect",
        "rejection_main_effect",
        "interaction",
    }
    assert factorial["transitions_from_full"]["no_barrier"]["valid_to_nonvalid"] == 1
    assert set(aggregate["component_comparisons"]) == set(runner.COMPONENT_ARMS)
    assert aggregate["component_comparisons"]["no_lbo"]["mean_delta_E_SD"] == pytest.approx(2.0)
    assert aggregate["component_comparisons"]["no_tutte"]["median_delta_E_SD"] == pytest.approx(4.0)


def test_quick_requires_explicit_cpu_device() -> None:
    runner = load_runner()
    parser = runner.build_parser()
    implicit = parser.parse_args(["run", "--quick", "--out-dir", "C:/external/quick"])
    assert implicit.device is None
    with pytest.raises(ValueError, match="explicit --device cpu"):
        runner.validate_run_device(quick=True, device=implicit.device)
    with pytest.raises(ValueError, match="CPU-only"):
        runner.validate_run_device(quick=True, device="cuda")
    assert runner.validate_run_device(quick=True, device="cpu") == "cpu"

    row = {"id": "simple", "scope": "quick", "relative_path": "quick/simple.obj"}
    with pytest.raises(ValueError, match="CPU-only"):
        runner.build_jobs([row], "quick", device="cuda")


def test_manifest_recomputes_top_level_inputs_hash() -> None:
    runner = load_runner()
    manifest = runner.read_json(runner.DEFAULT_MANIFEST_PATH)
    runner.validate_manifest_contract(manifest)
    tampered = copy.deepcopy(manifest)
    tampered["inputs"][0]["num_faces"] += 1
    with pytest.raises(ValueError, match="inputs_sha256"):
        runner.validate_manifest_contract(tampered)
    tampered = copy.deepcopy(manifest)
    tampered["release_gate"] = {"status": "maybe"}
    with pytest.raises(ValueError, match="release_gate"):
        runner.validate_manifest_contract(tampered)


def test_license_rows_are_semantically_joined_and_gate_only_selected_scope() -> None:
    runner = load_runner()
    inputs = runner.validate_manifest_contract(runner.read_json(runner.DEFAULT_MANIFEST_PATH))
    rows = runner.load_license_rows(
        runner.DEFAULT_LICENSE_PATH,
        inputs,
        require_resolved=True,
        selected_ids={"bob"},
    )
    assert len(rows) == 50
    with pytest.raises(ValueError, match="331045_xatlas_cut"):
        runner.load_license_rows(
            runner.DEFAULT_LICENSE_PATH,
            inputs,
            require_resolved=True,
            selected_ids={row["id"] for row in inputs if row["scope"] == "broader"},
        )

    tampered = copy.deepcopy(inputs)
    bob = next(row for row in tampered if row["id"] == "bob")
    bob["relative_path"] = "compact/not-bob.obj"
    with pytest.raises(ValueError, match="processed path"):
        runner.load_license_rows(
            runner.DEFAULT_LICENSE_PATH,
            tampered,
            require_resolved=False,
        )


def test_compact_tex_preserves_original_five_column_contract() -> None:
    runner = load_runner()
    jobs = [make_job(runner, arm) for arm in runner.ARM_ORDER]
    records = [make_record(runner, job, energy=float(index + 4)) for index, job in enumerate(jobs)]
    records[3] = make_record(runner, jobs[3], status="invalid", energy=7.0)
    aggregate = runner.aggregate_records(records, jobs, "compact")
    contract = runner.table_contract(aggregate, records)
    tex = runner.format_tex(contract)
    assert all(line.count("&") == 4 for line in tex.splitlines())
    no_barrier = next(row for row in contract["rows"] if row["arm"] == "no_barrier")
    assert no_barrier["rendered"]["evidence"].startswith("1/10; 0/1")
    assert "mesh:invalid" in no_barrier["rendered"]["evidence"]


def test_broader_aggregate_separates_finite_and_valid_energy_populations() -> None:
    runner = load_runner()
    jobs = [make_job(runner, arm, scope="broader") for arm in runner.ARM_ORDER]
    records = [make_record(runner, job, energy=4.0) for job in jobs]
    records[1] = make_record(runner, jobs[1], status="invalid", energy=9.0)
    aggregate = runner.aggregate_records(records, jobs, "broader")
    no_lbo = aggregate["arms"]["no_lbo"]
    assert no_lbo["median_finite_E_SD"] == 9.0
    assert no_lbo["median_finite_E_SD_population"] == 1
    assert no_lbo["median_valid_E_SD"] is None
    assert no_lbo["median_valid_E_SD_population"] == 0


def test_state_metrics_are_recomputed_instead_of_trusting_record(tmp_path: Path) -> None:
    runner = load_runner()
    job, _row, _prepared, record, _state_path, _arrays = _strict_state_fixture(
        runner, tmp_path
    )
    runner.validate_terminal_record(record, expected_job=job, out_dir=tmp_path)
    record["metrics"]["E_SD"] += 0.01
    with pytest.raises(ValueError, match="disagrees with its state"):
        runner.validate_terminal_record(record, expected_job=job, out_dir=tmp_path)


def _state_arrays_for_job(runner, job: dict, vertices, faces, uv):
    config = runner.job_config_payload(job["scope"], job["relative_path"], job["arm"])
    k = int(config["spectral"]["k"])
    eigenvalues = np.zeros((k,), dtype=np.float64)
    eigenvectors = np.zeros((vertices.shape[0], k), dtype=np.float64)
    features = np.concatenate([vertices, eigenvectors], axis=1).astype(np.float32)
    runner._ensure_paper_import_path()
    initialization = __import__("src.initialization", fromlist=["build_warmup_target"])
    warmup_target = initialization.build_warmup_target(
        str(config["warmup"]["target"]),
        vertices,
        faces,
        eigenvectors,
        require_disk=True,
    )
    return {
        "vertices": np.asarray(vertices, dtype=np.float64),
        "faces": np.asarray(faces, dtype=np.int64),
        "uv": np.asarray(uv, dtype=np.float64),
        "features": features,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "warmup_target": np.asarray(warmup_target, dtype=np.float64),
    }


def _strict_state_fixture(runner, tmp_path: Path, arm: str = "full"):
    job = make_job(runner, arm)
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    arrays = _state_arrays_for_job(runner, job, vertices, faces, uv)
    state_path = tmp_path / "compact" / "states" / f"mesh__{arm}.npz"
    runner.atomic_write_npz(state_path, **arrays)
    metrics = __import__("src.evaluate", fromlist=["compute_metrics"]).compute_metrics(
        uv, vertices, faces
    )
    row = {
        "id": "mesh",
        "scope": "compact",
        "relative_path": "compact/mesh.obj",
        "num_faces": 1,
        "sha256": "2" * 64,
        "parsed_vertices_sha256": runner.sha256_array(vertices),
        "parsed_faces_sha256": runner.sha256_array(faces),
    }
    prepared = {
        "inputs": [row],
        "jobs": [job],
        "core": {"sha256": "5" * 64},
        "protocol": runner.protocol_contract(),
        "runner_sha256": "6" * 64,
        "environment_sha256": "7" * 64,
    }
    record = make_record(runner, job)
    record["provenance"] = runner.expected_provenance(job, row, prepared)
    record["counts"] = {"input_faces": 1, "flips": 0, "determinant_population": 1}
    record["metrics"] = {
        "E_SD": metrics["E_SD"],
        "conformal": metrics["conformal_distortion"],
        "area_var": metrics["area_distortion_var"],
        "min_det": metrics["min_det_J"],
        "max_det": metrics["max_det_J"],
        "mean_det": metrics["mean_det_J"],
    }
    record["preprocessing"]["observed_sha256"] = runner._state_preprocessing_hash(state_path)
    record["final_state"]["sha256"] = runner.sha256_file(state_path)
    return job, row, prepared, record, state_path, arrays


def _rewrite_hashed_state(runner, state_path: Path, record: dict, arrays: dict) -> None:
    runner.atomic_write_npz(state_path, **arrays)
    record["provenance"]["parsed_vertices_sha256"] = runner.sha256_array(arrays["vertices"])
    record["provenance"]["parsed_faces_sha256"] = runner.sha256_array(arrays["faces"])
    record["preprocessing"]["observed_sha256"] = runner._state_preprocessing_hash(state_path)
    record["final_state"]["sha256"] = runner.sha256_file(state_path)


@pytest.mark.parametrize(
    ("field", "mutation"),
    [
        ("features", lambda value: value[:, :-1]),
        ("features", lambda value: value.astype(np.float64)),
        ("features", lambda value: np.full_like(value, np.nan)),
        ("features", lambda value: value + np.float32(0.25)),
        ("eigenvalues", lambda value: value.reshape(-1, 1)),
        ("eigenvalues", lambda value: np.full_like(value, np.inf)),
        ("eigenvectors", lambda value: value[:-1]),
        ("warmup_target", lambda value: value[:, :1]),
        ("warmup_target", lambda value: value + 0.25),
        ("vertices", lambda value: np.full_like(value, np.nan)),
        ("faces", lambda value: value.astype(np.int32)),
        ("faces", lambda value: np.array([[0, 1, 3]], dtype=np.int64)),
        ("uv", lambda value: value.astype(np.float32)),
        ("uv", lambda value: np.full_like(value, np.nan)),
    ],
)
def test_state_contract_rejects_hashed_shape_dtype_and_finite_tamper(
    tmp_path: Path,
    field: str,
    mutation,
) -> None:
    runner = load_runner()
    job, _row, _prepared, record, state_path, arrays = _strict_state_fixture(runner, tmp_path)
    arrays[field] = mutation(arrays[field])
    _rewrite_hashed_state(runner, state_path, record, arrays)
    with pytest.raises(ValueError, match="terminal record state"):
        runner.validate_terminal_record(record, expected_job=job, out_dir=tmp_path)


def test_resume_rejects_hashed_preprocessing_shape_tamper(tmp_path: Path) -> None:
    runner = load_runner()
    job, _row, _prepared, record, state_path, arrays = _strict_state_fixture(runner, tmp_path)
    arrays["eigenvectors"] = arrays["eigenvectors"][:, :-1]
    _rewrite_hashed_state(runner, state_path, record, arrays)
    record_path = tmp_path / "compact" / "records" / "mesh__full.json"
    runner.atomic_write_json(record_path, record)
    with pytest.raises(ValueError, match="terminal record state"):
        runner.validate_resume_record(record_path, tmp_path, job, record["provenance"])


def test_no_lbo_state_contract_requires_zero_spectral_width(tmp_path: Path) -> None:
    runner = load_runner()
    job, _row, _prepared, record, _state_path, arrays = _strict_state_fixture(
        runner, tmp_path, arm="no_lbo"
    )
    assert arrays["features"].shape == (3, 3)
    assert arrays["eigenvalues"].shape == (0,)
    assert arrays["eigenvectors"].shape == (3, 0)
    runner.validate_terminal_record(record, expected_job=job, out_dir=tmp_path)


def test_collection_rejects_hashed_nonfinite_preprocessing_tamper(tmp_path: Path) -> None:
    runner = load_runner()
    job, _row, prepared, record, state_path, arrays = _strict_state_fixture(runner, tmp_path)
    arrays["warmup_target"][0, 0] = np.inf
    _rewrite_hashed_state(runner, state_path, record, arrays)
    record_path = tmp_path / "compact" / "records" / "mesh__full.json"
    runner.atomic_write_json(record_path, record)
    with pytest.raises(ValueError, match="terminal record state"):
        runner._collect_scope_records(tmp_path, "compact", [job], prepared)


@pytest.mark.parametrize(
    ("failing_stage", "patch_target"),
    [
        ("deterministic_setup", "configure_determinism"),
        ("adapter_install", "install_solver_adapters"),
    ],
)
def test_attempt_setup_failures_still_write_exact_terminal_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_stage: str,
    patch_target: str,
) -> None:
    runner = load_runner()
    job = make_job(runner)
    mesh = tmp_path / "compact" / "mesh.obj"
    mesh.parent.mkdir(parents=True)
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    vertices, faces = runner.parse_obj_indexed(mesh, normalize=True)
    row = {
        "id": "mesh",
        "scope": "compact",
        "relative_path": "compact/mesh.obj",
        "num_faces": 1,
        "sha256": runner.sha256_file(mesh),
        "parsed_vertices_sha256": runner.sha256_array(vertices),
        "parsed_faces_sha256": runner.sha256_array(faces),
    }
    prepared = {
        "core": {"sha256": "5" * 64},
        "protocol": runner.protocol_contract(),
        "runner_sha256": "6" * 64,
        "environment_sha256": "7" * 64,
    }

    if patch_target == "install_solver_adapters":
        monkeypatch.setattr(
            runner,
            "configure_determinism",
            lambda seed: runner.determinism_policy(seed),
        )
    monkeypatch.setattr(
        runner,
        patch_target,
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("synthetic setup failure")),
    )
    with pytest.raises(runner.FatalAttemptError, match=failing_stage):
        runner.run_one_job(job, row, tmp_path, tmp_path, prepared, resume=False)
    record = runner.read_json(tmp_path / "compact" / "records" / "mesh__full.json")
    assert record["result_status"] == "exception"
    assert record["failure"]["stage"] == failing_stage
    assert (tmp_path / "compact" / "records" / "mesh__full.json").is_file()


def _quick_run_args(runner, out_dir: Path):
    return runner.build_parser().parse_args(
        ["run", "--quick", "--device", "cpu", "--out-dir", str(out_dir)]
    )


def _fake_solver_modules(runner, optimizer_type, compute_metrics=None):
    from omegaconf import OmegaConf

    if compute_metrics is None:
        compute_metrics = lambda *_args, **_kwargs: {}
    return {
        "OmegaConf": OmegaConf,
        "UVOptimizer": optimizer_type,
        "compute_metrics": compute_metrics,
        "torch": SimpleNamespace(device=lambda value: value),
    }


def test_command_setup_failure_writes_one_record_and_launches_no_later_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = load_runner()
    launches = []

    def fail_determinism(_seed):
        raise RuntimeError("synthetic deterministic setup failure")

    def unexpected_install():
        launches.append("adapter")
        raise AssertionError("adapter must not launch after deterministic setup fails")

    monkeypatch.setattr(runner, "configure_determinism", fail_determinism)
    monkeypatch.setattr(runner, "install_solver_adapters", unexpected_install)
    with pytest.raises(runner.FatalAttemptError, match="determinism"):
        runner.command_run(_quick_run_args(runner, tmp_path))
    records = sorted((tmp_path / "quick" / "records").glob("*.json"))
    assert len(records) == 1
    assert launches == []
    failure = runner.read_json(records[0])["failure"]
    assert failure["stage"] == "deterministic_setup"
    assert failure["category"] == "determinism"


@pytest.mark.parametrize(
    ("stage", "message"),
    [
        ("spectral_preprocessing", "operation has no deterministic implementation"),
        ("optimization", "deterministic mode rejected this operation"),
        ("final_evaluation", "this kernel is nondeterministic on the selected device"),
    ],
)
def test_command_deterministic_operation_failure_is_durable_and_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    message: str,
) -> None:
    runner = load_runner()
    launches = []

    class FailingOptimizer:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            launches.append(stage)
            if stage != "final_evaluation":
                runner._ACTIVE_STAGE["name"] = stage
                raise RuntimeError(message)
            return {
                "vertices": np.array(
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
                ),
                "faces": np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64),
                "uv": np.zeros((4, 2)),
                "timing": {"spectral": 0.0, "optimization": 0.0},
            }

    def metrics(*_args, **_kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr(
        runner,
        "configure_determinism",
        lambda seed: runner.determinism_policy(seed),
    )
    monkeypatch.setattr(
        runner,
        "install_solver_adapters",
        lambda: _fake_solver_modules(runner, FailingOptimizer, metrics),
    )
    with pytest.raises(runner.FatalAttemptError, match="determinism"):
        runner.command_run(_quick_run_args(runner, tmp_path))
    records = sorted((tmp_path / "quick" / "records").glob("*.json"))
    assert len(records) == 1
    assert launches == [stage]
    assert runner.read_json(records[0])["failure"]["category"] == "determinism"


@pytest.mark.parametrize(
    ("exception", "expected_category"),
    [
        (MemoryError("host allocator exhausted"), "resource_exhaustion"),
        (RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB"), "resource_exhaustion"),
        (RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"), "resource_exhaustion"),
        (RuntimeError("CUDNN_STATUS_ALLOC_FAILED while selecting an algorithm"), "resource_exhaustion"),
        (RuntimeError("DefaultCPUAllocator: can't allocate memory"), "resource_exhaustion"),
        (RuntimeError("Unable to allocate 2.00 GiB for an array"), "resource_exhaustion"),
        (
            RuntimeError("deterministic algorithm failed because CUDA out of memory"),
            "resource_exhaustion",
        ),
        (RuntimeError("operation has no deterministic implementation"), "determinism"),
        (RuntimeError("ordinary convergence failure"), None),
    ],
)
def test_fatal_category_has_resource_then_determinism_precedence(
    exception: Exception,
    expected_category: str | None,
) -> None:
    runner = load_runner()
    assert runner._fatal_attempt_category(exception, "optimization") == expected_category


@pytest.mark.parametrize(
    ("message", "claimed"),
    [
        ("CUDA out of memory. Tried to allocate 1.00 GiB", "execution"),
        ("operation has no deterministic implementation", "execution"),
        ("ordinary convergence failure", "resource_exhaustion"),
    ],
)
def test_terminal_failure_category_must_match_stable_signature(
    message: str,
    claimed: str,
) -> None:
    runner = load_runner()
    job = make_job(runner)
    record = make_record(runner, job, status="exception")
    record["failure"]["message"] = message
    record["failure"]["category"] = claimed
    with pytest.raises(ValueError, match="failure category"):
        runner.validate_terminal_record(record, expected_job=job)


@pytest.mark.parametrize(
    "message",
    [
        "CUDA out of memory. Tried to allocate 1.00 GiB",
        "CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate",
    ],
)
def test_command_resource_failure_is_durable_and_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    runner = load_runner()
    launches = []

    class FailingOptimizer:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            launches.append("optimization")
            runner._ACTIVE_STAGE["name"] = "optimization"
            raise RuntimeError(message)

    monkeypatch.setattr(
        runner,
        "configure_determinism",
        lambda seed: runner.determinism_policy(seed),
    )
    monkeypatch.setattr(
        runner,
        "install_solver_adapters",
        lambda: _fake_solver_modules(runner, FailingOptimizer),
    )
    with pytest.raises(runner.FatalAttemptError, match="resource_exhaustion"):
        runner.command_run(_quick_run_args(runner, tmp_path))
    records = sorted((tmp_path / "quick" / "records").glob("*.json"))
    assert len(records) == 1
    assert launches == ["optimization"]
    assert runner.read_json(records[0])["failure"]["category"] == "resource_exhaustion"


def test_command_ordinary_execution_failures_are_recorded_and_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = load_runner()
    launches = []

    class FailingOptimizer:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            launches.append("optimization")
            runner._ACTIVE_STAGE["name"] = "optimization"
            raise RuntimeError("ordinary convergence failure")

    monkeypatch.setattr(
        runner,
        "configure_determinism",
        lambda seed: runner.determinism_policy(seed),
    )
    monkeypatch.setattr(
        runner,
        "install_solver_adapters",
        lambda: _fake_solver_modules(runner, FailingOptimizer),
    )
    assert runner.command_run(_quick_run_args(runner, tmp_path)) == 0
    records = sorted((tmp_path / "quick" / "records").glob("*.json"))
    assert len(records) == len(runner.ARM_ORDER)
    assert len(launches) == len(runner.ARM_ORDER)
    assert all(runner.read_json(path)["failure"]["category"] == "execution" for path in records)


def test_preprocessing_failure_uses_actual_stage_not_optimization_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = load_runner()
    job = make_job(runner)
    mesh = tmp_path / "compact" / "mesh.obj"
    mesh.parent.mkdir(parents=True)
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    vertices, faces = runner.parse_obj_indexed(mesh, normalize=True)
    row = {
        "id": "mesh",
        "scope": "compact",
        "relative_path": "compact/mesh.obj",
        "num_faces": 1,
        "sha256": runner.sha256_file(mesh),
        "parsed_vertices_sha256": runner.sha256_array(vertices),
        "parsed_faces_sha256": runner.sha256_array(faces),
    }
    prepared = {
        "core": {"sha256": "5" * 64},
        "protocol": runner.protocol_contract(),
        "runner_sha256": "6" * 64,
        "environment_sha256": "7" * 64,
    }

    class FailingOptimizer:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self):
            runner._ACTIVE_STAGE["name"] = "spectral_preprocessing"
            raise RuntimeError("failure text says optimization but source stage is spectral")

    monkeypatch.setattr(
        runner,
        "configure_determinism",
        lambda seed: runner.determinism_policy(seed),
    )
    monkeypatch.setattr(
        runner,
        "install_solver_adapters",
        lambda: {"UVOptimizer": FailingOptimizer, "torch": SimpleNamespace(device=lambda value: value)},
    )
    monkeypatch.setattr(
        runner,
        "_runtime_config",
        lambda *_args, **_kwargs: (SimpleNamespace(), {}, job["config_sha256"]),
    )
    record = runner.run_one_job(job, row, tmp_path, tmp_path, prepared, resume=False)
    assert record["failure"]["stage"] == "spectral_preprocessing"


def test_expected_schema_binds_every_final_evidence_layer(tmp_path: Path) -> None:
    runner = load_runner()
    expected = make_expected_document(runner)
    path = tmp_path / "expected.json"
    runner.atomic_write_json(path, expected)
    runner.validate_expected_results(path)

    for field in (
        "jobs",
        "record_sha256s",
        "state_sha256s",
        "scientific_payload_sha256s",
        "aggregate",
        "table_contract",
        "tex",
    ):
        tampered = copy.deepcopy(expected)
        del tampered["scopes"]["compact"][field]
        runner.atomic_write_json(path, tampered)
        with pytest.raises(ValueError, match=field):
            runner.validate_expected_results(path)


def test_paper_verify_rejects_unrelated_expected_jobs_and_missing_local_artifacts(
    tmp_path: Path,
) -> None:
    runner = load_runner()
    expected = make_expected_document(runner)
    path = tmp_path / "expected.json"
    runner.atomic_write_json(path, expected)
    args = runner.build_parser().parse_args(
        [
            "verify",
            "--scope",
            "compact",
            "--out-dir",
            str(tmp_path / "missing-frozen-output"),
            "--expected-results",
            str(path),
        ]
    )
    with pytest.raises(FileNotFoundError, match="local frozen artifacts"):
        runner.command_verify(args)

    actual_scope = copy.deepcopy(expected["scopes"]["compact"])
    unrelated_scope = copy.deepcopy(actual_scope)
    unrelated_scope["jobs"]["content"][0]["device"] = "cuda:1"
    unrelated_scope["jobs"]["sha256"] = runner.sha256_bytes(
        runner.canonical_json_bytes(unrelated_scope["jobs"]["content"])
    )
    with pytest.raises(ValueError, match="jobs"):
        runner.compare_scope_evidence(actual_scope, unrelated_scope, "compact")


def test_paper_verify_binds_real_local_compact_artifact_chain(tmp_path: Path) -> None:
    runner = load_runner()
    manifest = runner.read_json(runner.DEFAULT_MANIFEST_PATH)
    rows = [copy.deepcopy(row) for row in manifest["inputs"] if row["scope"] == "compact"]
    jobs = [job.to_dict() for job in runner.build_jobs(rows, "compact", device="cuda")]
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    runner._ensure_paper_import_path()
    metrics = __import__("src.evaluate", fromlist=["compute_metrics"]).compute_metrics(uv, vertices, faces)
    for row in rows:
        row["sha256"] = "2" * 64
        row["parsed_vertices_sha256"] = runner.sha256_array(vertices)
        row["parsed_faces_sha256"] = runner.sha256_array(faces)
        row["num_vertices"] = 3
        row["num_faces"] = 1
        row["num_components"] = 1
    prepared = {
        "schema_version": runner.PREPARED_SCHEMA_VERSION,
        "kind": "geoint_component_ablation_prepared",
        "scope": "compact",
        "paper_evidence": True,
        "inputs": rows,
        "jobs": jobs,
        "core": {"sha256": "5" * 64},
        "protocol": runner.protocol_contract(),
        "runner_sha256": runner.sha256_file(runner.RUNNER_PATH),
        "environment_sha256": "7" * 64,
    }
    runner.atomic_write_json(tmp_path / "prepared_manifest.json", prepared)
    row_by_id = {row["id"]: row for row in rows}
    records = []
    for job in jobs:
        state_path = tmp_path / job["scope"] / "states" / f"{job['input_id']}__{job['arm']}.npz"
        runner.atomic_write_npz(
            state_path,
            **_state_arrays_for_job(runner, job, vertices, faces, uv),
        )
        record = make_record(runner, job)
        record["provenance"] = runner.expected_provenance(job, row_by_id[job["input_id"]], prepared)
        record["counts"] = {"input_faces": 1, "flips": 0, "determinant_population": 1}
        record["metrics"] = {
            "E_SD": metrics["E_SD"],
            "conformal": metrics["conformal_distortion"],
            "area_var": metrics["area_distortion_var"],
            "min_det": metrics["min_det_J"],
            "max_det": metrics["max_det_J"],
            "mean_det": metrics["mean_det_J"],
        }
        record["preprocessing"]["observed_sha256"] = runner._state_preprocessing_hash(state_path)
        record["final_state"]["sha256"] = runner.sha256_file(state_path)
        record_path = tmp_path / job["scope"] / "records" / f"{job['input_id']}__{job['arm']}.json"
        runner.atomic_write_json(record_path, record)
        records.append(record)
    runner.write_scope_outputs(tmp_path, "compact", jobs, records)

    expected = make_expected_document(runner)
    expected["scopes"]["compact"] = runner.scope_evidence(tmp_path, "compact", jobs, records)
    files = {}
    for evidence in expected["scopes"].values():
        files.update(evidence["record_sha256s"])
        files.update(evidence["state_sha256s"])
    expected["frozen_artifacts"] = {
        "files": files,
        "ledger_sha256": runner.sha256_bytes(runner.canonical_json_bytes(files)),
    }
    expected_path = tmp_path / "expected.json"
    runner.atomic_write_json(expected_path, expected)
    pristine_expected = copy.deepcopy(expected)
    args = runner.build_parser().parse_args(
        [
            "verify",
            "--scope",
            "compact",
            "--out-dir",
            str(tmp_path),
            "--expected-results",
            str(expected_path),
        ]
    )
    assert runner.command_verify(args) == 0

    expected["scopes"]["compact"]["record_sha256s"]["compact/records/hand__full.json"] = "f" * 64
    files = {}
    for evidence in expected["scopes"].values():
        files.update(evidence["record_sha256s"])
        files.update(evidence["state_sha256s"])
    expected["frozen_artifacts"] = {
        "files": files,
        "ledger_sha256": runner.sha256_bytes(runner.canonical_json_bytes(files)),
    }
    runner.atomic_write_json(expected_path, expected)
    with pytest.raises(ValueError, match="record_sha256s"):
        runner.command_verify(args)

    runner.atomic_write_json(expected_path, pristine_expected)
    state_path = tmp_path / "compact" / "states" / "hand__full.npz"
    with np.load(state_path, allow_pickle=False) as data:
        arrays = {name: np.ascontiguousarray(data[name]) for name in runner.STATE_ARRAYS}
    arrays["features"] = arrays["features"][:, :-1]
    runner.atomic_write_npz(state_path, **arrays)
    record_path = tmp_path / "compact" / "records" / "hand__full.json"
    record = runner.read_json(record_path)
    record["preprocessing"]["observed_sha256"] = runner._state_preprocessing_hash(state_path)
    record["final_state"]["sha256"] = runner.sha256_file(state_path)
    runner.atomic_write_json(record_path, record)
    with pytest.raises(ValueError, match="state array features"):
        runner.command_verify(args)


def test_known_reference_stack_and_xatlas_limitation_are_documented() -> None:
    root = Path(__file__).resolve().parents[3]
    docs = (root / "docs" / "paper_reproducibility.md").read_text(encoding="utf-8")
    readme = (root / "paper" / "README.md").read_text(encoding="utf-8")
    required_stack = (
        "Windows 11",
        "RTX 5070 Laptop GPU",
        "596.08",
        "PyTorch 2.11",
        "CUDA 12.8",
    )
    for token in required_stack:
        assert token in docs
    assert "77948_xatlas_cut" in docs
    assert "xatlas 0.0.11" in docs
    assert "differs from the historical cut" in docs
    assert "77948_xatlas_cut" in readme
    assert "xatlas 0.0.11" in readme
    assert "runtime and disk" in docs.lower()


def test_resume_metric_import_does_not_block_later_adapter_install() -> None:
    paper_dir = RUNNER_PATH.parents[2]
    program = f"""
import importlib.util
import sys
sys.path.insert(0, {str(paper_dir)!r})
spec = importlib.util.spec_from_file_location('geoint_resume_regression', {str(RUNNER_PATH)!r})
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
import src.evaluate
assert 'src.optimize' not in sys.modules
module.install_solver_adapters()
"""
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=paper_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    "unsafe",
    (
        "",
        ".",
        "../escape.json",
        "a//b.json",
        "a\\b.json",
        "/absolute.json",
        "C:/drive.json",
        "a:stream",
        "a/CON.json",
        "a/trailing. ",
        "a/control\x1f.json",
        "a/cafe\u0301.json",
    ),
)
def test_task8_bundle_paths_reject_unsafe_and_non_nfc_names(unsafe: str) -> None:
    runner = load_runner()
    with pytest.raises(ValueError, match="bundle path"):
        runner.validate_bundle_relative_path(unsafe)
    assert runner.validate_bundle_relative_path("compact/records/mesh__full.json") == "compact/records/mesh__full.json"


def test_task8_manifest_checksum_is_verified_before_json_parsing(tmp_path: Path) -> None:
    runner = load_runner()
    manifest = tmp_path / "bundle.json"
    manifest.write_bytes(b"{not-json")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        runner.load_evidence_manifest(manifest, "0" * 64)
    digest = runner.sha256_file(manifest)
    with pytest.raises(ValueError, match="strict JSON"):
        runner.load_evidence_manifest(manifest, digest)


def test_task8_manifest_paths_reject_case_aliases_and_unsorted_entries() -> None:
    runner = load_runner()
    entries = [
        {"path": "compact/records/A__full.json", "bytes": 1, "sha256": "a" * 64, "role": "compact_record", "scope": "compact", "job_key": "compact:A:full"},
        {"path": "compact/records/a__full.json", "bytes": 1, "sha256": "b" * 64, "role": "compact_record", "scope": "compact", "job_key": "compact:a:full"},
    ]
    with pytest.raises(ValueError, match="case-folded"):
        runner.validate_bundle_file_entries(entries, require_population=False)
    entries = [
        {"path": "compact/records/z__full.json", "bytes": 1, "sha256": "a" * 64, "role": "compact_record", "scope": "compact", "job_key": "compact:z:full"},
        {"path": "compact/records/a__full.json", "bytes": 1, "sha256": "b" * 64, "role": "compact_record", "scope": "compact", "job_key": "compact:a:full"},
    ]
    with pytest.raises(ValueError, match="UTF-8 ordinal"):
        runner.validate_bundle_file_entries(entries, require_population=False)


def test_task8_exclusive_atomic_writer_never_replaces_existing_bytes(tmp_path: Path) -> None:
    runner = load_runner()
    destination = tmp_path / "scope" / "table.json"
    destination.parent.mkdir()
    runner.exclusive_atomic_write(destination, b"first")
    with pytest.raises(FileExistsError):
        runner.exclusive_atomic_write(destination, b"second")
    assert destination.read_bytes() == b"first"

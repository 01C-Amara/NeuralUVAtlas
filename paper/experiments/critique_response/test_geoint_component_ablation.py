"""Focused contracts for the public GeoInt component-ablation runner."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT_DIR = Path(__file__).resolve().parent
RUNNER_PATH = SCRIPT_DIR / "run_geoint_component_ablation.py"
CUT_SCRIPT_PATH = SCRIPT_DIR.parents[1] / "scripts" / "cut_mesh_with_xatlas.py"
GALLERY_SCRIPT_PATH = SCRIPT_DIR.parents[1] / "scripts" / "render_geoint_input_gallery.py"


def load_runner():
    assert RUNNER_PATH.exists(), "public GeoInt runner is missing"
    spec = importlib.util.spec_from_file_location("geoint_public_runner", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_cut_script():
    spec = importlib.util.spec_from_file_location("geoint_xatlas_cut", CUT_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_gallery_script():
    assert GALLERY_SCRIPT_PATH.exists(), "public GeoInt gallery helper is missing"
    spec = importlib.util.spec_from_file_location("geoint_gallery", GALLERY_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def strict_job(runner, arm: str = "full", *, input_id: str = "hand") -> dict:
    row = {"id": input_id, "scope": "compact", "relative_path": f"compact/{input_id}.obj"}
    return next(job.to_dict() for job in runner.build_jobs([row], "compact", "cuda") if job.arm == arm)


def strict_record(runner, job: dict, status: str) -> dict:
    finite = status in {"valid", "invalid"}
    completed = status != "exception"
    valid = status == "valid"
    metrics = {
        "E_SD": 2.0 if finite else None,
        "conformal": 1.0 if finite else None,
        "area_var": 0.1 if finite else None,
        "min_det": 0.1 if valid else (-0.1 if finite else None),
        "max_det": 1.0 if finite else None,
        "mean_det": 0.5 if finite else None,
    }
    return {
        "schema_version": runner.RECORD_SCHEMA_VERSION,
        "job": dict(job),
        "provenance": {
            "input_sha256": "a" * 64,
            "parsed_vertices_sha256": "b" * 64,
            "parsed_faces_sha256": "c" * 64,
            "config_sha256": job["config_sha256"],
            "core_sha256": "d" * 64,
            "runner_sha256": "e" * 64,
            "environment_sha256": "f" * 64,
            "preprocessing_sha256": "1" * 64,
        },
        "outcome": "exception" if status == "exception" else "completed",
        "result_status": status,
        "completed": completed,
        "finite": finite,
        "valid": valid,
        "counts": {
            "input_faces": 10,
            "flips": 0 if valid else (1 if finite else None),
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
            "observed_sha256": "2" * 64 if completed else None,
        },
        "final_state": (
            {
                "relative_path": f"compact/states/{job['input_id']}__{job['arm']}.npz",
                "sha256": "3" * 64,
                "arrays": list(runner.STATE_ARRAYS),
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


def strict_state_arrays(runner, job: dict, vertices, faces, uv) -> dict:
    config = runner.job_config_payload(job["scope"], job["relative_path"], job["arm"])
    k = int(config["spectral"]["k"])
    eigenvalues = np.zeros((k,), dtype=np.float64)
    eigenvectors = np.zeros((vertices.shape[0], k), dtype=np.float64)
    runner._ensure_paper_import_path()
    initialization = __import__("src.initialization", fromlist=["build_warmup_target"])
    target = initialization.build_warmup_target(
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
        "features": np.concatenate([vertices, eigenvectors], axis=1).astype(np.float32),
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "warmup_target": np.asarray(target, dtype=np.float64),
    }


def test_six_arm_contract_and_job_counts() -> None:
    runner = load_runner()
    assert runner.ARM_ORDER == (
        "full",
        "no_lbo",
        "no_tutte",
        "no_barrier",
        "no_rejection",
        "neither",
    )
    assert runner.ARM_OVERRIDES["no_lbo"] == {"spectral.k": 0}
    assert runner.ARM_OVERRIDES["no_tutte"] == {
        "optimization.warmup_iterations": 0,
        "warmup.residual_target": False,
        "warmup.target": "spectral",
    }
    rows = [
        {"id": name, "scope": "compact", "relative_path": f"compact/{name}.obj"}
        for name in ("hand", "bob", "camel")
    ]
    rows += [
        {"id": f"mesh-{index:02d}", "scope": "broader", "relative_path": f"broader/{index:02d}.obj"}
        for index in range(47)
    ]
    assert len(runner.build_jobs(rows, "compact", device="cuda")) == 18
    assert len(runner.build_jobs(rows, "broader", device="cuda")) == 282


def test_task7_scientific_smoke_scope_and_clean_attempt_contract() -> None:
    runner = load_runner()
    assert runner.EXPECTED_SCOPE_ATTEMPTS == {
        "smoke": 9,
        "compact": 18,
        "broader": 282,
    }
    assert runner.EXPECTED_CLEAN_ATTEMPTS == 309

    manifest = runner.read_json(runner.DEFAULT_MANIFEST_PATH)
    rows = runner.validate_manifest_contract(manifest)
    jobs = [job.to_dict() for job in runner.build_scientific_smoke_jobs(rows)]
    assert [(job["input_id"], job["arm"]) for job in jobs] == [
        *(("331045_xatlas_cut", arm) for arm in runner.ARM_ORDER),
        ("59333_xatlas_cut", "full"),
        ("59333_xatlas_cut", "no_lbo"),
        ("59333_xatlas_cut", "no_tutte"),
    ]
    assert [job["iterations"] for job in jobs] == [20] * 9
    assert [job["warmup_iterations"] for job in jobs] == [10, 10, 0, 10, 10, 10, 10, 10, 0]
    assert {job["seed"] for job in jobs} == {17}
    assert {job["scope"] for job in jobs} == {"smoke"}
    assert all(job["quick"] is False and job["paper_evidence"] is False for job in jobs)

    quick_row = {"id": "simple", "scope": "quick", "relative_path": "quick/simple.obj"}
    quick_jobs = runner.build_jobs([quick_row], "quick", device="cpu")
    assert len(quick_jobs) == 6
    assert all(job.quick is True and job.paper_evidence is False for job in quick_jobs)
    assert "quick" not in runner.EXPECTED_SCOPE_ATTEMPTS
    assert runner._selected_scopes("all") == ("smoke", "compact", "broader")
    assert sum(runner.EXPECTED_SCOPE_ATTEMPTS[scope] for scope in runner._selected_scopes("all")) == 309
    parser = runner.build_parser()
    assert parser.parse_args(["prepare", "--scope", "smoke", "--input-root", "C:/inputs", "--out-dir", "C:/out"]).scope == "smoke"
    assert parser.parse_args(["run", "--scope", "smoke", "--input-root", "C:/inputs", "--out-dir", "C:/out"]).scope == "smoke"


def test_task7_manifest_has_exact_disjoint_scoped_input_identity() -> None:
    runner = load_runner()
    rows = runner.validate_manifest_contract(runner.read_json(runner.DEFAULT_MANIFEST_PATH))
    compact = [row for row in rows if row["scope"] == "compact"]
    broader = [row for row in rows if row["scope"] == "broader"]
    compact_ids = [row["id"] for row in compact]
    broader_ids = [row["id"] for row in broader]
    assert compact_ids == ["hand", "bob", "camel"]
    assert len(broader_ids) == len(set(broader_ids)) == 47
    assert set(compact_ids).isdisjoint(broader_ids)
    assert len(set(compact_ids + broader_ids)) == 50
    assert sum(row["num_components"] for row in broader) == 1443
    assert all(row["relative_path"].startswith(f"{row['scope']}/") for row in rows)
    assert {"331045_xatlas_cut", "59333_xatlas_cut"} <= set(broader_ids)


def test_task7_cli_requires_external_output_and_trusted_evidence_paths() -> None:
    runner = load_runner()
    parser = runner.build_parser()
    args = parser.parse_args(
        [
            "tables",
            "--evidence-root",
            "C:/external/evidence",
            "--evidence-manifest",
            "C:/external/bundle.json",
            "--evidence-manifest-sha256",
            "a" * 64,
            "--output-dir",
            "C:/external/tables",
        ]
    )
    assert args.command == "tables"
    assert args.evidence_root == "C:/external/evidence"
    assert args.evidence_manifest == "C:/external/bundle.json"
    assert args.evidence_manifest_sha256 == "a" * 64
    assert args.output_dir == "C:/external/tables"

    for command in ("prepare", "run", "aggregate", "verify"):
        with pytest.raises(SystemExit):
            parser.parse_args([command])
    with pytest.raises(SystemExit):
        parser.parse_args(["tables"])


def test_only_declared_arm_differences_are_accepted() -> None:
    runner = load_runner()
    reference = {
        "spectral": {"k": 16},
        "warmup": {"target": "tutte", "residual_target": True},
        "optimization": {
            "warmup_iterations": 200,
            "alpha_0": 10.0,
            "alpha_min": 0.1,
            "reject_flips": True,
            "lr": 5.0e-4,
        },
    }
    no_lbo = runner.config_for_arm(reference, "no_lbo")
    runner.validate_arm_config(reference, no_lbo, "no_lbo")
    no_lbo["optimization"]["lr"] = 1.0e-3
    with pytest.raises(ValueError, match="undeclared configuration difference"):
        runner.validate_arm_config(reference, no_lbo, "no_lbo")


def test_obj_parser_preserves_texture_indices_and_negative_indices(tmp_path: Path) -> None:
    runner = load_runner()
    seam_obj = tmp_path / "bob_like.obj"
    seam_obj.write_text(
        "\n".join(
            [
                "v 0 0 0",
                "v 1 0 0",
                "v 1 1 0",
                "v 0 1 0",
                "vt 0 0",
                "vt 1 0",
                "vt 1 1",
                "vt 0 0",
                "vt 0 1",
                "f 1/1 2/2 3/3",
                "f 1/4 3/3 4/5",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    vertices, faces = runner.parse_obj_indexed(seam_obj, normalize=False)
    assert vertices.shape == (5, 3)
    np.testing.assert_array_equal(faces, [[0, 1, 2], [3, 2, 4]])
    np.testing.assert_array_equal(vertices[0], vertices[3])

    negative_obj = tmp_path / "negative.obj"
    negative_obj.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "f -4 -3 -2\nf -4 -2 -1\n",
        encoding="utf-8",
    )
    _, negative_faces = runner.parse_obj_indexed(negative_obj, normalize=False)
    np.testing.assert_array_equal(negative_faces, [[0, 1, 2], [0, 2, 3]])


def test_obj_parser_triangulates_polygons_in_token_order(tmp_path: Path) -> None:
    runner = load_runner()
    path = tmp_path / "quad.obj"
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n",
        encoding="utf-8",
    )
    _, faces = runner.parse_obj_indexed(path)
    np.testing.assert_array_equal(faces, [[0, 1, 2], [0, 2, 3]])


def test_multicomponent_lbo_scatter_uses_exact_indices() -> None:
    runner = load_runner()
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    calls = []

    def laplacian(component_vertices, component_faces):
        calls.append(np.asarray(component_faces).copy())
        return component_vertices.shape[0], component_vertices.shape[0]

    def eigenfunctions(stiffness, _mass, k):
        marker = float(len(calls))
        return np.arange(k, dtype=float), np.full((stiffness, k), marker)

    spectral = SimpleNamespace(
        compute_cotangent_laplacian=laplacian,
        compute_lbo_eigenfunctions=eigenfunctions,
    )
    _, eigenvectors = runner.compute_lbo_multicomponent_exact(
        vertices,
        faces,
        1,
        spectral_module=spectral,
    )
    np.testing.assert_array_equal(eigenvectors[:3], 1.0)
    np.testing.assert_array_equal(eigenvectors[3:], 2.0)
    assert len(calls) == 3


@pytest.mark.parametrize(
    "relative",
    ["C:/paper.obj", "C:\\paper.obj", "/paper.obj", "../paper.obj", "a//b.obj", "a/./b.obj", "a\\b.obj", ""],
)
def test_input_paths_reject_unsafe_names(tmp_path: Path, relative: str) -> None:
    runner = load_runner()
    with pytest.raises(ValueError):
        runner.resolve_input_path(tmp_path, relative)


def test_input_paths_reject_symlink_escape(tmp_path: Path) -> None:
    runner = load_runner()
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.obj"
    outside.write_text("v 0 0 0\n", encoding="utf-8")
    link = root / "escape.obj"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ValueError, match="outside input root"):
        runner.resolve_input_path(root, "escape.obj")


def test_strict_json_sanitizes_nonfinite_values(tmp_path: Path) -> None:
    runner = load_runner()
    path = tmp_path / "record.json"
    runner.atomic_write_json(path, {"finite": 1.0, "nan": float("nan"), "inf": float("inf")})
    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"finite": 1.0, "inf": None, "nan": None}
    path.write_text('{"bad": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-standard JSON constant"):
        runner.read_json(path)


def test_manifest_contract_has_exact_scope_counts_and_components() -> None:
    runner = load_runner()
    manifest = runner.read_json(runner.DEFAULT_MANIFEST_PATH)
    rows = runner.validate_manifest_contract(manifest)
    assert [row["id"] for row in rows[:3]] == ["hand", "bob", "camel"]
    assert sum(row["scope"] == "compact" for row in rows) == 3
    assert sum(row["scope"] == "broader" for row in rows) == 47
    assert sum(row["num_components"] for row in rows if row["scope"] == "broader") == 1443


def test_repository_license_csv_matches_manifest_and_keeps_paper_gate_closed() -> None:
    runner = load_runner()
    manifest = runner.read_json(runner.DEFAULT_MANIFEST_PATH)
    input_rows = runner.validate_manifest_contract(manifest)
    license_rows = runner.load_license_rows(
        runner.DEFAULT_LICENSE_PATH,
        input_rows,
        require_resolved=False,
    )
    assert len(license_rows) == 50
    assert [row["input_id"] for row in license_rows] == [row["id"] for row in input_rows]
    with pytest.raises(ValueError, match="unresolved license or historical preprocessing"):
        runner.load_license_rows(
            runner.DEFAULT_LICENSE_PATH,
            input_rows,
            require_resolved=True,
        )


def test_resume_requires_exact_terminal_record_and_state(tmp_path: Path) -> None:
    runner = load_runner()
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    state = tmp_path / "compact" / "states" / "hand__full.npz"
    state.parent.mkdir(parents=True)
    job = strict_job(runner)
    runner.atomic_write_npz(state, **strict_state_arrays(runner, job, vertices, faces, uv))
    provenance = {
        "input_sha256": "a" * 64,
        "parsed_vertices_sha256": runner.sha256_array(vertices),
        "parsed_faces_sha256": runner.sha256_array(faces),
        "config_sha256": job["config_sha256"],
        "core_sha256": "d" * 64,
        "runner_sha256": "e" * 64,
        "environment_sha256": "f" * 64,
        "preprocessing_sha256": "1" * 64,
    }
    runner._ensure_paper_import_path()
    metrics = __import__("src.evaluate", fromlist=["compute_metrics"]).compute_metrics(uv, vertices, faces)
    record = strict_record(runner, job, "valid")
    record["provenance"] = dict(provenance)
    record["counts"] = {"input_faces": 1, "flips": 0, "determinant_population": 1}
    record["metrics"] = {
        "E_SD": metrics["E_SD"],
        "conformal": metrics["conformal_distortion"],
        "area_var": metrics["area_distortion_var"],
        "min_det": metrics["min_det_J"],
        "max_det": metrics["max_det_J"],
        "mean_det": metrics["mean_det_J"],
    }
    record["final_state"]["sha256"] = runner.sha256_file(state)
    record["preprocessing"]["observed_sha256"] = runner._state_preprocessing_hash(state)
    record_path = tmp_path / "compact" / "records" / "hand__full.json"
    runner.atomic_write_json(record_path, record)
    assert runner.validate_resume_record(record_path, tmp_path, job, provenance) == record
    record["provenance"]["core_sha256"] = "c" * 64
    runner.atomic_write_json(record_path, record)
    with pytest.raises(ValueError, match="provenance"):
        runner.validate_resume_record(record_path, tmp_path, job, provenance)


def test_preprocessing_state_fails_closed_when_capture_is_missing() -> None:
    runner = load_runner()
    result = {
        "eigenvalues": np.zeros(0),
        "eigenvectors": np.zeros((3, 0)),
        "warmup_target": np.zeros((3, 2)),
    }
    with pytest.raises(RuntimeError, match="preprocessing capture"):
        runner.collect_preprocessing_arrays({}, result)
    arrays = runner.collect_preprocessing_arrays({"features": np.zeros((3, 3))}, result)
    assert set(arrays) == {"features", "eigenvalues", "eigenvectors", "warmup_target"}


def test_aggregation_retains_every_attempt_denominator() -> None:
    runner = load_runner()
    jobs = [strict_job(runner, arm) for arm in runner.ARM_ORDER]
    records = []
    for index, job in enumerate(jobs):
        status = ("valid", "invalid", "non_finite", "exception", "valid", "invalid")[index]
        records.append(strict_record(runner, job, status))
    aggregate = runner.aggregate_records(records, jobs, "compact")
    for arm in runner.ARM_ORDER:
        assert aggregate["arms"][arm]["tried"] == 1
    assert aggregate["arms"]["no_tutte"]["finite"] == 0
    assert aggregate["arms"]["no_barrier"]["completed"] == 0
    assert aggregate["arms"]["no_tutte"]["flips_population_faces"] == 0


def test_aggregation_rejects_missing_duplicate_and_unexpected_records() -> None:
    runner = load_runner()
    job = strict_job(runner)
    record = strict_record(runner, job, "valid")
    with pytest.raises(ValueError, match="missing"):
        runner.match_records_to_jobs([], [job])
    with pytest.raises(ValueError, match="duplicate"):
        runner.match_records_to_jobs([record, record], [job])
    unexpected_job = {**job, "arm": "unknown"}
    unexpected = {**record, "job": unexpected_job}
    with pytest.raises(ValueError, match="unexpected"):
        runner.match_records_to_jobs([unexpected], [job])


def test_factorial_and_component_sets_are_not_conflated() -> None:
    runner = load_runner()
    assert runner.SAFETY_ARMS == ("full", "no_barrier", "no_rejection", "neither")
    assert runner.COMPONENT_ARMS == ("no_lbo", "no_tutte")
    with pytest.raises(ValueError, match="safety arms"):
        runner.safety_factorial({arm: 1.0 for arm in runner.ARM_ORDER})
    effects = runner.safety_factorial({arm: 1.0 for arm in runner.SAFETY_ARMS})
    assert set(effects) == {"barrier_main_effect", "rejection_main_effect", "interaction"}


def test_legacy_expected_results_are_rejected(tmp_path: Path) -> None:
    runner = load_runner()
    compact_tex = "Full & 1.000 \\\\\n"
    expected = {
        "schema_version": runner.EXPECTED_SCHEMA_VERSION,
        "kind": "geoint_component_ablation_expected_results",
        "research_evidence_runner_sha256": "a" * 64,
        "public_runner_sha256": "b" * 64,
        "frozen_artifacts": {"ledger_sha256": "c" * 64, "files": []},
        "scientific_identity": {"payload_sha256s": {}},
        "rerun_tolerances": {"E_SD": {"atol": 1e-6, "rtol": 1e-5}},
        "tables": {
            "compact": {"tex": compact_tex, "sha256": runner.sha256_bytes(compact_tex.encode())},
            "broader": {"tex": "", "sha256": runner.sha256_bytes(b"")},
        },
    }
    path = tmp_path / "expected.json"
    runner.atomic_write_json(path, expected)
    with pytest.raises(ValueError, match="strict final-evidence schema"):
        runner.validate_expected_results(path)


def test_parser_exposes_five_subcommands_and_quick_contract() -> None:
    runner = load_runner()
    parser = runner.build_parser()
    for name in ("prepare", "run", "aggregate", "verify", "tables"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([name, "--help"])
        assert exc.value.code == 0
    args = parser.parse_args(["run", "--quick", "--device", "cpu", "--out-dir", "C:/external/quick"])
    assert args.command == "run" and args.quick is True
    assert args.input_root is None


def test_xatlas_cut_protocol_pins_every_option() -> None:
    cut = load_cut_script()
    protocol = cut.xatlas_protocol()
    assert protocol["package"] == "xatlas==0.0.11"
    assert protocol["chart"] == {
        "fix_winding": False,
        "max_boundary_length": 0.0,
        "max_chart_area": 0.0,
        "max_cost": 2.0,
        "max_iterations": 1,
        "normal_deviation_weight": 2.0,
        "normal_seam_weight": 4.0,
        "roundness_weight": 0.01,
        "straightness_weight": 6.0,
        "texture_seam_weight": 0.5,
        "use_input_mesh_uvs": False,
    }
    assert protocol["pack"] == {
        "bilinear": True,
        "blockAlign": False,
        "bruteForce": False,
        "create_image": False,
        "max_chart_size": 0,
        "padding": 0,
        "resolution": 0,
        "rotate_charts": True,
        "rotate_charts_to_axis": True,
        "texels_per_unit": 0.0,
    }


def test_xatlas_failure_text_does_not_persist_local_paths(tmp_path: Path) -> None:
    cut = load_cut_script()
    private_path = tmp_path / "private" / "mesh.obj"
    message = cut.safe_error(ValueError(f"failed at {private_path}"), [private_path, tmp_path])
    assert str(tmp_path) not in message and tmp_path.as_posix() not in message
    assert "<path>" in message


def test_gallery_layout_is_exactly_47_inputs_plus_two_legends() -> None:
    gallery = load_gallery_script()
    runner = load_runner()
    rows = gallery.load_broader_rows(runner.DEFAULT_MANIFEST_PATH)
    cells = gallery.layout_cells(rows)
    assert len(rows) == 47 and len(cells) == 49
    assert [cell["kind"] for cell in cells[:47]] == ["input"] * 47
    assert [cell["id"] for cell in cells[:47]] == [row["id"] for row in rows]
    assert [cell["kind"] for cell in cells[47:]] == ["legend", "legend"]
    assert sum(row["num_components"] for row in rows) == 1443

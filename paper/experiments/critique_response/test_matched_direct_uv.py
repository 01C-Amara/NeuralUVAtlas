from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.direct_optimize import DirectUVOptimizer
from experiments.critique_response.run_matched_direct_uv import (
    PUBLICATION_MANIFEST_SHA256,
    _fmt,
    _prepare_output,
    _validate_publication_run_manifest,
    aggregate_records,
    environment_fingerprint,
    latex_table,
    publication_ready_requested,
    protocol_from_config,
    validate_publication_records,
)


ROOT = Path(__file__).resolve().parents[2]


def _write_square(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "v 0 0 0",
                "v 1 0 0",
                "v 1 1 0",
                "v 0 1 0",
                "f 1 2 3",
                "f 1 3 4",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _tiny_config(mesh_path: Path):
    cfg = OmegaConf.load(ROOT / "configs" / "default.yaml")
    return OmegaConf.merge(
        cfg,
        {
            "mesh": {"path": str(mesh_path), "require_disk": True},
            "optimization": {
                "num_iterations": 4,
                "warmup_iterations": 2,
                "lr": 1.0e-4,
                "early_stop": {"enabled": False},
            },
            "logging": {"output_dir": None, "log_interval": 1000},
            "visualization": {"save_figures": False},
        },
    )


def test_direct_control_starts_at_tutte_and_uses_reported_phase_budget(tmp_path: Path) -> None:
    mesh_path = tmp_path / "square.obj"
    _write_square(mesh_path)

    result = DirectUVOptimizer(_tiny_config(mesh_path), torch.device("cpu")).run()

    np.testing.assert_allclose(result["initial_uv"], result["warmup_target"], atol=0.0)
    assert [row["phase"] for row in result["history"]] == [
        "warmup",
        "warmup",
        "energy",
        "energy",
    ]
    assert all(isinstance(row["step_rejected"], bool) for row in result["history"])
    assert result["accepted_steps"] + result["rejected_steps"] == 4
    assert result["final_iteration"] == 4
    assert set(result["timing"]) >= {
        "initialization",
        "warmup",
        "energy",
        "optimization",
        "total",
    }


def test_protocol_signature_contains_every_matched_control_setting(tmp_path: Path) -> None:
    mesh_path = tmp_path / "square.obj"
    _write_square(mesh_path)
    signature = protocol_from_config(_tiny_config(mesh_path))

    assert signature == {
        "normalization": True,
        "require_disk": True,
        "warmup_target": "tutte",
        "warmup_mode": "pretrain",
        "warmup_weight": 1.0,
        "fit_output_layer": False,
        "residual_target": True,
        "spectral_k": 16,
        "spectral_normalize": True,
        "model_hidden_dim": 256,
        "model_num_layers": 5,
        "model_omega_0": 15.0,
        "loss_reduction": "area_mean",
        "stable_energy": True,
        "epsilon_j": 1.0e-4,
        "num_iterations": 4,
        "warmup_iterations": 2,
        "lr": 1.0e-4,
        "lr_min": 1.0e-6,
        "alpha_0": 10.0,
        "alpha_min": 0.1,
        "alpha_decay_rate": 5.0,
        "determinant_margin": 1.0e-3,
        "reject_flips": True,
        "backtrack_factor": 0.5,
        "min_lr": 1.0e-8,
        "max_grad_norm": 1.0,
        "early_stop_enabled": False,
        "early_stop_monitor": "E_SD",
        "early_stop_min_iterations": 750,
        "early_stop_patience": 100,
        "early_stop_rel_delta": 1.0e-4,
        "early_stop_check_every": 50,
        "early_stop_require_valid": True,
    }


def test_aggregation_keeps_failed_attempts_in_denominators() -> None:
    records = [
        {
            "scope": "compact",
            "input_id": "a",
            "method": "neural",
            "status": "completed",
            "finite": True,
            "valid": True,
            "metrics": {"E_SD": 4.0, "min_det_J": 0.2, "num_flipped": 0},
            "evaluated_triangles": 10,
            "timing": {"optimization": 2.0, "end_to_end": 3.0, "warmup": 0.5, "energy": 1.5},
            "accepted_steps": 9,
            "rejected_steps": 1,
            "final_iteration": 10,
        },
        {
            "scope": "compact",
            "input_id": "b",
            "method": "neural",
            "status": "completed",
            "finite": True,
            "valid": False,
            "metrics": {"E_SD": 8.0, "min_det_J": -0.1, "num_flipped": 2},
            "evaluated_triangles": 20,
            "timing": {"optimization": 4.0, "end_to_end": 5.0, "warmup": 0.7, "energy": 3.3},
            "accepted_steps": 8,
            "rejected_steps": 2,
            "final_iteration": 10,
        },
        {
            "scope": "compact",
            "input_id": "a",
            "method": "direct",
            "status": "completed",
            "finite": True,
            "valid": True,
            "metrics": {"E_SD": 5.0, "min_det_J": 0.1, "num_flipped": 0},
            "evaluated_triangles": 10,
            "timing": {"optimization": 1.0, "end_to_end": 1.5, "warmup": 0.2, "energy": 0.8},
            "accepted_steps": 10,
            "rejected_steps": 0,
            "final_iteration": 10,
        },
        {
            "scope": "compact",
            "input_id": "b",
            "method": "direct",
            "status": "error",
            "finite": False,
            "valid": False,
            "error": {"type": "RuntimeError", "message": "failed"},
        },
    ]

    summary = aggregate_records(records)

    assert summary["compact"]["neural"]["attempted"] == 2
    assert summary["compact"]["neural"]["valid"] == 1
    assert summary["compact"]["neural"]["E_SD_mean"] == 6.0
    assert summary["compact"]["direct"]["attempted"] == 2
    assert summary["compact"]["direct"]["completed"] == 1
    assert summary["compact"]["direct"]["valid"] == 1
    rendered = latex_table(summary)
    assert "1/2" in rendered
    assert r"\begin{tabular*}{\linewidth}" in rendered
    assert r"\resizebox" not in rendered
    assert r"\shortstack{Time (s)\\hold/opt./end}" in rendered
    assert "Iter." not in rendered
    assert "evaluated triangles, SIREN/direct: compact 30/10" in rendered
    assert "4{,}657 compact" not in rendered


def test_table_formats_heavy_tailed_means_compactly() -> None:
    assert _fmt(236_223_158.876) == r"$2.36{\times}10^{8}$"


def test_publication_gate_rejects_incomplete_or_mixed_protocol() -> None:
    protocol = {"num_iterations": 4, "warmup_iterations": 2}
    expected = [
        {
            "scope": "compact",
            "id": "a",
            "sha256": "a" * 64,
            "parsed_vertices_sha256": "b" * 64,
            "parsed_faces_sha256": "c" * 64,
            "num_vertices": 4,
            "num_faces": 2,
        }
    ]
    neural = {
        "schema_version": 2,
        "scope": "compact",
        "input_id": "a",
        "input_sha256": "a" * 64,
        "prepared_vertices_sha256": "b" * 64,
        "prepared_faces_sha256": "c" * 64,
        "prepared_num_vertices": 4,
        "prepared_num_faces": 2,
        "solver_vertices_sha256": "d" * 64,
        "solver_faces_sha256": "e" * 64,
        "solver_num_vertices": 4,
        "solver_num_faces": 2,
        "method": "neural",
        "protocol": protocol,
        "seed": 17,
    }

    with pytest.raises(ValueError, match="record set"):
        validate_publication_records([neural], expected, protocol, seed=17)

    direct = {**neural, "method": "direct", "protocol": {**protocol, "num_iterations": 5}}
    with pytest.raises(ValueError, match="protocol"):
        validate_publication_records([neural, direct], expected, protocol, seed=17)


def test_publication_gate_pins_prepared_and_solver_provenance() -> None:
    protocol = {"num_iterations": 4}
    expected = [
        {
            "scope": "compact",
            "id": "a",
            "sha256": "a" * 64,
            "parsed_vertices_sha256": "b" * 64,
            "parsed_faces_sha256": "c" * 64,
            "num_vertices": 4,
            "num_faces": 2,
        }
    ]
    common = {
        "schema_version": 2,
        "scope": "compact",
        "input_id": "a",
        "input_sha256": "a" * 64,
        "prepared_vertices_sha256": "b" * 64,
        "prepared_faces_sha256": "c" * 64,
        "prepared_num_vertices": 4,
        "prepared_num_faces": 2,
        "solver_vertices_sha256": "d" * 64,
        "solver_faces_sha256": "e" * 64,
        "solver_num_vertices": 4,
        "solver_num_faces": 2,
        "protocol": protocol,
        "seed": 17,
    }
    neural = {**common, "method": "neural"}
    direct = {**common, "method": "direct"}

    validate_publication_records([neural, direct], expected, protocol, seed=17)

    bad_prepared = {**direct, "prepared_num_faces": 3}
    with pytest.raises(ValueError, match="prepared input provenance"):
        validate_publication_records(
            [neural, bad_prepared], expected, protocol, seed=17
        )

    bad_solver = {**direct, "solver_faces_sha256": "f" * 64}
    with pytest.raises(ValueError, match="differs between arms"):
        validate_publication_records([neural, bad_solver], expected, protocol, seed=17)

    missing_solver = {**direct}
    missing_solver.pop("solver_num_faces")
    with pytest.raises(ValueError, match="missing solver provenance"):
        validate_publication_records(
            [neural, missing_solver], expected, protocol, seed=17
        )


def test_publication_output_requires_the_frozen_default_cuda_run(monkeypatch) -> None:
    canonical = SimpleNamespace(
        scope="all",
        limit=None,
        seed=17,
        iterations=None,
        warmup_iterations=None,
        device="cuda",
    )
    protocol = protocol_from_config(OmegaConf.load(ROOT / "configs" / "default.yaml"))
    kwargs = {"manifest_sha256": PUBLICATION_MANIFEST_SHA256, "protocol": protocol}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        "experiments.critique_response.run_matched_direct_uv.spectral_backend_identity",
        lambda: "manual_cotangent",
    )
    assert publication_ready_requested(canonical, **kwargs)

    for override in (
        {"scope": "compact"},
        {"limit": 1},
        {"seed": 18},
        {"iterations": 10},
        {"warmup_iterations": 1},
        {"device": "cpu"},
    ):
        args = SimpleNamespace(**{**vars(canonical), **override})
        assert not publication_ready_requested(args, **kwargs)

    assert not publication_ready_requested(
        canonical, manifest_sha256="0" * 64, protocol=protocol
    )
    assert not publication_ready_requested(
        canonical,
        manifest_sha256=PUBLICATION_MANIFEST_SHA256,
        protocol={**protocol, "num_iterations": 10},
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not publication_ready_requested(canonical, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        "experiments.critique_response.run_matched_direct_uv.spectral_backend_identity",
        lambda: "robust_laplacian",
    )
    assert not publication_ready_requested(canonical, **kwargs)


def test_resume_pins_device_and_environment_without_rewriting_identity(tmp_path: Path) -> None:
    environment = {
        "python": "3.14.3",
        "platform": "test-platform",
        "torch": "2.11.0+cu128",
        "numpy": "2.4.2",
        "device_request": "cuda",
        "cuda_available": True,
        "cuda_runtime": "12.8",
        "gpu": "test-gpu",
        "spectral_backend": "manual_cotangent",
        "seed": 17,
    }
    manifest = {
        "schema_version": 2,
        "seed": 17,
        "device_request": "cuda",
        "environment_fingerprint": environment_fingerprint(environment),
        "protocol": {"num_iterations": 4},
    }
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    manifest_path = output_dir / "run_manifest.json"
    environment_path = output_dir / "environment.json"
    manifest_text = json.dumps(manifest, indent=2)
    environment_text = json.dumps(environment, indent=2)
    manifest_path.write_text(manifest_text, encoding="utf-8")
    environment_path.write_text(environment_text, encoding="utf-8")

    assert _prepare_output(output_dir, manifest, environment, resume=True)
    assert manifest_path.read_text(encoding="utf-8") == manifest_text
    assert environment_path.read_text(encoding="utf-8") == environment_text

    other_device_environment = {**environment, "device_request": "cpu"}
    other_device_manifest = {
        **manifest,
        "device_request": "cpu",
        "environment_fingerprint": environment_fingerprint(other_device_environment),
    }
    with pytest.raises(ValueError, match="requested device"):
        _prepare_output(
            output_dir, other_device_manifest, other_device_environment, resume=True
        )

    other_environment = {**environment, "numpy": "9.9.9"}
    other_environment_manifest = {
        **manifest,
        "environment_fingerprint": environment_fingerprint(other_environment),
    }
    with pytest.raises(ValueError, match="execution environment"):
        _prepare_output(output_dir, other_environment_manifest, other_environment, resume=True)

    assert manifest_path.read_text(encoding="utf-8") == manifest_text
    assert environment_path.read_text(encoding="utf-8") == environment_text


def test_publication_manifest_requires_pinned_cuda_and_manual_spectral_backend() -> None:
    protocol = protocol_from_config(OmegaConf.load(ROOT / "configs" / "default.yaml"))
    environment = {
        "python": "3.14.3",
        "platform": "test-platform",
        "torch": "2.11.0+cu128",
        "numpy": "2.4.2",
        "device_request": "cuda",
        "cuda_available": True,
        "cuda_runtime": "12.8",
        "gpu": "test-gpu",
        "spectral_backend": "manual_cotangent",
        "seed": 17,
    }
    manifest = {
        "schema_version": 2,
        "manifest_sha256": PUBLICATION_MANIFEST_SHA256,
        "seed": 17,
        "protocol": protocol,
        "device_request": "cuda",
        "environment_fingerprint": environment_fingerprint(environment),
    }

    _validate_publication_run_manifest(manifest, environment)

    cpu_environment = {
        **environment,
        "device_request": "cpu",
        "cuda_available": False,
    }
    cpu_manifest = {
        **manifest,
        "device_request": "cpu",
        "environment_fingerprint": environment_fingerprint(cpu_environment),
    }
    with pytest.raises(ValueError, match="CUDA"):
        _validate_publication_run_manifest(cpu_manifest, cpu_environment)

    robust_environment = {**environment, "spectral_backend": "robust_laplacian"}
    robust_manifest = {
        **manifest,
        "environment_fingerprint": environment_fingerprint(robust_environment),
    }
    with pytest.raises(ValueError, match="manual-cotangent"):
        _validate_publication_run_manifest(robust_manifest, robust_environment)

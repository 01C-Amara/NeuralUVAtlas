#!/usr/bin/env python3
"""Run and verify the matched six-arm GeoInt component ablation."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import re
import stat
import sys
import tempfile
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np


RUNNER_PATH = Path(__file__).resolve()
SCRIPT_DIR = RUNNER_PATH.parent
PAPER_ROOT = RUNNER_PATH.parents[2]
REPO_ROOT = PAPER_ROOT.parent
DEFAULT_MANIFEST_PATH = SCRIPT_DIR / "geoint_input_manifest.json"
DEFAULT_LICENSE_PATH = SCRIPT_DIR / "geoint_input_licenses.csv"
DEFAULT_EXPECTED_RESULTS_PATH = SCRIPT_DIR / "geoint_expected_results.json"
DEFAULT_OUT_DIR = SCRIPT_DIR / "geoint_component_ablation_output"
QUICK_FIXTURE_PATH = REPO_ROOT / "fixtures" / "simple_quad.obj"

RECORD_SCHEMA_VERSION = 2
PREPARED_SCHEMA_VERSION = 2
EXPECTED_SCHEMA_VERSION = 3
PINNED_SEED = 17
PINNED_EIGSH_RNG_SEED = 17
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

ARM_ORDER = (
    "full",
    "no_lbo",
    "no_tutte",
    "no_barrier",
    "no_rejection",
    "neither",
)
SAFETY_ARMS = ("full", "no_barrier", "no_rejection", "neither")
COMPONENT_ARMS = ("no_lbo", "no_tutte")
ARM_OVERRIDES: dict[str, dict[str, Any]] = {
    "full": {},
    "no_lbo": {"spectral.k": 0},
    "no_tutte": {
        "optimization.warmup_iterations": 0,
        "warmup.residual_target": False,
        "warmup.target": "spectral",
    },
    "no_barrier": {
        "optimization.alpha_0": 0.0,
        "optimization.alpha_min": 0.0,
    },
    "no_rejection": {"optimization.reject_flips": False},
    "neither": {
        "optimization.alpha_0": 0.0,
        "optimization.alpha_min": 0.0,
        "optimization.reject_flips": False,
    },
}
ARM_LABELS = {
    "full": "Full",
    "no_lbo": "No LBO",
    "no_tutte": "No Tutte",
    "no_barrier": r"No $E_{\mathrm{inj}}$",
    "no_rejection": "No rejection",
    "neither": "Neither",
}
PROTOCOL = {
    "smoke": {"iterations": 20, "warmup_iterations": 10},
    "compact": {"iterations": 5000, "warmup_iterations": 200},
    "broader": {"iterations": 1000, "warmup_iterations": 200},
    "quick": {"iterations": 8, "warmup_iterations": 2},
}
EXPECTED_SCOPE_ATTEMPTS = {"smoke": 9, "compact": 18, "broader": 282}
TABLE_SCOPE_ATTEMPTS = {"compact": 18, "broader": 282}
EXPECTED_CLEAN_ATTEMPTS = sum(EXPECTED_SCOPE_ATTEMPTS.values())
SMOKE_INPUT_IDS = ("331045_xatlas_cut", "59333_xatlas_cut")
BUNDLE_COUNTS = {
    "smoke": 9,
    "compact": 18,
    "broader": 282,
    "clean_total": 309,
    "unique_inputs": 50,
    "broader_components": 1443,
}
BUNDLE_ROLE_COUNTS = {
    "execution_source_checkpoint": 1,
    "input_manifest": 1,
    "run_manifest": 1,
    "smoke_record": 9,
    "compact_record": 18,
    "broader_record": 282,
    "final_audit": 1,
    "freeze_audit": 1,
    "ledger_audit": 1,
    "compact_reference_aggregate": 1,
    "compact_reference_records_csv": 1,
    "compact_reference_table_contract": 1,
    "compact_reference_rows_tex": 1,
    "broader_reference_aggregate": 1,
    "broader_reference_records_csv": 1,
    "broader_reference_table_contract": 1,
    "broader_reference_rows_tex": 1,
}
BUNDLE_FIXED_ROLE_PATHS = {
    "execution_source_checkpoint": "execution_source_checkpoint.json",
    "input_manifest": "input_manifest.json",
    "run_manifest": "run_manifest.json",
    "final_audit": "audit/unified-task-4-publication-final-audit.json",
    "freeze_audit": "audit/unified-task-4-publication-freeze-audit.json",
    "ledger_audit": "audit/unified-task-4-publication-ledger-verification.json",
    "compact_reference_aggregate": "compact/aggregate.json",
    "compact_reference_records_csv": "compact/records.csv",
    "compact_reference_table_contract": "compact/table_contract.json",
    "compact_reference_rows_tex": "compact/compact_rows.tex",
    "broader_reference_aggregate": "broader/aggregate.json",
    "broader_reference_records_csv": "broader/records.csv",
    "broader_reference_table_contract": "broader/table_contract.json",
    "broader_reference_rows_tex": "broader/broader_rows.tex",
}
BUNDLE_REFERENCE_OUTPUTS = {
    role: relative
    for role, relative in BUNDLE_FIXED_ROLE_PATHS.items()
    if "_reference_" in role
}
BUNDLE_RECORD_RE = re.compile(
    r"^(smoke|compact|broader)/records/([A-Za-z0-9][A-Za-z0-9._-]*)__"
    r"(full|no_lbo|no_tutte|no_barrier|no_rejection|neither)\.json$"
)
WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL", "CLOCK$",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
BUNDLE_SOURCE_RELATIVE_PATHS = (
    "configs/default.yaml",
    "src/energy.py",
    "src/evaluate.py",
    "src/initialization.py",
    "src/mesh_utils.py",
    "src/model.py",
    "src/optimize.py",
    "src/spectral.py",
)
FORMATTER_CONTRACT = {
    "name": "format_tex",
    "version": 1,
    "table_contract_schema_version": 1,
    "missing_token": "---",
    "non_finite_token": "NF",
    "failure_prefix": "failed:",
    "compact": {
        "columns": 5,
        "energy_decimals": 3,
        "determinant_format": ".5g",
        "evidence": "nonpositive/known-finite-faces; valid/tried",
    },
    "broader": {
        "columns": 7,
        "energy_format": ".6g",
        "energy_population": "value (n)",
        "determinant_small_format": ".6f",
        "determinant_large_format": ".3f",
        "runtime_decimals": 2,
    },
}
CORE_SOURCE_RELATIVE_PATHS = (
    "configs/default.yaml",
    "src/optimize.py",
    "src/evaluate.py",
    "src/energy.py",
    "src/mesh_utils.py",
    "src/spectral.py",
    "src/initialization.py",
    "src/model.py",
)
LICENSE_REQUIRED_COLUMNS = (
    "input_id",
    "scope",
    "source_collection",
    "source_item_id",
    "source_url",
    "creator",
    "original_filename",
    "license_name",
    "license_url",
    "license_evidence_url",
    "raw_sha256",
    "processed_relative_path",
    "cut_tool",
    "cut_version",
    "cut_options",
    "cut_sha256",
    "redistribute_raw",
    "redistribute_processed",
    "attribution_required",
    "attribution_text",
    "historical_reproducibility",
    "review_status",
    "notes",
)


@dataclass(frozen=True)
class JobSpec:
    """Describe one immutable solver attempt."""

    scope: str
    input_id: str
    relative_path: str
    arm: str
    seed: int
    iterations: int
    warmup_iterations: int
    config_sha256: str
    device: str
    quick: bool
    paper_evidence: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FatalAttemptError(RuntimeError):
    """Signal a recorded setup or resource failure that must abort the run."""


_SOLVER_MODULES: dict[str, Any] | None = None
_PREPROCESSING_CAPTURE: dict[str, np.ndarray] = {}
_ACTIVE_STAGE: dict[str, str] = {"name": "idle"}

JOB_FIELDS = {
    "scope",
    "input_id",
    "relative_path",
    "arm",
    "seed",
    "iterations",
    "warmup_iterations",
    "config_sha256",
    "device",
    "quick",
    "paper_evidence",
}
PROVENANCE_FIELDS = {
    "input_sha256",
    "parsed_vertices_sha256",
    "parsed_faces_sha256",
    "config_sha256",
    "core_sha256",
    "runner_sha256",
    "environment_sha256",
    "preprocessing_sha256",
}
METRIC_FIELDS = {"E_SD", "conformal", "area_var", "min_det", "max_det", "mean_det"}
STATE_ARRAYS = (
    "vertices",
    "faces",
    "uv",
    "features",
    "eigenvalues",
    "eigenvectors",
    "warmup_target",
)


def sanitize_json(value: Any) -> Any:
    """Replace non-finite values and NumPy scalars with strict JSON values."""
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return sanitize_json(value.tolist())
    if isinstance(value, np.generic):
        return sanitize_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return value.as_posix()
    return value


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize a payload canonically for hashing."""
    return json.dumps(
        sanitize_json(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(canonical_json_bytes(list(contiguous.shape)))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-standard JSON constant: {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(
        sanitize_json(payload),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
    atomic_write_text(path, text)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".npz",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def validate_relative_posix(relative: str) -> PurePosixPath:
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise ValueError("input path must be a non-empty relative POSIX path")
    if "\\" in relative or "//" in relative:
        raise ValueError("input path must use canonical POSIX separators")
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or parsed.as_posix() != relative:
        raise ValueError("input path must be canonical and relative")
    if any(part in {"", ".", ".."} for part in parsed.parts):
        raise ValueError("input path contains an unsafe segment")
    if parsed.parts and re.match(r"^[A-Za-z]:", parsed.parts[0]):
        raise ValueError("drive-qualified input paths are forbidden")
    return parsed


def strict_json_loads(payload: bytes, *, label: str) -> Any:
    """Decode UTF-8 JSON while rejecting duplicate keys and non-standard numbers."""
    def reject_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} strict JSON contains duplicate key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"{label} strict JSON contains non-standard constant: {value}")

    try:
        text = payload.decode("utf-8", errors="strict")
        return json.loads(text, object_pairs_hook=reject_pairs, parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} strict JSON is invalid") from exc


def _is_reparse_point(path: Path) -> bool:
    attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & flag)


def _require_regular_non_reparse(path: Path, *, label: str) -> Path:
    resolved = path.resolve(strict=True)
    if path.is_symlink() or _is_reparse_point(path) or not resolved.is_file():
        raise ValueError(f"{label} must be a regular non-reparse file")
    return resolved


def validate_bundle_relative_path(relative: str) -> str:
    """Validate the full distribution-bundle path grammar before joining."""
    if not isinstance(relative, str) or not relative:
        raise ValueError("bundle path must be a non-empty UTF-8 POSIX-relative string")
    if unicodedata.normalize("NFC", relative) != relative:
        raise ValueError("bundle path must be NFC-normalized")
    if any(ord(character) < 32 or ord(character) == 127 for character in relative):
        raise ValueError("bundle path contains a control byte")
    if relative.startswith("/") or "\\" in relative or "//" in relative or ":" in relative:
        raise ValueError("bundle path is absolute, device-qualified, ADS-qualified, or non-POSIX")
    parsed = PurePosixPath(relative)
    if parsed.is_absolute() or parsed.as_posix() != relative:
        raise ValueError("bundle path must be canonical and relative")
    if not parsed.parts or any(part in {"", ".", ".."} for part in parsed.parts):
        raise ValueError("bundle path contains an unsafe segment")
    for part in parsed.parts:
        if part.endswith((".", " ")):
            raise ValueError("bundle path contains a trailing dot/space segment")
        device_stem = part.split(".", 1)[0].upper()
        if device_stem in WINDOWS_RESERVED_NAMES:
            raise ValueError("bundle path contains a Windows reserved device name")
    return relative


def validate_bundle_file_entries(entries: Any, *, require_population: bool = True) -> list[dict[str, Any]]:
    """Validate exact entry schemas, ordering, roles, and collision identities."""
    if not isinstance(entries, list):
        raise ValueError("bundle files must be a list")
    paths: list[str] = []
    aliases: set[str] = set()
    job_keys: set[str] = set()
    role_counts: dict[str, int] = {role: 0 for role in BUNDLE_ROLE_COUNTS}
    entry_fields = {"path", "bytes", "sha256", "role", "scope", "job_key"}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != entry_fields:
            raise ValueError("bundle file entry does not match the strict schema")
        relative = validate_bundle_relative_path(entry["path"])
        alias = unicodedata.normalize("NFC", relative).casefold()
        if alias in aliases:
            raise ValueError("bundle paths contain a duplicate Unicode-normalized or case-folded alias")
        aliases.add(alias)
        paths.append(relative)
        if type(entry["bytes"]) is not int or entry["bytes"] <= 0:
            raise ValueError("bundle file bytes must be a positive integer")
        if not isinstance(entry["sha256"], str) or not SHA256_RE.fullmatch(entry["sha256"]):
            raise ValueError("bundle file SHA-256 must be lowercase hexadecimal")
        role = entry["role"]
        if role not in BUNDLE_ROLE_COUNTS:
            raise ValueError(f"bundle file has unsupported role: {role}")
        role_counts[role] += 1
        if role.endswith("_record"):
            match = BUNDLE_RECORD_RE.fullmatch(relative)
            if match is None:
                raise ValueError("bundle record path does not match the strict grammar")
            scope, input_id, variant = match.groups()
            expected_role = f"{scope}_record"
            expected_key = f"{scope}:{input_id}:{variant}"
            if role != expected_role or entry["scope"] != scope or entry["job_key"] != expected_key:
                raise ValueError("bundle record role/scope/job_key binding mismatch")
            if expected_key in job_keys:
                raise ValueError("bundle contains a duplicate job key")
            job_keys.add(expected_key)
        else:
            if relative != BUNDLE_FIXED_ROLE_PATHS[role]:
                raise ValueError(f"bundle fixed-role path mismatch: {role}")
            expected_scope = role.split("_", 1)[0] if "_reference_" in role else None
            if entry["scope"] != expected_scope or entry["job_key"] is not None:
                raise ValueError("bundle fixed file scope/job_key binding mismatch")
    if paths != sorted(paths, key=lambda value: value.encode("utf-8")):
        raise ValueError("bundle files must use UTF-8 ordinal path ordering")
    if len(paths) != len(set(paths)):
        raise ValueError("bundle contains a duplicate path")
    if require_population:
        if len(entries) != 323 or role_counts != BUNDLE_ROLE_COUNTS:
            raise ValueError("bundle must declare the exact 323-file role population")
    return entries


def load_evidence_manifest(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Verify the mandatory trust anchor before parsing any manifest JSON."""
    if not isinstance(expected_sha256, str) or not SHA256_RE.fullmatch(expected_sha256):
        raise ValueError("evidence manifest SHA-256 must be 64 lowercase hexadecimal characters")
    _require_regular_non_reparse(path, label="evidence manifest")
    payload = path.read_bytes()
    if sha256_bytes(payload) != expected_sha256:
        raise ValueError("evidence manifest SHA-256 does not match supplied trust anchor")
    document = strict_json_loads(payload, label="evidence manifest")
    if not isinstance(document, dict):
        raise ValueError("evidence manifest strict JSON root must be an object")
    return document


def exclusive_atomic_write(destination: Path, payload: bytes) -> None:
    """Create one file durably without replacing or deleting any existing bytes."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not destination.parent.is_dir() or _is_reparse_point(destination.parent):
        raise ValueError("atomic output parent must be an existing non-reparse directory")
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    finally:
        handle.close()
    if temporary.stat().st_size != len(payload) or sha256_file(temporary) != sha256_bytes(payload):
        raise OSError("atomic output temporary file failed byte/hash verification")
    if os.name == "nt":
        os.rename(temporary, destination)
    else:
        os.link(temporary, destination)
        temporary.unlink()
    if destination.read_bytes() != payload:
        raise OSError("atomic output destination failed byte verification")


def resolve_input_path(input_root: Path, relative: str) -> Path:
    parsed = validate_relative_posix(relative)
    root = input_root.resolve(strict=True)
    candidate = root.joinpath(*parsed.parts).resolve(strict=True)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("input path resolves outside input root") from exc
    if not candidate.is_file():
        raise ValueError(f"input path is not a file: {relative}")
    return candidate


def _ensure_paper_import_path() -> None:
    paper = str(PAPER_ROOT)
    if paper not in sys.path:
        sys.path.insert(0, paper)


def parse_obj_indexed(path: str | Path, normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Parse OBJ geometry with deterministic fan triangulation and exact seam indices."""
    source = Path(path)
    positions: list[list[float]] = []
    texcoords: list[None] = []
    raw_faces: list[list[str]] = []
    with source.open("r", encoding="utf-8", errors="strict") as handle:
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
                texcoords.append(None)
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
    all_have_texture = bool(texcoords)
    texture_to_position: dict[int, int] = {}
    for triangle in raw_faces:
        for token in triangle:
            parts = token.split("/")
            position_index = resolve_index(parts[0], len(positions), "position")
            texture_index = None
            if len(parts) > 1 and parts[1]:
                texture_index = resolve_index(parts[1], len(texcoords), "texture")
            else:
                all_have_texture = False
            token_info[token] = (position_index, texture_index)
            if texture_index is not None:
                previous = texture_to_position.setdefault(texture_index, position_index)
                if previous != position_index:
                    all_have_texture = False

    faces: list[list[int]] = []
    if all_have_texture and len(texture_to_position) == len(texcoords):
        vertices = np.zeros((len(texcoords), 3), dtype=np.float64)
        for texture_index, position_index in texture_to_position.items():
            vertices[texture_index] = positions[position_index]
        faces = [
            [int(token_info[token][1]) for token in triangle]
            for triangle in raw_faces
        ]
    else:
        token_to_index: dict[str, int] = {}
        vertex_rows: list[list[float]] = []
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
    face_array = np.ascontiguousarray(faces, dtype=np.int64)
    if normalize:
        _ensure_paper_import_path()
        normalize_mesh = importlib.import_module("src.mesh_utils").normalize_mesh
        vertex_array = np.ascontiguousarray(normalize_mesh(vertex_array), dtype=np.float64)
    return vertex_array, face_array


def compute_lbo_multicomponent_exact(
    vertices: np.ndarray,
    faces: np.ndarray,
    k: int = 16,
    *,
    spectral_module: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scatter per-component LBO coordinates through exact integer indices."""
    vertices64 = np.ascontiguousarray(vertices, dtype=np.float64)
    faces64 = np.ascontiguousarray(faces, dtype=np.int64)
    if k <= 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((len(vertices64), 0), dtype=np.float64)
    _ensure_paper_import_path()
    spectral = spectral_module or importlib.import_module("src.spectral")
    chart_validation = importlib.import_module("src.chart_validation")
    components = chart_validation.face_components(faces64)
    if len(components) <= 1:
        stiffness, mass = spectral.compute_cotangent_laplacian(vertices64, faces64)
        return spectral.compute_lbo_eigenfunctions(stiffness, mass, k)

    global_eigenvectors = np.zeros((vertices64.shape[0], k), dtype=np.float64)
    for face_indices in components:
        used_vertices, local_faces = chart_validation.local_faces_from_global(faces64[face_indices])
        component_k = min(k, used_vertices.size - 2)
        if component_k < 1:
            continue
        stiffness, mass = spectral.compute_cotangent_laplacian(
            vertices64[used_vertices],
            local_faces,
        )
        _, component_eigenvectors = spectral.compute_lbo_eigenfunctions(
            stiffness,
            mass,
            component_k,
        )
        global_eigenvectors[used_vertices, :component_k] = component_eigenvectors[:, :component_k]
    stiffness, mass = spectral.compute_cotangent_laplacian(vertices64, faces64)
    eigenvalues, _ = spectral.compute_lbo_eigenfunctions(stiffness, mass, k)
    return eigenvalues, global_eigenvectors


def require_manual_cotangent_backend() -> None:
    if importlib.util.find_spec("robust_laplacian") is not None:
        raise RuntimeError(
            "robust_laplacian is installed; GeoInt requires the built-in manual cotangent backend"
        )


def determinism_policy(seed: int = PINNED_SEED) -> dict[str, Any]:
    """Return the exact deterministic policy without activating runtime state."""
    return {
        "seed": int(seed),
        "cublas_workspace_config": ":4096:8",
        "deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "eigsh_rng_seed": PINNED_EIGSH_RNG_SEED,
    }


def configure_determinism(seed: int = PINNED_SEED) -> dict[str, Any]:
    """Activate and report the deterministic runtime policy."""
    policy = determinism_policy(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = str(policy["cublas_workspace_config"])
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return policy


def install_solver_adapters() -> dict[str, Any]:
    """Install compatibility adapters before importing the optimizer."""
    global _SOLVER_MODULES
    if _SOLVER_MODULES is not None:
        return _SOLVER_MODULES
    require_manual_cotangent_backend()
    # Resume validation may import the stateless metric module before a pending arm.
    forbidden = [name for name in ("src.optimize",) if name in sys.modules]
    if forbidden:
        raise RuntimeError("the optimizer was imported before GeoInt adapters")
    _ensure_paper_import_path()
    mesh_utils = importlib.import_module("src.mesh_utils")
    spectral = importlib.import_module("src.spectral")
    original_build_features = spectral.build_vertex_features
    original_eigsh = spectral.splinalg.eigsh

    def load_mesh_indexed(path: str, normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
        _ACTIVE_STAGE["name"] = "mesh_loading"
        return parse_obj_indexed(path, normalize=normalize)

    def exact_lbo(vertices: np.ndarray, faces: np.ndarray, k: int = 16):
        return compute_lbo_multicomponent_exact(vertices, faces, k, spectral_module=spectral)

    def audited_features(*args: Any, **kwargs: Any):
        _ACTIVE_STAGE["name"] = "spectral_preprocessing"
        output = original_build_features(*args, **kwargs)
        _PREPROCESSING_CAPTURE.clear()
        _PREPROCESSING_CAPTURE["features"] = np.ascontiguousarray(output[0].detach().cpu().numpy())
        _PREPROCESSING_CAPTURE["eigenvalues"] = np.ascontiguousarray(output[1])
        _PREPROCESSING_CAPTURE["eigenvectors"] = np.ascontiguousarray(output[2])
        _ACTIVE_STAGE["name"] = "optimizer_setup"
        return output

    def pinned_eigsh(*args: Any, **kwargs: Any):
        if kwargs.get("v0") is None:
            supplied = kwargs.get("rng")
            if supplied not in {None, PINNED_EIGSH_RNG_SEED}:
                raise RuntimeError("unexpected eigsh RNG override")
            kwargs["rng"] = PINNED_EIGSH_RNG_SEED
        return original_eigsh(*args, **kwargs)

    pinned_eigsh._geoint_pinned_rng_seed = PINNED_EIGSH_RNG_SEED
    mesh_utils.load_mesh = load_mesh_indexed
    spectral.compute_lbo_multicomponent = exact_lbo
    spectral.build_vertex_features = audited_features
    spectral.splinalg.eigsh = pinned_eigsh
    optimize = importlib.import_module("src.optimize")
    original_warmup_target = optimize.build_warmup_target

    def staged_warmup_target(target: str, *args: Any, **kwargs: Any):
        _ACTIVE_STAGE["name"] = (
            "tutte_preprocessing" if str(target).lower() == "tutte" else "spectral_target_preprocessing"
        )
        output = original_warmup_target(target, *args, **kwargs)
        _ACTIVE_STAGE["name"] = "optimization"
        return output

    optimize.build_warmup_target = staged_warmup_target
    evaluate = importlib.import_module("src.evaluate")
    _SOLVER_MODULES = {
        "torch": importlib.import_module("torch"),
        "OmegaConf": importlib.import_module("omegaconf").OmegaConf,
        "UVOptimizer": optimize.UVOptimizer,
        "compute_metrics": evaluate.compute_metrics,
        "analyze_chart": importlib.import_module("src.chart_validation").analyze_chart,
    }
    return _SOLVER_MODULES


def _flatten_config(payload: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened = {}
    for key, value in payload.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(_flatten_config(value, dotted))
        else:
            flattened[dotted] = value
    return flattened


def _set_dotted(payload: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    current = payload
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value


def config_for_arm(reference: dict[str, Any], arm: str) -> dict[str, Any]:
    if arm not in ARM_OVERRIDES:
        raise ValueError(f"unknown arm: {arm}")
    candidate = copy.deepcopy(reference)
    for dotted, value in ARM_OVERRIDES[arm].items():
        _set_dotted(candidate, dotted, value)
    return candidate


def validate_arm_config(reference: dict[str, Any], candidate: dict[str, Any], arm: str) -> None:
    if arm not in ARM_OVERRIDES:
        raise ValueError(f"unknown arm: {arm}")
    reference_flat = _flatten_config(reference)
    candidate_flat = _flatten_config(candidate)
    if reference_flat.keys() != candidate_flat.keys():
        raise ValueError("undeclared configuration difference: key set changed")
    differences = {
        key for key in reference_flat if reference_flat[key] != candidate_flat[key]
    }
    expected = {
        key
        for key, value in ARM_OVERRIDES[arm].items()
        if reference_flat.get(key) != value
    }
    if differences != expected:
        raise ValueError(
            "undeclared configuration difference: "
            f"observed={sorted(differences)}, expected={sorted(expected)}"
        )
    for key, value in ARM_OVERRIDES[arm].items():
        if candidate_flat.get(key) != value:
            raise ValueError(f"arm override not applied: {key}")


def job_config_payload(scope: str, relative_path: str, arm: str) -> dict[str, Any]:
    """Build the repository-relative configuration hashed into one job."""
    if scope not in PROTOCOL:
        raise ValueError(f"unsupported job scope: {scope}")
    validate_relative_posix(relative_path)
    import yaml

    base = yaml.safe_load((PAPER_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    base["mesh"]["path"] = relative_path
    base["mesh"]["require_disk"] = True
    base["optimization"]["num_iterations"] = int(PROTOCOL[scope]["iterations"])
    base["optimization"]["warmup_iterations"] = int(PROTOCOL[scope]["warmup_iterations"])
    base["optimization"]["early_stop"]["enabled"] = False
    base["logging"]["output_dir"] = None
    base["logging"]["log_interval"] = max(int(PROTOCOL[scope]["iterations"]), 1)
    base["visualization"]["save_figures"] = False
    if scope == "quick":
        base["spectral"]["k"] = 2
        base["model"]["hidden_dim"] = 32
        base["model"]["num_layers"] = 2
    candidate = config_for_arm(base, arm)
    validate_arm_config(base, candidate, arm)
    return candidate


def job_config_sha256(scope: str, relative_path: str, arm: str) -> str:
    return sha256_bytes(canonical_json_bytes(job_config_payload(scope, relative_path, arm)))


def validate_run_device(*, quick: bool, device: str | None) -> str:
    """Require an explicit CPU device for non-paper quick runs."""
    if quick:
        if device is None:
            raise ValueError("quick mode requires explicit --device cpu")
        if device != "cpu":
            raise ValueError("quick mode is CPU-only; use --device cpu")
        return device
    if device is None:
        return "cuda"
    if not isinstance(device, str) or not device.strip():
        raise ValueError("paper device must be a non-empty string")
    return device


def build_jobs(rows: list[dict[str, Any]], scope: str, device: str) -> list[JobSpec]:
    if scope not in {"compact", "broader", "quick"}:
        raise ValueError(f"unsupported job scope: {scope}")
    protocol = PROTOCOL[scope]
    device = validate_run_device(quick=scope == "quick", device=device)
    jobs = []
    for row in rows:
        if row["scope"] != scope:
            continue
        for arm in ARM_ORDER:
            jobs.append(
                JobSpec(
                    scope=scope,
                    input_id=str(row["id"]),
                    relative_path=str(row["relative_path"]),
                    arm=arm,
                    seed=PINNED_SEED,
                    iterations=int(protocol["iterations"]),
                    warmup_iterations=0 if arm == "no_tutte" else int(protocol["warmup_iterations"]),
                    config_sha256=job_config_sha256(scope, str(row["relative_path"]), arm),
                    device=device,
                    quick=scope == "quick",
                    paper_evidence=scope != "quick",
                )
            )
    return jobs


def build_scientific_smoke_jobs(rows: list[dict[str, Any]]) -> list[JobSpec]:
    """Build the fixed nine-attempt scientific smoke schedule."""
    indexed = {str(row["id"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("scientific smoke rows contain duplicate input ids")
    missing = [input_id for input_id in SMOKE_INPUT_IDS if input_id not in indexed]
    if missing:
        raise ValueError(f"scientific smoke inputs are missing: {missing}")
    schedule = (
        (SMOKE_INPUT_IDS[0], ARM_ORDER),
        (SMOKE_INPUT_IDS[1], ARM_ORDER[:3]),
    )
    jobs: list[JobSpec] = []
    for input_id, arms in schedule:
        row = indexed[input_id]
        if row.get("scope") != "broader":
            raise ValueError(f"scientific smoke input must belong to broader: {input_id}")
        relative_path = str(row["relative_path"])
        for arm in arms:
            jobs.append(
                JobSpec(
                    scope="smoke",
                    input_id=input_id,
                    relative_path=relative_path,
                    arm=arm,
                    seed=PINNED_SEED,
                    iterations=20,
                    warmup_iterations=0 if arm == "no_tutte" else 10,
                    config_sha256=job_config_sha256("smoke", relative_path, arm),
                    device="cuda",
                    quick=False,
                    paper_evidence=False,
                )
            )
    if len(jobs) != EXPECTED_SCOPE_ATTEMPTS["smoke"]:
        raise AssertionError("scientific smoke schedule must contain exactly nine attempts")
    return jobs


def validate_manifest_contract(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "geoint_component_ablation_inputs":
        raise ValueError("unsupported GeoInt input manifest schema")
    rows = manifest.get("inputs")
    if not isinstance(rows, list) or len(rows) != 50:
        raise ValueError("manifest must contain exactly 50 inputs")
    observed_inputs_hash = sha256_bytes(canonical_json_bytes(rows))
    if manifest.get("inputs_sha256") != observed_inputs_hash:
        raise ValueError("manifest inputs_sha256 does not match its ordered input rows")
    required = {
        "id",
        "scope",
        "source_collection",
        "source_id",
        "relative_path",
        "size_bytes",
        "sha256",
        "parsed_vertices_sha256",
        "parsed_faces_sha256",
        "num_vertices",
        "num_faces",
        "num_components",
        "license_row_id",
    }
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for row in rows:
        missing = required - row.keys()
        if missing:
            raise ValueError(f"manifest row missing fields: {sorted(missing)}")
        input_id = str(row["id"])
        relative = str(row["relative_path"])
        validate_relative_posix(relative)
        if input_id in seen_ids or relative in seen_paths:
            raise ValueError("manifest contains duplicate input ID or path")
        seen_ids.add(input_id)
        seen_paths.add(relative)
        if row["scope"] not in {"compact", "broader"}:
            raise ValueError(f"invalid manifest scope: {row['scope']}")
        if row["license_row_id"] != input_id:
            raise ValueError("license row must match input ID")
        for field in ("sha256", "parsed_vertices_sha256", "parsed_faces_sha256"):
            if not SHA256_RE.fullmatch(str(row[field])):
                raise ValueError(f"invalid SHA-256 in manifest field {field}")
        for field in ("size_bytes", "num_vertices", "num_faces", "num_components"):
            if not isinstance(row[field], int) or row[field] <= 0:
                raise ValueError(f"manifest field {field} must be a positive integer")
    if [row["id"] for row in rows[:3]] != ["hand", "bob", "camel"]:
        raise ValueError("compact manifest order must be Hand, Bob, Camel")
    if any(row["scope"] != "compact" for row in rows[:3]):
        raise ValueError("first three manifest rows must be compact")
    if any(row["scope"] != "broader" for row in rows[3:]):
        raise ValueError("remaining manifest rows must be broader")
    if sum(int(row["num_components"]) for row in rows[3:]) != 1443:
        raise ValueError("broader manifest must contain 1,443 nested components")
    if manifest.get("broader_component_total") != 1443:
        raise ValueError("manifest broader_component_total is inconsistent")
    release_gate = manifest.get("release_gate")
    if (
        not isinstance(release_gate, dict)
        or set(release_gate) != {"status", "reason"}
        or release_gate["status"] not in {"resolved", "unresolved"}
        or not isinstance(release_gate["reason"], str)
        or not release_gate["reason"].strip()
    ):
        raise ValueError("manifest release_gate does not match the strict schema")
    return rows


def load_license_rows(
    path: Path,
    input_rows: list[dict[str, Any]],
    *,
    require_resolved: bool,
    selected_ids: set[str] | None = None,
) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(LICENSE_REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"license CSV missing columns: {sorted(missing)}")
        rows = list(reader)
    expected_ids = [str(row["id"]) for row in input_rows]
    if [row["input_id"] for row in rows] != expected_ids:
        raise ValueError("license CSV must match manifest order and membership")
    selected = set(expected_ids) if selected_ids is None else set(selected_ids)
    if not selected <= set(expected_ids):
        raise ValueError("selected license IDs are outside the input manifest")
    input_by_id = {str(row["id"]): row for row in input_rows}
    for row in rows:
        source = input_by_id[row["input_id"]]
        joins = {
            "scope": str(source["scope"]),
            "source_collection": str(source["source_collection"]),
            "source_item_id": str(source["source_id"]),
            "processed_relative_path": str(source["relative_path"]),
            "cut_sha256": str(source["sha256"]),
        }
        for field, expected in joins.items():
            if row[field] != expected:
                label = "processed path" if field == "processed_relative_path" else field
                raise ValueError(f"license CSV {label} does not match manifest for {row['input_id']}")
        for field in ("redistribute_raw", "redistribute_processed", "attribution_required"):
            if row[field] not in {"yes", "no", "unresolved"}:
                raise ValueError(f"invalid license decision in {field}")
        for field in ("raw_sha256", "cut_sha256"):
            if row[field] and not SHA256_RE.fullmatch(row[field]):
                raise ValueError(f"invalid license CSV SHA-256 in {field}")
        if row["review_status"] not in {"resolved", "unresolved"}:
            raise ValueError("license review_status must be resolved or unresolved")
        if row["historical_reproducibility"] not in {"exact", "unresolved"}:
            raise ValueError("license historical_reproducibility must be exact or unresolved")
        if row["review_status"] == "resolved":
            for field in ("source_url", "creator", "license_name", "license_url", "license_evidence_url"):
                if not row[field] or row[field] == "unresolved":
                    raise ValueError(f"resolved license row lacks {field}: {row['input_id']}")
            if row["attribution_required"] == "yes" and not row["attribution_text"]:
                raise ValueError(f"resolved license row lacks attribution text: {row['input_id']}")
        if require_resolved and row["input_id"] in selected:
            ready = (
                row["review_status"] == "resolved"
                and row["historical_reproducibility"] == "exact"
                and row["redistribute_raw"] != "unresolved"
                and row["redistribute_processed"] != "unresolved"
                and row["attribution_required"] != "unresolved"
            )
            if not ready:
                raise ValueError(
                    f"paper input {row['input_id']} has unresolved license or historical preprocessing evidence"
                )
    return rows


def core_source_contract() -> dict[str, Any]:
    files = {
        relative: sha256_file(PAPER_ROOT / relative)
        for relative in CORE_SOURCE_RELATIVE_PATHS
    }
    return {"files": files, "sha256": sha256_bytes(canonical_json_bytes(files))}


def protocol_contract() -> dict[str, Any]:
    payload = {
        "seed": PINNED_SEED,
        "arm_order": list(ARM_ORDER),
        "arm_overrides": ARM_OVERRIDES,
        "protocol": PROTOCOL,
        "spectral_backend": "manual_cotangent",
        "eigsh_rng_seed": PINNED_EIGSH_RNG_SEED,
        "determinism": determinism_policy(PINNED_SEED),
    }
    return {"payload": payload, "sha256": sha256_bytes(canonical_json_bytes(payload))}


def collect_environment(device: str) -> dict[str, Any]:
    import torch

    packages = {}
    for name in ("numpy", "scipy", "omegaconf", "matplotlib", "trimesh", "pytest", "tqdm", "xatlas"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": device,
        "packages": packages,
        "determinism": determinism_policy(PINNED_SEED),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        environment["gpu_name"] = torch.cuda.get_device_name(0)
    return environment


def _selected_scopes(scope: str) -> tuple[str, ...]:
    if scope == "all":
        return ("smoke", "compact", "broader")
    if scope in {"smoke", "compact", "broader", "quick"}:
        return (scope,)
    raise ValueError(f"unknown scope: {scope}")


def _selected_table_scopes(scope: str) -> tuple[str, ...]:
    if scope == "all":
        return ("compact", "broader")
    if scope in {"compact", "broader", "quick"}:
        return (scope,)
    raise ValueError(f"unknown table scope: {scope}")


def prepare_inputs(
    scope: str,
    input_root: Path,
    out_dir: Path,
    *,
    device: str,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    license_path: Path = DEFAULT_LICENSE_PATH,
) -> dict[str, Any]:
    require_manual_cotangent_backend()
    manifest = read_json(manifest_path)
    all_rows = validate_manifest_contract(manifest)
    requested_scopes = _selected_scopes(scope)
    selected = [
        row
        for row in all_rows
        if row["scope"] in requested_scopes
        or ("smoke" in requested_scopes and row["id"] in SMOKE_INPUT_IDS)
    ]
    selected = list({row["id"]: row for row in selected}.values())
    selected_ids = {row["id"] for row in selected}
    license_rows = load_license_rows(
        license_path,
        all_rows,
        require_resolved=True,
        selected_ids=selected_ids,
    )
    selected_licenses = [row for row in license_rows if row["input_id"] in selected_ids]
    if len(selected_licenses) != len(selected):
        raise ValueError("selected license rows do not match selected inputs")

    observed_paths = set()
    root = input_root.resolve(strict=True)
    for selected_scope in (("broader",) if scope == "smoke" else tuple({str(row["scope"]) for row in selected})):
        scope_dir = root / selected_scope
        if scope_dir.exists():
            observed_paths.update(
                path.resolve(strict=True).relative_to(root).as_posix()
                for path in scope_dir.rglob("*.obj")
                if path.is_file()
            )
    expected_paths = {str(row["relative_path"]) for row in selected}
    if scope == "smoke":
        observed_paths &= expected_paths
    if observed_paths != expected_paths:
        raise ValueError(
            "input root membership differs from manifest: "
            f"missing={sorted(expected_paths - observed_paths)}, extra={sorted(observed_paths - expected_paths)}"
        )

    prepared_rows = []
    _ensure_paper_import_path()
    analyze_chart = importlib.import_module("src.chart_validation").analyze_chart
    for row in selected:
        path = resolve_input_path(root, str(row["relative_path"]))
        if path.stat().st_size != row["size_bytes"] or sha256_file(path) != row["sha256"]:
            raise ValueError(f"input bytes differ from manifest: {row['id']}")
        vertices, faces = parse_obj_indexed(path, normalize=True)
        if sha256_array(vertices) != row["parsed_vertices_sha256"]:
            raise ValueError(f"parsed vertices differ from manifest: {row['id']}")
        if sha256_array(faces) != row["parsed_faces_sha256"]:
            raise ValueError(f"parsed faces differ from manifest: {row['id']}")
        analysis = analyze_chart(vertices, faces)
        if not analysis.is_valid_for_tutte:
            raise ValueError(f"input is not a disk-chart collection: {row['id']} ({analysis.status})")
        observed = (vertices.shape[0], faces.shape[0], len(analysis.components))
        expected = (row["num_vertices"], row["num_faces"], row["num_components"])
        if observed != expected:
            raise ValueError(f"input topology differs from manifest: {row['id']}")
        prepared_rows.append(copy.deepcopy(row))

    jobs = []
    for selected_scope in requested_scopes:
        if selected_scope == "smoke":
            jobs.extend(job.to_dict() for job in build_scientific_smoke_jobs(all_rows))
        else:
            jobs.extend(job.to_dict() for job in build_jobs(selected, selected_scope, device))
    if scope == "all" and len(jobs) != EXPECTED_CLEAN_ATTEMPTS:
        raise AssertionError("all paper scopes must prepare exactly 309 attempts")
    core = core_source_contract()
    protocol = protocol_contract()
    environment = collect_environment(device)
    payload = {
        "schema_version": PREPARED_SCHEMA_VERSION,
        "kind": "geoint_component_ablation_prepared",
        "scope": scope,
        "paper_evidence": scope != "smoke",
        "inputs": prepared_rows,
        "jobs": jobs,
        "core": core,
        "protocol": protocol,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "environment_sha256": sha256_bytes(canonical_json_bytes(environment)),
        "license_gate": {
            "status": "resolved",
            "csv_sha256": sha256_file(license_path),
        },
    }
    atomic_write_json(out_dir / "prepared_manifest.json", payload)
    atomic_write_json(out_dir / "environment.json", environment)
    return payload


def _write_quick_fixture(out_dir: Path) -> tuple[Path, str]:
    """Triangulate the repository's quad fixture into generated quick input."""
    if not QUICK_FIXTURE_PATH.is_file():
        raise FileNotFoundError(QUICK_FIXTURE_PATH)
    destination = out_dir / "quick" / "inputs" / "simple_quad_triangulated.obj"
    lines = QUICK_FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
    output = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("f "):
            tokens = stripped.split()[1:]
            if len(tokens) != 4:
                raise ValueError("quick fixture must contain one quadrilateral face")
            output.append("f " + " ".join((tokens[0], tokens[1], tokens[2])))
            output.append("f " + " ".join((tokens[0], tokens[2], tokens[3])))
        else:
            output.append(line)
    atomic_write_text(destination, "\n".join(output) + "\n")
    return destination, "quick/inputs/simple_quad_triangulated.obj"


def prepare_quick(out_dir: Path, device: str) -> tuple[dict[str, Any], Path]:
    device = validate_run_device(quick=True, device=device)
    fixture, relative = _write_quick_fixture(out_dir)
    vertices, faces = parse_obj_indexed(fixture, normalize=True)
    row = {
        "id": "simple_quad",
        "scope": "quick",
        "relative_path": relative,
        "size_bytes": fixture.stat().st_size,
        "sha256": sha256_file(fixture),
        "parsed_vertices_sha256": sha256_array(vertices),
        "parsed_faces_sha256": sha256_array(faces),
        "num_vertices": int(vertices.shape[0]),
        "num_faces": int(faces.shape[0]),
        "num_components": 1,
    }
    environment = collect_environment(device)
    payload = {
        "schema_version": PREPARED_SCHEMA_VERSION,
        "kind": "geoint_component_ablation_prepared",
        "scope": "quick",
        "paper_evidence": False,
        "source_fixture": "fixtures/simple_quad.obj",
        "inputs": [row],
        "jobs": [job.to_dict() for job in build_jobs([row], "quick", device)],
        "core": core_source_contract(),
        "protocol": protocol_contract(),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "environment_sha256": sha256_bytes(canonical_json_bytes(environment)),
    }
    atomic_write_json(out_dir / "prepared_manifest.json", payload)
    atomic_write_json(out_dir / "environment.json", environment)
    return payload, out_dir


def _job_dict(job: JobSpec | dict[str, Any]) -> dict[str, Any]:
    return job.to_dict() if isinstance(job, JobSpec) else copy.deepcopy(job)


def _job_key(job: JobSpec | dict[str, Any]) -> tuple[str, str, str]:
    data = _job_dict(job)
    return str(data["scope"]), str(data["input_id"]), str(data["arm"])


def _scope_paths(out_dir: Path, job: dict[str, Any]) -> tuple[Path, Path]:
    stem = f"{job['input_id']}__{job['arm']}"
    record = out_dir / job["scope"] / "records" / f"{stem}.json"
    state = out_dir / job["scope"] / "states" / f"{stem}.npz"
    return record, state


def _preprocessing_contract(job: dict[str, Any], config_sha256: str, row: dict[str, Any]) -> str:
    payload = {
        "input_sha256": row["sha256"],
        "parsed_vertices_sha256": row["parsed_vertices_sha256"],
        "parsed_faces_sha256": row["parsed_faces_sha256"],
        "config_sha256": config_sha256,
        "arm": job["arm"],
        "backend": "manual_cotangent",
        "eigsh_rng_seed": PINNED_EIGSH_RNG_SEED,
    }
    return sha256_bytes(canonical_json_bytes(payload))


def _runtime_config(
    job: dict[str, Any],
    mesh_path: Path,
    modules: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any], str]:
    modules = install_solver_adapters() if modules is None else modules
    OmegaConf = modules["OmegaConf"]
    arm_cfg = job_config_payload(str(job["scope"]), str(job["relative_path"]), str(job["arm"]))
    if int(arm_cfg["optimization"]["warmup_iterations"]) != int(job["warmup_iterations"]):
        raise ValueError("job/config warm-up mismatch")
    config_hash = sha256_bytes(canonical_json_bytes(arm_cfg))
    if config_hash != job.get("config_sha256"):
        raise ValueError("job/config identity mismatch")
    runtime = copy.deepcopy(arm_cfg)
    runtime["mesh"]["path"] = str(mesh_path)
    return OmegaConf.create(runtime), arm_cfg, config_hash


def _state_preprocessing_hash(state_path: Path) -> str:
    with np.load(state_path, allow_pickle=False) as data:
        keys = ("features", "eigenvalues", "eigenvectors", "warmup_target")
        payload = {key: sha256_array(data[key]) for key in keys}
    return sha256_bytes(canonical_json_bytes(payload))


def collect_preprocessing_arrays(
    capture: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Return the complete finite preprocessing state or fail closed."""
    raw = {
        "features": capture.get("features"),
        "eigenvalues": result.get("eigenvalues"),
        "eigenvectors": result.get("eigenvectors"),
        "warmup_target": result.get("warmup_target"),
    }
    missing = [name for name, value in raw.items() if value is None]
    if missing:
        raise RuntimeError(f"incomplete preprocessing capture: {', '.join(missing)}")
    arrays = {name: np.ascontiguousarray(value) for name, value in raw.items()}
    invalid = [
        name
        for name, value in arrays.items()
        if value.dtype.hasobject or not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all()
    ]
    if invalid:
        raise RuntimeError(f"non-finite preprocessing capture: {', '.join(invalid)}")
    return arrays


def validate_job_contract(job: dict[str, Any], expected: dict[str, Any] | None = None) -> None:
    """Validate the complete immutable job identity."""
    if not isinstance(job, dict) or set(job) != JOB_FIELDS:
        raise ValueError("terminal record job fields do not match the strict schema")
    if expected is not None and job != expected:
        raise ValueError("terminal record job does not equal the full expected job")
    scope = job["scope"]
    if scope not in PROTOCOL:
        raise ValueError("terminal record job has an invalid scope")
    if job["arm"] not in ARM_ORDER:
        raise ValueError("terminal record job has an invalid arm")
    if not isinstance(job["input_id"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", job["input_id"]):
        raise ValueError("terminal record job has an unsafe input ID")
    relative = validate_relative_posix(str(job["relative_path"]))
    expected_path_scope = "broader" if scope == "smoke" else scope
    if not relative.parts or relative.parts[0] != expected_path_scope:
        raise ValueError("terminal record job path does not match its scope")
    expected_quick = scope == "quick"
    if type(job["quick"]) is not bool or job["quick"] != expected_quick:
        raise ValueError("terminal record job has an inconsistent quick flag")
    expected_paper_evidence = scope in {"compact", "broader"}
    if type(job["paper_evidence"]) is not bool or job["paper_evidence"] != expected_paper_evidence:
        raise ValueError("terminal record job has an inconsistent paper-evidence flag")
    if type(job["seed"]) is not int or job["seed"] != PINNED_SEED:
        raise ValueError("terminal record job has the wrong seed")
    if type(job["iterations"]) is not int or job["iterations"] != int(PROTOCOL[scope]["iterations"]):
        raise ValueError("terminal record job has the wrong iteration budget")
    expected_warmup = 0 if job["arm"] == "no_tutte" else int(PROTOCOL[scope]["warmup_iterations"])
    if type(job["warmup_iterations"]) is not int or job["warmup_iterations"] != expected_warmup:
        raise ValueError("terminal record job has the wrong warm-up budget")
    validate_run_device(quick=expected_quick, device=job["device"])
    expected_config = job_config_sha256(scope, str(job["relative_path"]), str(job["arm"]))
    if job["config_sha256"] != expected_config:
        raise ValueError("terminal record job has the wrong config identity")


def expected_provenance(
    job: dict[str, Any],
    row: dict[str, Any],
    prepared: dict[str, Any],
) -> dict[str, Any]:
    """Derive record provenance solely from the prepared immutable contract."""
    return {
        "input_sha256": row["sha256"],
        "parsed_vertices_sha256": row["parsed_vertices_sha256"],
        "parsed_faces_sha256": row["parsed_faces_sha256"],
        "config_sha256": job["config_sha256"],
        "core_sha256": prepared["core"]["sha256"],
        "runner_sha256": prepared["runner_sha256"],
        "environment_sha256": prepared["environment_sha256"],
        "preprocessing_sha256": _preprocessing_contract(job, job["config_sha256"], row),
    }


def _validate_numeric(value: Any, name: str, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if type(value) not in {int, float} or not math.isfinite(float(value)):
        raise ValueError(f"terminal record {name} must be finite")


def _validate_state_array_contract(
    arrays: dict[str, np.ndarray],
    record: dict[str, Any],
) -> None:
    """Validate exact frozen-state dtypes, shapes, values, and configuration."""
    vertices = arrays["vertices"]
    faces = arrays["faces"]
    uv = arrays["uv"]
    features = arrays["features"]
    eigenvalues = arrays["eigenvalues"]
    eigenvectors = arrays["eigenvectors"]
    warmup_target = arrays["warmup_target"]
    expected_dtypes = {
        "vertices": np.dtype(np.float64),
        "faces": np.dtype(np.int64),
        "uv": np.dtype(np.float64),
        "features": np.dtype(np.float32),
        "eigenvalues": np.dtype(np.float64),
        "eigenvectors": np.dtype(np.float64),
        "warmup_target": np.dtype(np.float64),
    }
    for name, expected_dtype in expected_dtypes.items():
        if arrays[name].dtype != expected_dtype:
            raise ValueError(
                f"terminal record state array {name} has dtype {arrays[name].dtype}, "
                f"expected {expected_dtype}"
            )

    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 1:
        raise ValueError("terminal record state has invalid vertices shape")
    n_vertices = int(vertices.shape[0])
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or faces.shape[0] != record["counts"]["input_faces"]
    ):
        raise ValueError("terminal record state has invalid faces shape")
    if faces.size == 0 or int(faces.min()) < 0 or int(faces.max()) >= n_vertices:
        raise ValueError("terminal record state faces contain out-of-range indices")
    if uv.shape != (n_vertices, 2):
        raise ValueError("terminal record state has invalid UV shape")

    job = record["job"]
    config = job_config_payload(job["scope"], job["relative_path"], job["arm"])
    if sha256_bytes(canonical_json_bytes(config)) != job["config_sha256"]:
        raise ValueError("terminal record state job configuration is inconsistent")
    spectral_width = int(config["spectral"]["k"])
    expected_shapes = {
        "features": (n_vertices, 3 + spectral_width),
        "eigenvalues": (spectral_width,),
        "eigenvectors": (n_vertices, spectral_width),
        "warmup_target": (n_vertices, 2),
    }
    for name, expected_shape in expected_shapes.items():
        if arrays[name].shape != expected_shape:
            raise ValueError(
                f"terminal record state array {name} has shape {arrays[name].shape}, "
                f"expected {expected_shape}"
            )

    finite_names = (
        "vertices",
        "features",
        "eigenvalues",
        "eigenvectors",
        "warmup_target",
    )
    for name in finite_names:
        if not np.isfinite(arrays[name]).all():
            raise ValueError(f"terminal record state array {name} must be finite")
    if record["finite"] and not np.isfinite(uv).all():
        raise ValueError("terminal record state UVs must be finite for a finite result")

    expected_features = np.concatenate([vertices, eigenvectors], axis=1).astype(np.float32)
    if not np.array_equal(features, expected_features):
        raise ValueError("terminal record state features disagree with vertices/eigenvectors")
    _ensure_paper_import_path()
    initialization = importlib.import_module("src.initialization")
    expected_target = initialization.build_warmup_target(
        str(config["warmup"]["target"]),
        vertices,
        faces,
        eigenvectors,
        require_disk=bool(config["mesh"]["require_disk"]),
    )
    if not np.array_equal(warmup_target, np.asarray(expected_target, dtype=np.float64)):
        raise ValueError("terminal record state warm-up target disagrees with its configuration")


def _validate_state_against_record(record: dict[str, Any], out_dir: Path) -> None:
    job = record["job"]
    state = record["final_state"]
    expected_state = _scope_paths(out_dir, job)[1].relative_to(out_dir).as_posix()
    if state["relative_path"] != expected_state:
        raise ValueError("terminal record state path does not match its job")
    state_path = resolve_input_path(out_dir, state["relative_path"])
    if sha256_file(state_path) != state["sha256"]:
        raise ValueError("terminal record state hash mismatch")
    with np.load(state_path, allow_pickle=False) as data:
        if set(data.files) != set(STATE_ARRAYS):
            raise ValueError("terminal record state arrays do not match the strict schema")
        arrays = {name: np.ascontiguousarray(data[name]) for name in STATE_ARRAYS}
    _validate_state_array_contract(arrays, record)
    vertices = arrays["vertices"]
    faces = arrays["faces"]
    uv = arrays["uv"]
    if sha256_array(vertices) != record["provenance"]["parsed_vertices_sha256"]:
        raise ValueError("terminal record state vertices do not match parsed provenance")
    if sha256_array(faces) != record["provenance"]["parsed_faces_sha256"]:
        raise ValueError("terminal record state faces do not match parsed provenance")
    if _state_preprocessing_hash(state_path) != record["preprocessing"]["observed_sha256"]:
        raise ValueError("terminal record preprocessing hash mismatch")

    _ensure_paper_import_path()
    compute_metrics = importlib.import_module("src.evaluate").compute_metrics
    metrics = compute_metrics(uv, vertices, faces)
    observed = {
        "E_SD": float(metrics["E_SD"]),
        "conformal": float(metrics["conformal_distortion"]),
        "area_var": float(metrics["area_distortion_var"]),
        "min_det": float(metrics["min_det_J"]),
        "max_det": float(metrics["max_det_J"]),
        "mean_det": float(metrics["mean_det_J"]),
    }
    state_finite = bool(np.isfinite(uv).all() and all(math.isfinite(value) for value in observed.values()))
    if state_finite != record["finite"]:
        raise ValueError("terminal record finite flag disagrees with its state")
    if state_finite:
        if int(metrics["num_flipped"]) != record["counts"]["flips"]:
            raise ValueError("terminal record flip count disagrees with its state")
        for name, value in observed.items():
            if value != float(record["metrics"][name]):
                raise ValueError(f"terminal record metric {name} disagrees with its state")


def validate_terminal_record(
    record: dict[str, Any],
    *,
    expected_job: dict[str, Any] | None = None,
    expected_record_provenance: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> None:
    """Reject any terminal record whose schema or scientific truth is inconsistent."""
    required = {
        "schema_version",
        "job",
        "provenance",
        "outcome",
        "result_status",
        "completed",
        "finite",
        "valid",
        "counts",
        "metrics",
        "failure",
        "preprocessing",
        "final_state",
        "timing",
    }
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("terminal record fields do not match the strict schema")
    if record["schema_version"] != RECORD_SCHEMA_VERSION:
        raise ValueError("terminal record schema version mismatch")
    validate_job_contract(record["job"], expected_job)

    provenance = record["provenance"]
    if not isinstance(provenance, dict) or set(provenance) != PROVENANCE_FIELDS:
        raise ValueError("terminal record provenance fields do not match the strict schema")
    if any(not SHA256_RE.fullmatch(str(value)) for value in provenance.values()):
        raise ValueError("terminal record provenance contains an invalid hash")
    if provenance["config_sha256"] != record["job"]["config_sha256"]:
        raise ValueError("terminal record provenance config identity mismatch")
    if expected_record_provenance is not None and provenance != expected_record_provenance:
        raise ValueError("terminal record provenance does not equal the prepared contract")

    status = record["result_status"]
    if status not in {"valid", "invalid", "non_finite", "exception"}:
        raise ValueError("terminal record has an invalid result status")
    expected_outcome = "exception" if status == "exception" else "completed"
    expected_completed = status != "exception"
    expected_finite = status in {"valid", "invalid"}
    expected_valid = status == "valid"
    if record["outcome"] != expected_outcome:
        raise ValueError("terminal record outcome contradicts its status")
    if type(record["completed"]) is not bool or record["completed"] != expected_completed:
        raise ValueError("terminal record completed flag contradicts its status")
    if type(record["finite"]) is not bool or record["finite"] != expected_finite:
        raise ValueError("terminal record finite flag contradicts its status")
    if type(record["valid"]) is not bool or record["valid"] != expected_valid:
        raise ValueError("terminal record valid flag contradicts its status")

    counts = record["counts"]
    if not isinstance(counts, dict) or set(counts) != {"input_faces", "flips", "determinant_population"}:
        raise ValueError("terminal record counts do not match the strict schema")
    if type(counts["input_faces"]) is not int or counts["input_faces"] <= 0:
        raise ValueError("terminal record input-face count must be positive")
    if expected_finite:
        if type(counts["flips"]) is not int or not 0 <= counts["flips"] <= counts["input_faces"]:
            raise ValueError("terminal record finite flip count is invalid")
        if counts["determinant_population"] != counts["input_faces"]:
            raise ValueError("terminal record determinant population is inconsistent")
    elif counts["flips"] is not None or counts["determinant_population"] != 0:
        raise ValueError("terminal record unknown flips must remain null with zero population")

    metrics = record["metrics"]
    if not isinstance(metrics, dict) or set(metrics) != METRIC_FIELDS:
        raise ValueError("terminal record metrics do not match the strict schema")
    for name, value in metrics.items():
        _validate_numeric(value, f"metric {name}", allow_none=not expected_finite)
        if not expected_finite and value is not None:
            raise ValueError("terminal record non-finite metrics must be null")
    if status == "valid" and (counts["flips"] != 0 or float(metrics["min_det"]) <= 0.0):
        raise ValueError("terminal record valid geometry is contradictory")
    if status == "invalid" and counts["flips"] == 0 and float(metrics["min_det"]) > 0.0:
        raise ValueError("terminal record invalid geometry is contradictory")

    preprocessing = record["preprocessing"]
    if not isinstance(preprocessing, dict) or set(preprocessing) != {
        "backend",
        "warmup_target_kind",
        "observed_sha256",
    }:
        raise ValueError("terminal record preprocessing does not match the strict schema")
    if preprocessing["backend"] != "manual_cotangent":
        raise ValueError("terminal record preprocessing backend is inconsistent")
    expected_target = "spectral" if record["job"]["arm"] == "no_tutte" else "tutte"
    if preprocessing["warmup_target_kind"] != expected_target:
        raise ValueError("terminal record warm-up target is inconsistent")
    if expected_completed:
        if not SHA256_RE.fullmatch(str(preprocessing["observed_sha256"])):
            raise ValueError("terminal record preprocessing hash is invalid")
    elif preprocessing["observed_sha256"] is not None:
        raise ValueError("terminal record exception cannot claim preprocessing identity")

    state = record["final_state"]
    if expected_completed:
        if not isinstance(state, dict) or set(state) != {"relative_path", "sha256", "arrays"}:
            raise ValueError("terminal record final state does not match the strict schema")
        validate_relative_posix(str(state["relative_path"]))
        if not SHA256_RE.fullmatch(str(state["sha256"])) or state["arrays"] != list(STATE_ARRAYS):
            raise ValueError("terminal record final state identity is invalid")
    elif state is not None:
        raise ValueError("terminal record exception cannot have a final state")

    failure = record["failure"]
    if status == "exception":
        if not isinstance(failure, dict) or set(failure) != {
            "category",
            "stage",
            "type",
            "message",
        }:
            raise ValueError("terminal record failure does not match the strict schema")
        if any(not isinstance(failure[name], str) or not failure[name] for name in failure):
            raise ValueError("terminal record failure fields must be non-empty strings")
        if failure["category"] not in {
            "determinism",
            "resource_exhaustion",
            "setup",
            "execution",
        }:
            raise ValueError("terminal record failure category is invalid")
        classified = _fatal_category_from_identity(
            failure["type"], failure["message"], failure["stage"]
        )
        expected_category = classified or "execution"
        if failure["category"] != expected_category:
            raise ValueError("terminal record failure category contradicts its stable signature")
    elif failure is not None:
        raise ValueError("terminal record completed result cannot contain a failure")

    timing = record["timing"]
    if not isinstance(timing, dict) or set(timing) != {
        "preprocessing_seconds",
        "optimization_seconds",
        "wall_seconds",
    }:
        raise ValueError("terminal record timing does not match the strict schema")
    for name, value in timing.items():
        _validate_numeric(value, f"timing {name}", allow_none=name != "wall_seconds")
        if value is not None and float(value) < 0.0:
            raise ValueError("terminal record timing cannot be negative")
    if out_dir is not None and expected_completed:
        _validate_state_against_record(record, out_dir)


def validate_resume_record(
    record_path: Path,
    out_dir: Path,
    expected_job: dict[str, Any],
    expected_provenance: dict[str, Any],
) -> dict[str, Any]:
    record = read_json(record_path)
    validate_terminal_record(
        record,
        expected_job=expected_job,
        expected_record_provenance=expected_provenance,
        out_dir=out_dir,
    )
    return record


def _safe_failure_message(exc: Exception, paths: Iterable[Path]) -> str:
    message = str(exc).replace("\r", " ").replace("\n", " ")
    for path in paths:
        message = message.replace(str(path), "<path>")
        message = message.replace(path.as_posix(), "<path>")
    message = re.sub(r"[A-Za-z]:[\\/][^ ]+", "<path>", message)
    return message[:500]


def _fatal_category_from_identity(
    type_name: str,
    message_text: str,
    stage: str,
) -> str | None:
    """Classify stable fatal identities with resource exhaustion first."""
    class_name = type_name.lower()
    message = message_text.lower()
    resource_signatures = (
        "out of memory",
        "cannot allocate memory",
        "can't allocate memory",
        "could not allocate",
        "unable to allocate",
        "failed to allocate memory",
        "memory allocation failed",
        "not enough memory",
        "not enough gpu",
        "cublas_status_alloc_failed",
        "cudnn_status_alloc_failed",
        "defaultcpuallocator",
        "std::bad_alloc",
        "bad allocation",
    )
    if (
        class_name in {
            "memoryerror",
            "outofmemoryerror",
            "_arraymemoryerror",
            "arraymemoryerror",
        }
        or any(signature in message for signature in resource_signatures)
    ):
        return "resource_exhaustion"
    deterministic_signatures = (
        "deterministic implementation",
        "deterministic mode",
        "deterministic algorithm",
        "nondeterministic",
        "non-deterministic",
        "cublas_workspace_config",
    )
    if stage == "deterministic_setup" or any(
        signature in message for signature in deterministic_signatures
    ):
        return "determinism"
    if stage in {"adapter_install", "runtime_config"}:
        return "setup"
    return None


def _fatal_attempt_category(exc: Exception, stage: str) -> str | None:
    """Classify a live exception using its stable type and normalized message."""
    return _fatal_category_from_identity(type(exc).__name__, str(exc), stage)


def _fatal_attempt_exception(exc: Exception, stage: str) -> bool:
    return _fatal_attempt_category(exc, stage) is not None


def run_one_job(
    job_spec: JobSpec | dict[str, Any],
    row: dict[str, Any],
    input_root: Path,
    out_dir: Path,
    prepared: dict[str, Any],
    *,
    resume: bool,
) -> dict[str, Any]:
    job = _job_dict(job_spec)
    validate_job_contract(job)
    record_path, state_path = _scope_paths(out_dir, job)
    provenance = expected_provenance(job, row, prepared)
    if record_path.exists():
        if not resume:
            raise FileExistsError(f"record already exists: {record_path.name}")
        return validate_resume_record(record_path, out_dir, job, provenance)

    start = time.perf_counter()
    mesh_path: Path | None = None
    vertices = faces = None
    preprocessing_seconds = optimization_seconds = None
    fatal_exception: Exception | None = None
    fatal_category: str | None = None
    try:
        _ACTIVE_STAGE["name"] = "deterministic_setup"
        applied_policy = configure_determinism(int(job["seed"]))
        expected_policy = prepared["protocol"]["payload"]["determinism"]
        if applied_policy != expected_policy:
            raise RuntimeError("applied deterministic policy differs from prepared protocol")
        _ACTIVE_STAGE["name"] = "adapter_install"
        modules = install_solver_adapters()
        _ACTIVE_STAGE["name"] = "input_resolution"
        mesh_path = resolve_input_path(input_root, job["relative_path"])
        _ACTIVE_STAGE["name"] = "runtime_config"
        cfg, _config_payload, config_hash = _runtime_config(job, mesh_path, modules)
        if config_hash != job["config_sha256"]:
            raise ValueError("runtime config differs from immutable job identity")
        _ACTIVE_STAGE["name"] = "input_validation"
        vertices, faces = parse_obj_indexed(mesh_path, normalize=True)
        if sha256_array(vertices) != row["parsed_vertices_sha256"] or sha256_array(faces) != row["parsed_faces_sha256"]:
            raise ValueError("parsed input differs from prepared manifest")
        _PREPROCESSING_CAPTURE.clear()
        before_solver = time.perf_counter()
        _ACTIVE_STAGE["name"] = "optimizer_setup"
        optimizer = modules["UVOptimizer"](
            cfg,
            modules["torch"].device(str(job["device"])),
        )
        _ACTIVE_STAGE["name"] = "mesh_loading"
        result = optimizer.run()
        solver_elapsed = time.perf_counter() - before_solver
        preprocessing_seconds = float(result["timing"].get("spectral", 0.0))
        optimization_seconds = float(result["timing"].get("optimization", solver_elapsed))
        _ACTIVE_STAGE["name"] = "final_evaluation"
        uv = np.ascontiguousarray(result["uv"], dtype=np.float64)
        final_vertices = np.ascontiguousarray(result["vertices"], dtype=np.float64)
        final_faces = np.ascontiguousarray(result["faces"], dtype=np.int64)
        metrics_raw = modules["compute_metrics"](uv, final_vertices, final_faces)
        metric_values = {
            "E_SD": float(metrics_raw["E_SD"]),
            "conformal": float(metrics_raw["conformal_distortion"]),
            "area_var": float(metrics_raw["area_distortion_var"]),
            "min_det": float(metrics_raw["min_det_J"]),
            "max_det": float(metrics_raw["max_det_J"]),
            "mean_det": float(metrics_raw["mean_det_J"]),
        }
        finite = bool(
            np.isfinite(uv).all()
            and all(math.isfinite(value) for value in metric_values.values())
        )
        flips = int(metrics_raw["num_flipped"]) if finite else None
        valid = bool(finite and flips == 0 and metric_values["min_det"] > 0.0)
        status = "valid" if valid else ("invalid" if finite else "non_finite")
        preprocessing_arrays = collect_preprocessing_arrays(_PREPROCESSING_CAPTURE, result)
        features = preprocessing_arrays["features"]
        eigenvalues = preprocessing_arrays["eigenvalues"]
        eigenvectors = preprocessing_arrays["eigenvectors"]
        warmup_target = preprocessing_arrays["warmup_target"]
        _ACTIVE_STAGE["name"] = "state_write"
        atomic_write_npz(
            state_path,
            vertices=final_vertices,
            faces=final_faces,
            uv=uv,
            features=features,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors,
            warmup_target=warmup_target,
        )
        state_relative = state_path.relative_to(out_dir).as_posix()
        record = {
            "schema_version": RECORD_SCHEMA_VERSION,
            "job": job,
            "provenance": provenance,
            "outcome": "completed",
            "result_status": status,
            "completed": True,
            "finite": finite,
            "valid": valid,
            "counts": {
                "input_faces": int(final_faces.shape[0]),
                "flips": flips,
                "determinant_population": int(final_faces.shape[0]) if finite else 0,
            },
            "metrics": metric_values if finite else {key: None for key in metric_values},
            "failure": None,
            "preprocessing": {
                "backend": "manual_cotangent",
                "warmup_target_kind": str(cfg.warmup.target),
                "observed_sha256": _state_preprocessing_hash(state_path),
            },
            "final_state": {
                "relative_path": state_relative,
                "sha256": sha256_file(state_path),
                "arrays": [
                    "vertices",
                    "faces",
                    "uv",
                    "features",
                    "eigenvalues",
                    "eigenvectors",
                    "warmup_target",
                ],
            },
            "timing": {
                "preprocessing_seconds": preprocessing_seconds,
                "optimization_seconds": optimization_seconds,
                "wall_seconds": time.perf_counter() - start,
            },
        }
        _ACTIVE_STAGE["name"] = "state_validation"
        validate_terminal_record(
            record,
            expected_job=job,
            expected_record_provenance=provenance,
            out_dir=out_dir,
        )
    except Exception as exc:
        fatal_category = _fatal_attempt_category(exc, _ACTIVE_STAGE["name"])
        fatal_exception = exc if fatal_category is not None else None
        if state_path.is_file():
            state_path.unlink()
        safe_paths = [input_root, out_dir]
        if mesh_path is not None:
            safe_paths.append(mesh_path)
        record = {
            "schema_version": RECORD_SCHEMA_VERSION,
            "job": job,
            "provenance": provenance,
            "outcome": "exception",
            "result_status": "exception",
            "completed": False,
            "finite": False,
            "valid": False,
            "counts": {
                "input_faces": int(faces.shape[0]) if faces is not None else int(row["num_faces"]),
                "flips": None,
                "determinant_population": 0,
            },
            "metrics": {
                "E_SD": None,
                "conformal": None,
                "area_var": None,
                "min_det": None,
                "max_det": None,
                "mean_det": None,
            },
            "failure": {
                "category": fatal_category or "execution",
                "stage": _ACTIVE_STAGE["name"],
                "type": type(exc).__name__,
                "message": _safe_failure_message(exc, safe_paths),
            },
            "preprocessing": {
                "backend": "manual_cotangent",
                "warmup_target_kind": "spectral" if job["arm"] == "no_tutte" else "tutte",
                "observed_sha256": None,
            },
            "final_state": None,
            "timing": {
                "preprocessing_seconds": preprocessing_seconds,
                "optimization_seconds": optimization_seconds,
                "wall_seconds": time.perf_counter() - start,
            },
        }
        validate_terminal_record(
            record,
            expected_job=job,
            expected_record_provenance=provenance,
        )
    atomic_write_json(record_path, record)
    _ACTIVE_STAGE["name"] = "idle"
    if fatal_exception is not None:
        raise FatalAttemptError(
            f"recorded fatal {fatal_category} failure at {record['failure']['stage']}"
        ) from fatal_exception
    return record


def match_records_to_jobs(
    records: list[dict[str, Any]],
    jobs: list[JobSpec | dict[str, Any]],
) -> list[dict[str, Any]]:
    expected: dict[tuple[str, str, str], dict[str, Any]] = {}
    for job_spec in jobs:
        job = _job_dict(job_spec)
        validate_job_contract(job)
        key = _job_key(job)
        if key in expected:
            raise ValueError(f"duplicate expected job: {key}")
        expected[key] = job
    observed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("job"), dict):
            raise ValueError("terminal record has no job identity")
        key = _job_key(record["job"])
        if key not in expected:
            raise ValueError(f"unexpected record: {key}")
        if key in observed:
            raise ValueError(f"duplicate record: {key}")
        validate_terminal_record(record, expected_job=expected[key])
        observed[key] = record
    missing = [key for key in expected if key not in observed]
    if missing:
        raise ValueError(f"missing records: {missing}")
    return [observed[_job_key(job)] for job in jobs]


def safety_factorial(values: dict[str, float]) -> dict[str, float]:
    if set(values) != set(SAFETY_ARMS):
        raise ValueError("factorial values must contain exactly the four safety arms")
    full = float(values["full"])
    no_barrier = float(values["no_barrier"])
    no_rejection = float(values["no_rejection"])
    neither = float(values["neither"])
    return {
        "barrier_main_effect": 0.5 * ((full + no_rejection) - (no_barrier + neither)),
        "rejection_main_effect": 0.5 * ((full + no_barrier) - (no_rejection + neither)),
        "interaction": full - no_barrier - no_rejection + neither,
    }


def _validity_transitions(
    by_input: dict[str, dict[str, dict[str, Any]]],
    candidate_arm: str,
) -> dict[str, int]:
    counts = {
        "valid_to_valid": 0,
        "valid_to_nonvalid": 0,
        "nonvalid_to_valid": 0,
        "nonvalid_to_nonvalid": 0,
    }
    for records in by_input.values():
        full_valid = bool(records["full"]["valid"])
        candidate_valid = bool(records[candidate_arm]["valid"])
        key = (
            "valid_to_valid"
            if full_valid and candidate_valid
            else "valid_to_nonvalid"
            if full_valid
            else "nonvalid_to_valid"
            if candidate_valid
            else "nonvalid_to_nonvalid"
        )
        counts[key] += 1
    return counts


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def aggregate_records(
    records: list[dict[str, Any]],
    jobs: list[JobSpec | dict[str, Any]],
    scope: str,
) -> dict[str, Any]:
    ordered = match_records_to_jobs(records, jobs)
    arms: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        subset = [record for record in ordered if record["job"]["arm"] == arm]
        finite = [record for record in subset if record.get("finite")]
        valid = [record for record in subset if record.get("valid")]
        e_values = [float(record["metrics"]["E_SD"]) for record in finite if record["metrics"].get("E_SD") is not None]
        valid_e_values = [
            float(record["metrics"]["E_SD"])
            for record in valid
            if record["metrics"].get("E_SD") is not None
        ]
        det_values = [float(record["metrics"]["min_det"]) for record in finite if record["metrics"].get("min_det") is not None]
        time_values = [float(record["timing"]["wall_seconds"]) for record in subset if record.get("timing", {}).get("wall_seconds") is not None]
        known_flip_records = [record for record in finite if record.get("counts", {}).get("flips") is not None]
        arms[arm] = {
            "tried": len(subset),
            "completed": sum(bool(record.get("completed")) for record in subset),
            "finite": len(finite),
            "valid": len(valid),
            "status_counts": {
                status: sum(record.get("result_status") == status for record in subset)
                for status in ("valid", "invalid", "non_finite", "exception")
            },
            "median_finite_E_SD": _median(e_values),
            "median_finite_E_SD_population": len(e_values),
            "median_valid_E_SD": _median(valid_e_values),
            "median_valid_E_SD_population": len(valid_e_values),
            "median_min_det": _median(det_values),
            "median_min_det_population": len(det_values),
            "median_wall_seconds": _median(time_values),
            "runtime_population": len(time_values),
            "flips": sum(int(record["counts"]["flips"]) for record in known_flip_records),
            "flips_population_faces": sum(int(record["counts"]["input_faces"]) for record in known_flip_records),
            "inputs_with_flips": sum(int(record["counts"]["flips"]) > 0 for record in known_flip_records),
        }

    by_input: dict[str, dict[str, dict[str, Any]]] = {}
    for record in ordered:
        by_input.setdefault(record["job"]["input_id"], {})[record["job"]["arm"]] = record
    components = {}
    for arm in COMPONENT_ARMS:
        deltas = []
        for input_records in by_input.values():
            full = input_records.get("full")
            candidate = input_records.get(arm)
            if not full or not candidate or not full.get("finite") or not candidate.get("finite"):
                continue
            deltas.append(float(candidate["metrics"]["E_SD"]) - float(full["metrics"]["E_SD"]))
        components[arm] = {
            "comparison": f"{arm}-minus-full",
            "mean_delta_E_SD": float(np.mean(deltas)) if deltas else None,
            "median_delta_E_SD": _median(deltas),
            "delta_E_SD_population": len(deltas),
            "validity_transitions_from_full": _validity_transitions(by_input, arm),
        }

    valid_rates = {arm: arms[arm]["valid"] / arms[arm]["tried"] for arm in SAFETY_ARMS}
    finite_rates = {arm: arms[arm]["finite"] / arms[arm]["tried"] for arm in SAFETY_ARMS}
    common_finite_inputs = [
        records
        for records in by_input.values()
        if all(records[arm]["finite"] for arm in SAFETY_ARMS)
    ]
    common_finite_means = {
        arm: (
            float(np.mean([float(records[arm]["metrics"]["E_SD"]) for records in common_finite_inputs]))
            if common_finite_inputs
            else None
        )
        for arm in SAFETY_ARMS
    }
    safety = {
        "arm_set": list(SAFETY_ARMS),
        "transitions_from_full": {
            arm: _validity_transitions(by_input, arm)
            for arm in SAFETY_ARMS
            if arm != "full"
        },
        "valid_rate": {
            "arm_values": valid_rates,
            "effects": safety_factorial(valid_rates),
        },
        "finite_rate": {
            "arm_values": finite_rates,
            "effects": safety_factorial(finite_rates),
        },
        "common_finite_E_SD": {
            "population_inputs": len(common_finite_inputs),
            "arm_values": common_finite_means,
            "effects": (
                safety_factorial({arm: float(common_finite_means[arm]) for arm in SAFETY_ARMS})
                if common_finite_inputs
                else None
            ),
        },
    }

    aggregate: dict[str, Any] = {
        "schema_version": 1,
        "kind": "geoint_component_ablation_aggregate",
        "scope": scope,
        "expected_attempts": len(jobs),
        "arms": arms,
        "component_comparisons": components,
        "safety_factorial": safety,
    }
    if scope in {"compact", "quick"}:
        for arm in ARM_ORDER:
            subset = [record for record in ordered if record["job"]["arm"] == arm]
            per_input = {
                record["job"]["input_id"]: record["metrics"].get("E_SD") if record.get("finite") else None
                for record in subset
            }
            finite_values = [float(value) for value in per_input.values() if value is not None]
            arms[arm]["per_input_E_SD"] = per_input
            arms[arm]["mean_E_SD"] = (
                float(np.mean(finite_values)) if len(finite_values) == len(subset) and subset else None
            )
            arms[arm]["mean_E_SD_population"] = len(finite_values)
            determinants = [
                float(record["metrics"]["min_det"])
                for record in subset
                if record.get("finite") and record["metrics"].get("min_det") is not None
            ]
            arms[arm]["worst_min_det"] = min(determinants) if determinants else None
            arms[arm]["worst_min_det_population"] = len(determinants)
    return aggregate


def _record_evidence(record: dict[str, Any]) -> str:
    status = record.get("result_status")
    if status == "non_finite":
        return "NF"
    if status == "exception":
        return f"failed:{record.get('failure', {}).get('stage', 'execution')}"
    return status or "---"


def _compact_number(value: float | None) -> str:
    return "---" if value is None else f"{float(value):.3f}"


def _compact_determinant(value: float | None) -> str:
    return "---" if value is None else f"{float(value):.5g}"


def _broader_energy(value: float | None) -> str:
    if value is None:
        return "---"
    if value != 0 and (abs(value) >= 1.0e5 or abs(value) < 1.0e-4):
        return f"{value:.4e}"
    return f"{value:.6g}"


def _broader_determinant(value: float | None) -> str:
    if value is None:
        return "---"
    return f"{value:.6f}" if abs(value) < 1.0 else f"{value:.3f}"


def _energy_with_population(value: float | None, population: int) -> str:
    return f"{_broader_energy(value)} ({population})"


def table_contract(aggregate: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    scope = aggregate["scope"]
    rows = []
    by_arm = {arm: [record for record in records if record["job"]["arm"] == arm] for arm in ARM_ORDER}
    for arm in ARM_ORDER:
        summary = aggregate["arms"][arm]
        if scope in {"compact", "quick"}:
            inputs = by_arm[arm]
            rendered_inputs = [
                (
                    _compact_number(record["metrics"].get("E_SD"))
                    if record.get("finite")
                    else _record_evidence(record)
                )
                for record in inputs
            ]
            statuses = "; ".join(
                f"{record['job']['input_id']}:{_record_evidence(record)}" for record in inputs
            )
            evidence = (
                f"{summary['flips']}/{summary['flips_population_faces']}; "
                f"{summary['valid']}/{summary['tried']}"
            )
            if any(record["result_status"] != "valid" for record in inputs):
                evidence += f" ({statuses})"
            row = {
                "arm": arm,
                "unrounded": {
                    "mean_E_SD": summary.get("mean_E_SD"),
                    "per_input_E_SD": summary.get("per_input_E_SD"),
                    "worst_min_det": summary.get("worst_min_det"),
                },
                "rendered": {
                    "label": ARM_LABELS[arm],
                    "mean_E_SD": _compact_number(summary.get("mean_E_SD")),
                    "per_input_E_SD": rendered_inputs,
                    "evidence": evidence,
                    "worst_min_det": _compact_determinant(summary.get("worst_min_det")),
                },
            }
        else:
            row = {
                "arm": arm,
                "unrounded": {
                    "median_finite_E_SD": summary["median_finite_E_SD"],
                    "median_valid_E_SD": summary["median_valid_E_SD"],
                    "median_min_det": summary["median_min_det"],
                    "median_wall_seconds": summary["median_wall_seconds"],
                },
                "rendered": {
                    "label": ARM_LABELS[arm],
                    "valid": f"{summary['valid']}/{summary['tried']}",
                    "flips": f"{summary['flips']}/{summary['flips_population_faces']}",
                    "median_finite_E_SD": _energy_with_population(
                        summary["median_finite_E_SD"], summary["median_finite_E_SD_population"]
                    ),
                    "median_valid_E_SD": _energy_with_population(
                        summary["median_valid_E_SD"], summary["median_valid_E_SD_population"]
                    ),
                    "median_min_det": _broader_determinant(summary["median_min_det"]),
                    "median_wall_seconds": "---" if summary["median_wall_seconds"] is None else f"{summary['median_wall_seconds']:.2f}",
                },
            }
        rows.append(row)
    return {"schema_version": 1, "scope": scope, "rows": rows}


def format_tex(contract: dict[str, Any]) -> str:
    lines = []
    if contract["scope"] in {"compact", "quick"}:
        for row in contract["rows"]:
            rendered = row["rendered"]
            per_input = " / ".join(rendered["per_input_E_SD"])
            lines.append(
                f"{rendered['label']} & {rendered['mean_E_SD']} & {per_input} & "
                f"{rendered['evidence']} & {rendered['worst_min_det']} \\\\"
            )
    else:
        for row in contract["rows"]:
            rendered = row["rendered"]
            lines.append(
                f"{rendered['label']} & {rendered['valid']} & {rendered['flips']} & "
                f"{rendered['median_finite_E_SD']} & {rendered['median_valid_E_SD']} & "
                f"{rendered['median_min_det']} & {rendered['median_wall_seconds']} \\\\"
            )
    return "\n".join(lines) + "\n"


def _collect_scope_records(
    out_dir: Path,
    scope: str,
    jobs: list[dict[str, Any]],
    prepared: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    records_dir = out_dir / scope / "records"
    expected_paths = {
        _scope_paths(out_dir, job)[0].resolve(strict=False)
        for job in jobs
    }
    observed_paths = set(records_dir.glob("*.json")) if records_dir.exists() else set()
    observed_resolved = {path.resolve(strict=True) for path in observed_paths}
    if observed_resolved - expected_paths:
        raise ValueError("unexpected record files are present")
    input_rows = {row["id"]: row for row in prepared.get("inputs", [])} if prepared is not None else {}
    records = []
    for job in jobs:
        path = _scope_paths(out_dir, job)[0]
        if not path.exists():
            continue
        record = read_json(path)
        provenance = (
            expected_provenance(job, input_rows[job["input_id"]], prepared)
            if prepared is not None
            else None
        )
        validate_terminal_record(
            record,
            expected_job=job,
            expected_record_provenance=provenance,
            out_dir=out_dir,
        )
        records.append(record)
    return records


def write_scope_outputs(out_dir: Path, scope: str, jobs: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = match_records_to_jobs(records, jobs)
    aggregate = aggregate_records(ordered, jobs, scope)
    contract = table_contract(aggregate, ordered)
    tex = format_tex(contract)
    scope_dir = out_dir / scope
    atomic_write_json(scope_dir / "aggregate.json", aggregate)
    atomic_write_json(scope_dir / "table_contract.json", contract)
    atomic_write_text(scope_dir / ("broader_rows.tex" if scope == "broader" else "compact_rows.tex"), tex)
    csv_path = scope_dir / "records.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "scope",
        "input_id",
        "arm",
        "outcome",
        "result_status",
        "completed",
        "finite",
        "valid",
        "input_faces",
        "flips",
        "E_SD",
        "min_det",
        "wall_seconds",
        "failure_stage",
    ]
    temporary = csv_path.with_name(f".{csv_path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in ordered:
            writer.writerow(
                {
                    "scope": record["job"]["scope"],
                    "input_id": record["job"]["input_id"],
                    "arm": record["job"]["arm"],
                    "outcome": record.get("outcome"),
                    "result_status": record.get("result_status"),
                    "completed": record.get("completed"),
                    "finite": record.get("finite"),
                    "valid": record.get("valid"),
                    "input_faces": record.get("counts", {}).get("input_faces"),
                    "flips": record.get("counts", {}).get("flips"),
                    "E_SD": record.get("metrics", {}).get("E_SD"),
                    "min_det": record.get("metrics", {}).get("min_det"),
                    "wall_seconds": record.get("timing", {}).get("wall_seconds"),
                    "failure_stage": (record.get("failure") or {}).get("stage"),
                }
            )
    os.replace(temporary, csv_path)
    summary = [
        f"# GeoInt {scope} component ablation",
        "",
        f"All {len(jobs)} expected attempts are retained in the denominators.",
        "",
        "| Arm | Tried | Completed | Finite | Valid |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARM_ORDER:
        row = aggregate["arms"][arm]
        summary.append(f"| {ARM_LABELS[arm]} | {row['tried']} | {row['completed']} | {row['finite']} | {row['valid']} |")
    atomic_write_text(scope_dir / "summary.md", "\n".join(summary) + "\n")
    return aggregate


def write_sha256_ledger(out_dir: Path) -> None:
    files = sorted(
        path for path in out_dir.rglob("*")
        if path.is_file() and path.name != "sha256sums.txt"
    )
    lines = [f"{sha256_file(path)}  {path.relative_to(out_dir).as_posix()}" for path in files]
    atomic_write_text(out_dir / "sha256sums.txt", "\n".join(lines) + "\n")


def scientific_record_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Return the path-, timing-, and message-independent scientific record."""
    validate_terminal_record(record)
    provenance = record["provenance"]
    return {
        "schema_version": record["schema_version"],
        "job": record["job"],
        "provenance": {
            name: provenance[name]
            for name in (
                "input_sha256",
                "parsed_vertices_sha256",
                "parsed_faces_sha256",
                "config_sha256",
                "core_sha256",
                "preprocessing_sha256",
            )
        },
        "outcome": record["outcome"],
        "result_status": record["result_status"],
        "completed": record["completed"],
        "finite": record["finite"],
        "valid": record["valid"],
        "counts": record["counts"],
        "metrics": record["metrics"],
        "failure": (
            None
            if record["failure"] is None
            else {name: record["failure"][name] for name in ("stage", "type")}
        ),
        "preprocessing": record["preprocessing"],
    }


def _content_block(content: Any) -> dict[str, Any]:
    return {"content": content, "sha256": sha256_bytes(canonical_json_bytes(content))}


def scope_evidence(
    out_dir: Path,
    scope: str,
    jobs: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recompute every exact evidence layer for one frozen scope."""
    ordered = match_records_to_jobs(records, jobs)
    for record in ordered:
        validate_terminal_record(record, expected_job=record["job"], out_dir=out_dir)
    record_hashes = {}
    state_hashes = {}
    scientific_hashes = {}
    for record in ordered:
        job = record["job"]
        record_path, _ = _scope_paths(out_dir, job)
        relative_record = record_path.relative_to(out_dir).as_posix()
        if not record_path.is_file():
            raise FileNotFoundError(f"frozen record is missing: {relative_record}")
        if read_json(record_path) != record:
            raise ValueError(f"loaded record differs from frozen file: {relative_record}")
        record_hashes[relative_record] = sha256_file(record_path)
        state = record["final_state"]
        if state is not None:
            state_hashes[state["relative_path"]] = state["sha256"]
        scientific_hashes[f"{job['input_id']}/{job['arm']}"] = sha256_bytes(
            canonical_json_bytes(scientific_record_payload(record))
        )
    aggregate = aggregate_records(ordered, jobs, scope)
    contract = table_contract(aggregate, ordered)
    tex = format_tex(contract)
    return {
        "expected_attempts": len(jobs),
        "jobs": _content_block(jobs),
        "record_sha256s": record_hashes,
        "state_sha256s": state_hashes,
        "scientific_payload_sha256s": scientific_hashes,
        "aggregate": _content_block(aggregate),
        "table_contract": _content_block(contract),
        "tex": {"content": tex, "sha256": sha256_bytes(tex.encode("utf-8"))},
    }


def compare_scope_evidence(
    actual: dict[str, Any],
    expected: dict[str, Any],
    scope: str,
) -> None:
    """Require exact equality at every frozen scope-evidence layer."""
    fields = {
        "expected_attempts",
        "jobs",
        "record_sha256s",
        "state_sha256s",
        "scientific_payload_sha256s",
        "aggregate",
        "table_contract",
        "tex",
    }
    if set(actual) != fields or set(expected) != fields:
        missing = sorted(fields - set(expected))
        raise ValueError(f"{scope} expected evidence fields are incomplete: {missing}")
    for field in fields:
        if canonical_json_bytes(actual[field]) != canonical_json_bytes(expected[field]):
            raise ValueError(f"{scope} expected {field} does not match local frozen evidence")


def _validate_hash_mapping(mapping: Any, label: str) -> dict[str, str]:
    if not isinstance(mapping, dict):
        raise ValueError(f"{label} must be a hash mapping")
    for relative, digest in mapping.items():
        validate_relative_posix(str(relative))
        if not SHA256_RE.fullmatch(str(digest)):
            raise ValueError(f"{label} contains an invalid hash")
    return mapping


def _validate_content_block(block: Any, label: str) -> Any:
    if not isinstance(block, dict) or set(block) != {"content", "sha256"}:
        raise ValueError(f"{label} must contain exact content and sha256")
    observed = sha256_bytes(canonical_json_bytes(block["content"]))
    if block["sha256"] != observed:
        raise ValueError(f"{label} content hash mismatch")
    return block["content"]


def validate_expected_results(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    required = {
        "schema_version",
        "kind",
        "manifest_sha256",
        "inputs_sha256",
        "protocol_sha256",
        "research_evidence_runner_sha256",
        "public_runner_sha256",
        "formatter_contract",
        "rerun_tolerances",
        "scopes",
        "frozen_artifacts",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("expected results do not match the strict final-evidence schema")
    if payload["schema_version"] != EXPECTED_SCHEMA_VERSION:
        raise ValueError("unsupported expected-results schema")
    if payload["kind"] != "geoint_component_ablation_expected_results":
        raise ValueError("unexpected expected-results kind")
    for field in (
        "manifest_sha256",
        "inputs_sha256",
        "protocol_sha256",
        "research_evidence_runner_sha256",
        "public_runner_sha256",
    ):
        if not SHA256_RE.fullmatch(str(payload[field])):
            raise ValueError(f"invalid expected-results hash: {field}")
    manifest = read_json(DEFAULT_MANIFEST_PATH)
    validate_manifest_contract(manifest)
    current_hashes = {
        "manifest_sha256": sha256_file(DEFAULT_MANIFEST_PATH),
        "inputs_sha256": manifest["inputs_sha256"],
        "protocol_sha256": protocol_contract()["sha256"],
        "public_runner_sha256": sha256_file(RUNNER_PATH),
    }
    for field, observed in current_hashes.items():
        if payload[field] != observed:
            raise ValueError(f"expected results {field} is unrelated to this public interface")
    if payload["formatter_contract"] != FORMATTER_CONTRACT:
        raise ValueError("expected results formatter/rounding contract mismatch")
    tolerances = payload["rerun_tolerances"]
    if not isinstance(tolerances, dict) or set(tolerances) != METRIC_FIELDS:
        raise ValueError("expected results must name every metric rerun tolerance")
    for metric, tolerance in tolerances.items():
        if not isinstance(tolerance, dict) or set(tolerance) != {"atol", "rtol"}:
            raise ValueError(f"invalid rerun tolerance for {metric}")
        for value in tolerance.values():
            if type(value) not in {int, float} or not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"invalid rerun tolerance for {metric}")

    scopes = payload["scopes"]
    if not isinstance(scopes, dict) or set(scopes) != set(TABLE_SCOPE_ATTEMPTS):
        raise ValueError("expected results must contain exact compact and broader scopes")
    all_files = {}
    manifest_rows = validate_manifest_contract(manifest)
    for scope, expected_attempts in TABLE_SCOPE_ATTEMPTS.items():
        evidence = scopes[scope]
        fields = {
            "expected_attempts",
            "jobs",
            "record_sha256s",
            "state_sha256s",
            "scientific_payload_sha256s",
            "aggregate",
            "table_contract",
            "tex",
        }
        if not isinstance(evidence, dict) or set(evidence) != fields:
            missing = sorted(fields - set(evidence or {})) if isinstance(evidence, dict) else sorted(fields)
            label = missing[0] if missing else "scope fields"
            raise ValueError(f"{scope} expected evidence is missing {label}")
        if evidence["expected_attempts"] != expected_attempts:
            raise ValueError(f"{scope} expected-attempt count mismatch")
        jobs = _validate_content_block(evidence["jobs"], f"{scope} jobs")
        if not isinstance(jobs, list) or len(jobs) != expected_attempts:
            raise ValueError(f"{scope} jobs do not contain the complete matrix")
        for job in jobs:
            validate_job_contract(job)
            if job["scope"] != scope:
                raise ValueError(f"{scope} jobs contain another scope")
        expected_rows = [row for row in manifest_rows if row["scope"] == scope]
        expected_order = [(row["id"], arm) for row in expected_rows for arm in ARM_ORDER]
        if [(job["input_id"], job["arm"]) for job in jobs] != expected_order:
            raise ValueError(f"{scope} jobs do not match manifest/arm order")
        expected_record_paths = {
            _scope_paths(Path("."), job)[0].as_posix().lstrip("./") for job in jobs
        }
        record_hashes = _validate_hash_mapping(evidence["record_sha256s"], f"{scope} record_sha256s")
        if set(record_hashes) != expected_record_paths:
            raise ValueError(f"{scope} record_sha256s do not match expected jobs")
        possible_states = {
            _scope_paths(Path("."), job)[1].as_posix().lstrip("./") for job in jobs
        }
        state_hashes = _validate_hash_mapping(evidence["state_sha256s"], f"{scope} state_sha256s")
        if not set(state_hashes) <= possible_states:
            raise ValueError(f"{scope} state_sha256s contain an unrelated state")
        science = _validate_hash_mapping(
            evidence["scientific_payload_sha256s"],
            f"{scope} scientific_payload_sha256s",
        )
        expected_science = {f"{job['input_id']}/{job['arm']}" for job in jobs}
        if set(science) != expected_science:
            raise ValueError(f"{scope} scientific_payload_sha256s do not match expected jobs")
        aggregate = _validate_content_block(evidence["aggregate"], f"{scope} aggregate")
        if aggregate.get("scope") != scope or aggregate.get("expected_attempts") != expected_attempts:
            raise ValueError(f"{scope} aggregate content is inconsistent")
        contract = _validate_content_block(evidence["table_contract"], f"{scope} table_contract")
        if contract.get("scope") != scope or [row.get("arm") for row in contract.get("rows", [])] != list(ARM_ORDER):
            raise ValueError(f"{scope} table_contract content is inconsistent")
        tex = evidence["tex"]
        if not isinstance(tex, dict) or set(tex) != {"content", "sha256"}:
            raise ValueError(f"{scope} tex must contain exact content and sha256")
        if tex["sha256"] != sha256_bytes(str(tex["content"]).encode("utf-8")):
            raise ValueError(f"{scope} tex hash mismatch")
        if format_tex(contract) != tex["content"]:
            raise ValueError(f"{scope} table_contract does not reproduce tex")
        all_files.update(record_hashes)
        all_files.update(state_hashes)

    frozen = payload["frozen_artifacts"]
    if not isinstance(frozen, dict) or set(frozen) != {"files", "ledger_sha256"}:
        raise ValueError("frozen_artifacts must contain files and ledger_sha256")
    frozen_files = _validate_hash_mapping(frozen["files"], "frozen_artifacts files")
    if frozen_files != all_files:
        raise ValueError("frozen_artifacts files do not equal scope record/state ledgers")
    if frozen["ledger_sha256"] != sha256_bytes(canonical_json_bytes(frozen_files)):
        raise ValueError("frozen-artifact ledger hash mismatch")
    return payload


def _jobs_for_scope(prepared: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    scopes = set(_selected_scopes(scope))
    jobs = [job for job in prepared["jobs"] if job["scope"] in scopes]
    if not jobs:
        raise ValueError(f"prepared manifest contains no jobs for {scope}")
    return jobs


def command_prepare(args: argparse.Namespace) -> int:
    prepare_inputs(
        args.scope,
        Path(args.input_root),
        Path(args.out_dir),
        device=args.device,
        manifest_path=Path(args.manifest),
        license_path=Path(args.licenses),
    )
    print(f"Prepared {args.scope} paper inputs in {Path(args.out_dir)}")
    return 0


def command_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    device = validate_run_device(quick=bool(args.quick), device=args.device)
    if args.quick:
        prepared, input_root = prepare_quick(out_dir, device)
        scopes = ("quick",)
    else:
        if args.input_root is None:
            raise ValueError("--input-root is required for paper runs")
        prepared = prepare_inputs(
            args.scope,
            Path(args.input_root),
            out_dir,
            device=device,
            manifest_path=Path(args.manifest),
            license_path=Path(args.licenses),
        )
        input_root = Path(args.input_root)
        scopes = _selected_scopes(args.scope)
    rows = {row["id"]: row for row in prepared["inputs"]}
    for scope in scopes:
        jobs = [job for job in prepared["jobs"] if job["scope"] == scope]
        for job in jobs:
            record = run_one_job(
                job,
                rows[job["input_id"]],
                input_root,
                out_dir,
                prepared,
                resume=bool(args.resume),
            )
            print(f"[{record['result_status']}] {job['input_id']} / {job['arm']}", flush=True)
    write_sha256_ledger(out_dir)
    return 0


def command_aggregate(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    prepared = read_json(out_dir / "prepared_manifest.json")
    for scope in _selected_table_scopes(args.scope):
        jobs = [job for job in prepared["jobs"] if job["scope"] == scope]
        records = _collect_scope_records(out_dir, scope, jobs, prepared)
        write_scope_outputs(out_dir, scope, jobs, records)
        print(f"Aggregated {len(records)} {scope} records")
    write_sha256_ledger(out_dir)
    return 0


def command_verify(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    expected = None
    if args.scope != "quick":
        expected_path = Path(args.expected_results)
        if not expected_path.is_file():
            raise FileNotFoundError(
                "paper verification requires the separately distributed frozen expected-results file"
            )
        expected = validate_expected_results(expected_path)
    prepared_path = out_dir / "prepared_manifest.json"
    if not prepared_path.exists():
        if args.scope == "quick":
            raise FileNotFoundError("quick verification requires a local quick run")
        raise FileNotFoundError("paper verification requires local frozen artifacts and prepared_manifest.json")
    prepared = read_json(prepared_path)
    if prepared.get("schema_version") != PREPARED_SCHEMA_VERSION or prepared.get("kind") != "geoint_component_ablation_prepared":
        raise ValueError("local prepared manifest schema mismatch")
    if args.scope == "quick":
        if prepared.get("paper_evidence") is not False or prepared.get("scope") != "quick":
            raise ValueError("quick verification requires explicitly non-paper prepared evidence")
    else:
        if prepared.get("paper_evidence") is not True:
            raise ValueError("paper verification refuses non-paper prepared evidence")
        if prepared.get("runner_sha256") != expected["public_runner_sha256"]:
            raise ValueError("prepared public runner hash differs from expected evidence")
        if prepared.get("protocol", {}).get("sha256") != expected["protocol_sha256"]:
            raise ValueError("prepared protocol hash differs from expected evidence")
    for scope in _selected_table_scopes(args.scope):
        jobs = [job for job in prepared["jobs"] if job["scope"] == scope]
        records = _collect_scope_records(out_dir, scope, jobs, prepared)
        ordered = match_records_to_jobs(records, jobs)
        recomputed = aggregate_records(ordered, jobs, scope)
        stored = read_json(out_dir / scope / "aggregate.json")
        if canonical_json_bytes(recomputed) != canonical_json_bytes(stored):
            raise ValueError(f"stored {scope} aggregate differs from records")
        contract = table_contract(recomputed, ordered)
        stored_contract = read_json(out_dir / scope / "table_contract.json")
        if canonical_json_bytes(contract) != canonical_json_bytes(stored_contract):
            raise ValueError(f"stored {scope} table contract differs from records")
        tex_path = out_dir / scope / ("broader_rows.tex" if scope == "broader" else "compact_rows.tex")
        if format_tex(contract) != tex_path.read_text(encoding="utf-8"):
            raise ValueError(f"stored {scope} TeX differs from records")
        if expected is not None:
            actual_evidence = scope_evidence(out_dir, scope, jobs, ordered)
            compare_scope_evidence(actual_evidence, expected["scopes"][scope], scope)
        print(f"Verified {len(ordered)} {scope} records through aggregate and TeX.")
    if expected is not None:
        print("Bound local records, states, aggregates, table contracts, and TeX to frozen expected evidence.")
    return 0


def validate_evidence_manifest_document(document: Any) -> dict[str, Any]:
    """Validate the exact v1 evidence-manifest schema and local source binding."""
    top_fields = {"schema_version", "kind", "counts", "source_binding", "audit_binding", "files"}
    if not isinstance(document, dict) or set(document) != top_fields:
        raise ValueError("evidence manifest does not match the strict top-level schema")
    if document["schema_version"] != 1 or document["kind"] != "geoint_table_evidence_bundle":
        raise ValueError("unsupported evidence-bundle manifest schema")
    if document["counts"] != BUNDLE_COUNTS:
        raise ValueError("evidence manifest counts must be exactly 9/18/282/309/50/1443")
    source = document["source_binding"]
    source_fields = {
        "execution_checkpoint_sha256",
        "base_runner_sha256",
        "deterministic_wrapper_sha256",
        "config_sha256",
        "core_sha256s",
    }
    if not isinstance(source, dict) or set(source) != source_fields:
        raise ValueError("evidence manifest source_binding does not match the strict schema")
    for field in source_fields - {"core_sha256s"}:
        if not isinstance(source[field], str) or not SHA256_RE.fullmatch(source[field]):
            raise ValueError(f"invalid source-binding SHA-256: {field}")
    core = source["core_sha256s"]
    if not isinstance(core, dict) or set(core) != set(BUNDLE_SOURCE_RELATIVE_PATHS):
        raise ValueError("source-binding core_sha256s must name the exact public config/source set")
    for relative, expected in core.items():
        if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
            raise ValueError(f"invalid core source SHA-256: {relative}")
        local = PAPER_ROOT / relative
        if not local.is_file() or sha256_file(local) != expected:
            raise ValueError(f"local public source differs from reviewed checkpoint: {relative}")
    if source["config_sha256"] != core["configs/default.yaml"]:
        raise ValueError("source-binding config hash is inconsistent")
    audit = document["audit_binding"]
    audit_fields = {
        "publication_auditor_sha256",
        "publication_auditor_tests_sha256",
        "publication_auditor_review_sha256",
        "publication_runbook_sha256",
        "publication_runbook_review_sha256",
        "final_report_sha256",
        "freeze_report_sha256",
        "ledger_report_sha256",
    }
    if not isinstance(audit, dict) or set(audit) != audit_fields:
        raise ValueError("evidence manifest audit_binding does not match the strict schema")
    if any(not isinstance(value, str) or not SHA256_RE.fullmatch(value) for value in audit.values()):
        raise ValueError("evidence manifest contains an invalid audit-binding SHA-256")
    entries = validate_bundle_file_entries(document["files"])
    by_role = {entry["role"]: entry for entry in entries if not entry["role"].endswith("_record")}
    binding_pairs = {
        "execution_source_checkpoint": source["execution_checkpoint_sha256"],
        "final_audit": audit["final_report_sha256"],
        "freeze_audit": audit["freeze_report_sha256"],
        "ledger_audit": audit["ledger_report_sha256"],
    }
    for role, expected in binding_pairs.items():
        if by_role[role]["sha256"] != expected:
            raise ValueError(f"evidence manifest {role} hash is not bound")
    return document


def _require_directory_non_reparse(path: Path, *, label: str) -> Path:
    resolved = path.resolve(strict=True)
    if path.is_symlink() or _is_reparse_point(path) or not resolved.is_dir():
        raise ValueError(f"{label} must be a regular non-reparse directory")
    return resolved


def verify_evidence_bundle_files(root: Path, entries: list[dict[str, Any]]) -> dict[str, Path]:
    """Re-enumerate the evidence root and verify every declared byte and digest."""
    resolved_root = _require_directory_non_reparse(root, label="evidence root")
    observed: dict[str, Path] = {}
    for current, directory_names, file_names in os.walk(resolved_root, followlinks=False):
        current_path = Path(current)
        for name in directory_names:
            directory = current_path / name
            if directory.is_symlink() or _is_reparse_point(directory):
                raise ValueError("evidence root contains a symlink or reparse directory")
        for name in file_names:
            candidate = current_path / name
            if candidate.is_symlink() or _is_reparse_point(candidate) or not candidate.is_file():
                raise ValueError("evidence root contains a non-regular or reparse file")
            relative = candidate.relative_to(resolved_root).as_posix()
            validate_bundle_relative_path(relative)
            observed[relative] = candidate
    declared = {entry["path"] for entry in entries}
    if set(observed) != declared:
        missing = sorted(declared - set(observed))
        extra = sorted(set(observed) - declared)
        raise ValueError(f"evidence bundle physical population mismatch; missing={missing[:1]} extra={extra[:1]}")
    verified: dict[str, Path] = {}
    for entry in entries:
        candidate = observed[entry["path"]].resolve(strict=True)
        if os.path.commonpath((str(resolved_root), str(candidate))) != str(resolved_root):
            raise ValueError("evidence file resolves outside the evidence root")
        if candidate.stat().st_size != entry["bytes"] or sha256_file(candidate) != entry["sha256"]:
            raise ValueError(f"evidence file byte/hash mismatch: {entry['path']}")
        verified[entry["path"]] = candidate
    return verified


def _bundle_json(files: dict[str, Path], relative: str, *, label: str) -> dict[str, Any]:
    payload = strict_json_loads(files[relative].read_bytes(), label=label)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} strict JSON root must be an object")
    return payload


def validate_research_input_manifest(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fields = {"broader_inputs", "canonical_payload_sha256", "compact_inputs", "kind", "schema_version", "smoke", "sources"}
    if set(payload) != fields or payload["schema_version"] != 2 or payload["kind"] != "geoint_safety_factorial_input_manifest":
        raise ValueError("research input manifest does not match the strict v2 schema")
    canonical_payload = {key: value for key, value in payload.items() if key != "canonical_payload_sha256"}
    if payload["canonical_payload_sha256"] != sha256_bytes(canonical_json_bytes(canonical_payload)):
        raise ValueError("research input manifest canonical payload hash mismatch")
    sources = payload["sources"]
    if not isinstance(sources, dict) or set(sources) != {"benchmark", "compact_topology_manifest", "broader_topology_manifest"}:
        raise ValueError("research input manifest sources do not match the strict schema")
    for descriptor in sources.values():
        if not isinstance(descriptor, dict) or set(descriptor) != {"path", "bytes", "sha256"}:
            raise ValueError("research input source descriptor schema mismatch")
        if type(descriptor["bytes"]) is not int or descriptor["bytes"] <= 0 or not SHA256_RE.fullmatch(str(descriptor["sha256"])):
            raise ValueError("research input source descriptor is invalid")
    row_fields = {
        "input_id", "display_name", "input_path", "bytes", "sha256",
        "benchmark_vertices", "benchmark_faces", "topology_vertices", "topology_faces",
        "topology_components", "parsed_vertices", "parsed_faces", "parsed_components",
    }
    compact = payload["compact_inputs"]
    broader = payload["broader_inputs"]
    if not isinstance(compact, list) or not isinstance(broader, list) or len(compact) != 3 or len(broader) != 47:
        raise ValueError("research input manifest must contain exactly 3 compact and 47 broader inputs")
    if [row.get("input_id") for row in compact] != ["hand", "bob", "camel"]:
        raise ValueError("compact research input identity/order mismatch")
    if broader != sorted(broader, key=lambda row: (row.get("benchmark_faces"), row.get("input_id"))):
        raise ValueError("broader research inputs are not in benchmark-face/input-id order")
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for scope, rows in (("compact", compact), ("broader", broader)):
        for row in rows:
            if not isinstance(row, dict) or set(row) != row_fields:
                raise ValueError(f"{scope} research input row schema mismatch")
            input_id = row["input_id"]
            path_alias = unicodedata.normalize("NFC", str(row["input_path"])).casefold()
            if input_id in seen_ids or path_alias in seen_paths:
                raise ValueError("research inputs contain duplicate identity/path")
            seen_ids.add(input_id)
            seen_paths.add(path_alias)
            if type(row["bytes"]) is not int or row["bytes"] <= 0 or not SHA256_RE.fullmatch(str(row["sha256"])):
                raise ValueError("research input byte/hash identity is invalid")
            for stem in ("vertices", "faces", "components"):
                if row[f"topology_{stem}"] != row[f"parsed_{stem}"] or type(row[f"parsed_{stem}"]) is not int or row[f"parsed_{stem}"] <= 0:
                    raise ValueError("research input topology/parsed counts disagree")
            if scope == "compact":
                if row["benchmark_vertices"] is not None or row["benchmark_faces"] is not None:
                    raise ValueError("compact benchmark counts must be unavailable")
            elif row["benchmark_vertices"] != row["parsed_vertices"] or row["benchmark_faces"] != row["parsed_faces"]:
                raise ValueError("broader benchmark/parsed counts disagree")
    if len(seen_ids) != 50 or sum(row["parsed_components"] for row in broader) != 1443:
        raise ValueError("research input identity/component totals mismatch")
    if min(row["parsed_components"] for row in broader) != 3 or max(row["parsed_components"] for row in broader) != 230:
        raise ValueError("broader component extrema mismatch")
    if payload["smoke"] != {"smallest_input_id": SMOKE_INPUT_IDS[0], "largest_input_id": SMOKE_INPUT_IDS[1]}:
        raise ValueError("research smoke input identity mismatch")
    return ({row["input_id"]: row for row in compact}, {row["input_id"]: row for row in broader})


def expected_research_job_matrix(compact: dict[str, Any], broader: dict[str, Any]) -> list[tuple[str, str, str]]:
    matrix = [("smoke", SMOKE_INPUT_IDS[0], variant) for variant in ARM_ORDER]
    matrix.extend(("smoke", SMOKE_INPUT_IDS[1], variant) for variant in ARM_ORDER[:3])
    matrix.extend(("compact", input_id, variant) for input_id in compact for variant in ARM_ORDER)
    matrix.extend(("broader", input_id, variant) for input_id in broader for variant in ARM_ORDER)
    if len(matrix) != EXPECTED_CLEAN_ATTEMPTS:
        raise AssertionError("research job matrix must contain exactly 309 attempts")
    return matrix


def validate_execution_checkpoint(payload: dict[str, Any], source: dict[str, Any]) -> None:
    fields = {"schema_version", "kind", "execution_entrypoint", "base_runner_pin", "variant_order", "files"}
    if set(payload) != fields or payload["schema_version"] != 1 or payload["kind"] != "geoint_unified_six_arm_execution_source_checkpoint":
        raise ValueError("execution source checkpoint schema mismatch")
    if tuple(payload["variant_order"]) != ARM_ORDER or payload["base_runner_pin"] != source["base_runner_sha256"]:
        raise ValueError("execution source checkpoint protocol/base-runner mismatch")
    checkpoint_files = payload["files"]
    expected_paths = {
        *BUNDLE_SOURCE_RELATIVE_PATHS,
        "experiments/geoint_safety_factorial_20260714/run_safety_factorial.py",
        "experiments/geoint_safety_factorial_20260714/run_safety_factorial_deterministic.py",
        "experiments/geoint_safety_factorial_20260714/test_deterministic_spectral_runner.py",
        "experiments/geoint_safety_factorial_20260714/test_run_safety_factorial.py",
    }
    if not isinstance(checkpoint_files, dict) or set(checkpoint_files) != expected_paths:
        raise ValueError("execution source checkpoint must contain the exact 12-file set")
    for relative, digest in source["core_sha256s"].items():
        if checkpoint_files[relative] != digest:
            raise ValueError(f"execution checkpoint/public source mismatch: {relative}")
    if checkpoint_files["experiments/geoint_safety_factorial_20260714/run_safety_factorial.py"] != source["base_runner_sha256"]:
        raise ValueError("execution checkpoint base-runner binding mismatch")
    if checkpoint_files[payload["execution_entrypoint"]] != source["deterministic_wrapper_sha256"]:
        raise ValueError("execution checkpoint deterministic-wrapper binding mismatch")


def validate_research_run_and_records(
    files: dict[str, Path],
    entries: list[dict[str, Any]],
    input_payload: dict[str, Any],
    compact: dict[str, Any],
    broader: dict[str, Any],
    source: dict[str, Any],
) -> tuple[list[tuple[str, str, str]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    run = _bundle_json(files, "run_manifest.json", label="research run manifest")
    run_fields = {"attempts", "events", "input_manifest_sha256", "kind", "runner_sha256", "schema_version"}
    if set(run) != run_fields or run["schema_version"] != 2 or run["kind"] != "geoint_safety_factorial_run_manifest":
        raise ValueError("research run manifest does not match the strict v2 schema")
    if run["input_manifest_sha256"] != input_payload["canonical_payload_sha256"] or run["runner_sha256"] != source["deterministic_wrapper_sha256"]:
        raise ValueError("research run manifest source/input binding mismatch")
    if run["events"] != [] or not isinstance(run["attempts"], list) or len(run["attempts"]) != 309:
        raise ValueError("research run manifest must contain 309 clean attempts and zero events")
    matrix = expected_research_job_matrix(compact, broader)
    expected_keys = [f"{scope}:{input_id}:{variant}" for scope, input_id, variant in matrix]
    if [attempt.get("job_key") for attempt in run["attempts"]] != expected_keys:
        raise ValueError("research run manifest attempt order/matrix mismatch")
    record_entries = {entry["job_key"]: entry for entry in entries if entry["role"].endswith("_record")}
    if set(record_entries) != set(expected_keys):
        raise ValueError("bundle records do not equal the exact research job matrix")
    attempt_fields = {
        "argv", "attempt_id", "ended_utc", "exception_category", "failure", "job_key", "job_path",
        "job_sha256", "preservation_action", "record_outcome", "record_path", "record_sha256",
        "return_code", "scope", "started_utc", "state", "stderr_path", "stderr_sha256",
        "stdout_path", "stdout_sha256", "stored_environment_sha256", "validation",
    }
    record_fields = {
        "accepted_steps", "actual_counts", "completed", "ended_utc", "energy_step_budget", "exception",
        "final_learning_rate", "final_state", "finite", "flip_status", "history_length", "hold_step_budget",
        "job", "metrics", "optimizer_step_budget", "optimizer_timing", "outcome", "outer_wall_seconds",
        "provenance", "rejected_steps", "result_status", "schema_version", "started_utc", "stop_reason", "valid",
    }
    job_fields = {"device", "input_id", "input_path", "input_sha256", "iterations", "scope", "seed", "variant", "warmup_iterations"}
    metric_fields = {"E_SD", "conformal_distortion", "area_distortion_var", "pct_flipped", "num_flipped", "num_triangles", "min_det_J", "max_det_J", "mean_det_J"}
    count_fields = {"optimizer_components", "optimizer_faces", "optimizer_vertices", "parsed_components", "parsed_faces", "parsed_vertices"}
    provenance_fields = {"core_source_sha256", "default_config_sha256", "environment", "environment_sha256", "input_sha256", "preprocessing", "preprocessing_sha256", "resolved_config", "resolved_config_sha256", "script_sha256"}
    records: dict[str, dict[str, Any]] = {}
    attempts: dict[str, dict[str, Any]] = {}
    statuses: dict[str, int] = {"valid": 0, "invalid": 0, "non_finite": 0, "exception": 0}
    for ordinal, ((scope, input_id, variant), attempt) in enumerate(zip(matrix, run["attempts"], strict=True), start=1):
        key = f"{scope}:{input_id}:{variant}"
        if not isinstance(attempt, dict) or set(attempt) != attempt_fields:
            raise ValueError(f"research attempt schema mismatch: {key}")
        if (
            attempt["attempt_id"] != ordinal
            or attempt["scope"] != scope
            or attempt["state"] != "terminal"
            or attempt["record_outcome"] != "completed"
            or attempt["return_code"] != 0
            or attempt["failure"] is not None
            or attempt["exception_category"] is not None
            or attempt["preservation_action"] is not None
            or attempt["validation"] != {"disposition": "terminal", "reason": "exact terminal completed record"}
        ):
            raise ValueError(f"research attempt is not a clean terminal success: {key}")
        entry = record_entries[key]
        if attempt["record_sha256"] != entry["sha256"]:
            raise ValueError(f"research attempt/record hash mismatch: {key}")
        record = _bundle_json(files, entry["path"], label=f"research record {key}")
        if set(record) != record_fields or record["schema_version"] != 2:
            raise ValueError(f"research record schema mismatch: {key}")
        expected_job_fields = job_fields | ({"paper_evidence"} if scope == "smoke" else set())
        job = record.get("job")
        if not isinstance(job, dict) or set(job) != expected_job_fields:
            raise ValueError(f"research record job schema mismatch: {key}")
        input_row = broader[input_id] if scope in {"smoke", "broader"} else compact[input_id]
        iterations = {"smoke": 20, "compact": 5000, "broader": 1000}[scope]
        warmup = 0 if variant == "no_tutte" else ({"smoke": 10, "compact": 200, "broader": 200}[scope])
        if (
            job["scope"] != scope
            or job["input_id"] != input_id
            or job["variant"] != variant
            or job["device"] != "cuda"
            or job["seed"] != PINNED_SEED
            or job["iterations"] != iterations
            or job["warmup_iterations"] != warmup
            or job["input_sha256"] != input_row["sha256"]
            or job["input_path"] != input_row["input_path"]
            or (scope == "smoke" and job["paper_evidence"] is not False)
        ):
            raise ValueError(f"research record job/protocol mismatch: {key}")
        if (
            record["completed"] is not True
            or record["finite"] is not True
            or record["exception"] is not None
            or record["outcome"] != "completed"
            or record["flip_status"] != "known"
            or record["result_status"] not in {"valid", "invalid"}
            or record["valid"] is not (record["result_status"] == "valid")
        ):
            raise ValueError(f"research record terminal truth mismatch: {key}")
        metrics = record["metrics"]
        counts = record["actual_counts"]
        provenance = record["provenance"]
        if not isinstance(metrics, dict) or set(metrics) != metric_fields:
            raise ValueError(f"research record metric schema mismatch: {key}")
        if any(type(value) not in {int, float} or not math.isfinite(float(value)) for value in metrics.values()):
            raise ValueError(f"research record contains unavailable/non-finite completed metrics: {key}")
        if not isinstance(counts, dict) or set(counts) != count_fields:
            raise ValueError(f"research record actual-count schema mismatch: {key}")
        if counts["parsed_components"] != input_row["parsed_components"] or counts["parsed_faces"] != input_row["parsed_faces"] or counts["parsed_vertices"] != input_row["parsed_vertices"]:
            raise ValueError(f"research record parsed counts differ from input manifest: {key}")
        if metrics["num_triangles"] != counts["optimizer_faces"] or metrics["num_flipped"] < 0 or metrics["num_flipped"] > metrics["num_triangles"]:
            raise ValueError(f"research record face-level denominator mismatch: {key}")
        if not isinstance(record["optimizer_timing"], dict) or set(record["optimizer_timing"]) != {"optimization", "spectral", "total"}:
            raise ValueError(f"research optimizer timing schema mismatch: {key}")
        if not isinstance(provenance, dict) or set(provenance) != provenance_fields:
            raise ValueError(f"research provenance schema mismatch: {key}")
        if provenance["input_sha256"] != input_row["sha256"] or provenance["default_config_sha256"] != source["config_sha256"] or provenance["script_sha256"] != source["deterministic_wrapper_sha256"]:
            raise ValueError(f"research provenance source/input binding mismatch: {key}")
        expected_core = {relative: digest for relative, digest in source["core_sha256s"].items() if relative.startswith("src/")}
        expected_core["experiments/geoint_safety_factorial_20260714/run_safety_factorial.py"] = source["base_runner_sha256"]
        if provenance["core_source_sha256"] != expected_core:
            raise ValueError(f"research provenance core-source binding mismatch: {key}")
        statuses[record["result_status"]] += 1
        records[key] = record
        attempts[key] = attempt
    if statuses != {"valid": 147, "invalid": 162, "non_finite": 0, "exception": 0}:
        raise ValueError("research record status totals must be exactly 147 valid and 162 invalid")
    return matrix, records, attempts


def _validate_presentation_tokens(value: Any) -> None:
    if isinstance(value, list):
        for item in value:
            _validate_presentation_tokens(item)
    elif isinstance(value, dict):
        if "numeric_token" in value:
            numeric = value.get("numeric_token")
            evidence = value.get("evidence_token")
            status = value.get("result_status")
            applicable = value.get("applicable")
            if numeric == "NF":
                raise ValueError("NF is evidence-only and cannot be a numeric token")
            if status == "non_finite" and (numeric != "---" or evidence != "NF"):
                raise ValueError("known non-finite presentation must use --- with NF evidence")
            if applicable is False and numeric not in {"---", "N/A"}:
                raise ValueError("unavailable/not-applicable presentation token is inconsistent")
            if evidence == "NF" and status != "non_finite":
                raise ValueError("NF may be used only for a known non-finite result")
        for item in value.values():
            _validate_presentation_tokens(item)


def validate_reference_exports(
    files: dict[str, Path],
    input_payload: dict[str, Any],
    matrix: list[tuple[str, str, str]],
    records: dict[str, dict[str, Any]],
    attempts: dict[str, dict[str, Any]],
) -> dict[str, bytes]:
    output_bytes: dict[str, bytes] = {}
    aggregate_fields = {"analysis_design", "by_variant", "component_comparisons", "diagnostics", "expected_attempt_grid", "interaction", "manifest_sha256", "paper_evidence", "preprocessing_status_by_input", "publication_gates", "rows", "schema_version", "scope", "sets", "subset_invariants", "transitions", "variant_order"}
    aggregate_row_fields = {"job_key", "scope", "input_id", "variant", "status", "record_path", "record_sha256", "canonical_file_present", "record_exact", "outcome", "completed", "finite", "valid", "flip_status", "result_status", "exception_stage", "exception_category", "metrics", "actual_face_count", "outer_wall_seconds", "optimizer_total_seconds", "accepted_steps", "rejected_steps", "history_length", "validation_reason"}
    csv_fields = ["job_key", "scope", "input_id", "variant", "status", "record_path", "record_sha256", "canonical_file_present", "record_exact", "outcome", "completed", "finite", "valid", "flip_status", "result_status", "exception_stage", "exception_category", "E_SD", "conformal_distortion", "area_distortion_var", "pct_flipped", "num_flipped", "num_triangles", "min_det_J", "max_det_J", "mean_det_J", "outer_wall_seconds", "optimizer_total_seconds", "accepted_steps", "rejected_steps", "history_length", "validation_reason"]
    for scope, expected_inputs in (("compact", 3), ("broader", 47)):
        scoped = [(input_id, variant) for job_scope, input_id, variant in matrix if job_scope == scope]
        expected_keys = [f"{scope}:{input_id}:{variant}" for input_id, variant in scoped]
        aggregate_path = f"{scope}/aggregate.json"
        aggregate_bytes = files[aggregate_path].read_bytes()
        aggregate = strict_json_loads(aggregate_bytes, label=f"{scope} reference aggregate")
        if not isinstance(aggregate, dict) or set(aggregate) != aggregate_fields or aggregate.get("schema_version") != 2 or aggregate.get("scope") != scope:
            raise ValueError(f"{scope} reference aggregate schema mismatch")
        if tuple(aggregate["variant_order"]) != ARM_ORDER or aggregate["manifest_sha256"] != input_payload["canonical_payload_sha256"]:
            raise ValueError(f"{scope} reference aggregate protocol/input binding mismatch")
        expected_grid = {"complete": True, "expected_attempts": len(expected_keys), "expected_inputs": expected_inputs, "expected_variants": list(ARM_ORDER), "observed_attempts": len(expected_keys), "observed_inputs": expected_inputs, "scope": scope}
        if aggregate["expected_attempt_grid"] != expected_grid:
            raise ValueError(f"{scope} aggregate attempted-input denominator mismatch")
        rows = aggregate["rows"]
        if not isinstance(rows, list) or [row.get("job_key") for row in rows] != expected_keys:
            raise ValueError(f"{scope} aggregate row matrix/order mismatch")
        for row in rows:
            key = row["job_key"]
            record = records[key]
            attempt = attempts[key]
            if set(row) != aggregate_row_fields:
                raise ValueError(f"{scope} aggregate row schema mismatch: {key}")
            expected_status = "completed_finite_valid" if record["valid"] else "completed_finite_invalid"
            expected_values = {
                "scope": scope, "input_id": record["job"]["input_id"], "variant": record["job"]["variant"],
                "status": expected_status, "record_path": attempt["record_path"], "record_sha256": attempt["record_sha256"],
                "canonical_file_present": True, "record_exact": True, "outcome": "completed", "completed": True,
                "finite": True, "valid": record["valid"], "flip_status": "known", "result_status": record["result_status"],
                "exception_stage": None, "exception_category": None, "metrics": record["metrics"],
                "actual_face_count": record["actual_counts"]["optimizer_faces"], "outer_wall_seconds": record["outer_wall_seconds"],
                "optimizer_total_seconds": record["optimizer_timing"]["total"], "accepted_steps": record["accepted_steps"],
                "rejected_steps": record["rejected_steps"], "history_length": record["history_length"],
                "validation_reason": "exact terminal completed record",
            }
            for field, expected in expected_values.items():
                if row[field] != expected:
                    raise ValueError(f"{scope} aggregate row differs from canonical record: {key}/{field}")
        for variant in ARM_ORDER:
            summary = aggregate["by_variant"].get(variant)
            if not isinstance(summary, dict):
                raise ValueError(f"{scope} aggregate is missing variant summary: {variant}")
            for denominator in ("tried", "records_present", "completed", "finite"):
                if summary.get(denominator, {}).get("value") != expected_inputs or summary.get(denominator, {}).get("n") != expected_inputs:
                    raise ValueError(f"{scope} aggregate denominator mismatch: {variant}/{denominator}")
        csv_path = f"{scope}/records.csv"
        csv_bytes = files[csv_path].read_bytes()
        if b"\r" in csv_bytes:
            raise ValueError(f"{scope} reference CSV must use LF line endings")
        reader = csv.DictReader(csv_bytes.decode("utf-8", errors="strict").splitlines())
        csv_rows = list(reader)
        if reader.fieldnames != csv_fields or [row["job_key"] for row in csv_rows] != expected_keys:
            raise ValueError(f"{scope} reference CSV schema/order mismatch")
        table_path = f"{scope}/table_contract.json"
        tex_path = f"{scope}/{scope}_rows.tex"
        table_bytes = files[table_path].read_bytes()
        tex_bytes = files[tex_path].read_bytes()
        table = strict_json_loads(table_bytes, label=f"{scope} reference table contract")
        table_fields = {"aggregate_sha256", "analysis_design", "columns", "formatter", "kind", "manifest_sha256", "rendered_tex_sha256", "rows", "schema_version", "scope", "variant_order"}
        if not isinstance(table, dict) or set(table) != table_fields or table["schema_version"] != 2 or table["kind"] != "geoint_six_arm_table_contract" or table["scope"] != scope:
            raise ValueError(f"{scope} reference table-contract schema mismatch")
        if table["aggregate_sha256"] != sha256_bytes(aggregate_bytes) or table["rendered_tex_sha256"] != sha256_bytes(tex_bytes) or table["manifest_sha256"] != input_payload["canonical_payload_sha256"]:
            raise ValueError(f"{scope} reference table-contract hash binding mismatch")
        if tuple(table["variant_order"]) != ARM_ORDER or [row.get("variant") for row in table["rows"]] != list(ARM_ORDER):
            raise ValueError(f"{scope} reference table arm ordering mismatch")
        formatter = table["formatter"]
        required_tokens = {"failed_numeric_token": "---", "non_finite_numeric_token": "---", "non_finite_evidence_token": "NF", "non_applicable_token": "N/A", "invalid_token": "invalid=k/N"}
        if any(formatter.get(key) != value for key, value in required_tokens.items()):
            raise ValueError(f"{scope} reference formatter token contract mismatch")
        _validate_presentation_tokens(table["rows"])
        tex_text = tex_bytes.decode("utf-8", errors="strict")
        if not tex_text.endswith("\n") or any(row["rendered_tex_line"] not in tex_text for row in table["rows"]):
            raise ValueError(f"{scope} reference TeX does not reproduce table rows")
        output_bytes[aggregate_path] = aggregate_bytes
        output_bytes[csv_path] = csv_bytes
        output_bytes[table_path] = table_bytes
        output_bytes[tex_path] = tex_bytes
    return output_bytes

def validate_audit_reports(files: dict[str, Path], document: dict[str, Any], input_payload: dict[str, Any]) -> None:
    roles = ("final_audit", "freeze_audit", "ledger_audit")
    modes = ("final", "freeze", "ledger-verify")
    fields = {"audit_source_sha256", "audit_version", "details", "failures", "freeze_utc", "input_hashes", "kind", "manifest_file_sha256", "manifest_payload_sha256", "mode", "new_root", "old_root", "schema_version", "scope", "success", "summary"}
    reports = []
    for role, mode in zip(roles, modes, strict=True):
        report = _bundle_json(files, BUNDLE_FIXED_ROLE_PATHS[role], label=f"{mode} audit report")
        if set(report) != fields or report["schema_version"] != 1 or report["kind"] != "geoint_independent_task4_audit_report" or report["audit_version"] != "1.1.1":
            raise ValueError(f"{mode} audit report strict schema mismatch")
        if report["mode"] != mode or report["success"] is not True or report["failures"] != [] or report["scope"] is not None:
            raise ValueError(f"{mode} audit report is not a strict PASS")
        summary = report["summary"]
        if summary.get("attempt_count") != 309 or summary.get("record_count") != 309 or summary.get("event_count") != 0:
            raise ValueError(f"{mode} audit report count mismatch")
        if summary.get("result_status_counts") != {"exception": 0, "invalid": 162, "non_finite": 0, "valid": 147}:
            raise ValueError(f"{mode} audit report status totals mismatch")
        if report["audit_source_sha256"] != document["audit_binding"]["publication_auditor_sha256"]:
            raise ValueError(f"{mode} audit report source binding mismatch")
        if report["manifest_file_sha256"] != sha256_file(files["input_manifest.json"]) or report["manifest_payload_sha256"] != input_payload["canonical_payload_sha256"]:
            raise ValueError(f"{mode} audit report input-manifest binding mismatch")
        if not isinstance(report["input_hashes"], dict) or any(not SHA256_RE.fullmatch(str(value)) for value in report["input_hashes"].values()):
            raise ValueError(f"{mode} audit report input-hash schema mismatch")
        reports.append(report)
    if len({report["new_root"] for report in reports}) != 1 or len({report["old_root"] for report in reports}) != 1:
        raise ValueError("audit reports do not agree on reviewed roots")
    if reports[0]["freeze_utc"] is not None or not reports[1]["freeze_utc"] or reports[1]["freeze_utc"] != reports[2]["freeze_utc"]:
        raise ValueError("audit reports do not agree on the freeze declaration")


def _path_is_within(candidate: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath((str(candidate), str(parent))) == str(parent)
    except ValueError:
        return False


def regenerate_tables_from_bundle(evidence_root: Path, evidence_manifest: Path, evidence_manifest_sha256: str, output_dir: Path) -> dict[str, str]:
    """Validate one exact audited bundle, then create the fixed nine-file output tree."""
    if not all(path.is_absolute() for path in (evidence_root, evidence_manifest, output_dir)):
        raise ValueError("evidence, manifest, and output paths must be absolute")
    manifest_resolved = _require_regular_non_reparse(evidence_manifest, label="evidence manifest")
    root_resolved = _require_directory_non_reparse(evidence_root, label="evidence root")
    repo_resolved = REPO_ROOT.resolve(strict=True)
    if _path_is_within(manifest_resolved, root_resolved):
        raise ValueError("evidence manifest must be outside the exact 323-file evidence root")
    if _path_is_within(root_resolved, repo_resolved) or _path_is_within(manifest_resolved, repo_resolved):
        raise ValueError("evidence inputs must be external to the public repository")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError("output directory must be absent")
    output_parent = _require_directory_non_reparse(output_dir.parent, label="output parent")
    destination = output_parent / output_dir.name
    if _path_is_within(destination, root_resolved) or _path_is_within(destination, repo_resolved):
        raise ValueError("output directory must be external and separate from evidence/public repository")
    document = validate_evidence_manifest_document(load_evidence_manifest(manifest_resolved, evidence_manifest_sha256))
    entries = document["files"]
    files = verify_evidence_bundle_files(root_resolved, entries)
    checkpoint = _bundle_json(files, "execution_source_checkpoint.json", label="execution source checkpoint")
    validate_execution_checkpoint(checkpoint, document["source_binding"])
    input_payload = _bundle_json(files, "input_manifest.json", label="research input manifest")
    compact, broader = validate_research_input_manifest(input_payload)
    matrix, records, attempts = validate_research_run_and_records(files, entries, input_payload, compact, broader, document["source_binding"])
    validate_audit_reports(files, document, input_payload)
    output_bytes = validate_reference_exports(files, input_payload, matrix, records, attempts)
    expected_paths = set(BUNDLE_REFERENCE_OUTPUTS.values())
    if set(output_bytes) != expected_paths:
        raise AssertionError("table adapter did not produce the exact eight reference exports")
    os.mkdir(destination)
    os.mkdir(destination / "compact")
    os.mkdir(destination / "broader")
    hashes = {}
    for relative in sorted(output_bytes, key=lambda value: value.encode("utf-8")):
        payload = output_bytes[relative]
        exclusive_atomic_write(destination.joinpath(*PurePosixPath(relative).parts), payload)
        hashes[relative] = sha256_bytes(payload)
    ledger = "".join(f"{hashes[relative]}  {relative}\n" for relative in sorted(hashes, key=lambda value: value.encode("utf-8"))).encode("utf-8")
    exclusive_atomic_write(destination / "sha256sums.txt", ledger)
    observed = {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()}
    if observed != expected_paths | {"sha256sums.txt"}:
        raise OSError("generated output population differs from the fixed nine-file contract")
    return hashes


def command_tables(args: argparse.Namespace) -> int:
    """Validate a distribution bundle and regenerate publication tables."""
    hashes = regenerate_tables_from_bundle(
        Path(args.evidence_root),
        Path(args.evidence_manifest),
        args.evidence_manifest_sha256,
        Path(args.output_dir),
    )
    print(f"Regenerated {len(hashes)} verified compact/broader table exports.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Validate exact paper inputs and write the job manifest.")
    prepare.add_argument("--scope", choices=("smoke", "compact", "broader", "all"), default="all")
    prepare.add_argument("--input-root", required=True)
    prepare.add_argument("--out-dir", required=True)
    prepare.add_argument("--device", default="cuda")
    prepare.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    prepare.add_argument("--licenses", default=str(DEFAULT_LICENSE_PATH))
    prepare.set_defaults(handler=command_prepare)

    run = subparsers.add_parser("run", help="Run expected jobs sequentially and retain every attempt.")
    run.add_argument("--scope", choices=("smoke", "compact", "broader", "all"), default="all")
    run.add_argument("--input-root")
    run.add_argument("--out-dir", required=True)
    run.add_argument("--device", default=None)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--quick", action="store_true", help="Run a CPU-scale non-paper fixture check.")
    run.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH))
    run.add_argument("--licenses", default=str(DEFAULT_LICENSE_PATH))
    run.set_defaults(handler=command_run)

    aggregate = subparsers.add_parser("aggregate", help="Aggregate a complete expected record matrix.")
    aggregate.add_argument("--scope", choices=("compact", "broader", "all", "quick"), default="all")
    aggregate.add_argument("--out-dir", required=True)
    aggregate.set_defaults(handler=command_aggregate)

    verify = subparsers.add_parser("verify", help="Regenerate aggregate and TeX identities without CUDA.")
    verify.add_argument("--scope", choices=("compact", "broader", "all", "quick"), default="all")
    verify.add_argument("--out-dir", required=True)
    verify.add_argument("--expected-results", default=str(DEFAULT_EXPECTED_RESULTS_PATH))
    verify.set_defaults(handler=command_verify)

    tables = subparsers.add_parser("tables", help="Regenerate tables from a strict evidence bundle.")
    tables.add_argument("--evidence-root", required=True)
    tables.add_argument("--evidence-manifest", required=True)
    tables.add_argument("--evidence-manifest-sha256", required=True)
    tables.add_argument("--output-dir", required=True)
    tables.set_defaults(handler=command_tables)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())

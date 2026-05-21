"""Download/copy a curated Thingi10K candidate subset for topology scanning.

The public ``thingi10k`` package has had small API differences across
versions. This script handles both the newer ``init(variant="raw")`` API and
older/default NPZ-only setups. Raw mesh files are copied directly when
available; NPZ entries are converted to OBJ so the repository scanner can read
them via trimesh.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np


MESH_EXTENSIONS = {".obj", ".off", ".ply", ".stl"}
CORRUPT_FILE_IDS = {49911, 74463, 286163, 77942}
HF_NPZ_URL = "https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main/npz/{file_id}.npz"


def main() -> None:
    args = parse_args()
    try:
        import thingi10k
    except ModuleNotFoundError:
        raise SystemExit(
            "Missing dependency: thingi10k. Install it with:\n"
            "  python -m pip install thingi10k"
        )

    out_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        variant_used = init_thingi10k(thingi10k, variant=args.variant, cache_dir=cache_dir)
    except Exception as exc:
        print(f"thingi10k.init failed ({type(exc).__name__}: {exc})")
        print("Falling back to direct metadata-driven NPZ downloads.")
        direct_npz_download(thingi10k, args, out_dir, cache_dir)
        return

    entries = get_candidate_entries(thingi10k, args)

    copied_rows: list[dict[str, Any]] = []
    for entry in entries:
        if len(copied_rows) >= args.limit:
            break

        src = Path(str(entry.get("file_path", "")))
        file_id = str(entry.get("file_id", src.stem or len(copied_rows)))
        try:
            dst = copy_or_convert_entry(thingi10k, src, out_dir, file_id)
        except Exception as exc:
            print(f"[skip] {file_id}: {exc}")
            continue

        row = {
            "file_id": entry.get("file_id"),
            "thing_id": entry.get("thing_id"),
            "source_path": str(src),
            "candidate_path": str(dst),
            "num_vertices": entry.get("num_vertices"),
            "num_facets": entry.get("num_facets"),
            "num_components": entry.get("num_components"),
            "num_boundary_edges": entry.get("num_boundary_edges"),
            "closed": entry.get("closed"),
            "self_intersecting": entry.get("self_intersecting"),
            "license": entry.get("license"),
            "variant_used": variant_used,
        }
        copied_rows.append(row)
        print(f"[{len(copied_rows):04d}] {dst.name}")

    manifest_path = out_dir / "thingi10k_candidates_manifest.json"
    manifest_path.write_text(json.dumps(copied_rows, indent=2), encoding="utf-8")

    print(f"\nCopied/converted {len(copied_rows)} candidates to {out_dir}")
    print(f"Saved manifest: {manifest_path}")
    print("\nNext scan command:")
    print(
        "  python scripts/scan_mesh_topology.py "
        f"--mesh-dir {out_dir} --pattern '*' "
        "--output-dir experiments/thingi10k_manifest"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="raw", choices=["raw", "npz", "tetwild"])
    parser.add_argument("--cache-dir", default="data/thingi10k_cache")
    parser.add_argument("--output-dir", default="data/thingi10k_candidates")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--max-vertices", type=int, default=20_000)
    parser.add_argument("--max-faces", type=int, default=50_000)
    parser.add_argument("--open-only", action="store_true", default=True)
    parser.add_argument("--allow-closed", dest="open_only", action="store_false")
    parser.add_argument("--single-component", action="store_true", default=True)
    parser.add_argument("--allow-multi-component", dest="single_component", action="store_false")
    parser.add_argument("--reject-self-intersections", action="store_true", default=True)
    parser.add_argument("--allow-self-intersections", dest="reject_self_intersections", action="store_false")
    return parser.parse_args()


def init_thingi10k(thingi10k: Any, variant: str, cache_dir: Path) -> str:
    """Initialize thingi10k while adapting to older package signatures."""
    sig = inspect.signature(thingi10k.init)
    kwargs: dict[str, Any] = {}
    if "variant" in sig.parameters:
        kwargs["variant"] = variant
    if "cache_dir" in sig.parameters:
        kwargs["cache_dir"] = str(cache_dir)

    try:
        thingi10k.init(**kwargs)
        return str(kwargs.get("variant", "default"))
    except TypeError:
        # Some older package builds expose fewer keyword arguments than their
        # docs. Fall back to positional/no-argument initialization.
        thingi10k.init()
        return "default"


def direct_npz_download(
    thingi10k: Any,
    args: argparse.Namespace,
    out_dir: Path,
    cache_dir: Path,
) -> None:
    """Fallback for old thingi10k packages blocked by newer HF datasets.

    Older releases ship local metadata CSVs plus a dataset loading script. Newer
    versions of Hugging Face ``datasets`` reject script-based datasets, but the
    metadata still tells us exactly which NPZ files to download. We use that
    metadata to fetch only a curated subset and convert each NPZ to OBJ.
    """
    package_dir = Path(thingi10k.__file__).resolve().parent
    metadata_dir = package_dir / "metadata"
    geometry_path = metadata_dir / "geometry_data.csv"
    summary_path = metadata_dir / "input_summary.csv"
    contextual_path = metadata_dir / "contextual_data.csv"

    if not geometry_path.exists():
        raise FileNotFoundError(f"Missing Thingi10K metadata: {geometry_path}")

    summary_by_file = read_summary(summary_path)
    context_by_thing = read_contextual(contextual_path)
    candidates = select_geometry_candidates(geometry_path, args)

    rows: list[dict[str, Any]] = []
    npz_cache = cache_dir / "npz"
    npz_cache.mkdir(parents=True, exist_ok=True)

    for geom in candidates:
        if len(rows) >= args.limit:
            break
        file_id = int(geom["file_id"])
        npz_path = npz_cache / f"{file_id}.npz"
        if not npz_path.exists():
            url = HF_NPZ_URL.format(file_id=file_id)
            print(f"Downloading {file_id}.npz...")
            urllib.request.urlretrieve(url, npz_path)

        try:
            vertices, faces = load_npz_geometry(npz_path)
            dst = out_dir / f"{file_id}.obj"
            write_obj(dst, vertices, triangulate_faces(faces))
        except Exception as exc:
            print(f"[skip] {file_id}: {exc}")
            continue

        thing_id = summary_by_file.get(file_id)
        context = context_by_thing.get(thing_id, {})
        row = {
            "file_id": file_id,
            "thing_id": thing_id,
            "source_path": str(npz_path),
            "candidate_path": str(dst),
            "num_vertices": as_int(geom.get("num_vertices")),
            "num_facets": as_int(geom.get("num_faces")),
            "num_components": as_int(geom.get("num_connected_components")),
            "num_boundary_edges": as_int(geom.get("num_boundary_edges")),
            "closed": as_int(geom.get("num_boundary_edges")) == 0,
            "self_intersecting": as_int(geom.get("num_self_intersections")) > 0,
            "license": context.get("License", "unknown"),
            "variant_used": "direct_npz",
        }
        rows.append(row)
        print(f"[{len(rows):04d}] {dst.name}")

    manifest_path = out_dir / "thingi10k_candidates_manifest.json"
    manifest_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"\nCopied/converted {len(rows)} candidates to {out_dir}")
    print(f"Saved manifest: {manifest_path}")
    print("\nNext scan command:")
    print(
        "  python scripts/scan_mesh_topology.py "
        f"--mesh-dir {out_dir} --pattern '*' "
        "--output-dir experiments/thingi10k_manifest"
    )


def read_summary(path: Path) -> dict[int, int]:
    if not path.exists():
        return {}
    rows: dict[int, int] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            file_id = as_int(row.get("ID"))
            thing_id = as_int(row.get("Thing ID"))
            if file_id is not None and thing_id is not None:
                rows[file_id] = thing_id
    return rows


def read_contextual(path: Path) -> dict[int, dict[str, str]]:
    if not path.exists():
        return {}
    rows: dict[int, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            thing_id = as_int(row.get("Thing ID"))
            if thing_id is not None:
                rows[thing_id] = row
    return rows


def select_geometry_candidates(path: Path, args: argparse.Namespace) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            file_id = as_int(row.get("file_id"))
            if file_id is None or file_id in CORRUPT_FILE_IDS:
                continue
            if not passes_geometry_csv_filters(row, args):
                continue
            candidates.append(row)
    candidates.sort(
        key=lambda row: (
            as_int(row.get("num_faces")) or 0,
            as_int(row.get("num_vertices")) or 0,
            as_int(row.get("file_id")) or 0,
        )
    )
    return candidates


def passes_geometry_csv_filters(row: dict[str, str], args: argparse.Namespace) -> bool:
    vertices = as_int(row.get("num_vertices"))
    faces = as_int(row.get("num_faces"))
    components = as_int(row.get("num_connected_components"))
    boundary_edges = as_int(row.get("num_boundary_edges"))
    self_intersections = as_int(row.get("num_self_intersections"))

    if vertices is None or faces is None:
        return False
    if vertices > args.max_vertices or faces > args.max_faces:
        return False
    if args.open_only and boundary_edges == 0:
        return False
    if args.single_component and components != 1:
        return False
    if args.reject_self_intersections and self_intersections not in (None, 0):
        return False
    return True


def as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def get_candidate_entries(thingi10k: Any, args: argparse.Namespace) -> list[dict[str, Any]]:
    sig = inspect.signature(thingi10k.dataset)
    supported = sig.parameters
    filters: dict[str, Any] = {}
    if args.open_only and "closed" in supported:
        filters["closed"] = False
    if args.single_component and "num_components" in supported:
        filters["num_components"] = 1
    if args.reject_self_intersections and "self_intersecting" in supported:
        filters["self_intersecting"] = False
    if "num_vertices" in supported:
        filters["num_vertices"] = (None, args.max_vertices)
    if "num_facets" in supported:
        filters["num_facets"] = (None, args.max_faces)

    try:
        dataset = thingi10k.dataset(**filters)
    except TypeError:
        dataset = thingi10k.dataset()

    rows: list[dict[str, Any]] = []
    for entry in dataset:
        row = dict(entry)
        if not passes_manual_filters(row, args):
            continue
        rows.append(row)
        # Keep the iteration bounded even if package-side filters were ignored.
        if len(rows) >= max(args.limit * 5, args.limit):
            break
    return rows


def passes_manual_filters(row: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.open_only and row.get("closed") is True:
        return False
    if args.single_component and row.get("num_components") not in (None, 1):
        return False
    if args.reject_self_intersections and row.get("self_intersecting") is True:
        return False
    if row.get("num_vertices") is not None and int(row["num_vertices"]) > args.max_vertices:
        return False
    if row.get("num_facets") is not None and int(row["num_facets"]) > args.max_faces:
        return False
    return True


def copy_or_convert_entry(thingi10k: Any, src: Path, out_dir: Path, file_id: str) -> Path:
    if not src.exists():
        raise FileNotFoundError(f"source path does not exist: {src}")

    suffix = src.suffix.lower()
    if suffix in MESH_EXTENSIONS:
        dst = out_dir / f"{file_id}{suffix}"
        shutil.copy2(src, dst)
        return dst

    vertices, faces = load_entry_geometry(thingi10k, src)
    dst = out_dir / f"{file_id}.obj"
    write_obj(dst, vertices, triangulate_faces(faces))
    return dst


def load_entry_geometry(thingi10k: Any, src: Path) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(thingi10k, "load_file"):
        vertices, faces = thingi10k.load_file(str(src))
    else:
        with np.load(src) as data:
            vertices = data["vertices"]
            faces = data["facets"] if "facets" in data else data["faces"]
    return np.asarray(vertices, dtype=float), np.asarray(faces)


def load_npz_geometry(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        if "vertices" not in data:
            raise ValueError("NPZ file missing 'vertices'")
        if "facets" in data:
            faces = data["facets"]
        elif "faces" in data:
            faces = data["faces"]
        else:
            raise ValueError("NPZ file missing 'facets'/'faces'")
        return np.asarray(data["vertices"], dtype=float), np.asarray(faces)


def triangulate_faces(faces: np.ndarray) -> np.ndarray:
    if faces.ndim != 2:
        raise ValueError(f"expected a 2D face array, got shape {faces.shape}")
    if faces.shape[1] == 3:
        return faces.astype(np.int64)

    triangles = []
    for face in faces:
        valid = [int(v) for v in face if int(v) >= 0]
        for i in range(1, len(valid) - 1):
            triangles.append([valid[0], valid[i], valid[i + 1]])
    if not triangles:
        raise ValueError("no triangular faces after fan triangulation")
    return np.asarray(triangles, dtype=np.int64)


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# Converted from Thingi10K candidate cache\n")
        for v in vertices:
            f.write(f"v {v[0]:.10g} {v[1]:.10g} {v[2]:.10g}\n")
        for tri in faces:
            a, b, c = tri + 1
            f.write(f"f {a} {b} {c}\n")


if __name__ == "__main__":
    main()

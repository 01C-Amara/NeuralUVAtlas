"""Select and optionally download a small Amara Spatial pilot set.

The script intentionally starts from metadata. It does not download all GLBs.
Use ``--download-assets`` after inspecting the manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import traceback
from pathlib import Path
from typing import Any


DATASET_ID = "ZeroOneCreative/amara-spatial-10k"
ROOT = Path(__file__).resolve().parents[1]


KEEP_FIELDS = (
    "asset_id",
    "top_category",
    "sub_category",
    "asset_basename",
    "brief_description",
    "mesh_shard",
    "mesh_path",
    "collision_path",
    "vertices",
    "decimation_faces",
    "approx_islands",
    "watertight_percent",
    "manifold_edge_ratio",
    "degenerate_triangle_count",
    "non_manifold_vertices",
    "has_uv_coordinates",
    "euler_number",
    "unique_edges",
    "surface_area",
    "mesh_volume",
    "bounding_box_volume",
    "average_edge_length",
    "aspect_ratio",
)


def main() -> bool:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_metadata(args)
    selected = select_pilot(rows, args)
    manifest = {
        "dataset": DATASET_ID,
        "source_url": "https://huggingface.co/datasets/ZeroOneCreative/amara-spatial-10k",
        "metadata_limit": args.metadata_limit,
        "selection": {
            "high_quality": args.high_quality,
            "messy": args.messy,
            "uv_positive": args.uv_positive,
        },
        "rows_seen": len(rows),
        "selected_count": len(selected),
        "selected": selected,
    }

    if args.download_assets:
        global DOWNLOAD_MODE, MAX_SHARD_MB
        DOWNLOAD_MODE = args.download_mode
        MAX_SHARD_MB = args.max_shard_mb
        manifest["downloaded"] = download_assets(selected, Path(args.asset_dir))

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved: {manifest_path}")
    print(f"Selected: {len(selected)} / rows seen: {len(rows)}")
    return not args.no_hard_exit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument("--split", default="train")
    parser.add_argument("--metadata-limit", type=int, default=1000)
    parser.add_argument("--high-quality", type=int, default=10)
    parser.add_argument("--messy", type=int, default=10)
    parser.add_argument("--uv-positive", type=int, default=5)
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "amara_spatial_pilot"))
    parser.add_argument("--asset-dir", default=str(ROOT / "data" / "amara_spatial_pilot"))
    parser.add_argument("--download-assets", action="store_true")
    parser.add_argument(
        "--download-mode",
        choices=("stream", "shard"),
        default="stream",
        help="Stream-extract selected GLBs by default; `shard` downloads entire multi-GB tar shards.",
    )
    parser.add_argument("--max-shard-mb", type=float, default=1024.0)
    parser.add_argument(
        "--no-hard-exit",
        action="store_true",
        help=(
            "Allow normal interpreter shutdown. By default this script exits "
            "with os._exit(0) after writing outputs to avoid occasional "
            "pyarrow/datasets shutdown crashes under conda run."
        ),
    )
    return parser.parse_args()


def read_metadata(args: argparse.Namespace) -> list[dict]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing optional dependency `datasets`. Install optional requirements first:\n"
            "  python -m pip install -r requirements-optional.txt"
        ) from exc

    dataset = load_dataset(args.dataset, split=args.split, streaming=True)
    rows = []
    for idx, row in enumerate(dataset):
        if idx >= args.metadata_limit:
            break
        mesh_path = row.get("mesh_path")
        if not mesh_path:
            continue
        clean = {field: json_safe(row.get(field)) for field in KEEP_FIELDS}
        clean["quality_score"] = quality_score(clean)
        clean["messiness_score"] = messiness_score(clean)
        rows.append(clean)
    return rows


def select_pilot(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    seen = set()
    selected = []

    def add(group: str, candidates: list[dict], count: int) -> None:
        for row in candidates:
            key = row.get("asset_id") or row.get("mesh_path")
            if key in seen:
                continue
            item = dict(row)
            item["pilot_group"] = group
            selected.append(item)
            seen.add(key)
            if sum(entry["pilot_group"] == group for entry in selected) >= count:
                break

    high = sorted(rows, key=lambda row: row["quality_score"], reverse=True)
    messy = sorted(rows, key=lambda row: row["messiness_score"], reverse=True)
    uv = sorted(
        [row for row in rows if row.get("has_uv_coordinates")],
        key=lambda row: row["quality_score"],
        reverse=True,
    )

    add("high_quality", high, args.high_quality)
    add("messy", messy, args.messy)
    add("uv_positive", uv, args.uv_positive)
    return selected


def download_assets(selected: list[dict], asset_dir: Path) -> list[dict]:
    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing optional dependency `huggingface_hub`. Install optional requirements first:\n"
            "  python -m pip install -r requirements-optional.txt"
        ) from exc

    asset_dir.mkdir(parents=True, exist_ok=True)
    by_shard: dict[int, list[dict]] = {}
    for row in selected:
        shard = int(row.get("mesh_shard") or 0)
        by_shard.setdefault(shard, []).append(row)

    downloaded = []
    for shard, rows in by_shard.items():
        if DOWNLOAD_MODE == "stream":
            extracted = stream_extract_meshes_from_shard(shard, rows, asset_dir)
        else:
            extracted = download_shard_and_extract(shard, rows, asset_dir)
        for row in rows:
            mesh_path = row["mesh_path"]
            local_path = extracted[mesh_path]
            downloaded.append(
                {
                    "asset_id": row.get("asset_id"),
                    "mesh_shard": shard,
                    "mesh_path": mesh_path,
                    "local_path": str(local_path),
                }
            )
    return downloaded


DOWNLOAD_MODE = "stream"
MAX_SHARD_MB = 1024.0


def download_shard_and_extract(shard: int, rows: list[dict], asset_dir: Path) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download, hf_hub_url, get_hf_file_metadata

    shard_name = f"meshes/shard-{shard:05d}.tar"
    url = hf_hub_url(DATASET_ID, filename=shard_name, repo_type="dataset")
    metadata = get_hf_file_metadata(url)
    size_mb = (metadata.size or 0) / 1024 / 1024
    if size_mb > MAX_SHARD_MB:
        raise RuntimeError(
            f"{shard_name} is {size_mb:.1f} MB, above --max-shard-mb={MAX_SHARD_MB:.1f}. "
            "Use --download-mode stream or raise the limit explicitly."
        )

    shard_dir = asset_dir / "_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = Path(
        hf_hub_download(
            repo_id=DATASET_ID,
            repo_type="dataset",
            filename=shard_name,
            local_dir=shard_dir,
        )
    )
    extracted = {}
    for row in rows:
        extracted[row["mesh_path"]] = extract_mesh_from_shard(shard_path, row["mesh_path"], asset_dir)
    return extracted


def stream_extract_meshes_from_shard(shard: int, rows: list[dict], asset_dir: Path) -> dict[str, Path]:
    import requests
    from huggingface_hub import hf_hub_url

    targets = {row["mesh_path"]: asset_dir / Path(row["mesh_path"]).name for row in rows}
    remaining = set(targets)
    extracted = {mesh_path: path for mesh_path, path in targets.items() if path.exists()}
    remaining.difference_update(extracted)
    if not remaining:
        return extracted

    url = hf_hub_url(
        DATASET_ID,
        filename=f"meshes/shard-{shard:05d}.tar",
        repo_type="dataset",
    )
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                matched = next((mesh_path for mesh_path in remaining if _tar_member_matches(member.name, mesh_path)), None)
                if matched is None:
                    continue
                source = tar.extractfile(member)
                if source is None:
                    continue
                with targets[matched].open("wb") as target:
                    target.write(source.read())
                extracted[matched] = targets[matched]
                remaining.remove(matched)
                if not remaining:
                    break
    if remaining:
        raise FileNotFoundError(f"Meshes not found in shard {shard}: {sorted(remaining)}")
    return extracted


def _tar_member_matches(member_name: str, mesh_path: str) -> bool:
    target_name = Path(mesh_path).name
    return (
        member_name == mesh_path
        or member_name.endswith(f"/{mesh_path}")
        or Path(member_name).name == target_name
    )


def extract_mesh_from_shard(shard_path: Path, mesh_path: str, asset_dir: Path) -> Path:
    """Extract one mesh from a downloaded shard tar."""
    target_name = Path(mesh_path).name
    output_path = asset_dir / target_name
    if output_path.exists():
        return output_path

    with tarfile.open(shard_path) as tar:
        member = next(
            (
                item
                for item in tar.getmembers()
                if item.isfile()
                and (item.name == mesh_path or item.name.endswith(f"/{mesh_path}") or Path(item.name).name == target_name)
            ),
            None,
        )
        if member is None:
            raise FileNotFoundError(f"{mesh_path} not found in shard {shard_path}.")
        source = tar.extractfile(member)
        if source is None:
            raise FileNotFoundError(f"Could not extract {member.name} from {shard_path}.")
        with output_path.open("wb") as target:
            target.write(source.read())
    return output_path


def quality_score(row: dict) -> float:
    watertight = numeric(row.get("watertight_percent")) / 100.0
    manifold = numeric(row.get("manifold_edge_ratio"))
    degenerate = numeric(row.get("degenerate_triangle_count"))
    non_manifold = numeric(row.get("non_manifold_vertices"))
    islands = numeric(row.get("approx_islands"))
    aspect = numeric(row.get("aspect_ratio"))
    return (
        2.0 * watertight
        + 2.0 * manifold
        - 0.001 * degenerate
        - 0.02 * non_manifold
        - 0.00005 * islands
        - 0.02 * max(aspect - 1.0, 0.0)
    )


def messiness_score(row: dict) -> float:
    watertight = numeric(row.get("watertight_percent")) / 100.0
    manifold = numeric(row.get("manifold_edge_ratio"))
    degenerate = numeric(row.get("degenerate_triangle_count"))
    non_manifold = numeric(row.get("non_manifold_vertices"))
    islands = numeric(row.get("approx_islands"))
    aspect = numeric(row.get("aspect_ratio"))
    return (
        2.0 * (1.0 - watertight)
        + 2.0 * (1.0 - manifold)
        + 0.001 * degenerate
        + 0.02 * non_manifold
        + 0.00005 * islands
        + 0.02 * max(aspect - 1.0, 0.0)
    )


def numeric(value: Any) -> float:
    try:
        if value is None:
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


if __name__ == "__main__":
    try:
        should_hard_exit = main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    if should_hard_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

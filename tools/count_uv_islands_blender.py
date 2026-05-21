#!/usr/bin/env python3
"""Count connected UV islands in a mesh using Blender's importers."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, deque
from pathlib import Path

import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_mesh", type=Path)
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_mesh(path: Path) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    suffix = path.suffix.lower()
    if suffix == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    elif suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        raise SystemExit(f"unsupported mesh format: {path}")
    return [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]


def q_uv(uv, scale: float = 1.0e8) -> tuple[int, int]:
    return (round(float(uv.x) * scale), round(float(uv.y) * scale))


def count_object_uv_islands(obj: bpy.types.Object) -> tuple[int, int, int, int]:
    mesh = obj.data
    if not mesh.uv_layers:
        return (len(mesh.polygons), 0, len(mesh.polygons), 0)
    uv_layer = mesh.uv_layers.active.data
    edge_to_faces: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = defaultdict(list)
    uv_faces = []
    missing_faces = 0
    for poly in mesh.polygons:
        if len(poly.loop_indices) < 3:
            missing_faces += 1
            continue
        uvs = [q_uv(uv_layer[loop_index].uv) for loop_index in poly.loop_indices]
        if len(set(uvs)) < 3:
            missing_faces += 1
            continue
        face_index = len(uv_faces)
        uv_faces.append(uvs)
        for i, a in enumerate(uvs):
            b = uvs[(i + 1) % len(uvs)]
            edge_to_faces[tuple(sorted((a, b)))].append(face_index)

    adjacency = [set() for _ in uv_faces]
    for owners in edge_to_faces.values():
        if len(owners) < 2:
            continue
        for owner in owners:
            adjacency[owner].update(other for other in owners if other != owner)

    islands = 0
    seen = [False] * len(uv_faces)
    for start in range(len(uv_faces)):
        if seen[start]:
            continue
        islands += 1
        seen[start] = True
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for other in adjacency[current]:
                if not seen[other]:
                    seen[other] = True
                    queue.append(other)
    return (len(mesh.polygons), len(uv_faces), missing_faces, islands)


def main() -> None:
    args = parse_args()
    clear_scene()
    objects = import_mesh(args.input_mesh)
    totals = {
        "mesh": str(args.input_mesh),
        "objects": len(objects),
        "faces": 0,
        "uv_faces": 0,
        "missing_or_degenerate_uv_faces": 0,
        "uv_islands": 0,
    }
    for obj in objects:
        faces, uv_faces, missing_faces, islands = count_object_uv_islands(obj)
        totals["faces"] += faces
        totals["uv_faces"] += uv_faces
        totals["missing_or_degenerate_uv_faces"] += missing_faces
        totals["uv_islands"] += islands
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()

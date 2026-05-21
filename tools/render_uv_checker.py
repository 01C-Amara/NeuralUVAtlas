#!/usr/bin/env python3
"""Render an OBJ loop-UV layout with distinct colors per connected UV island."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

from PIL import Image, ImageDraw

Uv = tuple[float, float]
Triangle = list[Uv]


def parse_obj_uv_triangles(path: Path) -> list[Triangle]:
    texcoords: list[tuple[float, float]] = []
    triangles: list[Triangle] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "vt" and len(parts) >= 3:
            texcoords.append((float(parts[1]), float(parts[2])))
        elif parts[0] == "f" and len(parts) >= 4:
            face_uvs: list[tuple[float, float]] = []
            for token in parts[1:]:
                fields = token.split("/")
                if len(fields) < 2 or not fields[1]:
                    face_uvs = []
                    break
                uv_index = int(fields[1])
                if uv_index < 0:
                    uv_index = len(texcoords) + uv_index
                else:
                    uv_index -= 1
                if uv_index < 0 or uv_index >= len(texcoords):
                    face_uvs = []
                    break
                face_uvs.append(texcoords[uv_index])
            for i in range(1, len(face_uvs) - 1):
                triangles.append([face_uvs[0], face_uvs[i], face_uvs[i + 1]])
    return triangles


def quantized_uv(uv: Uv, scale: float = 1.0e8) -> tuple[int, int]:
    return (round(uv[0] * scale), round(uv[1] * scale))


def triangle_islands(triangles: list[Triangle]) -> list[list[int]]:
    edge_to_triangles: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = defaultdict(list)
    for tri_index, tri in enumerate(triangles):
        keys = [quantized_uv(uv) for uv in tri]
        for a, b in [(keys[0], keys[1]), (keys[1], keys[2]), (keys[2], keys[0])]:
            edge_to_triangles[tuple(sorted((a, b)))].append(tri_index)

    adjacency = [set() for _ in triangles]
    for owners in edge_to_triangles.values():
        if len(owners) < 2:
            continue
        for tri_index in owners:
            adjacency[tri_index].update(other for other in owners if other != tri_index)

    islands: list[list[int]] = []
    seen = [False] * len(triangles)
    for start in range(len(triangles)):
        if seen[start]:
            continue
        seen[start] = True
        island = []
        queue = deque([start])
        while queue:
            tri_index = queue.popleft()
            island.append(tri_index)
            for other in adjacency[tri_index]:
                if not seen[other]:
                    seen[other] = True
                    queue.append(other)
        islands.append(island)
    return islands


def island_palette(index: int) -> tuple[int, int, int]:
    palette = [
        (31, 119, 180),
        (255, 127, 14),
        (44, 160, 44),
        (214, 39, 40),
        (148, 103, 189),
        (140, 86, 75),
        (227, 119, 194),
        (127, 127, 127),
        (188, 189, 34),
        (23, 190, 207),
        (39, 174, 96),
        (230, 126, 34),
        (52, 152, 219),
        (155, 89, 182),
        (231, 76, 60),
        (22, 160, 133),
    ]
    return palette[index % len(palette)]


def render_uv_plate(triangles: list[Triangle], output: Path, size: int, grid: int) -> None:
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image, "RGBA")
    if grid > 0:
        for i in range(grid + 1):
            p = round(i * (size - 1) / grid)
            draw.line([(p, 0), (p, size - 1)], fill=(232, 235, 238, 255), width=1)
            draw.line([(0, p), (size - 1, p)], fill=(232, 235, 238, 255), width=1)
    draw.rectangle([0, 0, size - 1, size - 1], outline=(38, 46, 56, 255), width=2)

    islands = triangle_islands(triangles)
    islands.sort(
        key=lambda island: sum(
            abs(
                (triangles[i][1][0] - triangles[i][0][0])
                * (triangles[i][2][1] - triangles[i][0][1])
                - (triangles[i][1][1] - triangles[i][0][1])
                * (triangles[i][2][0] - triangles[i][0][0])
            )
            for i in island
        ),
        reverse=True,
    )

    for island_index, island in enumerate(islands):
        color = island_palette(island_index)
        for tri_index in island:
            tri = triangles[tri_index]
            pts = [(u * (size - 1), (1.0 - v) * (size - 1)) for u, v in tri]
            draw.polygon(pts, fill=(*color, 96), outline=(*color, 230))

    for tri in triangles:
        pts = []
        for u, v in tri:
            pts.append((u * (size - 1), (1.0 - v) * (size - 1)))
        draw.line([pts[0], pts[1], pts[2], pts[0]], fill=(20, 24, 30, 90), width=1)

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_obj", type=Path)
    parser.add_argument("output_png", type=Path)
    parser.add_argument("--size", type=int, default=1200)
    parser.add_argument("--checks", type=int, default=24, help="Deprecated alias for --grid")
    parser.add_argument("--grid", type=int, default=None)
    args = parser.parse_args()

    triangles = parse_obj_uv_triangles(args.input_obj)
    if not triangles:
        raise SystemExit(f"no loop-UV triangles found in {args.input_obj}")
    render_uv_plate(triangles, args.output_png, args.size, args.grid or args.checks)


if __name__ == "__main__":
    main()

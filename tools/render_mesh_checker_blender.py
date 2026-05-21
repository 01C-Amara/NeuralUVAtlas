#!/usr/bin/env python3
"""Render an unwrapped mesh with a UV-driven checker material in Blender.

Run with:

    blender --background --python tools/render_mesh_checker_blender.py -- \
      input.obj output.png --checks 32 --size 1400
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_mesh", type=Path)
    parser.add_argument("output_png", type=Path)
    parser.add_argument("--checks", type=float, default=32.0)
    parser.add_argument("--size", type=int, default=1400)
    parser.add_argument("--yaw", type=float, default=42.0)
    parser.add_argument("--pitch", type=float, default=24.0)
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_mesh(path: Path) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    if path.suffix.lower() == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    elif path.suffix.lower() in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        raise SystemExit(f"unsupported mesh format: {path}")
    imported = [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]
    if not imported:
        raise SystemExit(f"no mesh objects imported from {path}")
    return imported


def checker_material(checks: float) -> bpy.types.Material:
    mat = bpy.data.materials.new("NeuralUV checker")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    texcoord = nodes.new("ShaderNodeTexCoord")
    checker = nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = checks
    checker.inputs["Color1"].default_value = (0.92, 0.94, 0.96, 1.0)
    checker.inputs["Color2"].default_value = (0.08, 0.12, 0.18, 1.0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.62
    output = nodes.new("ShaderNodeOutputMaterial")

    links.new(texcoord.outputs["UV"], checker.inputs["Vector"])
    links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    return mat


def assign_material(objects: list[bpy.types.Object], mat: bpy.types.Material) -> None:
    for obj in objects:
        obj.data.materials.clear()
        obj.data.materials.append(mat)


def scene_bounds(objects: list[bpy.types.Object]) -> tuple[Vector, float]:
    points = []
    for obj in objects:
        for corner in obj.bound_box:
            points.append(obj.matrix_world @ Vector(corner))
    min_v = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    max_v = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    center = (min_v + max_v) * 0.5
    extent = max((max_v - min_v).x, (max_v - min_v).y, (max_v - min_v).z)
    return center, max(extent, 1.0e-6)


def look_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_camera_and_light(objects: list[bpy.types.Object], yaw: float, pitch: float) -> None:
    center, extent = scene_bounds(objects)
    yaw_rad = math.radians(yaw)
    pitch_rad = math.radians(pitch)
    direction = Vector(
        (
            math.cos(pitch_rad) * math.cos(yaw_rad),
            math.cos(pitch_rad) * math.sin(yaw_rad),
            math.sin(pitch_rad),
        )
    ).normalized()

    camera_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = center + direction * extent * 2.4
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = extent * 1.42
    look_at(camera, center)
    bpy.context.scene.camera = camera

    light_data = bpy.data.lights.new("Key_Area", "AREA")
    light = bpy.data.objects.new("Key_Area", light_data)
    bpy.context.collection.objects.link(light)
    light.location = center + Vector((extent * 1.3, -extent * 1.7, extent * 2.2))
    light_data.energy = 550.0
    light_data.size = extent * 1.8


def setup_render(output_png: Path, size: int) -> None:
    scene = bpy.context.scene
    try:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.film_transparent = False
    scene.world = scene.world or bpy.data.worlds.new("World")
    scene.world.color = (1.0, 1.0, 1.0)
    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.look = "Medium High Contrast"
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(output_png)


def main() -> None:
    args = parse_args()
    clear_scene()
    objects = import_mesh(args.input_mesh)
    assign_material(objects, checker_material(args.checks))
    setup_camera_and_light(objects, args.yaw, args.pitch)
    setup_render(args.output_png, args.size)
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

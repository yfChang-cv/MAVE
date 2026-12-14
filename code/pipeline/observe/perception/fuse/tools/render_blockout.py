"""Build one shot's white model in Blender and render it (pplagent_v2): v4's build with more shapes.

v4's build_blockout.py does everything (dolls, camera, lights, render,
silhouettes); this replaces only its blockout() so the scene can also hold
wedges and ellipsoids (shapes.py), boxes turned by yaw, and elements made
from templates: every primitive with the same "assembly" is parented under one
empty named after it, so a table or a door moves as one object.

    blender --background --python render_blockout.py -- scene.json out.blend frames_dir eval_dir
"""

from __future__ import annotations

import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix

import importlib.util

_CORE_BUILD = Path(__file__).resolve().parents[2] / "core" / "build_blockout.py"
_spec = importlib.util.spec_from_file_location("core_build_blockout", _CORE_BUILD)
v4 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(v4)


def unit_meshes(mat) -> dict:
    """One unit mesh per kind, shared and scaled into place (resizing in Blender is scaling)."""
    meshes = {}
    for kind in ("box", "cylinder", "wedge", "ellipsoid"):
        mesh = bpy.data.meshes.new(f"unit_{kind}")
        bm = bmesh.new()
        if kind == "box":
            bmesh.ops.create_cube(bm, size=1.0)
        elif kind == "cylinder":
            v4.make_cylinder(bm, 1.0, 1.0, Matrix.Identity(4), segments=20)
        elif kind == "ellipsoid":
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=0.5)
        else:
            # Full height at -y, nothing at +y (shapes: the ramp's slope runs toward +y).
            verts = [bm.verts.new(v) for v in ((-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
                                               (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5))]
            for face in ((0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 5), (0, 4, 3), (4, 5, 2, 3)):
                bm.faces.new([verts[i] for i in face])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
        meshes[kind] = mesh
    return meshes


def blockout(primitives: list[dict], collection, mat) -> None:
    meshes = unit_meshes(mat)
    groups: dict = {}
    assemblies: dict = {}

    def home(category: str):
        if category not in groups:
            groups[category] = bpy.data.collections.new(f"env_{category}")
            collection.children.link(groups[category])
        return groups[category]

    for index, spec in enumerate(primitives):
        name = spec.get("name", f"block_{index:03d}")
        target = home(spec.get("category", "misc"))
        if spec["kind"] == "group":
            root = bpy.data.objects.new(name, None)
            root.empty_display_type = "CUBE"
            root.empty_display_size = 0.2
            root.location = spec["center"]
            root.rotation_euler = (0.0, 0.0, float(spec.get("yaw", 0.0)))
            target.objects.link(root)
            for part in spec["parts"]:
                child = bpy.data.objects.new(f"{name}_{part['name']}", meshes[part.get("kind", "box")])
                child.scale = part["size"]
                child.location = part["center"]
                child.parent = root
                target.objects.link(child)
            root["category"] = spec.get("category", "")
            continue
        kind = spec["kind"]
        obj = bpy.data.objects.new(name, meshes.get(kind, meshes["box"]))
        if kind == "cylinder":
            obj.scale = (spec["radius"], spec["radius"], spec["height"])
        else:
            obj.scale = spec["size"]
        obj.location = spec["center"]
        obj.rotation_euler = (0.0, 0.0, float(spec.get("yaw", 0.0)))
        obj["category"] = spec.get("category", "")
        target.objects.link(obj)
        assembly = spec.get("assembly")
        if assembly:
            if assembly not in assemblies:
                root = bpy.data.objects.new(assembly, None)
                root.empty_display_type = "PLAIN_AXES"
                root.empty_display_size = 0.3
                root.location = obj.location
                target.objects.link(root)
                assemblies[assembly] = root
            root = assemblies[assembly]
            obj.parent = root
            # The root was just made (no depsgraph update yet): its world matrix is its location.
            obj.matrix_parent_inverse = Matrix.Translation(root.location).inverted()


def add_vehicle(spec: dict, collection, mat, fps: float, frames: int) -> None:
    """A moving vehicle (vehicles): a car-shaped body (body + cabin) along its path, turning with it.

    path rows are (t, x, y, z, yaw) with yaw turning local y (the length) onto the heading; v4's
    rows (t, x, y, _) keep spec["yaw"] and the ground at z = 0."""
    import math

    root = bpy.data.objects.new(spec["name"], None)
    collection.objects.link(root)
    for row in spec["path"]:
        t, x, y = row[:3]
        z = row[3] if len(row) > 4 else 0.0
        yaw = row[4] if len(row) > 4 else spec["yaw"]
        frame = int(round(t * fps)) + 1
        root.location = (x, y, z)
        root.rotation_euler = (0.0, 0.0, yaw)
        root.keyframe_insert("location", frame=frame)
        root.keyframe_insert("rotation_euler", frame=frame)
    width, length, height = spec.get("size", [1.9, 4.4, 1.5])
    belt = height * 0.55
    for part, (sx, sy, sz, oy, oz) in {"body": (width, length, belt, 0.0, belt / 2),
                                       "cabin": (width * 0.9, length * 0.55, height - belt, -0.05 * length, belt + (height - belt) / 2)}.items():
        obj = bpy.data.objects.new(f"{spec['name']}_{part}", bpy.data.meshes.new(f"{spec['name']}_{part}"))
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, oy, oz)) @ Matrix.Diagonal((sx, sy, sz, 1.0)))
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.materials.append(mat)
        obj.parent = root
        collection.objects.link(obj)
    start = max(1, int(round(spec["visible"][0] * fps)) + 1)
    end = min(frames, int(round(spec["visible"][1] * fps)) + 1)
    keys = [(start, 1.0), (end + 1, 0.0)]
    if start > 1:
        keys.insert(0, (1, 0.0))
    for frame, value in keys:
        root.scale = (value, value, value)
        root.keyframe_insert("scale", frame=frame)
    v4.set_interpolation(root, "CONSTANT", "scale")
    del math


v4.blockout = blockout
v4.add_vehicle = add_vehicle

if __name__ == "__main__":
    v4.main()

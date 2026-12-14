"""Build one shot's white model in Blender and render it.

The input is scene.json from detectors.py: camera per frame, the static
scene as boxes and cylinders (z up, floor at z = 0), people and vehicles.

Every person is the same rigged doll (one mesh on an armature) in one solid
color per identity, so the .blend stays easy to edit: move the armature,
re-pose its bones, or swap the material. The doll stands, sits or crouches as
scene.json says, swings its limbs while it walks, and is lifted or sunk so its
head stays where the source person's head is. The environment is one matte
light gray, like the clay condition the VDN pipeline uses.

    blender --background --python build_blockout.py -- scene.json out.blend frames_dir
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

ENV_GRAY = (0.824, 0.824, 0.824)  # #D2D2D2, the VDN environment color
SKY = (0.80, 0.81, 0.82)
CAR = (0.70, 0.72, 0.76)
DEFAULT_DOLL = (0.62, 0.78, 0.95)
FACE_BAND = (1.0, 1.0, 1.0)

# Bones of the doll: name, head, tail, parent. The doll faces +Y; its left is -X.
BONES = [
    ("pelvis", (0.0, 0.0, 0.88), (0.0, 0.0, 1.00), None),
    ("spine", (0.0, 0.0, 1.00), (0.0, 0.0, 1.45), "pelvis"),
    ("neck", (0.0, 0.0, 1.45), (0.0, 0.0, 1.55), "spine"),
    ("head", (0.0, 0.0, 1.55), (0.0, 0.0, 1.76), "neck"),
]
for side, x in (("L", -1.0), ("R", 1.0)):
    BONES += [
        (f"upper_arm.{side}", (0.215 * x, 0.0, 1.40), (0.215 * x, 0.0, 1.12), "spine"),
        (f"forearm.{side}", (0.215 * x, 0.0, 1.12), (0.215 * x, 0.0, 0.88), f"upper_arm.{side}"),
        (f"hand.{side}", (0.215 * x, 0.0, 0.88), (0.215 * x, 0.0, 0.78), f"forearm.{side}"),
        (f"thigh.{side}", (0.09 * x, 0.0, 0.88), (0.09 * x, 0.0, 0.48), "pelvis"),
        (f"shin.{side}", (0.09 * x, 0.0, 0.48), (0.09 * x, 0.0, 0.08), f"thigh.{side}"),
        (f"foot.{side}", (0.09 * x, 0.0, 0.08), (0.09 * x, 0.16, 0.03), f"shin.{side}"),
    ]

# Body parts: kind, bone, center, size. Spheres and cubes take size as full
# extents; cylinders take (radius, length) and run along z.
PARTS = [
    ("cube", "pelvis", (0.0, 0.0, 0.93), (0.30, 0.18, 0.16)),
    ("cylinder", "spine", (0.0, 0.0, 1.04), (0.06, 0.10)),
    ("cube", "spine", (0.0, 0.0, 1.26), (0.36, 0.20, 0.38)),
    ("cylinder", "neck", (0.0, 0.0, 1.50), (0.04, 0.10)),
    ("sphere", "head", (0.0, 0.0, 1.635), (0.20, 0.22, 0.25)),
    # White face band: ~0.9× head width (X); height unchanged. Matches _band_patch.
    ("band", "head", (0.0, 0.0, 1.655), (0.18, 0.22, 0.25)),
    # White chest band on torso front (+Y), FaceBand material.
    ("chest_band", "spine", (0.0, 0.112, 1.22), (0.26, 0.018, 0.055)),
]
for side, x in (("L", -1.0), ("R", 1.0)):
    PARTS += [
        ("sphere", f"upper_arm.{side}", (0.215 * x, 0.0, 1.40), (0.11, 0.11, 0.11)),
        ("cylinder", f"upper_arm.{side}", (0.215 * x, 0.0, 1.26), (0.04, 0.28)),
        ("sphere", f"forearm.{side}", (0.215 * x, 0.0, 1.12), (0.09, 0.09, 0.09)),
        ("cylinder", f"forearm.{side}", (0.215 * x, 0.0, 1.00), (0.035, 0.24)),
        ("cube", f"hand.{side}", (0.215 * x, 0.0, 0.83), (0.06, 0.045, 0.11)),
        ("sphere", f"thigh.{side}", (0.09 * x, 0.0, 0.88), (0.14, 0.14, 0.14)),
        ("cylinder", f"thigh.{side}", (0.09 * x, 0.0, 0.68), (0.065, 0.40)),
        ("sphere", f"shin.{side}", (0.09 * x, 0.0, 0.48), (0.12, 0.12, 0.12)),
        ("cylinder", f"shin.{side}", (0.09 * x, 0.0, 0.28), (0.05, 0.40)),
        ("cube", f"foot.{side}", (0.09 * x, 0.05, 0.035), (0.10, 0.22, 0.07)),
    ]

# Pose presets: (bone, rotation about the armature X axis in degrees) applied
# root to leaf, plus how far the pelvis drops. +X turns a hanging limb forward.
POSES = {
    "stand": {"drop": 0.0, "turns": []},
    "sit": {
        "drop": 0.43,
        "turns": [("thigh.L", 90), ("thigh.R", 90), ("shin.L", -90), ("shin.R", -90),
                  ("forearm.L", 55), ("forearm.R", 55), ("upper_arm.L", 10), ("upper_arm.R", 10)],
    },
    "crouch": {
        "drop": 0.46,
        "turns": [("spine", 25), ("neck", -15), ("thigh.L", 68), ("thigh.R", 68), ("shin.L", -136), ("shin.R", -136),
                  ("foot.L", 68), ("foot.R", 68), ("upper_arm.L", 35), ("upper_arm.R", 35)],
    },
}
WALK_PHASES = 8


def args_after_double_dash() -> list[str]:
    if "--" not in sys.argv:
        raise SystemExit("expected arguments after --")
    return sys.argv[sys.argv.index("--") + 1 :]


def srgb_to_linear(rgb) -> tuple[float, float, float, float]:
    out = []
    for value in rgb[:3]:
        value = min(max(float(value), 0.0), 1.0)
        out.append(value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4)
    return (*out, 1.0)


def material(name: str, srgb, roughness: float = 0.85) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    principled = next(node for node in mat.node_tree.nodes if node.bl_idname == "ShaderNodeBsdfPrincipled")
    principled.inputs["Base Color"].default_value = srgb_to_linear(srgb)
    principled.inputs["Roughness"].default_value = roughness
    principled.inputs["Metallic"].default_value = 0.0
    mat.diffuse_color = srgb_to_linear(srgb)
    return mat


def fcurves(id_data) -> list:
    action = id_data.animation_data and id_data.animation_data.action
    if action is None:
        return []
    curves = getattr(action, "fcurves", None)
    if curves is None:
        # Layered actions (Blender 4.4+): walk every channelbag.
        curves = [curve for layer in action.layers for strip in layer.strips for bag in strip.channelbags for curve in bag.fcurves]
    return list(curves)


def set_interpolation(id_data, mode: str, data_path: str | None = None) -> None:
    for curve in fcurves(id_data):
        if data_path is None or curve.data_path == data_path:
            for point in curve.keyframe_points:
                point.interpolation = mode


# ---------------------------------------------------------------- environment


def blockout(primitives: list[dict], collection, mat) -> None:
    """One object per primitive, in a sub-collection per category.

    Boxes and cylinders share one unit mesh each and are scaled into place, so
    resizing in Blender is just scaling. A furniture group is an empty with its
    parts (seat, back, top, legs) parented to it: move the empty to move it all.
    """
    box_mesh = bpy.data.meshes.new("unit_box")
    cylinder_mesh = bpy.data.meshes.new("unit_cylinder")
    for mesh, maker in ((box_mesh, "cube"), (cylinder_mesh, "cylinder")):
        bm = bmesh.new()
        if maker == "cube":
            bmesh.ops.create_cube(bm, size=1.0)
        else:
            make_cylinder(bm, 1.0, 1.0, Matrix.Identity(4), segments=20)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
    groups: dict = {}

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
            target.objects.link(root)
            for part in spec["parts"]:
                child = bpy.data.objects.new(f"{name}_{part['name']}", box_mesh)
                child.scale = part["size"]
                child.location = part["center"]
                child.parent = root
                target.objects.link(child)
            root["category"] = spec.get("category", "")
            continue
        if spec["kind"] == "box":
            obj = bpy.data.objects.new(name, box_mesh)
            obj.scale = spec["size"]
        else:
            obj = bpy.data.objects.new(name, cylinder_mesh)
            obj.scale = (spec["radius"], spec["radius"], spec["height"])
        obj.location = spec["center"]
        if "yaw" in spec:
            obj.rotation_euler = (0.0, 0.0, spec["yaw"])
        obj["category"] = spec.get("category", "")
        target.objects.link(obj)


def add_lights(payload: dict, collection) -> None:
    """Key light from above and to the left of the average camera, plus a weak fill.

    Lit from where the camera looks, every face would come out the same gray;
    from the side, walls, floor and furniture read as separate planes.
    """
    forward = Vector((0.0, 0.0, 0.0))
    for _, _, _, _, qw, qx, qy, qz, _ in payload["camera"][:: max(1, len(payload["camera"]) // 20)]:
        forward += Quaternion((qw, qx, qy, qz)) @ Vector((0.0, 0.0, -1.0))
    forward.z = 0.0
    if forward.length < 1e-6:
        forward = Vector((0.0, 1.0, 0.0))
    forward.normalize()
    heading = math.atan2(forward.y, forward.x)
    for name, energy, elevation, side in (("Key", 3.0, 50.0, 55.0), ("Fill", 0.8, 30.0, -120.0)):
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
        light.data.energy = energy
        light.data.angle = math.radians(12)
        # Direction the light travels: down and along the camera's view, turned by `side`.
        azimuth = heading + math.radians(side)
        direction = Vector((math.cos(azimuth) * math.cos(math.radians(elevation)),
                            math.sin(azimuth) * math.cos(math.radians(elevation)),
                            -math.sin(math.radians(elevation))))
        light.rotation_mode = "QUATERNION"
        light.rotation_quaternion = direction.to_track_quat("-Z", "Y")
        if name == "Fill":
            light.data.use_shadow = False
        collection.objects.link(light)


# ---------------------------------------------------------------- doll


def make_cylinder(bm, radius: float, length: float, matrix: Matrix, segments: int = 16):
    try:
        return bmesh.ops.create_cone(bm, cap_ends=True, segments=segments, radius1=radius, radius2=radius, depth=length, matrix=matrix)
    except TypeError:
        return bmesh.ops.create_cone(
            bm, cap_ends=True, segments=segments, diameter1=radius, diameter2=radius, depth=length, matrix=matrix
        )


def face_band(bm, center, size) -> dict:
    """A strip of a slightly larger head shell, across the front (+Y) at eye height."""
    scale = Matrix.Diagonal((size[0] / 2 * 1.04, size[1] / 2 * 1.04, size[2] / 2 * 1.04, 1.0))
    made = bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=24, radius=1.0, matrix=Matrix.Translation((0.0, 0.0, 1.635)) @ scale)
    height = 0.027
    drop = [v for v in made["verts"] if abs(v.co.z - center[2]) > height or v.co.y < 0.35 * size[1] / 2]
    bmesh.ops.delete(bm, geom=drop, context="VERTS")
    return {"verts": [v for v in made["verts"] if v.is_valid]}


def doll_mesh(name: str, bone_names: list[str]) -> bpy.types.Mesh:
    """All body parts in one mesh; each part's vertices belong fully to its bone."""
    bm = bmesh.new()
    deform = bm.verts.layers.deform.verify()
    group = {bone: index for index, bone in enumerate(bone_names)}
    for kind, bone, center, size in PARTS:
        if kind == "cube":
            matrix = Matrix.Translation(center) @ Matrix.Diagonal((*size, 1.0))
            made = bmesh.ops.create_cube(bm, size=1.0, matrix=matrix)
            smooth = False
        elif kind == "sphere":
            matrix = Matrix.Translation(center) @ Matrix.Diagonal((size[0] / 2, size[1] / 2, size[2] / 2, 1.0))
            made = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=1.0, matrix=matrix)
            smooth = True
        elif kind == "band":
            made = face_band(bm, center, size)
            smooth = True
        elif kind == "chest_band":
            matrix = Matrix.Translation(center) @ Matrix.Diagonal((*size, 1.0))
            made = bmesh.ops.create_cube(bm, size=1.0, matrix=matrix)
            smooth = False
        else:
            made = make_cylinder(bm, size[0], size[1], Matrix.Translation(center))
            smooth = True
        verts = made["verts"]
        if kind in ("band", "chest_band"):
            for face in {face for vert in verts for face in vert.link_faces}:
                face.material_index = 1
        for vert in verts:
            vert[deform][group[bone]] = 1.0
        if smooth:
            for face in {face for vert in verts for face in vert.link_faces}:
                face.smooth = True
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def doll_armature(name: str, collection) -> bpy.types.Object:
    data = bpy.data.armatures.new(f"{name}_rig")
    rig = bpy.data.objects.new(name, data)
    collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for bone_name, head, tail, parent in BONES:
        bone = data.edit_bones.new(bone_name)
        bone.head, bone.tail, bone.roll = head, tail, 0.0
        if parent:
            bone.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def pose_values(rig: bpy.types.Object, preset: str, walk_phase: float | None = None) -> dict:
    """Local pose-bone values for a preset, optionally mid-stride."""
    for bone in rig.pose.bones:
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = Quaternion()
        bone.location = Vector()
    bpy.context.view_layer.update()
    spec = POSES[preset]
    turns = list(spec["turns"])
    if walk_phase is not None:
        swing = math.sin(2 * math.pi * walk_phase)
        turns += [("thigh.L", 24 * swing), ("thigh.R", -24 * swing), ("upper_arm.L", -18 * swing), ("upper_arm.R", 18 * swing)]
        turns += [("shin.L", -30 * max(0.0, -swing)), ("shin.R", -30 * max(0.0, swing))]
    if spec["drop"]:
        pelvis = rig.pose.bones["pelvis"]
        pelvis.matrix = Matrix.Translation((0.0, 0.0, -spec["drop"])) @ pelvis.matrix
        bpy.context.view_layer.update()
    order = [name for name, *_ in BONES]
    for bone_name, degrees in sorted(turns, key=lambda turn: order.index(turn[0])):
        bone = rig.pose.bones[bone_name]
        head = bone.matrix.translation.copy()
        turn = Matrix.Translation(head) @ Matrix.Rotation(math.radians(degrees), 4, "X") @ Matrix.Translation(-head)
        bone.matrix = turn @ bone.matrix
        bpy.context.view_layer.update()
    values = {bone.name: (bone.rotation_quaternion.copy(), bone.location.copy()) for bone in rig.pose.bones}
    values["_head_top"] = (rig.pose.bones["head"].tail.z,)
    return values


# Bones aimed at the source person's joints (COCO indices), parents first.
JOINT_BONES = [
    ("spine", "hips", "shoulders"),
    ("upper_arm.L", 5, 7), ("forearm.L", 7, 9), ("upper_arm.R", 6, 8), ("forearm.R", 8, 10),
    ("thigh.L", 11, 13), ("shin.L", 13, 15), ("thigh.R", 12, 14), ("shin.R", 14, 16),
]


def joint_point(joints: list, key) -> Vector | None:
    if key == "hips":
        pair = (joints[11], joints[12])
    elif key == "shoulders":
        pair = (joints[5], joints[6])
    else:
        return None if joints[key] is None else Vector(joints[key])
    if pair[0] is None or pair[1] is None:
        return None
    return (Vector(pair[0]) + Vector(pair[1])) / 2


def follow_joints(rig: bpy.types.Object, base: dict, joints: list) -> dict:
    """Pose values that start from a preset and aim each seen limb at the person's joints."""
    for bone in rig.pose.bones:
        rotation, location = base[bone.name]
        bone.rotation_quaternion = rotation
        bone.location = location
    bpy.context.view_layer.update()
    to_rig = rig.matrix_world.inverted()
    for bone_name, start, end in JOINT_BONES:
        a, b = joint_point(joints, start), joint_point(joints, end)
        if a is None or b is None or (b - a).length < 0.08:
            continue
        target = (to_rig.to_3x3() @ (b - a)).normalized()
        bone = rig.pose.bones[bone_name]
        current = bone.matrix.copy()
        direction = (current.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
        turn = direction.rotation_difference(target)
        head = current.translation.copy()
        bone.matrix = Matrix.Translation(head) @ turn.to_matrix().to_4x4() @ Matrix.Translation(-head) @ current
        bpy.context.view_layer.update()
    values = {bone.name: (bone.rotation_quaternion.copy(), bone.location.copy()) for bone in rig.pose.bones}
    values["_head_top"] = base["_head_top"]
    return values


def nearest_joints(series: list, t: float, reach: float) -> list | None:
    best = None
    for time, joints in series:
        if abs(time - t) <= reach and (best is None or abs(time - t) < abs(best[0] - t)):
            best = (time, joints)
    if best is None or sum(joint is not None for joint in best[1]) < 4:
        return None
    return best[1]


def key_pose(rig: bpy.types.Object, values: dict, frame: int) -> None:
    for bone in rig.pose.bones:
        rotation, location = values[bone.name]
        bone.rotation_quaternion = rotation
        bone.location = location
        bone.keyframe_insert("rotation_quaternion", frame=frame)
        bone.keyframe_insert("location", frame=frame)


def series_at(series: list[list], t: float):
    """Linear interpolation of [t, value] pairs, skipping missing values."""
    known = [(time, value) for time, value in series if value is not None]
    if not known:
        return None
    if t <= known[0][0]:
        return known[0][1]
    for (t0, v0), (t1, v1) in zip(known, known[1:]):
        if t0 <= t <= t1:
            return v0 + (v1 - v0) * (0.0 if t1 == t0 else (t - t0) / (t1 - t0))
    return known[-1][1]


def location_at(path: list[list[float]], t: float) -> tuple[float, float]:
    if t <= path[0][0]:
        return path[0][1], path[0][2]
    for left, right in zip(path, path[1:]):
        if left[0] <= t <= right[0]:
            w = 0.0 if right[0] == left[0] else (t - left[0]) / (right[0] - left[0])
            return left[1] + (right[1] - left[1]) * w, left[2] + (right[2] - left[2]) * w
    return path[-1][1], path[-1][2]


def pose_at(poses: list[list], t: float) -> str:
    current = poses[0][1] if poses else "stand"
    for start, name in poses:
        if start <= t:
            current = name
    return current


def add_doll(spec: dict, collection, mats: dict, library: dict, fps: float, frames: int) -> None:
    name = f"{spec.get('identity', 'P00')}_{spec['name']}"
    rig = doll_armature(name, collection)
    body = bpy.data.objects.new(f"{name}_body", doll_mesh(f"{name}_body", [bone for bone, *_ in BONES]))
    for bone, *_ in BONES:
        body.vertex_groups.new(name=bone)
    body.modifiers.new("Armature", "ARMATURE").object = rig
    body.parent = rig
    body.data.materials.append(mats.setdefault(spec.get("identity", "P00"), material(spec.get("identity", "P00"), spec.get("color", DEFAULT_DOLL), 0.6)))
    body.data.materials.append(mats.setdefault("_face_band", material("FaceBand", FACE_BAND, 0.4)))
    collection.objects.link(body)
    rig["identity"] = spec.get("identity", "")
    rig["source_track"] = spec["name"]

    if not library:
        for preset in POSES:
            library[preset] = pose_values(rig, preset)
        library["walk"] = [pose_values(rig, "stand", phase / WALK_PHASES) for phase in range(WALK_PHASES)]

    path = spec["path"]
    poses = spec.get("poses") or [[0.0, "stand"]]
    heads = spec.get("head_z") or []
    start = max(1, int(round(spec["visible"][0] * fps)) + 1)
    end = min(frames, int(round(spec["visible"][1] * fps)) + 1)
    joint_track = spec.get("joints") or []
    facing = spec.get("facing") or [[0.0, spec["yaw"]]]
    spacing = (joint_track[-1][0] - joint_track[0][0]) / max(1, len(joint_track) - 1) if len(joint_track) > 1 else 0.2
    rig.rotation_mode = "XYZ"
    step = 2
    for frame in range(start, end + 1, step):
        t = (frame - 1) / fps
        x, y = location_at(path, t)
        preset = pose_at(poses, t)
        head = series_at(heads, t)
        # Keep the doll's head on the source head. It may sink a little, or stand
        # as high as it must (stairs, a mezzanine, a stage).
        lift = 0.0 if head is None else float(max(-0.9, min(6.0, head - library[preset]["_head_top"][0])))
        rig.location = (x, y, lift)
        rig.rotation_euler = (0.0, 0.0, series_at(facing, t))
        rig.keyframe_insert("location", frame=frame)
        rig.keyframe_insert("rotation_euler", frame=frame)
        ahead = location_at(path, t + 0.15)
        walking = preset == "stand" and math.hypot(ahead[0] - x, ahead[1] - y) > 0.08
        base = library["walk"][int(t * 1.8 * WALK_PHASES) % WALK_PHASES] if walking else library[preset]
        joints = nearest_joints(joint_track, t, 0.6 * spacing + 0.05)
        if joints is not None:
            bpy.context.view_layer.update()
            base = follow_joints(rig, base, joints)
        key_pose(rig, base, frame)
    # Hidden outside the frames the person is seen in.
    keys = [(start, 1.0), (end + 1, 0.0)]
    if start > 1:
        keys.insert(0, (1, 0.0))
    for frame, value in keys:
        rig.scale = (value, value, value)
        rig.keyframe_insert("scale", frame=frame)
    set_interpolation(rig, "CONSTANT", "scale")


def add_vehicle(spec: dict, collection, mat, fps: float, frames: int) -> None:
    root = bpy.data.objects.new(spec["name"], None)
    collection.objects.link(root)
    root.rotation_euler = (0.0, 0.0, spec["yaw"])
    for t, x, y, _ in spec["path"]:
        root.location = (x, y, 0.0)
        root.keyframe_insert("location", frame=int(round(t * fps)) + 1)
    size = spec.get("size", [1.9, 4.4, 1.5])
    body = bpy.data.objects.new(f"{spec['name']}_body", bpy.data.meshes.new(f"{spec['name']}_body"))
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, size[2] / 2)) @ Matrix.Diagonal((*size, 1.0)))
    bm.to_mesh(body.data)
    bm.free()
    body.data.materials.append(mat)
    body.parent = root
    collection.objects.link(body)
    start = max(1, int(round(spec["visible"][0] * fps)) + 1)
    end = min(frames, int(round(spec["visible"][1] * fps)) + 1)
    keys = [(start, 1.0), (end + 1, 0.0)]
    if start > 1:
        keys.insert(0, (1, 0.0))
    for frame, value in keys:
        root.scale = (value, value, value)
        root.keyframe_insert("scale", frame=frame)
    set_interpolation(root, "CONSTANT", "scale")


# ---------------------------------------------------------------- camera and render


def add_camera(payload: dict, collection) -> bpy.types.Object:
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Shot"))
    collection.objects.link(camera)
    camera.rotation_mode = "QUATERNION"
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = payload["sensor_width"]
    camera.data.clip_start = 0.03
    camera.data.clip_end = 500.0
    previous = None
    for index, (t, x, y, z, qw, qx, qy, qz, lens) in enumerate(payload["camera"]):
        frame = index + 1
        quat = Quaternion((qw, qx, qy, qz))
        if previous is not None and previous.dot(quat) < 0:
            quat.negate()
        previous = quat
        camera.location = (x, y, z)
        camera.rotation_quaternion = quat
        camera.data.lens = lens
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_quaternion", frame=frame)
        camera.data.keyframe_insert("lens", frame=frame)
    set_interpolation(camera, "LINEAR")
    set_interpolation(camera.data, "LINEAR")
    return camera


def configure_render(scene, payload: dict, output: Path, video: bool = False) -> None:
    """Cycles on the GPU through OptiX, or on the CPU when no GPU shows up.

    Blender 4.5 ships no sm_90 kernel, so the first OptiX render on an H800
    compiles one (about seven minutes, one core). run_v2.sh keeps the driver's
    caches on pfs so later renders start at once.
    """
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
        except (TypeError, ValueError):
            continue
        gpus = [device for device in prefs.devices if device.type == kind]
        if gpus:
            for device in prefs.devices:
                device.use = device.type == kind
            scene.cycles.device = "GPU"
            scene.cycles.denoiser = "OPTIX" if kind == "OPTIX" else "OPENIMAGEDENOISE"
            break
    print(f"render device {scene.cycles.device} {prefs.compute_device_type}")
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Base Contrast"
    scene.render.resolution_x = payload["width"]
    scene.render.resolution_y = payload["height"]
    scene.render.resolution_percentage = 100
    # 23.976 and 29.97 need fps_base, or a straight-to-video render runs fast.
    scene.render.fps = int(round(payload["fps"]))
    scene.render.fps_base = scene.render.fps / float(payload["fps"])
    scene.frame_start = 1
    scene.frame_end = payload["frames"]
    if video:
        # Straight to H.264: no PNG round trip through the disk.
        output.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(output)
        scene.render.use_file_extension = False
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.ffmpeg.ffmpeg_preset = "GOOD"
        scene.render.ffmpeg.audio_codec = "NONE"
    else:
        output.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(output / "frame_")
        scene.render.image_settings.file_format = "PNG"
        scene.render.use_file_extension = True


def build_and_render(scene_path: str, blend_path: str, output: str, video: bool = False) -> dict:
    """Build one shot from scene.json, save the .blend, render to frames or an mp4.

    Also called many times over by blender_server.py inside one long-lived
    Blender, so it starts from an empty file every time.
    """
    import time

    started = time.perf_counter()
    payload = json.loads(Path(scene_path).read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    fps = float(payload["fps"])
    frames = int(payload["frames"])
    groups = {}
    for name in ("Environment", "People", "Vehicles", "Camera"):
        groups[name] = bpy.data.collections.new(name)
        scene.collection.children.link(groups[name])
    env = material("Environment", ENV_GRAY)
    floor = bpy.data.objects.new("floor", bpy.data.meshes.new("floor"))
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=200.0)
    bm.to_mesh(floor.data)
    bm.free()
    floor.data.materials.append(env)
    groups["Environment"].objects.link(floor)
    blockout(payload.get("primitives", []), groups["Environment"], env)

    doll_mats: dict = {}
    library: dict = {}
    for spec in payload["objects"]:
        if spec["kind"] == "person":
            add_doll(spec, groups["People"], doll_mats, library, fps, frames)
        else:
            add_vehicle(spec, groups["Vehicles"], material("Vehicle", CAR), fps, frames)
    scene.camera = add_camera(payload, groups["Camera"])

    add_lights(payload, groups["Camera"])
    world = bpy.data.worlds.new("Sky")
    scene.world = world
    world.use_nodes = True
    background = next(node for node in world.node_tree.nodes if node.bl_idname == "ShaderNodeBackground")
    background.inputs["Color"].default_value = srgb_to_linear(SKY)
    background.inputs["Strength"].default_value = 0.55

    configure_render(scene, payload, Path(output).resolve(), video)
    scene.frame_set(1)
    Path(blend_path).resolve().parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path(blend_path).resolve()))
    built = time.perf_counter()
    if payload.get("render", True):
        bpy.ops.render.render(animation=True)
    timing = {"build": round(built - started, 2), "render": round(time.perf_counter() - built, 2), "frames": frames}
    (Path(blend_path).resolve().parent / "blender_timing.json").write_text(json.dumps(timing))
    print(f"rendered {output} {timing}")
    return timing


def main() -> None:
    scene_path, blend_path, frames_dir = args_after_double_dash()
    build_and_render(scene_path, blend_path, frames_dir)


if __name__ == "__main__":
    main()

"""White-model helpers inside Blender, for the agent's edit scripts (fuse_v2).

Use from a script run by apply.py (these names are already imported there):

    box("hall_wall_back", center=(0, 8, 1.4), size=(10, 0.15, 2.8), category="wall")
    cylinder("pillar_2", center=(3, 4, 1.5), radius=0.25, height=3.0, category="column")
    wedge("roof_front", center=(0, -2, 6), size=(10, 4, 2), yaw=math.pi, category="roof")
    ellipsoid("bush_3", center=(5, -3, 0.6), size=(1.5, 1.5, 1.2), category="plant")
    move("wall_03", center=(...)); resize("wall_03", size=(...)); delete("misc_04", "misc_05")
    for item in objects(): print(item)

Units are metres, z up, the floor at the scene's floor (usually z = 0). size is
the full extent in the object's own frame, turned about z by yaw (radians).
Every shape gets the scene's grey "Environment" material and goes into the
collection env_<category> under "Environment", like the pipeline's shapes.
People, vehicles and the camera are animated from the video: do not edit them.
"""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Matrix, Vector


def _material():
    return bpy.data.materials.get("Environment") or bpy.data.materials.new("Environment")


def _collection(category: str):
    root = bpy.data.collections.get("Environment")
    name = f"env_{category}"
    if name not in bpy.data.collections:
        bpy.data.collections.new(name)
        root.children.link(bpy.data.collections[name])
    collection = bpy.data.collections[name]
    if collection.name not in root.children:
        root.children.link(collection)
    return collection


def _unit_mesh(kind: str):
    name = f"unit_{kind}"
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    if kind == "box":
        bmesh.ops.create_cube(bm, size=1.0)
    elif kind == "cylinder":
        bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=1.0, radius2=1.0, depth=1.0)
    elif kind == "ellipsoid":
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=0.5)
    else:  # wedge: full height at local -y, sloping to nothing at +y
        verts = [bm.verts.new(v) for v in ((-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
                                           (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5))]
        for face in ((0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 5), (0, 4, 3), (4, 5, 2, 3)):
            bm.faces.new([verts[i] for i in face])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(_material())
    return mesh


def _new(kind: str, name: str, center, scale, yaw: float, category: str):
    if name in bpy.data.objects:
        delete(name)
    obj = bpy.data.objects.new(name, _unit_mesh(kind))
    obj.scale = scale
    obj.location = center
    obj.rotation_euler = (0.0, 0.0, float(yaw))
    obj["category"] = category
    obj["agent"] = True
    _collection(category).objects.link(obj)
    return obj


def box(name: str, center, size, yaw: float = 0.0, category: str = "agent"):
    return _new("box", name, center, size, yaw, category)


def cylinder(name: str, center, radius: float, height: float, category: str = "agent"):
    return _new("cylinder", name, center, (radius, radius, height), 0.0, category)


def wedge(name: str, center, size, yaw: float = 0.0, category: str = "agent"):
    return _new("wedge", name, center, size, yaw, category)


def ellipsoid(name: str, center, size, yaw: float = 0.0, category: str = "agent"):
    return _new("ellipsoid", name, center, size, yaw, category)


def delete(*names: str) -> None:
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)


def move(name: str, center=None, yaw: float | None = None) -> None:
    obj = bpy.data.objects[name]
    if center is not None:
        obj.location = center
    if yaw is not None:
        obj.rotation_euler = (0.0, 0.0, float(yaw))


def resize(name: str, size) -> None:
    """Full extents in the object's frame (for boxes, wedges, ellipsoids; cylinders: (2r, 2r, h))."""
    obj = bpy.data.objects[name]
    if obj.data is not None and obj.data.name == "unit_cylinder":
        obj.scale = (size[0] / 2, size[1] / 2, size[2])
    else:
        obj.scale = size


def world_bounds(obj) -> tuple[list[float], list[float]]:
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return ([round(min(c[i] for c in corners), 2) for i in range(3)], [round(max(c[i] for c in corners), 2) for i in range(3)])


def objects(collection: str = "Environment") -> list[dict]:
    """Every mesh in the collection (and its children): name, sub-collection, world bounds, yaw."""
    root = bpy.data.collections.get(collection)
    out = []
    for obj in root.all_objects if root else []:
        if obj.type != "MESH":
            continue
        low, high = world_bounds(obj)
        out.append({"name": obj.name, "collection": obj.users_collection[0].name, "min": low, "max": high,
                    "yaw": round(float(obj.rotation_euler[2]), 3), "agent": bool(obj.get("agent"))})
    return out


__all__ = ["box", "cylinder", "wedge", "ellipsoid", "delete", "move", "resize", "objects", "world_bounds", "math"]


def people_as_video(masks_path, min_gap: int = 6) -> list[str]:
    """Show each person's doll from the video's camera only while the video shows that person.

    The pipeline keeps a doll in place while its person is hidden or out of the shot (so people do not jump),
    which is right in the 3D scene but can put a doll in the source view where the video shows nobody (a doll
    walking through a wall the camera looks at). For the source-view renders, hide each doll over every gap of
    at least `min_gap` video frames without that person's mask (shorter gaps are tracking drop-outs). Keyframes
    hide_render on the doll and its children; clear_people_as_video() removes them again (for the orbit).
    Returns one line per hidden span."""
    import numpy as np

    masks = np.load(str(masks_path))
    seen: dict[str, set[int]] = {}
    for key in masks.files:
        track, frame = key.rsplit("/", 1)
        if masks[key].any():
            seen.setdefault(track, set()).add(int(frame))
    scene = bpy.context.scene
    report = []
    people = bpy.data.collections.get("People")
    for rig in (people.objects if people else []):
        if rig.parent is not None:
            continue
        track = next((t for t in seen if rig.name.endswith(t)), None)
        if track is None:
            continue
        parts = [rig, *rig.children_recursive]
        hidden = [f - 1 not in seen[track] for f in range(scene.frame_start, scene.frame_end + 1)]
        start = None
        for index, gone in enumerate(hidden + [False]):
            if gone and start is None:
                start = index
            elif not gone and start is not None:
                if index - start >= min_gap:
                    first, last = scene.frame_start + start, scene.frame_start + index - 1
                    for part in parts:
                        for frame, value in ((first - 1, False), (first, True), (last, True), (last + 1, False)):
                            part.hide_render = value
                            part.keyframe_insert("hide_render", frame=frame)
                    report.append(f"{rig.name}: hidden in the source view for video frames {first - 1}..{last - 1} (not in the video)")
                start = None
        for part in parts:
            part.hide_render = False
            part.keyframe_insert("hide_render", frame=scene.frame_start - 1)
    return report


def clear_people_as_video() -> None:
    """Undo people_as_video: every doll visible in every frame again."""
    people = bpy.data.collections.get("People")
    for rig in (people.objects if people else []):
        for part in [rig, *rig.children_recursive]:
            action = part.animation_data.action if part.animation_data else None
            for curve in [c for c in (action.fcurves if action else []) if c.data_path == "hide_render"]:
                action.fcurves.remove(curve)
            part.hide_render = False


# ---- people against the place (from fuse_v4, release 2026-10-30) ------------------------------------------------------------------------
# The pipeline places each doll from the video (its body, and its feet on the floor); the place is built separately.
# Where they disagree (a doll standing under a staircase the video shows her on, a doll walking through a table),
# a doll may only move along its camera ray, scaled with its distance: the video's camera then sees exactly the
# same doll, so the match with the video is kept.


def _rigs():
    people = bpy.data.collections.get("People")
    return [o for o in (people.objects if people else []) if o.parent is None and o.type == "ARMATURE"]


def _shapes(with_floor: bool = False):
    root = bpy.data.collections.get("Environment")
    return [o for o in (root.all_objects if root else []) if o.type == "MESH" and (with_floor or o.name != "floor")]


def _doll_points(rig, every: int = 4):
    """World positions of the doll's (posed) vertices at the current frame, every n-th."""
    import numpy as np

    graph = bpy.context.evaluated_depsgraph_get()
    out = []
    for part in [p for p in rig.children_recursive if p.type == "MESH"]:
        evaluated = part.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        matrix = np.array(evaluated.matrix_world)
        local = np.array([v.co for v in mesh.vertices])[::every]
        evaluated.to_mesh_clear()
        if len(local):
            out.append(local @ matrix[:3, :3].T + matrix[:3, 3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def _boxes(shapes):
    """Per shape: (inverse world matrix, local bounds) for inside tests."""
    import numpy as np

    out = []
    for obj in shapes:
        corners = np.array([list(c) for c in obj.bound_box])
        out.append((obj.name, np.linalg.inv(np.array(obj.matrix_world)), corners.min(axis=0), corners.max(axis=0)))
    return out


def _inside(points, box, margin: float = 0.02):
    import numpy as np

    _, inverse, low, high = box
    local = points @ inverse[:3, :3].T + inverse[:3, 3]
    return ((local > low + margin) & (local < high - margin)).all(axis=1)


def _support(x: float, y: float, z: float, shapes) -> float | None:
    """Height of the highest surface under (x, y) at most 0.4 m above z (shapes and the floor)."""
    best = None
    for obj in shapes:
        inverse = obj.matrix_world.inverted()
        origin = inverse @ Vector((x, y, z + 0.4))
        direction = (inverse.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        hit, location, _, _ = obj.ray_cast(origin, direction)
        if hit:
            height = (obj.matrix_world @ location).z
            best = height if best is None else max(best, height)
    return best


def _camera_at(frame: int):
    scene = bpy.context.scene
    scene.frame_set(frame)
    return scene.camera.matrix_world.translation.copy()


def _sample_frames(rig) -> list[int]:
    action = rig.animation_data.action if rig.animation_data else None
    frames = set()
    for curve in (action.fcurves if action else []):
        if curve.data_path == "location":
            frames.update(int(round(k.co[0])) for k in curve.keyframe_points)
    return sorted(frames)


# Shapes a person may plausibly cross in the model without it showing (a doorway the wall was guessed across, a
# person off screen beyond an estimated wall): reported, not required to be fixed. Everything else (furniture,
# fixtures, plants, stairs, parked cars) is an object a person must not pass through.
STRUCTURE = ("wall", "ceiling", "roof", "door", "window", "glass", "blind", "curtain", "painting", "picture", "panel",
             "header", "sill", "pier", "jamb", "mullion", "beam", "column", "pillar", "lintel", "ledge", "trim")
CONTACT = 0.03  # deeper than this inside a shape counts; touching, sitting on or leaning on it does not


def _kind(obj) -> str:
    """By the shape's category (its collection env_<category>), else by its name (wall_shelf: category shelf, an object)."""
    collection = obj.users_collection[0].name.lower() if obj.users_collection else ""
    category = collection[4:] if collection.startswith("env_") and collection != "env_agent" else ""
    return "structure" if any(word in (category or obj.name.lower()) for word in STRUCTURE) else "object"


def _planes(obj):
    """The shape's face planes in world space (unit normal n, offset d: n.p = d on the face, n points out)."""
    import numpy as np

    matrix = np.array(obj.matrix_world)
    normal_matrix = np.linalg.inv(matrix[:3, :3]).T
    mesh = obj.data
    verts = np.array([v.co for v in mesh.vertices]) @ matrix[:3, :3].T + matrix[:3, 3]
    normals, offsets = [], []
    for poly in mesh.polygons:
        n = normal_matrix @ np.array(poly.normal)
        length = np.linalg.norm(n)
        if length < 1e-9:
            continue
        n = n / length
        normals.append(n)
        offsets.append(float(n @ verts[poly.vertices[0]]))
    return np.array(normals), np.array(offsets), verts.min(axis=0), verts.max(axis=0)


def _depth_inside(points, planes):
    """Per point: how deep inside the (convex) shape it is, in metres (<= 0 outside). The helpers' shapes (box,
    cylinder, wedge, ellipsoid) are convex, so a point is inside when it is behind every face plane, and its depth is
    the distance to the nearest face."""
    import numpy as np

    normals, offsets, low, high = planes
    depth = np.full(len(points), -1.0)
    near = ((points > low - 0.01) & (points < high + 0.01)).all(axis=1)
    if near.any() and len(normals):
        depth[near] = (offsets[None, :] - points[near] @ normals.T).min(axis=1)
    return depth


def people_report(step: int = 3) -> list[dict]:
    """For every doll, every shape it passes through more than CONTACT deep (video frames, deepest point in metres,
    share of the doll's points inside, "object" or "structure"), and the frames where its feet float above or sink
    below the surface under them (> 0.15 m). Every `step`-th frame it is visible. Exact for the helpers' convex shapes."""
    import numpy as np

    scene = bpy.context.scene
    shapes = _shapes()
    planes = {obj.name: _planes(obj) for obj in shapes}
    kinds = {obj.name: _kind(obj) for obj in shapes}
    support_shapes = _shapes(with_floor=True)
    report = []
    for rig in _rigs():
        hits, gaps, distances = {}, [], []
        for frame in range(scene.frame_start, scene.frame_end + 1, step):
            scene.frame_set(frame)
            if max(rig.scale) < 1e-3:
                continue
            distances.append(float((rig.matrix_world.translation - scene.camera.matrix_world.translation).length))
            points = _doll_points(rig, every=2)
            if not len(points):
                continue
            for name, plane in planes.items():
                depth = _depth_inside(points, plane)
                deep = depth > CONTACT
                if deep.sum() >= 3:
                    hits.setdefault(name, []).append((frame - 1, float(depth.max()), float(deep.mean())))
            feet = points[points[:, 2] <= np.percentile(points[:, 2], 3)].mean(axis=0)
            under = _support(feet[0], feet[1], feet[2], support_shapes)
            if under is not None and abs(feet[2] - under) > 0.15:
                gaps.append((frame - 1, round(float(feet[2] - under), 2)))
        import json

        report.append({"doll": rig.name, "height": round(_height(rig), 2), "lambda": round(_lambda(rig), 2),
                       "distance": round(float(np.median(distances)), 1) if distances else None,
                       "dropped": json.loads(rig.get("drops", "[]")), "feet_off": gaps,
                       "through": {name: {"kind": kinds[name], "frames": [f for f, _, _ in v],
                                          "depth": round(max(d for _, d, _ in v), 2), "worst": round(max(s for _, _, s in v), 2)}
                                   for name, v in hits.items()}})
    return report


def _resolve(name: str):
    rig = bpy.data.objects.get(name) or next((r for r in _rigs() if r.name.startswith(name) or r.name.endswith(name)), None)
    if rig is None:
        raise KeyError(f"no doll {name!r}; dolls: {[r.name for r in _rigs()]}")
    return rig


# ---- set_person / drop_person: the agent's two judgements about a person ------------------------------------------
# The picture fixes each doll's pose, motion and place in the frame, and the ratio of its height to its distance; one
# number is left per person: lambda, scaling the doll about the camera centre (lambda 1.2: 20 % farther and 20 % taller),
# which keeps the picture exactly as the video's camera saw it. One lambda for the whole shot (a person does not change
# height). set_person sets it from where the person stands or how tall they are; the two check each other: a lambda
# from "stands on that shape" that gives an implausible height means the shape (or the track) is wrong, not the doll.
# drop_person removes a track (or part of it) the video shows is not a person.
LAMBDA_RANGE = (0.5, 2.0)  # relative to data preparation's placement
HEIGHT_RANGE = (0.8, 2.2)  # a person's standing height, metres: outside it set_person refuses
ADULT = (1.45, 2.0)  # outside it the report asks to check (a child, or the shape it stands on)


def _rest_height(rig) -> float:
    """Height of the doll mesh standing at rest, at rig scale 1 (rig space, metres)."""
    import numpy as np

    heights = []
    for part in [p for p in rig.children_recursive if p.type == "MESH"]:
        # static: matrix_local goes through the parent's current world matrix, which is degenerate while hidden (scale 0)
        local = np.array(part.matrix_parent_inverse @ part.matrix_basis)
        z = np.array([v.co for v in part.data.vertices]) @ local[2, :3] + local[2, 3]
        heights += [z.min(), z.max()]
    return float(max(heights) - min(heights)) if heights else 1.75


def _scale_keys(rig) -> list:
    return [key for curve in rig.animation_data.action.fcurves if curve.data_path == "scale" for key in curve.keyframe_points]


def _visible_scale(rig) -> float:
    return max((key.co[1] for key in _scale_keys(rig)), default=0.0)


def _height(rig) -> float:
    """The doll's standing height now (its scale while visible times its rest height)."""
    return _rest_height(rig) * _visible_scale(rig)


def _lambda(rig) -> float:
    """lambda now, relative to data preparation's placement (rig["size"])."""
    return _visible_scale(rig) / (float(rig.get("size", 1.0)) or 1.0)


def _scale_about_camera(rig, factor: float) -> None:
    """Scale the doll about each frame's camera centre by `factor` (location keys moved, scale keys multiplied): the
    video's camera sees exactly the same doll."""
    scene = bpy.context.scene
    curves = [c for c in rig.animation_data.action.fcurves if c.data_path == "location"]
    frames = sorted({int(round(k.co[0])) for c in curves for k in c.keyframe_points})
    moved = {}
    for frame in frames:  # read every key first, then write
        scene.frame_set(frame)
        camera = scene.camera.matrix_world.translation.copy()
        moved[frame] = camera + (rig.location.copy() - camera) * factor
    for frame, location in moved.items():
        rig.location = location
        rig.keyframe_insert("location", frame=frame)
    for key in _scale_keys(rig):
        key.co[1] *= factor
        key.handle_left[1] *= factor
        key.handle_right[1] *= factor


def _surface_under(obj, x: float, y: float, z_from: float) -> float | None:
    """Height of `obj`'s surface straight below (x, y), casting down from z_from."""
    inverse = obj.matrix_world.inverted()
    origin = inverse @ Vector((x, y, z_from))
    direction = (inverse.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    hit, location, _, _ = obj.ray_cast(origin, direction)
    return float((obj.matrix_world @ location).z) if hit else None


def _feet(rig):
    import numpy as np

    points = _doll_points(rig, every=2)
    if not len(points):
        return None
    return points[points[:, 2] <= np.percentile(points[:, 2], 3)].mean(axis=0)


def _height_hint(height: float) -> str:
    if not HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1]:
        return "  <-- not a plausible height for a person: the shape it stands on, or the track, is wrong"
    if not ADULT[0] <= height <= ADULT[1]:
        return "  <-- unusual for an adult: a child (the video shows), else check the shape it stands on"
    return ""


def _visible_frames(rig, frames: tuple[int, int] | None) -> list[int]:
    scene = bpy.context.scene
    out = []
    for frame in _sample_frames(rig):
        if frames is not None and not frames[0] + 1 <= frame <= frames[1] + 1:
            continue
        scene.frame_set(frame)
        if rig.scale[0] > 1e-3:
            out.append(frame)
    return out


def set_person(name: str, stand_on: str | None = None, height: float | None = None, scale: float | None = None,
               frames: tuple[int, int] | None = None) -> str:
    """Set a doll's one lambda (distance and height together, the picture unchanged) from one judgement:

    stand_on="landing_upper"  the person stands on that shape (in `frames`, video frames, default all it is seen):
                              the soles' height is linear in lambda (they move along their own camera rays), so lambda
                              is the least-squares fit of the soles to the shape's top over those frames; rays nearly
                              level with the camera say little and weigh little (all level: refused, with the gap)
    height=1.30               the person is this tall (standing height, metres: a child the video shows)
    scale=1.0                 lambda itself, relative to data preparation's placement (1 = as prepared)
    One lambda for the whole shot. Refused (nothing changes) outside LAMBDA_RANGE or HEIGHT_RANGE: then the shape, or
    the track, is wrong rather than the doll. Returns lambda, the height and distance it gives, and for stand_on the
    gap left between soles and the shape's top; a height unusual for an adult is pointed out.
    """
    import numpy as np

    if sum(v is not None for v in (stand_on, height, scale)) != 1:
        raise ValueError("set_person: give exactly one of stand_on, height, scale")
    rig = _resolve(name)
    if rig.get("dropped") == "all":
        return f"{rig.name}: dropped (not a person); nothing changed"
    now, tall = _lambda(rig), _height(rig)
    if tall <= 0:
        return f"{rig.name}: not visible; nothing changed"
    if scale is not None:
        factor = float(scale) / now
    elif height is not None:
        factor = float(height) / tall
    else:
        obj = bpy.data.objects.get(stand_on)
        if obj is None or obj.type != "MESH":
            raise KeyError(f"set_person: no shape {stand_on!r}")
        top = float(max((obj.matrix_world @ Vector(c)).z for c in obj.bound_box)) + 1.0
        samples = []
        for frame in _visible_frames(rig, frames)[::2]:
            camera = np.array(_camera_at(frame))
            foot = _feet(rig)
            if foot is not None:
                samples.append((frame, camera, foot))
        if not samples:
            return f"{rig.name}: not visible in these frames; nothing changed"
        steep = float(np.median([abs(f[2] - c[2]) / np.linalg.norm(f - c) for _, c, f in samples]))
        factor, gap = 1.0, None
        for _ in range(4):  # the shape's top under the moved soles, then the least-squares lambda, a few times
            a, b, rest = [], [], []
            for frame, camera, foot in samples:
                moved = camera + factor * (foot - camera)
                under = _surface_under(obj, moved[0], moved[1], top)
                if under is not None:
                    a.append(foot[2] - camera[2])
                    b.append(under - camera[2])
                    rest.append(moved[2] - under)
            if not a:
                return (f"{rig.name}: its soles are never over {stand_on} in these frames; nothing changed (is the shape "
                        "where the video shows the person?)")
            gap = float(np.median(rest))
            if steep < 0.05:
                break
            factor = float(np.dot(a, b) / np.dot(a, a))
        if steep < 0.05:
            return (f"{rig.name}: the camera sees its soles almost level, so lambda barely changes their height (now "
                    f"{gap:+.2f} m from the top of {stand_on}); nothing changed: if that gap is wrong, the shape's height "
                    "is more likely wrong than the doll")
    target, new_height = now * factor, tall * factor
    if not LAMBDA_RANGE[0] <= target <= LAMBDA_RANGE[1] or not HEIGHT_RANGE[0] <= new_height <= HEIGHT_RANGE[1]:
        return (f"{rig.name}: refused, lambda {target:.2f} would make it {new_height:.2f} m tall; nothing changed: "
                f"{'the shape it would stand on, or the track, is more likely wrong' if stand_on else 'check the judgement'}")
    _scale_about_camera(rig, factor)
    scene = bpy.context.scene
    seen = _visible_frames(rig, None)
    distances = []
    for frame in seen[:: max(1, len(seen) // 12)]:
        scene.frame_set(frame)
        distances.append(float((rig.matrix_world.translation - scene.camera.matrix_world.translation).length))
    line = (f"{rig.name}: lambda {target:.2f}; height {new_height:.2f} m; distance {np.median(distances):.1f} m"
            if distances else f"{rig.name}: lambda {target:.2f}; height {new_height:.2f} m")
    if stand_on is not None:
        gaps = []
        shown = _visible_frames(rig, frames)
        for frame in shown[:: max(1, len(shown) // 12)]:
            scene.frame_set(frame)
            foot = _feet(rig)
            under = None if foot is None else _surface_under(bpy.data.objects[stand_on], foot[0], foot[1], foot[2] + 1.0)
            if under is not None:
                gaps.append(foot[2] - under)
        if gaps:
            line += f"; soles {np.median(gaps):+.2f} m from the top of {stand_on}"
    return line + _height_hint(new_height)


def drop_person(name: str, why: str, frames: tuple[int, int] | None = None) -> str:
    """The video shows this track is not a person (a statue, a reflection, a post the tracker took for a head), or not
    this person over `frames` (video frames; the tracker jumped to something else): hide the doll there, for the whole
    shot by default. Name it in notes.md with the reason (finish.py checks). Undo with undrop_person."""
    import json

    rig = _resolve(name)
    record = json.loads(rig.get("drops", "[]"))
    scene = bpy.context.scene
    if frames is None:
        keys = [(k, k.co[1], k.handle_left[1], k.handle_right[1]) for k in _scale_keys(rig)]
        rig["undo_scales"] = json.dumps([[float(v) for v in item[1:]] for item in keys])
        for key, *_ in keys:
            key.co[1] = key.handle_left[1] = key.handle_right[1] = 0.0
        rig["dropped"] = "all"
        record.append([None, None, why])
    else:
        first, last = frames[0] + 1, frames[1] + 1
        scene.frame_set(last + 1)
        after = float(rig.scale[0])
        rig.scale = (0.0, 0.0, 0.0)
        rig.keyframe_insert("scale", frame=first)
        rig.scale = (after, after, after)
        rig.keyframe_insert("scale", frame=last + 1)
        for key in _scale_keys(rig):
            key.interpolation = "CONSTANT"
        record.append([frames[0], frames[1], why])
    rig["drops"] = json.dumps(record)
    return f"{rig.name}: dropped {'for the whole shot' if frames is None else f'over video frames {frames[0]}..{frames[1]}'} ({why})"


def undrop_person(name: str) -> str:
    """Undo drop_person for the whole shot."""
    import json

    rig = _resolve(name)
    if rig.get("dropped") != "all":
        return f"{rig.name}: not dropped for the whole shot; nothing changed"
    for key, values in zip(_scale_keys(rig), json.loads(rig.get("undo_scales", "[]"))):
        key.co[1], key.handle_left[1], key.handle_right[1] = values
    del rig["dropped"]
    rig["drops"] = json.dumps([r for r in json.loads(rig.get("drops", "[]")) if r[0] is not None])
    return f"{rig.name}: back in the shot"


__all__ += ["people_report", "set_person", "drop_person", "undrop_person"]

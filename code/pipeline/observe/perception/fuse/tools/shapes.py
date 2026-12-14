"""Shapes of the white model (pplagent_v2): primitives, ray casting, templates.

Primitives (scene.json "primitives", z up, metres; size = full extents in the
shape's own frame, turned about z by yaw):
- box       center, size, [yaw]
- cylinder  center, radius, height (vertical)
- wedge     center, size, [yaw]: a ramp; full height at local -y, sloping to
            nothing at +y (half a gable roof, a slope, a stair run's side)
- ellipsoid center, size, [yaw]: tree crowns, bushes, lamps, balls
- group     center, parts (boxes relative to the center; v4's furniture)

A primitive may carry "assembly": the name of the element it belongs to
(templates); Blender parents an assembly's parts under one empty.

Templates (template()): an element from its 3D box (center, size, yaw; size x
= width, y = depth, z = height, bottom at center z - height / 2) → named
primitives: table, cabinet, door, window, tree, roof, car. Doors and windows
also cut their opening out of the wall they sit in (cut_opening()).
"""

from __future__ import annotations

import math

import numpy as np

KINDS = ("box", "cylinder", "wedge", "ellipsoid", "group")
TEMPLATES = ("table", "cabinet", "door", "window", "tree", "roof", "car")


# ---------------------------------------------------------------- frames


def _turn(yaw: float) -> np.ndarray:
    return np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])


def _local(points: np.ndarray, center, yaw: float) -> np.ndarray:
    """World points (..., 3) into the shape's frame."""
    rel = points - np.asarray(center, dtype=float)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1], rel[..., 2]], axis=-1)


def _local_dir(dirs: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * dirs[..., 0] + s * dirs[..., 1], -s * dirs[..., 0] + c * dirs[..., 1], dirs[..., 2]], axis=-1)


def _world(local, center, yaw: float) -> list[float]:
    xy = _turn(yaw) @ np.asarray(local[:2], dtype=float)
    return [float(xy[0] + center[0]), float(xy[1] + center[1]), float(local[2] + center[2])]


# ---------------------------------------------------------------- ray casting


def _convex(o: np.ndarray, d: np.ndarray, planes: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """First hit t of rays (o + t d, o one point) with the convex body {p: n.p <= c}; inf where missed."""
    near = np.zeros(len(d))
    far = np.full(len(d), np.inf)
    for n, c in planes:
        denom = d @ n
        dist = c - o @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            t = dist / denom
        entering = denom < 0
        leaving = denom > 0
        near = np.where(entering, np.maximum(near, t), near)
        far = np.where(leaving, np.minimum(far, t), far)
        # Parallel and outside: never inside.
        far = np.where((denom == 0) & (dist < 0), -np.inf, far)
    hit = (far >= near) & (near > 0.05)
    return np.where(hit, near, np.inf)


def _box_planes(half) -> list:
    hx, hy, hz = half
    return [(np.array([1.0, 0, 0]), hx), (np.array([-1.0, 0, 0]), hx), (np.array([0, 1.0, 0]), hy),
            (np.array([0, -1.0, 0]), hy), (np.array([0, 0, 1.0]), hz), (np.array([0, 0, -1.0]), hz)]


def intersect(primitive: dict, origin: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """First hit distance along unit rays from one origin; inf where missed. Groups: nearest part."""
    kind = primitive["kind"]
    if kind == "group":
        best = np.full(len(dirs), np.inf)
        for part in primitive["parts"]:
            sub = {"kind": part.get("kind", "box"), **part, "center": list(np.add(primitive["center"], part["center"]))}
            best = np.minimum(best, intersect(sub, origin, dirs))
        return best
    yaw = float(primitive.get("yaw", 0.0))
    o = _local(origin[None], primitive["center"], yaw)[0]
    d = _local_dir(dirs, yaw)
    if kind == "box":
        return _convex(o, d, _box_planes(np.divide(primitive["size"], 2)))
    if kind == "wedge":
        hx, hy, hz = np.divide(primitive["size"], 2)
        planes = _box_planes((hx, hy, hz))
        # The slope through (y=-hy, z=+hz) and (y=+hy, z=-hz): hz y + hy z <= 0.
        norm = math.hypot(hz, hy)
        planes.append((np.array([0.0, hz / norm, hy / norm]), 0.0))
        return _convex(o, d, planes)
    if kind == "cylinder":
        radius, half = float(primitive["radius"]), float(primitive["height"]) / 2
        a = d[:, 0] ** 2 + d[:, 1] ** 2
        b = 2 * (o[0] * d[:, 0] + o[1] * d[:, 1])
        c = o[0] ** 2 + o[1] ** 2 - radius ** 2
        disc = b * b - 4 * a * c
        with np.errstate(invalid="ignore", divide="ignore"):
            root = np.sqrt(np.maximum(disc, 0))
            t0, t1 = (-b - root) / (2 * a), (-b + root) / (2 * a)
            # Vertical rays: inside the circle for all t.
            t0 = np.where(a < 1e-12, np.where(c <= 0, -np.inf, np.inf), t0)
            t1 = np.where(a < 1e-12, np.where(c <= 0, np.inf, -np.inf), t1)
            z0, z1 = (-half - o[2]) / d[:, 2], (half - o[2]) / d[:, 2]
        zn, zf = np.minimum(z0, z1), np.maximum(z0, z1)
        zn = np.where(np.abs(d[:, 2]) < 1e-12, np.where(abs(o[2]) <= half, -np.inf, np.inf), zn)
        zf = np.where(np.abs(d[:, 2]) < 1e-12, np.where(abs(o[2]) <= half, np.inf, -np.inf), zf)
        near, far = np.maximum(t0, zn), np.minimum(t1, zf)
        hit = (disc >= 0) & (far >= near) & (near > 0.05)
        return np.where(hit, near, np.inf)
    if kind == "ellipsoid":
        half = np.maximum(np.divide(primitive["size"], 2), 1e-3)
        os_, ds = o / half, d / half
        a = (ds * ds).sum(axis=1)
        b = 2 * (ds @ os_)
        c = os_ @ os_ - 1
        disc = b * b - 4 * a * c
        with np.errstate(invalid="ignore"):
            t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        return np.where((disc >= 0) & (t > 0.05), t, np.inf)
    return np.full(len(dirs), np.inf)


def as_boxes(primitive: dict) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """(center, half size, yaw) boxes standing in for a primitive where only boxes are understood
    (v4's caster and scene_eval): a wedge as three steps, an ellipsoid as its inner box."""
    kind = primitive["kind"]
    yaw = float(primitive.get("yaw", 0.0))
    if kind == "wedge":
        sx, sy, sz = primitive["size"]
        out = []
        for step in range(3):
            # Step k spans y in [-sy/2 + k sy/3, -sy/2 + (k+1) sy/3], height at its middle.
            y_mid = -sy / 2 + (step + 0.5) * sy / 3
            height = sz * (1 - (step + 0.5) / 3)
            local = [0.0, y_mid, -sz / 2 + height / 2]
            out.append((np.array(_world(local, primitive["center"], yaw)), np.array([sx / 2, sy / 6, height / 2]), yaw))
        return out
    if kind == "ellipsoid":
        return [(np.array(primitive["center"], dtype=float), np.array(primitive["size"], dtype=float) / 2 * 0.7, yaw)]
    return []


# ---------------------------------------------------------------- templates


def _part(assembly: str, name: str, kind: str, center_local, size, box: dict, category: str, **extra) -> dict:
    yaw = float(box.get("yaw", 0.0))
    item = {"kind": kind, "name": f"{assembly}_{name}", "assembly": assembly, "category": category, "label": category,
            "fit": "template", "center": _world(center_local, box["center"], yaw)}
    if kind == "cylinder":
        item["radius"], item["height"] = float(size[0]), float(size[1])
    else:
        item["size"] = [float(v) for v in size]
        if yaw:
            item["yaw"] = yaw
    item.update(extra)
    return item


def template(kind: str, name: str, box: dict, params: dict | None = None) -> list[dict]:
    """An element's primitives from its 3D box {center, size, yaw}. Local frame: x width, y depth, z up,
    origin at the box center."""
    params = params or {}
    w, d, h = (float(v) for v in box["size"])
    bottom = -h / 2
    parts: list[dict] = []
    if kind == "table":
        top = float(params.get("top", 0.04))
        leg = float(params.get("leg", min(0.06, w / 8, d / 8)))
        parts.append(_part(name, "top", "box", [0, 0, h / 2 - top / 2], [w, d, top], box, "table"))
        for sx in (-1, 1):
            for sy in (-1, 1):
                parts.append(_part(name, f"leg_{'l' if sx < 0 else 'r'}{'f' if sy < 0 else 'b'}", "box",
                                   [sx * (w / 2 - leg), sy * (d / 2 - leg), bottom + (h - top) / 2], [leg, leg, h - top], box, "table"))
    elif kind == "cabinet":
        # Console, sideboard, counter, shelf unit: a body under a top that overhangs a little.
        top = float(params.get("top", 0.04))
        plinth = float(params.get("plinth", 0.08))
        parts.append(_part(name, "top", "box", [0, 0, h / 2 - top / 2], [w, d, top], box, "cabinet"))
        parts.append(_part(name, "body", "box", [0, 0.01, bottom + plinth + (h - top - plinth) / 2], [w - 0.04, d - 0.04, h - top - plinth], box, "cabinet"))
        parts.append(_part(name, "plinth", "box", [0, 0.02, bottom + plinth / 2], [w - 0.08, d - 0.08, plinth], box, "cabinet"))
    elif kind == "door":
        # Frame (two jambs and a head) and the leaf, open by `open` degrees about the left jamb.
        jamb = float(params.get("jamb", 0.06))
        leaf_t = 0.04
        open_deg = float(params.get("open", 0.0))
        for side, x in (("jamb_l", -w / 2 + jamb / 2), ("jamb_r", w / 2 - jamb / 2)):
            parts.append(_part(name, side, "box", [x, 0, 0], [jamb, max(d, 0.1), h], box, "door"))
        parts.append(_part(name, "head", "box", [0, 0, h / 2 - jamb / 2], [w, max(d, 0.1), jamb], box, "door"))
        leaf_w, leaf_h = w - 2 * jamb, h - jamb
        angle = math.radians(open_deg)
        hinge = np.array([-w / 2 + jamb, 0.0])
        mid = hinge + leaf_w / 2 * np.array([math.cos(angle), math.sin(angle)])
        leaf_box = {**box, "yaw": float(box.get("yaw", 0.0)) + angle}
        center = _world([mid[0], mid[1], bottom + leaf_h / 2], box["center"], float(box.get("yaw", 0.0)))
        parts.append({"kind": "box", "name": f"{name}_leaf", "assembly": name, "category": "door", "label": "door", "fit": "template",
                      "center": center, "size": [leaf_w, leaf_t, leaf_h], **({"yaw": leaf_box["yaw"]} if leaf_box["yaw"] else {})})
    elif kind == "window":
        # Frame bars, a sill; glass only when the video cannot see through it (params glass: true).
        bar = float(params.get("bar", 0.05))
        sill_d = float(params.get("sill_depth", 0.12))
        depth = max(d, 0.08)
        for side, x in (("frame_l", -w / 2 + bar / 2), ("frame_r", w / 2 - bar / 2)):
            parts.append(_part(name, side, "box", [x, 0, 0], [bar, depth, h], box, "window"))
        parts.append(_part(name, "frame_t", "box", [0, 0, h / 2 - bar / 2], [w, depth, bar], box, "window"))
        parts.append(_part(name, "frame_b", "box", [0, 0, bottom + bar / 2], [w, depth, bar], box, "window"))
        parts.append(_part(name, "sill", "box", [0, -(depth / 2 + sill_d / 2) + 0.02, bottom - 0.02], [w + 0.1, sill_d, 0.04], box, "window"))
        if params.get("glass"):
            parts.append(_part(name, "glass", "box", [0, 0, 0], [w - 2 * bar, 0.02, h - 2 * bar], box, "window"))
    elif kind == "tree":
        # A crown no wider than the tree is tall, round in plan; a trunk sized to the tree, up into the crown.
        crown = float(params.get("crown", 0.6))  # share of the height that is crown
        width = min(max(w, d), h * 1.1)
        trunk_r = float(np.clip(h * 0.025, 0.08, 0.4))
        crown_h = h * crown
        trunk_h = h - crown_h * 0.6
        parts.append(_part(name, "trunk", "cylinder", [0, 0, bottom + trunk_h / 2], [trunk_r, trunk_h], box, "tree"))
        parts.append(_part(name, "crown", "ellipsoid", [0, 0, h / 2 - crown_h / 2], [width, width, crown_h], box, "tree"))
    elif kind == "roof":
        # Gable along x: two wedges back to back, ridge at the box top; eaves at bottom of the box.
        half_d = d / 2
        parts.append(_part(name, "front", "wedge", [0, -half_d / 2, 0], [w, half_d, h], {**box, "yaw": float(box.get("yaw", 0.0)) + math.pi}, "roof"))
        parts[-1]["center"] = _world([0, -half_d / 2, 0], box["center"], float(box.get("yaw", 0.0)))
        parts.append(_part(name, "back", "wedge", [0, half_d / 2, 0], [w, half_d, h], box, "roof"))
    elif kind == "car":
        # Along x: a body up to the belt line and a cabin set back a little (a parked car; vehicles).
        belt = h * 0.55
        parts.append(_part(name, "body", "box", [0, 0, bottom + belt / 2], [w, d, belt], box, "car"))
        parts.append(_part(name, "cabin", "box", [-0.05 * w, 0, bottom + belt + (h - belt) / 2], [w * 0.55, d * 0.9, h - belt], box, "car"))
    else:
        raise ValueError(f"unknown template {kind}; one of {TEMPLATES}")
    return parts


def cut_opening(primitives: list[dict], box: dict, sill: float | None = None) -> tuple[list[dict], list[str]]:
    """Cut a door or window opening (its box: center, size w x d x h, yaw) out of the wall boxes it sits in.

    A wall box whose plane is within 0.3 m of the opening's and whose yaw matches (or is a quarter turn off,
    for walls stored along y) is split into the pieces around the opening. Returns the new list and the walls cut.
    """
    w, _, h = box["size"]
    yaw = float(box.get("yaw", 0.0))
    out, cut = [], []
    for item in primitives:
        is_wall = item["kind"] == "box" and ("wall" in item["name"] or item.get("category") in ("wall", "building"))
        if not is_wall:
            out.append(item)
            continue
        size = np.array(item["size"], dtype=float)
        item_yaw = float(item.get("yaw", 0.0))
        # Express the wall in the opening's frame: along = x, thin = y.
        local_c = _local(np.array(item["center"])[None], box["center"], yaw)[0]
        rel = (item_yaw - yaw) % math.pi
        if min(rel, math.pi - rel) < 0.05:
            along, thick = size[0], size[1]
        elif abs(rel - math.pi / 2) < 0.05:
            along, thick = size[1], size[0]
        else:
            out.append(item)
            continue
        if abs(local_c[1]) > 0.3 + thick / 2 or thick > 0.6:
            out.append(item)
            continue
        a0, a1 = local_c[0] - along / 2, local_c[0] + along / 2
        z0, z1 = local_c[2] - size[2] / 2, local_c[2] + size[2] / 2
        o0, o1, oz0, oz1 = -w / 2, w / 2, -h / 2, h / 2
        if a1 <= o0 or a0 >= o1 or z1 <= oz0 or z0 >= oz1:
            out.append(item)
            continue
        cut.append(item["name"])
        pieces = [("l", a0, min(o0, a1), z0, z1), ("r", max(o1, a0), a1, z0, z1),
                  ("b", max(o0, a0), min(o1, a1), z0, min(oz0, z1)), ("t", max(o0, a0), min(o1, a1), max(oz1, z0), z1)]
        for tag, x0, x1, q0, q1 in pieces:
            if x1 - x0 < 0.02 or q1 - q0 < 0.02:
                continue
            center = _world([(x0 + x1) / 2, local_c[1], (q0 + q1) / 2], box["center"], yaw)
            piece = {**item, "name": f"{item['name']}{tag}", "center": center, "size": [float(x1 - x0), float(thick), float(q1 - q0)]}
            if yaw:
                piece["yaw"] = yaw
            else:
                piece.pop("yaw", None)
            out.append(piece)
    return out, cut

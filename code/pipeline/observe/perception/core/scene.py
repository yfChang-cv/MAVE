"""Static scene of one shot as whole boxes and cylinders, checked against the views.

Propose, then verify by rendering:

1. Mask2Former labels the keyframes; DA3 lifts each segment into the world
   (z up, floor at z = 0, walls on the x and y axes). Segments of one object
   seen from several views are merged.
2. Every object gets a few candidate shapes: a whole block stood on the
   floor, its parts (seat and back, top and legs), or just what was seen.
   Walls and building fronts become slabs across their whole extent, the
   ceiling one slab; solid that no object explains keeps coarse blocks.
3. Each candidate is ray cast into every keyframe and compared with what the
   camera saw there (DA3 depth, people included):
   - where the candidate's surface matches the observed depth, it is supported;
   - where the camera saw something farther away *through* it, it is wrong:
     that space is empty. Seeing a person through it weighs triple, since a
     person the source shows must stay in view.
   An object keeps its best-scoring candidate, or goes when every one is
   mostly wrong. Walls get holes where views saw through them (doors,
   windows, people in front), instead of going.
4. Nothing may stand inside a person's body, except a seat under someone
   sitting.

One test replaces v2's separate rules for doorways, see-through openings,
people behind walls, objects over faces and furniture through bodies.
"""

from __future__ import annotations

import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
from scene_objects import (  # noqa: E402  (label tables and helpers, read-only reuse from v2)
    BUILDING, CEILING, CYLINDER, FLOATING, GROUNDED, IGNORE, TREE, WALL, cluster_segments, erode, furniture_parts,
    next_index, rectangles, unproject_pixels,
)

# Labels of the ground itself (the floor plane and its levels).
FLOOR_LABELS = {"floor", "road", "sidewalk", "grass", "earth", "field", "sand", "path", "rug", "runway", "dirt track", "land"}
# Parked cars belong to the scene in v3 (people are tracked, vehicles are not).
VEHICLES = {"car": ("vehicle", 1.7), "truck": ("vehicle", 2.2), "bus": ("vehicle", 2.5), "van": ("vehicle", 1.9)}
GROUND = {**GROUNDED, **VEHICLES}
SKIP = IGNORE - set(VEHICLES)
# Rays per keyframe: every RAY_STEP-th pixel each way.
RAY_STEP = 2
# A candidate goes when this share of its weighted pixels sees through it.
MAX_WRONG = 0.25
# Cells of a wall seen through by at least this weight open up.
OPEN_WEIGHT = 3.0
# A shape in front of more person rays than this hides someone the source shows.
MAX_HIDDEN = 4
# Kinds the camera sees through by nature (leaves, railings, fences): they may be
# seen through this much before they go, as long as they hide nobody.
POROUS = {"tree": 0.5, "plant": 0.5, "fence": 0.5, "railing": 0.5}
# Wall points facing an axis within about 10 degrees belong to the axis pass;
# the rest are left for walls at an angle.
AXIS_FACING = 0.985
# Most platforms the ground keeps (the largest).
MAX_PLATFORMS = 40


def group_of(label: str) -> str | None:
    if label in SKIP:
        return None
    if label in WALL:
        return "wall"
    if label in BUILDING:
        return "building"
    if label in CEILING:
        return "ceiling"
    if label in CYLINDER:
        return "cylinder"
    if label in TREE:
        return "tree"
    if label in GROUND:
        return GROUND[label][0]
    if label in FLOATING:
        return label
    return "misc"


# ---------------------------------------------------------------- shapes


def oriented_boxes(primitive: dict) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Boxes of a primitive as (center, half size, yaw about z); walls may turn, other boxes do not."""
    if primitive["kind"] == "group":
        base = np.array(primitive["center"], dtype=float)
        return [(base + np.array(part["center"], dtype=float), np.array(part["size"], dtype=float) / 2, 0.0)
                for part in primitive["parts"]]
    if primitive["kind"] == "box":
        return [(np.array(primitive["center"], dtype=float), np.array(primitive["size"], dtype=float) / 2,
                 float(primitive.get("yaw", 0.0)))]
    return []


def contains(primitive: dict, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Which points lie inside the primitive's boxes (turned ones too), `margin` in from the faces."""
    inside = np.zeros(len(points), dtype=bool)
    for center, half, yaw in oriented_boxes(primitive):
        c, s_ = math.cos(yaw), math.sin(yaw)
        rel = points - center
        local = np.stack([c * rel[:, 0] + s_ * rel[:, 1], -s_ * rel[:, 0] + c * rel[:, 1], rel[:, 2]], axis=1)
        inside |= np.all(np.abs(local) < half - margin, axis=1)
    return inside


def shape_parts(primitive: dict) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, float, float, float]]]:
    """World boxes (low, high) and vertical cylinders (center xy, radius, z0, z1) of a primitive.

    A turned box (a wall at an angle) comes back as the box around it: right
    for bounds and overlaps, loose for anything exact (use contains / the Caster).
    """
    if primitive["kind"] == "box" and primitive.get("yaw"):
        center, half, yaw = oriented_boxes(primitive)[0]
        c, s_ = abs(math.cos(yaw)), abs(math.sin(yaw))
        extent = np.array([c * half[0] + s_ * half[1], s_ * half[0] + c * half[1], half[2]])
        return [(center - extent, center + extent)], []
    if primitive["kind"] == "group":
        base = np.array(primitive["center"], dtype=float)
        boxes = []
        for part in primitive["parts"]:
            center = base + np.array(part["center"], dtype=float)
            half = np.array(part["size"], dtype=float) / 2
            boxes.append((center - half, center + half))
        return boxes, []
    center = np.array(primitive["center"], dtype=float)
    if primitive["kind"] == "cylinder":
        half = primitive["height"] / 2
        return [], [(center[:2], float(primitive["radius"]), center[2] - half, center[2] + half)]
    half = np.array(primitive["size"], dtype=float) / 2
    return [(center - half, center + half)], []


class Caster:
    """First-hit depth of many candidates in every keyframe, on the GPU.

    Ray directions are K^-1 [u, v, 1] turned into the world, so the hit
    parameter along a ray is the camera z-depth, comparable with DA3 depth.
    """

    def __init__(self, Ks: np.ndarray, cams: np.ndarray, size: tuple[int, int], step: int = RAY_STEP):
        import torch

        self.torch = torch
        height, width = size
        vs, us = np.mgrid[0:height:step, 0:width:step]
        self.pixels = (vs.ravel(), us.ravel())
        self.origins, self.dirs = [], []
        for K, cam in zip(Ks, cams):
            local = np.stack([(us.ravel() - K[0, 2]) / K[0, 0], (vs.ravel() - K[1, 2]) / K[1, 1], np.ones(us.size)], axis=1)
            self.origins.append(torch.tensor(cam[:3, 3], dtype=torch.float32, device="cuda"))
            self.dirs.append(torch.tensor(local @ cam[:3, :3].T, dtype=torch.float32, device="cuda"))

    def depth(self, view: int, primitives: list[dict]):
        """(len(primitives), rays) first-hit depth, inf where missed; 0 when the camera is inside."""
        torch = self.torch
        o, d = self.origins[view], self.dirs[view]
        owners, centers, halves, turns, cyl_owner, cyl = [], [], [], [], [], []
        for index, primitive in enumerate(primitives):
            for center, half, yaw in oriented_boxes(primitive):
                owners.append(index)
                centers.append(center)
                halves.append(half)
                turns.append([math.cos(yaw), math.sin(yaw)])
            for center, radius, z0, z1 in shape_parts(primitive)[1]:
                cyl_owner.append(index)
                cyl.append([center[0], center[1], radius, z0, z1])
        out = torch.full((len(primitives), d.shape[0]), float("inf"), device="cuda")
        if centers:
            # Each box in its own frame: rays turned by -yaw about its center, then a slab test.
            center = torch.tensor(np.array(centers), dtype=torch.float32, device="cuda")[:, None]
            half = torch.tensor(np.array(halves), dtype=torch.float32, device="cuda")[:, None]
            turn = torch.tensor(np.array(turns), dtype=torch.float32, device="cuda")[:, None]
            cos, sin = turn[..., 0], turn[..., 1]
            rel = o - center
            local_o = torch.stack([cos * rel[..., 0] + sin * rel[..., 1], -sin * rel[..., 0] + cos * rel[..., 1], rel[..., 2]], dim=-1)
            local_d = torch.stack([cos * d[:, 0] + sin * d[:, 1], -sin * d[:, 0] + cos * d[:, 1], d[:, 2].expand(cos.shape[0], -1)], dim=-1)
            safe_d = torch.where(local_d.abs() < 1e-9, torch.full_like(local_d, 1e-9), local_d)
            t1 = (-half - local_o) / safe_d
            t2 = (half - local_o) / safe_d
            near = torch.minimum(t1, t2).amax(dim=-1)
            far = torch.maximum(t1, t2).amin(dim=-1)
            hit = (far >= near) & (far > 0.05)
            t = torch.where(hit, near.clamp(min=0.0), torch.full_like(near, float("inf")))
            index = torch.tensor(owners, device="cuda")[:, None].expand_as(t)
            out.scatter_reduce_(0, index, t, reduce="amin")
        if cyl:
            c = torch.tensor(cyl, dtype=torch.float32, device="cuda")[:, None]
            ox, oy = o[0] - c[..., 0], o[1] - c[..., 1]
            a = d[:, 0] ** 2 + d[:, 1] ** 2
            b = 2 * (ox * d[:, 0] + oy * d[:, 1])
            cc = ox ** 2 + oy ** 2 - c[..., 2] ** 2
            disc = b ** 2 - 4 * a * cc
            root = torch.sqrt(disc.clamp(min=0.0))
            t_side = (-b - root) / (2 * a.clamp(min=1e-9))
            z = o[2] + t_side * d[:, 2]
            side = (disc >= 0) & (t_side > 0.05) & (z >= c[..., 3]) & (z <= c[..., 4])
            # Caps: where the ray crosses the cylinder's top or bottom inside the circle.
            best = torch.where(side, t_side, torch.full_like(t_side, float("inf")))
            for k in (3, 4):
                t_cap = (c[..., k] - o[2]) / torch.where(d[:, 2].abs() < 1e-9, torch.full_like(d[:, 2], 1e-9), d[:, 2])
                x = ox + t_cap * d[:, 0]
                y = oy + t_cap * d[:, 1]
                cap = (t_cap > 0.05) & (x ** 2 + y ** 2 <= c[..., 2] ** 2)
                best = torch.minimum(best, torch.where(cap, t_cap, torch.full_like(t_cap, float("inf"))))
            index = torch.tensor(cyl_owner, device="cuda")[:, None].expand_as(best)
            out.scatter_reduce_(0, index, best, reduce="amin")
        return out


def observations(depth: np.ndarray, conf: np.ndarray, people: np.ndarray):
    """Per keyframe, at the ray pixels: observed depth, weight, and who is a person."""
    import torch

    seen = []
    for view in range(len(depth)):
        d = depth[view][::RAY_STEP, ::RAY_STEP]
        c = conf[view][::RAY_STEP, ::RAY_STEP]
        grad_y, grad_x = np.gradient(depth[view])
        # Depth edges belong to neither side; low confidence counts little.
        clean = (np.hypot(grad_x, grad_y) < 0.05 * depth[view])[::RAY_STEP, ::RAY_STEP]
        weight = np.clip(c / max(float(np.percentile(conf[view], 70)), 1e-6), 0.0, 1.0) * clean
        # A pixel in from the outline: mask edges and depth edges disagree a little.
        person = erode(people[view], 1)[::RAY_STEP, ::RAY_STEP]
        weight = np.where(person, 3.0, weight)
        seen.append(tuple(torch.tensor(a.ravel(), dtype=torch.float32, device="cuda") for a in (d, weight, person.astype(np.float32))))
    return seen


def verify(caster: Caster, seen: list, primitives: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per candidate: weighted pixels that support it, pixels that see through
    it, and person rays it stands in front of (SAM 3 masks hold only the
    visible part of a person, so any of those is a real error)."""
    torch = caster.torch
    support = torch.zeros(len(primitives), device="cuda")
    wrong = torch.zeros(len(primitives), device="cuda")
    hides = torch.zeros(len(primitives), device="cuda")
    for start in range(0, len(primitives), 256):
        chunk = primitives[start : start + 256]
        for view, (d, weight, person) in enumerate(seen):
            t = caster.depth(view, chunk)
            tolerance = torch.clamp(0.06 * d, min=0.12)
            hit = torch.isfinite(t)
            through = hit & (d > t + tolerance)
            support[start : start + len(chunk)] += ((hit & ((t - d).abs() < tolerance)) * weight).sum(dim=1)
            wrong[start : start + len(chunk)] += (through * weight).sum(dim=1)
            hides[start : start + len(chunk)] += (through * person).sum(dim=1)
    return support.cpu().numpy(), wrong.cpu().numpy(), hides.cpu().numpy()


def passes(support: float, wrong: float, hides: float, least: float = 20.0, porous: float = MAX_WRONG) -> bool:
    return support + wrong >= least and wrong <= porous * (support + wrong) and hides <= MAX_HIDDEN


def inside_bodies(primitive: dict, bodies: list[tuple[np.ndarray, bool]]) -> bool:
    """Whether the shape stands in someone's body. bodies: (joints N x 3, sitting, share of frames with feet in view) per person."""
    boxes, cylinders = shape_parts(primitive)
    seat = primitive.get("category") in {"chair", "sofa", "bench"}
    for joints, sitting, _ in bodies:
        if seat and sitting:
            continue
        inside = contains(primitive, joints, margin=0.04)
        for center, radius, z0, z1 in cylinders:
            inside |= (np.linalg.norm(joints[:, :2] - center, axis=1) < radius - 0.03) & (joints[:, 2] > z0) & (joints[:, 2] < z1)
        if inside.mean() > 0.05:
            return True
    return False


# ---------------------------------------------------------------- proposals


def wall_planes(points: np.ndarray, cams: np.ndarray, top: float, extrude: float, kind: str, bottom: float = 0.0) -> list[dict]:
    """Upright slabs through wall points, at any angle, one per stretch of wall seen.

    Walls along the room's axes come first (histogram peaks, so a room stays
    square and easy to edit); RANSAC then looks in the points they leave for
    walls that really run at an angle (a corner cut off, a facade along a bent
    street, the side of a house), counting only points whose own facing (from
    their neighbours) agrees with the plane within 20 degrees, so a plane
    through two different walls collects nothing; and it must be at least 8
    degrees off the axes. Along each plane the points split
    where nothing was seen for a while: two stretches of wall, not one slab
    across the gap. Each slab sits behind its surface, away from the cameras.
    """
    rng = np.random.default_rng(0)
    if len(points) > 40000:
        points = points[rng.choice(len(points), 40000, replace=False)]
    camera_xy = cams[:, :2, 3].mean(axis=0)
    thickness = extrude if extrude > 0 else 0.12
    xy = points[:, :2]
    remaining = np.ones(len(points), dtype=bool)
    slabs = []
    # First the walls along the room's axes, by histogram peaks (v3's way, which
    # cannot join two different walls); then, from what they leave, walls at an
    # angle, which must hold far more points: two points of different walls
    # also define a plane, and such a plane runs through the room.
    # Each point's own facing (from its neighbours, seen from above): a plane only
    # counts points that face its way, so a plane cutting across two walls finds none.
    from scipy.spatial import cKDTree

    # On 5 cm cells, not points: many points stack up one wall at the same spot.
    cells, cell_of = np.unique(np.floor(xy / 0.05).astype(int), axis=0, return_inverse=True)
    cell_of = cell_of.ravel()
    centers = (cells + 0.5) * 0.05
    _, neighbours = cKDTree(centers).query(centers, k=min(9, len(centers)))
    spread = centers[neighbours] - centers[neighbours].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", spread, spread)
    facing = np.linalg.eigh(cov)[1][:, :, 0][cell_of]
    planes = []
    for _ in range(8):
        best = None
        for axis in (0, 1):
            # Only points that face this axis: a wall at an angle is left whole for RANSAC.
            coords = points[remaining & (np.abs(facing[:, axis]) > AXIS_FACING), axis]
            if len(coords) < 200:
                continue
            counts, edges = np.histogram(coords, bins=np.arange(coords.min() - 0.05, coords.max() + 0.1, 0.05))
            counts = np.convolve(counts, [1, 2, 1], mode="same")
            peak = int(np.argmax(counts))
            if best is None or counts[peak] > best[0]:
                best = (counts[peak], axis, 0.5 * (edges[peak] + edges[peak + 1]))
        if best is None or best[0] < max(150, 0.04 * len(points)):
            break
        _, axis, position = best
        normal = np.array([1.0, 0.0]) if axis == 0 else np.array([0.0, 1.0])
        inlier = remaining & (np.abs(points[:, axis] - position) < 0.12) & (np.abs(facing[:, axis]) > AXIS_FACING)
        remaining &= ~inlier
        if inlier.sum() >= 150:
            planes.append((normal, float(np.median(points[inlier, axis])), inlier))
    least = max(200, int(0.04 * len(points)))
    for _ in range(6):
        pool = np.flatnonzero(remaining)
        if len(pool) < least:
            break
        best, best_count = None, 0
        for _ in range(300):
            i, j = rng.choice(pool, 2, replace=False)
            along = xy[j] - xy[i]
            length = np.linalg.norm(along)
            if length < 0.3:
                continue
            normal = np.array([-along[1], along[0]]) / length
            count = int(((np.abs((xy[pool] - xy[i]) @ normal) < 0.08) & (np.abs(facing[pool] @ normal) > 0.94)).sum())
            if count > best_count:
                best, best_count = (normal, xy[i]), count
        if best is None or best_count < least:
            break
        normal, origin = best
        inlier = remaining & (np.abs((xy - origin) @ normal) < 0.1) & (np.abs(facing @ normal) > 0.94)
        centered = xy[inlier] - xy[inlier].mean(axis=0)
        normal = np.linalg.svd(centered, full_matrices=False)[2][1]
        angle = math.atan2(normal[1], normal[0])
        snapped = round(angle / (math.pi / 2)) * (math.pi / 2)
        offset = float(np.median(xy[inlier] @ normal))
        inlier = remaining & (np.abs(xy @ normal - offset) < 0.12) & (np.abs(facing @ normal) > 0.94)
        remaining &= ~inlier
        if abs(angle - snapped) < math.radians(8):
            # Nearly square to the room: the axis pass left it as noise.
            continue
        planes.append((normal, offset, inlier))
    for normal, offset, inlier in planes:
        direction = np.array([-normal[1], normal[0]])
        along = xy[inlier] @ direction
        order = np.argsort(along)
        cuts = np.flatnonzero(np.diff(along[order]) > 1.5) + 1
        heights = points[inlier, 2][order]
        for part, z in zip(np.split(along[order], cuts), np.split(heights, cuts)):
            if len(part) < 100:
                continue
            low, high = np.percentile(part, [1, 99])
            if high - low < 0.6:
                continue
            middle = 0.5 * (low + high)
            surface = offset * normal + middle * direction
            # The slab sits behind the surface, away from the cameras.
            away = 1.0 if (surface - camera_xy) @ normal >= 0 else -1.0
            center_xy = surface + away * normal * thickness / 2
            z_top = max(top, float(np.percentile(z, 99)) + 0.2)
            yaw = math.atan2(direction[1], direction[0])
            # Square walls keep a plain box (no turn) for editing.
            size = [float(high - low), thickness, z_top - bottom]
            quarter = round(yaw / (math.pi / 2))
            if abs(yaw - quarter * math.pi / 2) < 1e-6:
                if quarter % 2:
                    size = [size[1], size[0], size[2]]
                yaw = 0.0
            slab = {"kind": "box", "category": kind, "center": [float(center_xy[0]), float(center_xy[1]), (bottom + z_top) / 2],
                    "size": size}
            if yaw:
                slab["yaw"] = float(yaw)
            slabs.append(slab)
    return slabs


def solid_bounds(points: np.ndarray, solid: np.ndarray, low: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Bounds of the fused solid (TSDF) cells next to an object's points: already consistent with free space."""
    from scipy import ndimage

    cells = np.floor((points - low) / voxel).astype(int)
    inside = np.all((cells >= 0) & (cells < solid.shape), axis=1)
    if inside.sum() < 10:
        return None
    near = np.zeros(solid.shape, dtype=bool)
    near[tuple(cells[inside].T)] = True
    near = ndimage.binary_dilation(near, iterations=1) & solid
    found = np.argwhere(near)
    if len(found) < 3:
        return None
    return low + found.min(axis=0) * voxel, low + (found.max(axis=0) + 1) * voxel


def thing_candidates(members: list[dict], camera_xy: np.ndarray, solid: np.ndarray, grid_low: np.ndarray,
                     voxel: float) -> tuple[str, list[dict]]:
    """Candidate shapes for one merged object, most complete first."""
    points = np.concatenate([member["points"] for member in members])
    label = max({m["label"] for m in members}, key=lambda name: sum(len(m["points"]) for m in members if m["label"] == name))
    group = members[0]["group"]
    low, high = np.percentile(points, 4, axis=0), np.percentile(points, 96, axis=0)
    if group == "tree":
        trunk_top = max(1.5, float(np.percentile(points[:, 2], 40)))
        center_xy = 0.5 * (low[:2] + high[:2])
        width = float(max(high[0] - low[0], high[1] - low[1], 1.0))
        canopy = max(0.5, float(high[2]) - trunk_top)
        tree = {"kind": "group", "category": "tree", "label": label, "center": [*map(float, center_xy), 0.0], "parts": [
            {"name": "trunk", "center": [0.0, 0.0, trunk_top / 2], "size": [0.3, 0.3, trunk_top]},
            {"name": "canopy", "center": [0.0, 0.0, trunk_top + canopy / 2], "size": [width, width, canopy]}]}
        return "tree", [tree]
    if group == "cylinder":
        center_xy = 0.5 * (low[:2] + high[:2])
        radius = float(np.clip(0.25 * ((high[0] - low[0]) + (high[1] - low[1])), 0.05, 0.8))
        return label, [{"kind": "cylinder", "category": label, "label": label, "center": [*map(float, center_xy), float(high[2]) / 2],
                        "radius": radius, "height": float(high[2])}]
    candidates = []
    grounded = group in {entry[0] for entry in GROUND.values()}
    minimum = GROUND.get(label, (group, 0.2))[1]
    shapes = []
    seen_low, seen_high = low.copy(), high.copy()
    full_low, full_high = low.copy(), high.copy()
    if grounded and low[2] < 0.6:
        full_low[2] = 0.0
    # Only the front was seen: grow away from the cameras up to the footprint the kind usually has.
    for axis in (0, 1):
        if full_high[axis] - full_low[axis] < minimum:
            if 0.5 * (full_low[axis] + full_high[axis]) >= camera_xy[axis]:
                full_high[axis] = full_low[axis] + minimum
            else:
                full_low[axis] = full_high[axis] - minimum
    shapes.append(("whole", full_low, full_high))
    if grounded:
        shapes.append(("grounded", np.array([*seen_low[:2], full_low[2]]), seen_high))
    shapes.append(("seen", seen_low, seen_high))
    fused = solid_bounds(points, solid, grid_low, voxel)
    if fused is not None:
        shapes.append(("fused", *fused))
    # The bulk of the points only: what a sloped or see-through outline leaves.
    shapes.append(("core", np.percentile(points, 15, axis=0), np.percentile(points, 85, axis=0)))
    # What is really there, in a few boxes: an umbrella's canopy and pole, a
    # table's top and legs, a tree's crown and trunk, whatever the labels say.
    parts = voxel_parts(points, solid, grid_low, voxel)
    if parts:
        candidates.append(parts | {"category": group, "label": label, "fit": "parts"})
    for name, lo, hi in shapes:
        size = hi - lo
        if np.prod(size) < 0.004 or size.max() < 0.12:
            continue
        center = 0.5 * (lo + hi)
        parts = furniture_parts(group, lo, hi, camera_xy)
        if parts:
            candidates.append({"kind": "group", "category": group, "label": label, "fit": name,
                               "center": [float(center[0]), float(center[1]), 0.0], "parts": parts,
                               "bounds": [[float(v) for v in center], [float(v) for v in size]]})
        candidates.append({"kind": "box", "category": group, "label": label, "fit": name,
                           "center": [float(v) for v in center], "size": [float(v) for v in size]})
    return group, candidates


# ---------------------------------------------------------------- ground levels


def ground_levels(points: np.ndarray, bodies: list[tuple[np.ndarray, bool, float]], cams: np.ndarray,
                  cell: float = 0.4, step: float = 0.15) -> tuple[float, list[dict]]:
    """The ground as a floor plane plus platforms, from the ground pixels' heights.

    People stand at z = 0, but the ground the camera sees may not all be there:
    a street below a terrace, a raised lawn or sidewalk, a stage, or simply
    the ground under people whose feet are out of frame (their legs, and so
    z = 0, are the body model's guess). The ground points are binned into
    cells across; each cell takes its median height, rounded to `step`. The
    floor plane goes to the lowest level that covers a real area; the cells of
    each higher level become a few rectangles, each a box from the floor up. Cells under feet the camera saw are at 0; cells
    not seen take the level of a seen cell next to them, else the floor.
    Returns the floor height and the platform boxes.
    """
    from scipy import ndimage

    if len(points) < 300:
        return 0.0, []
    low = np.percentile(points[:, :2], 1, axis=0) - cell
    high = np.percentile(points[:, :2], 99, axis=0) + cell
    # Per sampled frame, the lowest joint; only feet in view pin the ground.
    feet = [joints.reshape(-1, 20, 3)[np.arange(len(joints) // 20), joints.reshape(-1, 20, 3)[:, :, 2].argmin(axis=1)]
            for joints, _, seen_feet in bodies if seen_feet > 0.5]
    anchors = [cams[:, :2, 3]] + [f[:, :2] for f in feet]
    anchor_xy = np.concatenate(anchors)
    low = np.minimum(low, anchor_xy.min(axis=0) - cell)
    high = np.maximum(high, anchor_xy.max(axis=0) + cell)
    shape = np.minimum(np.ceil((high - low) / cell).astype(int), 160)
    cell_xy = (high - low) / shape
    index = np.clip(((points[:, :2] - low) / cell_xy).astype(int), 0, shape - 1)
    flat = index[:, 0] * shape[1] + index[:, 1]
    order = np.argsort(flat)
    flat, z = flat[order], points[order, 2]
    cells, starts, counts = np.unique(flat, return_index=True, return_counts=True)
    level = np.full(shape, np.nan)
    for key, start, n in zip(cells, starts, counts):
        if n >= 4:
            level.flat[key] = np.median(z[start : start + n])
    level = np.round(level / step) * step
    level[np.abs(level) < step] = 0.0
    standing = np.zeros(shape, dtype=bool)
    for f in feet:
        spot = np.clip(((f[:, :2] - low) / cell_xy).astype(int), 0, shape - 1)
        standing[spot[:, 0], spot[:, 1]] = True
    level[standing] = 0.0
    seen = np.isfinite(level)
    if not seen.any():
        return 0.0, []
    # Lone cells off by a level are depth noise.
    filled = np.where(seen, level, 0.0)
    smooth = ndimage.median_filter(filled, size=3)
    level = np.where(seen & (ndimage.uniform_filter(seen.astype(float), 3) > 0.3), smooth, level)
    # Unseen cells: the nearest seen cell's level within two cells, else the floor.
    distance, nearest = ndimage.distance_transform_edt(~seen, return_indices=True)
    level = np.where(distance <= 2, level[nearest[0], nearest[1]], np.nan)
    level[standing] = 0.0
    area = cell_xy[0] * cell_xy[1]
    values, sizes = np.unique(level[np.isfinite(level)], return_counts=True)
    real = values[sizes * area >= 3.0]
    floor = float(real.min()) if len(real) else 0.0
    if standing.any():
        floor = min(floor, 0.0)
    level = np.nan_to_num(level, nan=floor)
    values = np.unique(level)
    boxes = []
    for value in sorted(values):
        if value <= floor + 1e-6:
            continue
        # Specks go, except where someone stands.
        mask = ndimage.binary_opening(np.abs(level - value) < 1e-6, iterations=1) | (standing & (abs(value) < 1e-6))
        for x0, y0, x1, y1 in rectangles(mask):
            if (x1 - x0) * (y1 - y0) * area < 0.5:
                continue
            # Each platform stands on the floor: dropping one never leaves another floating.
            lo = np.array([low[0] + x0 * cell_xy[0], low[1] + y0 * cell_xy[1], floor])
            hi = np.array([low[0] + x1 * cell_xy[0], low[1] + y1 * cell_xy[1], value])
            boxes.append({"kind": "box", "category": "ground", "center": [float(v) for v in (lo + hi) / 2],
                          "size": [float(v) for v in hi - lo]})
    boxes.sort(key=lambda box: -box["size"][0] * box["size"][1])
    return floor, boxes[:MAX_PLATFORMS]


def voxel_parts(points: np.ndarray, solid: np.ndarray, low: np.ndarray, voxel: float, limit: int = 4) -> dict | None:
    """The fused solid next to an object's points, as up to `limit` boxes (a group)."""
    from scipy import ndimage

    sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
    from detectors import grow_box

    cells = np.floor((points - low) / voxel).astype(int)
    inside = np.all((cells >= 0) & (cells < solid.shape), axis=1)
    if inside.sum() < 20:
        return None
    near = np.zeros(solid.shape, dtype=bool)
    near[tuple(cells[inside].T)] = True
    occupied = (ndimage.binary_dilation(near, iterations=1) & solid) | near
    found = np.argwhere(occupied)
    lo_cell, hi_cell = found.min(axis=0), found.max(axis=0) + 1
    remaining = occupied[lo_cell[0] : hi_cell[0], lo_cell[1] : hi_cell[1], lo_cell[2] : hi_cell[2]].copy()
    total = int(remaining.sum())
    boxes = []
    while remaining.any() and len(boxes) < limit:
        best = None
        for seed in np.argwhere(remaining)[:: max(1, int(remaining.sum()) // 64)]:
            for order in ((0, 1, 2), (2, 0, 1)):
                lo, hi = grow_box(remaining, seed, order)
                volume = int(np.prod(hi - lo))
                if best is None or volume > best[0]:
                    best = (volume, lo, hi)
        volume, lo, hi = best
        remaining[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = False
        if volume < 2:
            break
        boxes.append((lo + lo_cell, hi + lo_cell))
    covered = total - int(remaining.sum())
    if not boxes or covered < 0.6 * total:
        return None
    lows = np.array([low + lo * voxel for lo, _ in boxes])
    highs = np.array([low + hi * voxel for _, hi in boxes])
    center = 0.5 * (lows.min(axis=0) + highs.max(axis=0))
    return {"kind": "group", "center": [float(center[0]), float(center[1]), 0.0],
            "parts": [{"name": f"part_{i}", "center": [float(v) for v in (0.5 * (lo + hi) - [center[0], center[1], 0.0])],
                       "size": [float(v) for v in hi - lo]} for i, (lo, hi) in enumerate(zip(lows, highs))],
            "bounds": [[float(v) for v in center], [float(v) for v in highs.max(axis=0) - lows.min(axis=0)]]}


# ---------------------------------------------------------------- walls with openings


def wall_frame(wall: dict) -> tuple[np.ndarray, np.ndarray, float, float]:
    """A slab's run direction (unit, xy), its center, length and thickness."""
    center, half, yaw = oriented_boxes(wall)[0]
    if half[1] > half[0] and not wall.get("yaw"):
        # An unturned slab running along y.
        return np.array([0.0, 1.0]), center, 2 * half[1], 2 * half[0]
    return np.array([math.cos(yaw), math.sin(yaw)]), center, 2 * half[0], 2 * half[1]


def open_walls(caster: Caster, seen: list, walls: list[dict], cell: float = 0.1, majority: bool = True) -> list[dict]:
    """Cut each wall where views saw through it, keep the rest whole, then check the pieces.

    Openings seen through to the background must be door-sized (smaller ones
    are depth noise) and, inside (`majority`), seen through more than seen as
    wall; a building front is recessed and porous, so any real see-through
    opens it. Openings seen through to a person stay whatever their
    size, a cell wider: near the camera a person's sight lines cross a wall in
    a small patch, and that patch must be open. Cells run along the wall and
    up it, so a wall at an angle opens the same way.
    """
    from scipy import ndimage

    torch = caster.torch
    out = []
    for wall in walls:
        direction, center, length, _ = wall_frame(wall)
        z_low = float(center[2] - wall["size"][2] / 2)
        start = center[:2] - direction * length / 2
        n_along = max(1, int(math.ceil(length / cell)))
        n_up = max(1, int(math.ceil(wall["size"][2] / cell)))
        through = torch.zeros(n_along * n_up, device="cuda")
        on_wall = torch.zeros(n_along * n_up, device="cuda")
        to_person = torch.zeros(n_along * n_up, device="cuda")
        run = torch.tensor(direction, dtype=torch.float32, device="cuda")
        begin = torch.tensor(start, dtype=torch.float32, device="cuda")
        for view, (d, weight, person) in enumerate(seen):
            t = caster.depth(view, [wall])[0]
            tolerance = torch.clamp(0.06 * d, min=0.12)
            hit = torch.isfinite(t)
            if not hit.any():
                continue
            point = caster.origins[view] + t[hit, None] * caster.dirs[view][hit]
            a = (((point[:, :2] - begin) @ run) / cell).long().clamp(0, n_along - 1)
            z = ((point[:, 2] - z_low) / cell).long().clamp(0, n_up - 1)
            cells = a * n_up + z
            wrong = (d[hit] > t[hit] + tolerance[hit]).float()
            right = ((t[hit] - d[hit]).abs() < tolerance[hit]).float()
            through.index_add_(0, cells, weight[hit] * (1.0 - person[hit]) * wrong)
            on_wall.index_add_(0, cells, weight[hit] * right)
            to_person.index_add_(0, cells, person[hit] * wrong)
        # Open where seeing through is common and outweighs seeing the wall
        # itself: a few far readings on a wall the views mostly see are noise.
        opening = ((through >= OPEN_WEIGHT) & ((through > on_wall) | (not majority))).reshape(n_along, n_up).cpu().numpy()
        opening = ndimage.binary_closing(opening, iterations=2)
        # Door-sized at least: small specks are depth noise and would shred the wall.
        opening = ndimage.binary_opening(opening, structure=np.ones((max(1, int(0.4 / cell)), max(1, int(0.6 / cell)))))
        if opening.mean() > 0.5:
            # Seen through nearly everywhere (glass, a fence of posts): not a wall.
            continue
        people = ndimage.binary_dilation((to_person.reshape(n_along, n_up) >= 1).cpu().numpy(), iterations=1)
        if len(rectangles(~opening)) > 12:
            # Openings that would shred the wall are depth noise more often than
            # doors; only the ones people are seen through stay.
            opening = np.zeros_like(opening)
        opening |= people
        pieces = rectangles(~opening) if opening.any() else [(0, 0, n_along, n_up)]
        for x0, z0, x1, z1 in pieces:
            size_along, size_up = min(x1 * cell, length) - x0 * cell, min(z1 * cell, wall["size"][2]) - z0 * cell
            if size_along * size_up < 0.04:
                continue
            middle = start + direction * (x0 * cell + size_along / 2)
            piece = dict(wall, center=[float(middle[0]), float(middle[1]), z_low + z0 * cell + size_up / 2])
            size = list(wall["size"])
            if direction[1] > 0.5 and not wall.get("yaw"):
                size[1] = size_along
            else:
                size[0] = size_along
            size[2] = size_up
            piece["size"] = [float(v) for v in size]
            out.append(piece)
    if not out:
        return out
    # A piece still mostly seen through (a wall plane fitted to a glass front
    # at a grazing angle, say) goes.
    # A wall at an angle is a guess the axes do not back: it must hold up better.
    support, wrong, hides = verify(caster, seen, out)
    return [piece for piece, s, w, h in zip(out, support, wrong, hides)
            if passes(s, w, h, least=0.0, porous=0.1 if piece.get("yaw") else MAX_WRONG)]


# ---------------------------------------------------------------- entry


def collect(segments: list, depth: np.ndarray, masks: np.ndarray, Ks: np.ndarray, cams: np.ndarray):
    """World points per labelled segment: walls, building fronts, ceilings, things (records), and the ground (points)."""
    walls, buildings, ceilings, things, ground = [], [], [], [], []
    for view, (segmentation, info) in enumerate(segments):
        for entry in info:
            if entry["label"] in FLOOR_LABELS:
                vs, us = np.nonzero(erode(segmentation == entry["id"]) & masks[view])
                if len(vs) > 3000:
                    pick = np.random.default_rng(view).choice(len(vs), 3000, replace=False)
                    vs, us = vs[pick], us[pick]
                if len(vs):
                    ground.append(unproject_pixels(depth[view], Ks[view], cams[view], vs, us))
                continue
            group = group_of(entry["label"])
            if group is None:
                continue
            mask = erode(segmentation == entry["id"]) & masks[view]
            vs, us = np.nonzero(mask)
            if len(vs) < 25:
                continue
            if len(vs) > 4000:
                pick = np.random.default_rng(view).choice(len(vs), 4000, replace=False)
                vs, us = vs[pick], us[pick]
            d = depth[view][vs, us]
            median = float(np.median(d))
            # Mask edges bleed onto what is behind: keep the segment's own depth band.
            keep = np.ones_like(d, bool) if group in {"wall", "building", "ceiling"} else np.abs(d - median) < max(0.6, 0.35 * median)
            record = {"label": entry["label"], "group": group, "view": view,
                      "points": unproject_pixels(depth[view], Ks[view], cams[view], vs[keep], us[keep])}
            {"wall": walls, "building": buildings, "ceiling": ceilings}.get(group, things).append(record)
    return walls, buildings, ceilings, things, ground


def build_scene(
    images: list[np.ndarray],
    depth: np.ndarray,
    conf: np.ndarray,
    masks: np.ndarray,
    people_masks: np.ndarray,
    Ks: np.ndarray,
    cams: np.ndarray,
    segments: list,
    solid: np.ndarray,
    low: np.ndarray,
    voxel: float,
    blocks,
    bodies: list[tuple[np.ndarray, bool]],
    trusted: dict | None = None,
    doll_depth: np.ndarray | None = None,
) -> tuple[list[dict], dict, dict]:
    """Primitives for one shot, counts per category, and the verification report.

    depth/conf/masks/people_masks are per keyframe at DA3 resolution; masks are
    the static pixels (for proposals), people_masks every tracked person;
    trusted, optional per-keyframe mask of preferred depth pixels (unused when
    None: all DA3 views equal weight); doll_depth, per keyframe, how deep the
    dolls stand on their people's pixels.
    V4_SCENE=rules keeps v4r6's per-shape thresholds (for comparison); the
    default is the global fit (build_scene_fit).
    """
    if os.environ.get("V4_SCENE", "fit") == "fit":
        return build_scene_fit(depth, conf, masks, people_masks, Ks, cams, segments, solid, low, voxel, blocks, bodies, trusted,
                               doll_depth)
    count, height, width = depth.shape
    camera_xy = cams[:, :2, 3].mean(axis=0)
    walls, buildings, ceilings, things, ground = collect(segments, depth, masks, Ks, cams)
    caster = Caster(Ks, cams, (height, width))
    seen = observations(depth, conf, people_masks)
    counters: dict = {}
    report = {"proposed": 0, "kept": 0, "dropped": defaultdict(int)}

    # The ground first: walls stand on its lowest level.
    if os.environ.get("SCENE_DUMP"):
        np.savez(os.environ["SCENE_DUMP"], ground=np.concatenate(ground) if ground else np.zeros((0, 3)), cams=cams,
                 walls=np.concatenate([r["points"] for r in walls]) if walls else np.zeros((0, 3)),
                 feet=np.concatenate([j for j, _, _ in bodies]) if bodies else np.zeros((0, 3)))
    floor_z, platforms = ground_levels(np.concatenate(ground) if ground else np.zeros((0, 3)), bodies, cams)
    report["floor_z"] = round(floor_z, 3)
    report["proposed"] += len(platforms)
    if platforms:
        support, wrong, hides = verify(caster, seen, platforms)
        # A platform must not swallow anyone's legs either (feet out of frame stand where the body model put them).
        kept = [p for p, s_, w, h in zip(platforms, support, wrong, hides)
                if passes(s_, w, h, least=0.0) and not inside_bodies(p, bodies)]
        report["dropped"]["ground"] += len(platforms) - len(kept)
        platforms = kept

    ceiling_z = None
    if ceilings:
        z = np.concatenate([record["points"][:, 2] for record in ceilings])
        ceiling_z = float(np.median(z)) if len(z) > 200 else None
    slabs = []
    # Building fronts stay thin: their depth is never seen, and a guessed block
    # behind a facade seen at a grazing angle fills the street in front of it.
    for records, kind, extrude, default_top in ((walls, "wall", 0.0, 2.7), (buildings, "building", 0.4, 6.0)):
        if records:
            points = np.concatenate([record["points"] for record in records])
            top = ceiling_z if (kind == "wall" and ceiling_z) else default_top
            slabs += wall_planes(points, cams, top, extrude, kind, bottom=floor_z)
    primitives = open_walls(caster, seen, [slab for slab in slabs if slab["category"] == "wall"])
    primitives += open_walls(caster, seen, [slab for slab in slabs if slab["category"] == "building"], cell=0.3, majority=False)
    primitives += platforms
    report["proposed"] += len(slabs)
    if ceiling_z and primitives:
        xs = [p["center"][0] for p in primitives] + list(cams[:, 0, 3])
        ys = [p["center"][1] for p in primitives] + list(cams[:, 1, 3])
        ceiling = {"kind": "box", "category": "ceiling",
                   "center": [float((min(xs) + max(xs)) / 2), float((min(ys) + max(ys)) / 2), ceiling_z + 0.06],
                   "size": [float(max(xs) - min(xs) + 1.0), float(max(ys) - min(ys) + 1.0), 0.12]}
        # The sky or an upper floor seen through it means there is no ceiling there.
        s, w, h = verify(caster, seen, [ceiling])
        if passes(s[0], w[0], h[0], least=0.0):
            primitives.append(ceiling)
        else:
            report["dropped"]["ceiling"] += 1
    for primitive in primitives:
        primitive["name"] = f"{primitive['category']}_{next_index(counters, primitive['category']):02d}"

    # Objects: every candidate of every object verified in one batch.
    objects = [thing_candidates(members, camera_xy, solid, low, voxel) for members in cluster_segments(things)
               if sum(len(m["points"]) for m in members) >= 60]
    flat = [candidate for _, candidates in objects for candidate in candidates]
    report["proposed"] += len(objects)
    support, wrong, hides = verify(caster, seen, flat) if flat else (np.zeros(0), np.zeros(0), np.zeros(0))
    cursor = 0
    for group, candidates in objects:
        best, best_score = None, -np.inf
        for offset, candidate in enumerate(candidates):
            s, w = support[cursor + offset], wrong[cursor + offset]
            if not passes(s, w, hides[cursor + offset], porous=POROUS.get(group, MAX_WRONG)) or inside_bodies(candidate, bodies):
                continue
            # Earlier candidates are more complete: a small bonus keeps them when they fit as well.
            score = (s - 2.0 * w) * (1.0 - 0.05 * offset)
            if score > best_score:
                best, best_score = candidate, score
        cursor += len(candidates)
        if best is None:
            report["dropped"][group] += 1
            continue
        best["name"] = f"{group.replace(' ', '_')}_{next_index(counters, group):02d}"
        primitives.append(best)

    # Solid structure no object explains keeps coarse blocks, verified the same way.
    leftover = solid.copy()
    centers = np.stack(np.meshgrid(*[np.arange(n) for n in solid.shape], indexing="ij"), axis=-1) * voxel + low + voxel / 2
    for primitive in primitives:
        boxes, cylinders = shape_parts(primitive)
        for lo, hi in boxes + [(np.array([c[0] - r, c[1] - r, z0]), np.array([c[0] + r, c[1] + r, z1])) for c, r, z0, z1 in cylinders]:
            leftover &= ~np.all((centers >= lo - 0.15) & (centers <= hi + 0.15), axis=-1)
    extra = [item for item in blocks(leftover, low, voxel, limit=60) if item["kind"] == "box" and np.prod(item["size"]) >= 0.05]
    report["proposed"] += len(extra)
    if extra:
        support, wrong, hides = verify(caster, seen, extra)
        for item, s, w, h in zip(extra, support, wrong, hides):
            if not passes(s, w, h, least=10.0) or inside_bodies(item, bodies):
                report["dropped"]["misc"] += 1
                continue
            item["category"] = "misc"
            item["name"] = f"misc_{next_index(counters, 'misc'):02d}"
            primitives.append(item)

    # Anything a camera sits in goes (a car around the camera, a box over the lens).
    for primitive in list(primitives):
        if contains(primitive, cams[:, :3, 3]).any():
            primitives.remove(primitive)
            report["dropped"]["camera_inside"] += 1
    report["kept"] = len(primitives)
    report["dropped"] = dict(report["dropped"])
    summary = defaultdict(int)
    for primitive in primitives:
        summary[primitive["category"]] += 1
    return primitives, dict(summary), report


def build_scene_fit(depth, conf, masks, people_masks, Ks, cams, segments, solid, low, voxel, blocks, bodies,
                    trusted: dict | None, doll_depth: np.ndarray | None = None) -> tuple[list[dict], dict, dict]:
    """The scene as one choice among all proposals (scene_fit)."""
    from scene_fit import Objective, select, tiles, merge, POROUS_FRONT

    camera_xy = cams[:, :2, 3].mean(axis=0)
    walls, buildings, ceilings, things, ground = collect(segments, depth, masks, Ks, cams)
    report = {"proposed": 0, "kept": 0, "dropped": defaultdict(int)}
    if os.environ.get("SCENE_DUMP"):
        np.savez(os.environ["SCENE_DUMP"], ground=np.concatenate(ground) if ground else np.zeros((0, 3)), cams=cams,
                 walls=np.concatenate([r["points"] for r in walls]) if walls else np.zeros((0, 3)),
                 feet=np.concatenate([j for j, _, _ in bodies]) if bodies else np.zeros((0, 3)))
    floor_z, platforms = ground_levels(np.concatenate(ground) if ground else np.zeros((0, 3)), bodies, cams)
    report["floor_z"] = round(floor_z, 3)

    ceiling_z = None
    if ceilings:
        z = np.concatenate([record["points"][:, 2] for record in ceilings])
        ceiling_z = float(np.median(z)) if len(z) > 200 else None
    slabs = []
    for records, kind, extrude, default_top in ((walls, "wall", 0.0, 2.7), (buildings, "building", 0.4, 6.0)):
        if records:
            points = np.concatenate([record["points"] for record in records])
            top = ceiling_z if (kind == "wall" and ceiling_z) else default_top
            slabs += [(slab, kind) for slab in wall_planes(points, cams, top, extrude, kind, bottom=floor_z)]
    if ceiling_z:
        xs = [slab["center"][0] for slab, _ in slabs] + list(cams[:, 0, 3])
        ys = [slab["center"][1] for slab, _ in slabs] + list(cams[:, 1, 3])
        slabs.append(({"kind": "box", "category": "ceiling",
                       "center": [float((min(xs) + max(xs)) / 2), float((min(ys) + max(ys)) / 2), ceiling_z + 0.06],
                       "size": [float(max(xs) - min(xs) + 1.0), float(max(ys) - min(ys) + 1.0), 0.12]}, "ceiling"))

    # The pool: tiles of every slab, every object's alternatives, platforms, and
    # blocks of fused solid the slabs do not already cover.
    shapes, kinds, groups, owners = [], [], [], []

    def offer(shape, kind, group=-1, owner=None):
        if contains(shape, cams[:, :3, 3]).any():
            report["dropped"]["camera_inside"] += 1
            return
        if kind != "tile" and inside_bodies(shape, bodies):
            report["dropped"]["in_body"] += 1
            return
        shapes.append(shape)
        kinds.append(kind)
        groups.append(group)
        owners.append(owner)

    for number, (slab, kind) in enumerate(slabs):
        for tile in tiles(slab, kind):
            offer(tile, "tile", owner=number)
    for platform in platforms:
        offer(platform, "platform")
    objects = [thing_candidates(members, camera_xy, solid, low, voxel) for members in cluster_segments(things)
               if sum(len(m["points"]) for m in members) >= 60]
    for number, (group, candidates) in enumerate(objects):
        for candidate in candidates:
            offer(candidate, "object", group=number)
    leftover = solid.copy()
    centers = np.stack(np.meshgrid(*[np.arange(n) for n in solid.shape], indexing="ij"), axis=-1) * voxel + low + voxel / 2
    for slab, _ in slabs:
        inside = contains(slab, centers.reshape(-1, 3), margin=-0.15).reshape(solid.shape)
        leftover &= ~inside
    for item in blocks(leftover, low, voxel, limit=80):
        if item["kind"] == "box" and np.prod(item["size"]) >= 0.05:
            offer(dict(item, category="misc"), "block")
    report["proposed"] = len(shapes)

    # The floor plane first, alone, from the views only: people's soles only place its pivot, they do not pin its
    # height (people need not stand on it: stairs, several floors, a horse, the air).
    soles = [joints.reshape(-1, 20, 3)[np.arange(len(joints) // 20), joints.reshape(-1, 20, 3)[:, :, 2].argmin(axis=1)]
             for joints, _, seen_feet in bodies if seen_feet > 0.5]
    soles = np.concatenate(soles) if soles else np.zeros((0, 3))
    pivot = soles[:, :2].mean(axis=0) if len(soles) else camera_xy
    ground_masks = np.zeros(depth.shape, dtype=bool)
    for view, (segmentation, info) in enumerate(segments):
        ids = [entry["id"] for entry in info if entry["label"] in FLOOR_LABELS]
        if ids:
            ground_masks[view] = np.isin(segmentation, ids)
    objective = Objective(depth, conf, masks, people_masks, trusted or {}, Ks, cams,
                          {"z": floor_z, "slope": [0.0, 0.0], "pivot": [float(pivot[0]), float(pivot[1])]}, doll_depth, ground_masks)
    log: dict = {}
    if os.environ.get("V4_FLOOR", "fit") == "fit":
        report["floor"] = objective.fit_floor(floor_z, pivot, soles[:0], log)
    else:
        report["floor"] = objective.floor_spec
    chosen = select(objective, shapes, kinds, groups, [POROUS_FRONT.get(s_.get("category"), 1.0) for s_ in shapes], log)
    report["fit"] = log
    import torch

    torch.cuda.empty_cache()

    primitives, counters = [], {}
    by_slab: dict = defaultdict(list)
    for index in chosen:
        if kinds[index] == "tile":
            by_slab[owners[index]].append(shapes[index]["_cell"])
        else:
            primitives.append({k: v for k, v in shapes[index].items() if not k.startswith("_")})
    for number, cells in by_slab.items():
        slab, kind = slabs[number]
        primitives += merge(slab, kind, cells)
    for primitive in primitives:
        category = primitive.get("category", "misc")
        primitive["name"] = f"{category.replace(' ', '_')}_{next_index(counters, category):02d}"
    report["kept"] = len(primitives)
    report["dropped"] = dict(report["dropped"])
    summary = defaultdict(int)
    for primitive in primitives:
        summary[primitive["category"]] += 1
    return primitives, dict(summary), report

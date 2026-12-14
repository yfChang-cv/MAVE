"""Whole scene objects for the white model, one simple primitive each.

Mask2Former (ADE20K panoptic) labels the keyframes; DA3 depth lifts every
segment into the shot's world (z up, floor at z = 0, walls on the x and y axes
after the Manhattan turn in detectors.fit_shot). Then, per kind of thing:

- walls and building fronts become slabs that span the whole wall. Cells of
  the wall that a camera looked through (an arch, a door, a window) stay open;
  cells nobody saw are filled, so a wall is complete instead of holed.
  Buildings are extruded back into a block;
- furniture, vehicles and similar things become one box each, merged across
  views, stood on the floor and grown to a sensible depth where only their
  front was seen;
- columns, poles and trunks become cylinders, trees get a canopy;
- whatever solid structure is left unexplained keeps a few coarse blocks.

Every primitive carries a name and a category so the .blend is easy to edit.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict

import numpy as np

# Path comes from env.sh (or the environment); no machine-local default here.
M2F_MODEL = os.environ.get("M2F_MODEL", "")
MAX_SEG_VIEWS = 24
# Labels that move: masked out of the static scene by their own outline.
MOVERS = {"person", "car", "truck", "bus", "van", "minibike", "bicycle", "animal", "boat", "airplane"}

WALL = {"wall", "door", "windowpane", "curtain", "mirror", "painting", "poster", "blind", "screen door",
        "bulletin board", "fireplace", "radiator", "sconce", "clock"}
BUILDING = {"building", "house", "skyscraper", "hovel", "tower"}
CEILING = {"ceiling"}
IGNORE = {"sky", "person", "floor", "road", "sidewalk", "grass", "earth", "field", "sand", "path", "rug", "runway",
          "dirt track", "land", "water", "sea", "river", "lake", "swimming pool", "waterfall", "light", "chandelier",
          "flag", "apparel", "towel", "book", "bottle", "glass", "plate", "food", "cushion", "pillow", "blanket",
          "flower", "vase", "tray", "ball", "bag", "pot", "basket", "trade name", "animal", "plaything", "car", "truck",
          "bus", "van", "minibike", "bicycle"}  # people and road vehicles have their own tracks
CYLINDER = {"column", "pole", "streetlight", "traffic light", "pier", "barrel", "ashcan"}
TREE = {"tree", "palm"}
# Things that stand on the floor, with a minimum footprint (m) for a box only seen from the front.
GROUNDED = {
    "bed": ("bed", 1.4), "cabinet": ("cabinet", 0.4), "table": ("table", 0.6), "chair": ("chair", 0.45),
    "sofa": ("sofa", 0.8), "shelf": ("shelf", 0.3), "desk": ("desk", 0.6), "wardrobe": ("cabinet", 0.5),
    "armchair": ("chair", 0.7), "seat": ("chair", 0.45), "chest of drawers": ("cabinet", 0.45), "counter": ("counter", 0.6),
    "bathtub": ("bathtub", 0.7), "box": ("box", 0.3), "case": ("cabinet", 0.4), "refrigerator": ("cabinet", 0.6),
    "pool table": ("table", 1.2), "bookcase": ("shelf", 0.3), "coffee table": ("table", 0.5), "toilet": ("toilet", 0.4),
    "bench": ("bench", 0.4), "countertop": ("counter", 0.6), "stove": ("cabinet", 0.6), "kitchen island": ("counter", 0.9),
    "swivel chair": ("chair", 0.5), "bar": ("counter", 0.6), "arcade machine": ("cabinet", 0.6), "booth": ("sofa", 0.8),
    "ottoman": ("chair", 0.4), "buffet": ("cabinet", 0.5), "stage": ("stage", 1.5), "washer": ("cabinet", 0.6),
    "stool": ("chair", 0.35), "dishwasher": ("cabinet", 0.6), "oven": ("cabinet", 0.6), "stairs": ("stairs", 1.0),
    "stairway": ("stairs", 1.0), "step": ("stairs", 0.4), "fence": ("fence", 0.05), "railing": ("railing", 0.05),
    "bannister": ("railing", 0.05), "rock": ("rock", 0.5), "mountain": ("rock", 3.0), "hill": ("rock", 3.0),
    "fountain": ("fountain", 1.0), "plant": ("plant", 0.3), "tent": ("tent", 1.5), "grandstand": ("stage", 2.0),
    "boat": ("boat", 1.5), "ship": ("boat", 4.0), "airplane": ("vehicle", 4.0), "cradle": ("bed", 0.5),
    "lamp": ("lamp", 0.3), "tank": ("cabinet", 1.0), "sculpture": ("sculpture", 0.4),
}
# Things that hang or sit on something else: boxed where they are.
FLOATING = {"television receiver", "computer", "monitor", "crt screen", "screen", "signboard", "awning", "canopy",
            "hood", "microwave", "fan", "shower", "sink", "conveyer belt", "escalator", "bridge", "base", "kitchen island"}

_SEGMENTER = None


def segmenter():
    global _SEGMENTER
    if _SEGMENTER is None:
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        processor = AutoImageProcessor.from_pretrained(M2F_MODEL)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F_MODEL).to("cuda").eval()
        _SEGMENTER = (processor, model, torch)
    return _SEGMENTER


def segment_views(images: list[np.ndarray], size: tuple[int, int]) -> list[tuple[np.ndarray, list[dict]]]:
    """Panoptic segments per image at the given (height, width)."""
    processor, model, torch = segmenter()
    results = []
    for start in range(0, len(images), 4):
        batch = images[start : start + 4]
        inputs = processor(images=batch, return_tensors="pt").to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            outputs = model(**inputs)
        found = processor.post_process_panoptic_segmentation(
            outputs, threshold=0.5, target_sizes=[size] * len(batch), label_ids_to_fuse=set()
        )
        for item in found:
            segmentation = item["segmentation"].cpu().numpy()
            info = [
                {"id": entry["id"], "label": model.config.id2label[entry["label_id"]].strip(), "score": float(entry["score"])}
                for entry in item["segments_info"]
            ]
            results.append((segmentation, info))
    return results


def erode(mask: np.ndarray, iterations: int = 2) -> np.ndarray:
    from scipy import ndimage

    return ndimage.binary_erosion(mask, iterations=iterations)


def unproject_pixels(depth: np.ndarray, K: np.ndarray, cam: np.ndarray, vs: np.ndarray, us: np.ndarray) -> np.ndarray:
    d = depth[vs, us]
    x = (us - K[0, 2]) / K[0, 0] * d
    y = (vs - K[1, 2]) / K[1, 1] * d
    local = np.stack([x, y, d], axis=1)
    return local @ cam[:3, :3].T + cam[:3, 3]


# ---------------------------------------------------------------- walls


def wall_slabs(
    points: np.ndarray,
    views: np.ndarray,
    cams: np.ndarray,
    all_points: np.ndarray,
    all_views: np.ndarray,
    top: float,
    extrude: float,
    kind: str,
    cell: float = 0.1,
) -> list[dict]:
    """Axis-aligned planes through wall points, each a slab with its seen openings cut out."""
    rng = np.random.default_rng(1)
    slabs = []
    remaining = np.ones(len(points), dtype=bool)
    camera_xy = cams[:, :2, 3].mean(axis=0)
    for _ in range(8):
        best = None
        for axis in (0, 1):
            coords = points[remaining, axis]
            if len(coords) < 200:
                continue
            bins = np.arange(coords.min() - 0.05, coords.max() + 0.1, 0.05)
            counts, edges = np.histogram(coords, bins=bins)
            counts = np.convolve(counts, [1, 2, 1], mode="same")
            peak = int(np.argmax(counts))
            if best is None or counts[peak] > best[0]:
                best = (counts[peak], axis, 0.5 * (edges[peak] + edges[peak + 1]))
        if best is None or best[0] < max(150, 0.04 * len(points)):
            break
        _, axis, position = best
        inlier = remaining & (np.abs(points[:, axis] - position) < 0.12)
        span_axis = 1 - axis
        along = points[inlier, span_axis]
        if len(along) < 150:
            remaining &= ~inlier
            continue
        low, high = np.percentile(along, [1, 99])
        if high - low < 0.6:
            remaining &= ~inlier
            continue
        position = float(np.median(points[inlier, axis]))
        # The slab sits behind the surface, away from the cameras.
        away = 1.0 if position >= camera_xy[axis] else -1.0
        thickness = extrude if extrude > 0 else 0.12
        z_top = max(top, float(np.percentile(points[inlier, 2], 99)) + 0.2)

        # Wall-plane grid: along x height. Solid where seen, open where seen through.
        n_along = max(1, int(math.ceil((high - low) / cell)))
        n_up = max(1, int(math.ceil(z_top / cell)))
        solid = np.zeros((n_along, n_up), dtype=bool)
        hit_a = np.clip(((points[inlier, span_axis] - low) / cell).astype(int), 0, n_along - 1)
        hit_z = np.clip((points[inlier, 2] / cell).astype(int), 0, n_up - 1)
        solid[hit_a, hit_z] = True
        # A point seen beyond the wall means its ray crossed the wall plane there.
        sample = rng.choice(len(all_points), min(len(all_points), 300000), replace=False)
        point = all_points[sample]
        origin = cams[all_views[sample], :3, 3]
        beyond = (point[:, axis] - position) * away > 0.3
        denominator = point[:, axis] - origin[:, axis]
        ok = beyond & (np.abs(denominator) > 1e-6)
        s = np.where(ok, (position - origin[:, axis]) / np.where(ok, denominator, 1.0), -1.0)
        ok &= (s > 0.0) & (s < 1.0)
        crossing = origin[ok] + s[ok, None] * (point[ok] - origin[ok])
        a = ((crossing[:, span_axis] - low) / cell).astype(int)
        z = (crossing[:, 2] / cell).astype(int)
        inside = (a >= 0) & (a < n_along) & (z >= 0) & (z < n_up)
        through = np.zeros_like(solid, dtype=np.int32)
        np.add.at(through, (a[inside], z[inside]), 1)
        from scipy import ndimage

        # An opening needs several rays through it and a door-like size; small
        # see-through specks are depth noise and would shred the wall.
        opening = (through >= 3) & ~solid
        opening = ndimage.binary_closing(opening, iterations=1)
        opening = ndimage.binary_opening(opening, structure=np.ones((max(1, int(0.5 / cell)), max(1, int(0.8 / cell)))))
        wall = ~opening
        pieces = rectangles(wall)
        if len(pieces) > 12:
            pieces = [(0, 0, n_along, n_up)]
        for x0, z0, x1, z1 in pieces:
            size_along = (x1 - x0) * cell
            size_up = (z1 - z0) * cell
            if size_along * size_up < 0.04:
                continue
            center = [0.0, 0.0, z0 * cell + size_up / 2]
            center[span_axis] = low + x0 * cell + size_along / 2
            center[axis] = position + away * thickness / 2
            size = [0.0, 0.0, size_up]
            size[span_axis] = size_along
            size[axis] = thickness
            slabs.append({"kind": "box", "category": kind, "center": center, "size": size})
        remaining &= ~inlier
    return slabs


def rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Greedy cover of a 2D bool mask with few axis-aligned rectangles."""
    mask = mask.copy()
    found = []
    for x, z in np.argwhere(mask):
        if not mask[x, z]:
            continue
        z1 = z
        while z1 + 1 < mask.shape[1] and mask[x, z1 + 1]:
            z1 += 1
        x1 = x
        while x1 + 1 < mask.shape[0] and mask[x1 + 1, z : z1 + 1].all():
            x1 += 1
        mask[x : x1 + 1, z : z1 + 1] = False
        found.append((x, z, x1 + 1, z1 + 1))
    return found


# ---------------------------------------------------------------- things


def cluster_segments(segments: list[dict], cell: float = 0.25) -> list[list[dict]]:
    """Union of same-category segments whose voxels overlap across views."""
    keys = []
    for segment in segments:
        keys.append(set(map(tuple, np.floor(segment["points"] / cell).astype(int))))
    parent = list(range(len(segments)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(segments)):
        for j in range(i + 1, len(segments)):
            if segments[i]["group"] != segments[j]["group"]:
                continue
            if segments[i]["view"] == segments[j]["view"]:
                continue
            shared = len(keys[i] & keys[j])
            if shared and shared / max(1, min(len(keys[i]), len(keys[j]))) > 0.25:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for index, segment in enumerate(segments):
        groups[find(index)].append(segment)
    return list(groups.values())


def thing_primitives(clusters: list[list[dict]], camera_xy: np.ndarray, counters: dict) -> list[dict]:
    out = []
    for members in clusters:
        points = np.concatenate([member["points"] for member in members])
        if len(points) < 60:
            continue
        label = max({m["label"] for m in members}, key=lambda name: sum(len(m["points"]) for m in members if m["label"] == name))
        group = members[0]["group"]
        low = np.percentile(points, 4, axis=0)
        high = np.percentile(points, 96, axis=0)
        if group == "tree":
            trunk_top = max(1.5, float(np.percentile(points[:, 2], 40)))
            center_xy = 0.5 * (low[:2] + high[:2])
            width = float(max(high[0] - low[0], high[1] - low[1]))
            name = f"tree_{next_index(counters, 'tree'):02d}"
            out.append({"kind": "cylinder", "category": "tree", "name": f"{name}_trunk",
                        "center": [*map(float, center_xy), trunk_top / 2], "radius": max(0.12, 0.06 * width), "height": trunk_top})
            canopy = max(0.5, float(high[2]) - trunk_top)
            out.append({"kind": "box", "category": "tree", "name": f"{name}_canopy",
                        "center": [*map(float, center_xy), trunk_top + canopy / 2], "size": [max(width, 1.0)] * 2 + [canopy]})
            continue
        if group == "cylinder":
            center_xy = 0.5 * (low[:2] + high[:2])
            radius = float(np.clip(0.25 * ((high[0] - low[0]) + (high[1] - low[1])), 0.05, 0.8))
            height = float(high[2])
            name = f"{label.replace(' ', '_')}_{next_index(counters, label):02d}"
            out.append({"kind": "cylinder", "category": label, "name": name,
                        "center": [*map(float, center_xy), height / 2], "radius": radius, "height": height})
            continue
        grounded = group in {entry[0] for entry in GROUNDED.values()}
        minimum = GROUNDED.get(label, (group, 0.2))[1]
        if grounded and low[2] < 0.6:
            low[2] = 0.0
        # Only the front was seen: grow the box away from the cameras up to the minimum.
        for axis in (0, 1):
            if high[axis] - low[axis] < minimum:
                center = 0.5 * (low[axis] + high[axis])
                if center >= camera_xy[axis]:
                    high[axis] = low[axis] + minimum
                else:
                    low[axis] = high[axis] - minimum
        size = high - low
        if np.prod(size) < 0.004 or size.max() < 0.12:
            continue
        name = f"{group.replace(' ', '_')}_{next_index(counters, group):02d}"
        center = 0.5 * (low + high)
        parts = furniture_parts(group, low, high, camera_xy)
        if parts:
            out.append({"kind": "group", "category": group, "label": label, "name": name,
                        "center": [float(center[0]), float(center[1]), 0.0], "parts": parts,
                        "bounds": [[float(v) for v in center], [float(v) for v in size]]})
        else:
            out.append({"kind": "box", "category": group, "label": label, "name": name,
                        "center": [float(v) for v in center], "size": [float(v) for v in size]})
    return out


def furniture_parts(group: str, low: np.ndarray, high: np.ndarray, camera_xy: np.ndarray) -> list[dict]:
    """Seat and back for seats, top and legs for tables; boxes relative to the footprint center.

    A solid box would swallow a doll sitting on a chair or with its legs
    under a table. The back goes on the side away from the cameras.
    """
    size = high - low
    cx, cy = 0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1])
    top = float(high[2])

    def box(name, center, extent):
        return {"name": name, "center": [float(center[0] - cx), float(center[1] - cy), float(center[2])], "size": [float(v) for v in extent]}

    if group in {"chair", "sofa", "bench"}:
        seat = float(np.clip(min(0.46, 0.55 * top), 0.3, 0.5))
        parts = [box("seat", (cx, cy, seat / 2), (size[0], size[1], seat))]
        if group != "bench" and top > seat + 0.15:
            # The back runs along the longer side that faces away from the cameras.
            axis = 1 if size[0] >= size[1] else 0
            far = 1.0 if (cx, cy)[axis] >= camera_xy[axis] else -1.0
            thickness = 0.08 if group == "chair" else 0.2
            center = [cx, cy, (seat + top) / 2]
            extent = [size[0], size[1], top - seat]
            center[axis] = (high[axis] if far > 0 else low[axis]) - far * thickness / 2
            extent[axis] = thickness
            parts.append(box("back", center, extent))
            if group == "sofa":
                other = 1 - axis
                for side, edge in (("arm_a", low[other]), ("arm_b", high[other])):
                    arm_center = [cx, cy, (seat + 0.62) / 2]
                    arm_extent = [size[0], size[1], 0.62 - seat]
                    arm_center[other] = edge + (0.1 if side == "arm_a" else -0.1)
                    arm_extent[other] = 0.2
                    parts.append(box(side, arm_center, arm_extent))
        return parts
    if group in {"railing", "fence"} and top - low[2] > 0.4:
        # See-through: a top rail and posts, never a solid panel.
        axis = 0 if size[0] >= size[1] else 1
        length = float(size[axis])
        parts = []
        rail = [cx, cy, top - 0.03]
        extent = [size[0], size[1], 0.06]
        extent[1 - axis] = 0.06
        parts.append(box("rail", rail, extent))
        posts = max(2, int(length / 1.2) + 1)
        for index in range(posts):
            position = low[axis] + length * index / (posts - 1)
            base = float(low[2])
            center = [cx, cy, (base + top - 0.06) / 2]
            center[axis] = min(max(position, low[axis] + 0.03), high[axis] - 0.03)
            post = [0.06, 0.06, top - 0.06 - base]
            parts.append(box(f"post_{index + 1}", center, post))
        return parts
    if group in {"table", "desk"} and top > 0.3 and min(size[0], size[1]) > 0.3:
        thickness = 0.06
        parts = [box("top", (cx, cy, top - thickness / 2), (size[0], size[1], thickness))]
        leg = 0.07
        for index, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)), start=1):
            x = cx + sx * (size[0] / 2 - leg / 2 - 0.03)
            y = cy + sy * (size[1] / 2 - leg / 2 - 0.03)
            parts.append(box(f"leg_{index}", (x, y, (top - thickness) / 2), (leg, leg, top - thickness)))
        return parts
    return []


def next_index(counters: dict, key: str) -> int:
    counters[key] = counters.get(key, 0) + 1
    return counters[key]


def group_of(label: str) -> str | None:
    if label in IGNORE:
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
    if label in GROUNDED:
        return GROUNDED[label][0]
    if label in FLOATING:
        return label
    return "misc"


# ---------------------------------------------------------------- entry


def scene_primitives(
    images: list[np.ndarray],
    depth: np.ndarray,
    masks: np.ndarray,
    Ks: np.ndarray,
    cams: np.ndarray,
    solid: np.ndarray,
    low: np.ndarray,
    voxel: float,
    blocks,
    segments: list | None = None,
) -> tuple[list[dict], dict]:
    """Primitives for one shot, and counts per category for the report.

    segments, when given, are the panoptic results of every view already.
    """
    count, height, width = depth.shape
    chosen = sorted(set(np.linspace(0, count - 1, min(count, MAX_SEG_VIEWS)).round().astype(int).tolist()))
    if segments is not None:
        segments_per_view = [segments[index] for index in chosen]
    else:
        segments_per_view = segment_views([images[index] for index in chosen], (height, width))
    camera_xy = cams[:, :2, 3].mean(axis=0)

    # Every static pixel of the chosen views, for the see-through test on walls.
    all_points, all_views = [], []
    for view in chosen:
        vs, us = np.nonzero(masks[view][::2, ::2])
        vs, us = vs * 2, us * 2
        all_points.append(unproject_pixels(depth[view], Ks[view], cams[view], vs, us))
        all_views.append(np.full(len(vs), view))
    all_points = np.concatenate(all_points)
    all_views = np.concatenate(all_views)

    walls, buildings, ceilings, things = [], [], [], []
    for view, (segmentation, info) in zip(chosen, segments_per_view):
        for entry in info:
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
            # Mask edges bleed onto what is behind: keep the segment's own depth band.
            d = depth[view][vs, us]
            median = float(np.median(d))
            keep = np.abs(d - median) < max(0.6, 0.35 * median) if group not in {"wall", "building", "ceiling"} else np.ones_like(d, bool)
            points = unproject_pixels(depth[view], Ks[view], cams[view], vs[keep], us[keep])
            record = {"label": entry["label"], "group": group, "view": view, "points": points}
            if group == "wall":
                walls.append(record)
            elif group == "building":
                buildings.append(record)
            elif group == "ceiling":
                ceilings.append(record)
            else:
                things.append(record)

    primitives: list[dict] = []
    ceiling_z = None
    if ceilings:
        z = np.concatenate([record["points"][:, 2] for record in ceilings])
        ceiling_z = float(np.median(z)) if len(z) > 200 else None
    for records, kind, extrude, default_top in ((walls, "wall", 0.0, 2.7), (buildings, "building", 6.0, 6.0)):
        if not records:
            continue
        points = np.concatenate([record["points"] for record in records])
        views = np.concatenate([np.full(len(record["points"]), record["view"]) for record in records])
        top = ceiling_z if (kind == "wall" and ceiling_z) else default_top
        primitives += wall_slabs(points, views, cams, all_points, all_views, top, extrude, kind, cell=0.1 if kind == "wall" else 0.3)
    if ceiling_z and primitives:
        xs = [p["center"][0] for p in primitives] + list(cams[:, 0, 3])
        ys = [p["center"][1] for p in primitives] + list(cams[:, 1, 3])
        primitives.append({"kind": "box", "category": "ceiling", "center": [float(np.mean([min(xs), max(xs)])), float(np.mean([min(ys), max(ys)])), ceiling_z + 0.06],
                           "size": [float(max(xs) - min(xs) + 1.0), float(max(ys) - min(ys) + 1.0), 0.12]})
    counters: dict = {}
    for primitive in primitives:
        primitive["name"] = f"{primitive['category']}_{next_index(counters, primitive['category']):02d}"
    primitives += thing_primitives(cluster_segments(things), camera_xy, counters)

    # Solid structure that no object explains keeps a few coarse blocks.
    leftover = solid.copy()
    centers = np.stack(np.meshgrid(*[np.arange(n) for n in solid.shape], indexing="ij"), axis=-1) * voxel + low + voxel / 2
    for primitive in primitives:
        if primitive["kind"] == "group":
            c, half = np.array(primitive["bounds"][0]), np.array(primitive["bounds"][1]) / 2 + 0.15
        else:
            c = np.array(primitive["center"])
            half = (np.array(primitive["size"]) / 2 if primitive["kind"] == "box"
                    else np.array([primitive["radius"], primitive["radius"], primitive["height"] / 2])) + 0.15
        inside = np.all(np.abs(centers - c) <= half, axis=-1)
        leftover &= ~inside
    # Only boxes: a leftover thin and tall bit is a wall edge or a mirror more often than a pillar.
    extra = [item for item in blocks(leftover, low, voxel, limit=120) if item["kind"] == "box" and np.prod(item["size"]) >= 0.02]
    for item in extra:
        item["category"] = "misc"
        item["name"] = f"misc_{next_index(counters, 'misc'):02d}"
    primitives += extra
    summary = defaultdict(int)
    for primitive in primitives:
        summary[primitive["category"]] += 1
    return primitives, dict(summary)


# ---------------------------------------------------------------- people see-through


def segment_hits_box(start: np.ndarray, end: np.ndarray, center: np.ndarray, size: np.ndarray) -> float | None:
    """Fraction along start->end where the segment enters an axis-aligned box, or None."""
    low, high = center - size / 2, center + size / 2
    direction = end - start
    t0, t1 = 0.0, 1.0
    for axis in range(3):
        if abs(direction[axis]) < 1e-9:
            if start[axis] < low[axis] or start[axis] > high[axis]:
                return None
            continue
        a = (low[axis] - start[axis]) / direction[axis]
        b = (high[axis] - start[axis]) / direction[axis]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 > t1:
            return None
    return t0


def primitive_box(primitive: dict) -> tuple[np.ndarray, np.ndarray]:
    """Center and full size of any primitive's bounding box."""
    if primitive["kind"] == "group":
        return np.array(primitive["bounds"][0]), np.array(primitive["bounds"][1])
    if primitive["kind"] == "cylinder":
        r = primitive["radius"]
        return np.array(primitive["center"]), np.array([2 * r, 2 * r, primitive["height"]])
    return np.array(primitive["center"]), np.array(primitive["size"])


def keep_people_visible(
    primitives: list[dict],
    sightings: list[tuple[np.ndarray, list[np.ndarray]]],
    cameras: np.ndarray,
    width: float = 0.9,
    height: float = 2.2,
) -> list[dict]:
    """Nothing the scene adds may hide a person the source shows.

    Walls are completed over parts nobody saw, and depth errors put things in
    odd places, but the subject must stay in view. For every sight line from a
    camera to a person (head and torso), a wall it crosses gets a doorway, and
    any other object that blocks most of that person's sightings goes. So does
    anything a camera sits inside.
    """
    blocked: dict[int, int] = {}
    looks = 0
    cuts: dict[int, list[float]] = {}
    for index, primitive in enumerate(primitives):
        center, size = primitive_box(primitive)
        if any(np.all(np.abs(camera - center) <= size / 2) for camera in cameras):
            blocked[index] = 10**9
    for camera, targets in sightings:
        looks += 1
        for index, primitive in enumerate(primitives):
            center, size = primitive_box(primitive)
            hits = [segment_hits_box(camera, target, center, size) for target in targets]
            hits = [hit for hit in hits if hit is not None]
            if not hits:
                continue
            if primitive["kind"] == "box" and primitive.get("category") in {"wall", "building"}:
                end = targets[-1]
                crossing = camera + min(hits) * (end - camera)
                along = 0 if size[0] >= size[1] else 1
                # The doorway spans the person's own height, wherever they stand.
                head_z = float(targets[-1][2])
                cuts.setdefault(index, []).append((float(crossing[along]), head_z - 1.75, head_z + 0.35))
            elif any(segment_hits_box(camera, target, center, size) is not None for target in targets[1:]):
                # Only the head line counts here: a table may hide a seated
                # person's middle, but nothing the scene adds may hide a face.
                blocked[index] = blocked.get(index, 0) + 1
    gone = {index for index, count in blocked.items() if count >= max(1, 0.1 * looks) or count >= 10**9}
    out = []
    for index, primitive in enumerate(primitives):
        if index in gone:
            continue
        if index not in cuts:
            out.append(primitive)
            continue
        out += cut_doorways(primitive, cuts[index], width)
    return out


def cut_doorways(primitive: dict, cuts: list[tuple[float, float, float]], width: float) -> list[dict]:
    """Split a wall slab around doorways given as (position along, bottom, top)."""
    center, size = np.array(primitive["center"]), np.array(primitive["size"])
    along = 0 if size[0] >= size[1] else 1
    low, high = center[along] - size[along] / 2, center[along] + size[along] / 2
    spans = sorted((c - width / 2, c + width / 2, z0, z1) for c, z0, z1 in cuts)
    merged = [list(spans[0])]
    for a, b, z0, z1 in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2] = min(merged[-1][2], z0)
            merged[-1][3] = max(merged[-1][3], z1)
        else:
            merged.append([a, b, z0, z1])
    z_low, z_high = center[2] - size[2] / 2, center[2] + size[2] / 2
    cursor = low
    pieces = []
    for a, b, door_low, door_high in merged:
        a, b = max(a, low), min(b, high)
        door_low = max(z_low, door_low if door_low > z_low + 0.3 else z_low)
        door_high = min(z_high, door_high)
        if a > cursor:
            pieces.append((cursor, a, z_low, z_high))
        if b > a and z_high > door_high:
            pieces.append((a, b, door_high, z_high))
        if b > a and door_low > z_low:
            pieces.append((a, b, z_low, door_low))
        cursor = max(cursor, b)
    if cursor < high:
        pieces.append((cursor, high, z_low, z_high))
    out = []
    for number, (a, b, z0, z1) in enumerate(pieces, start=1):
        if b - a < 0.05 or z1 - z0 < 0.05:
            continue
        piece_center, piece_size = center.copy(), size.copy()
        piece_center[along], piece_size[along] = (a + b) / 2, b - a
        piece_center[2], piece_size[2] = (z0 + z1) / 2, z1 - z0
        out.append(dict(primitive, name=f"{primitive['name']}_{number}", center=piece_center.tolist(), size=piece_size.tolist()))
    return out


def clear_furniture_for_people(
    primitives: list[dict], people: list[tuple[np.ndarray, str, float | None]], camera_xy: np.ndarray, clearance: float = 0.22
) -> list[dict]:
    """Nothing but a seat someone sits on may stand where a doll is.

    Where a person is, the person is right. Walls move back behind them, a
    ceiling below a head goes up above it, and any other object that overlaps
    a doll's body yields on the side facing it. A seat stays only under
    someone sitting.
    """
    out = []
    for primitive in primitives:
        category = primitive.get("category")
        if category in {"wall", "building"} and primitive["kind"] == "box":
            out.append(push_wall_back(primitive, people, camera_xy, clearance))
            continue
        center, size = primitive_box(primitive)
        low, high = center - size / 2, center + size / 2
        if category == "ceiling":
            heads = [head for xy, _pose, head in people if head is not None
                     and all(low[axis] < xy[axis] < high[axis] for axis in (0, 1))]
            if heads and low[2] < max(heads) + 0.15:
                shift = max(heads) + 0.15 - low[2]
                out.append(dict(primitive, center=[center[0], center[1], center[2] + shift]))
            else:
                out.append(primitive)
            continue
        if category == "tree" or primitive["kind"] == "cylinder":
            out.append(primitive)
            continue
        for xy, pose, head in people:
            if category in {"chair", "sofa", "bench"} and pose == "sit":
                continue
            inside = all(low[axis] - clearance < xy[axis] < high[axis] + clearance for axis in (0, 1))
            body_top = head if head is not None else 1.8
            if not inside or high[2] < 0.2 or low[2] > body_top:
                continue
            gaps = {(axis, side): abs(xy[axis] - (low if side < 0 else high)[axis]) for axis in (0, 1) for side in (-1, 1)}
            axis, side = min(gaps, key=gaps.get)
            if side < 0:
                low[axis] = xy[axis] + clearance
            else:
                high[axis] = xy[axis] - clearance
        size = high - low
        if np.any(size[:2] < 0.1):
            continue
        if primitive["kind"] == "group":
            parts = furniture_parts(primitive["category"], low, high, camera_xy)
            new_center = 0.5 * (low + high)
            out.append(dict(primitive, center=[float(new_center[0]), float(new_center[1]), 0.0], parts=parts or primitive["parts"],
                            bounds=[new_center.tolist(), size.tolist()]))
        else:
            out.append(dict(primitive, center=(0.5 * (low + high)).tolist(), size=size.tolist()))
    return out


def push_wall_back(primitive: dict, people: list[tuple[np.ndarray, str]], camera_xy: np.ndarray, clearance: float) -> dict:
    """Move a wall slab behind anyone standing in it, away from the camera."""
    center, size = np.array(primitive["center"], dtype=float), np.array(primitive["size"], dtype=float)
    thin = 0 if size[0] < size[1] else 1
    along = 1 - thin
    away = 1.0 if center[thin] >= camera_xy[thin] else -1.0
    for xy, _pose, _head in people:
        if abs(xy[along] - center[along]) > size[along] / 2:
            continue
        front = center[thin] - away * size[thin] / 2
        # Only people on the wall's camera side, or inside it, push it.
        if (xy[thin] - front) * away > -clearance and (xy[thin] - (center[thin] + away * size[thin] / 2)) * away < 0.3:
            shift = (xy[thin] + away * clearance) - front
            if shift * away > 0:
                center[thin] += shift
    return dict(primitive, center=center.tolist())

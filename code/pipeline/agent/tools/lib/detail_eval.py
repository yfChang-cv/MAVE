#!/usr/bin/env python3
"""Does the white model look like the place? Two scores the depth F (scene_eval) does not give.

    python detail_eval.py <video_dir> [...]

Scene F rewards depth agreement pixel by pixel, so a patchwork of tiles that
hugs the depth scores as well as a clean wall, and a console table is a few
percent of the pixels. These two scores look at what a viewer sees:

- edges (structure-edge F): depth discontinuities of the white model against
  those of DA3, per keyframe (steps across 3 grid pixels, matched within 2 grid pixels; a grid pixel is 2 DA3 pixels). A wall
  broken into tiles and holes makes edges the video does not have (precision);
  furniture, door frames and pillars the model lacks lose edges (recall).
- layout (layout IoU): per pixel, what the first shape hit is (floor /
  structure: walls, columns, doors, ceiling / object: furniture and the rest)
  against Mask2Former's class of the same pixel; IoU per class, and the mean.
  Mask2Former is independent of the depth the scene was built from. v4's
  unlabelled boxes ("misc") count as objects.

People pixels and sky are left out. Reads shotNN/geometry.npz (run.sh) and
shotNN/scene.json; writes shotNN/detail_eval.json and prints the scores.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

FLOOR = {"floor", "rug", "road", "ground", "grass", "sidewalk", "earth", "field", "sand", "path", "dirt track", "land"}
STRUCTURE = {"wall", "building", "ceiling", "column", "door", "windowpane", "railing", "fence", "stairs", "stairway", "step",
             "skyscraper", "house", "glass", "curtain", "screen door", "double door", "pillar", "bannister", "booth"}
IGNORE = {"?", "person", "sky"}
CLASSES = ("floor", "structure", "object")
EDGE_RATIO = 0.08  # neighbouring pixels further apart than 8 % of their depth: an edge


def group_label(name: str) -> int:
    """0 floor, 1 structure, 2 object, -1 ignore."""
    if name in IGNORE:
        return -1
    if name in FLOOR:
        return 0
    if name in STRUCTURE:
        return 1
    return 2


def group_shape(item: dict) -> int:
    kind = f"{item.get('category', '')} {item.get('label', '')} {item['name']}"
    if any(word in kind for word in ("platform", "floor", "ground", "stairs")):
        return 0
    if any(word in kind for word in ("wall", "building", "column", "pillar", "door", "ceiling", "window", "fence", "railing", "roof")):
        return 1
    return 2


def cast(origin: np.ndarray, dirs: np.ndarray, primitives: list[dict], floor: dict) -> tuple[np.ndarray, np.ndarray]:
    """First hit distance along unit rays and the primitive index hit (-1 floor, -2 nothing); exact for every
    kind in shapes (box, cylinder, wedge, ellipsoid, group)."""
    from shapes import intersect

    count = len(dirs)
    best = np.full(count, np.inf)
    owner = np.full(count, -2)
    boxes = [index for index, item in enumerate(primitives) if item["kind"] == "box"]
    if boxes:
        t, which = _cast_boxes(origin, dirs, [primitives[i] for i in boxes])
        best, owner = t, np.where(np.isfinite(t), np.array(boxes)[which], -2)
    for index, item in enumerate(primitives):
        if item["kind"] == "box":
            continue
        t = intersect(item, origin, dirs)
        closer = t < best
        best[closer] = t[closer]
        owner[closer] = index
    # Floor plane z = h + sx (x - px) + sy (y - py).
    sx, sy = floor.get("slope", [0.0, 0.0])
    px, py = floor.get("pivot", [0.0, 0.0])
    normal = np.array([-sx, -sy, 1.0])
    offset = floor.get("z", 0.0) - sx * px - sy * py
    denom = dirs @ normal
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (offset - origin @ normal) / denom
    floor_hit = (t > 0.05) & (t < best)
    best[floor_hit] = t[floor_hit]
    owner[floor_hit] = -1
    return best, owner


def _cast_boxes(origin: np.ndarray, dirs: np.ndarray, boxes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """All boxes at once (slab test, turned by yaw), on the GPU when there is one: (first hit t, index into boxes)."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    centers = torch.tensor([b["center"] for b in boxes], dtype=torch.float32, device=device)
    halves = torch.tensor([np.divide(b["size"], 2) for b in boxes], dtype=torch.float32, device=device)
    yaws = torch.tensor([float(b.get("yaw", 0.0)) for b in boxes], dtype=torch.float32, device=device)
    c, s_ = torch.cos(yaws)[:, None], torch.sin(yaws)[:, None]
    d = torch.tensor(dirs, dtype=torch.float32, device=device)
    o = torch.tensor(origin, dtype=torch.float32, device=device)
    best = torch.full((len(dirs),), float("inf"), device=device)
    which = torch.zeros(len(dirs), dtype=torch.long, device=device)
    for start in range(0, len(boxes), 64):
        sl = slice(start, start + 64)
        rel = o[None] - centers[sl]                                        # (b, 3)
        ox = c[sl] * rel[:, :1] + s_[sl] * rel[:, 1:2]                     # (b, 1)
        oy = -s_[sl] * rel[:, :1] + c[sl] * rel[:, 1:2]
        oz = rel[:, 2:3]
        dx = c[sl] * d[None, :, 0] + s_[sl] * d[None, :, 1]                # (b, n)
        dy = -s_[sl] * d[None, :, 0] + c[sl] * d[None, :, 1]
        dz = d[None, :, 2].expand_as(dx)
        near = torch.zeros_like(dx)
        far = torch.full_like(dx, float("inf"))
        for oo, dd, hh in ((ox, dx, halves[sl, 0:1]), (oy, dy, halves[sl, 1:2]), (oz, dz, halves[sl, 2:3])):
            inv = 1.0 / torch.where(dd.abs() < 1e-12, torch.full_like(dd, 1e-12), dd)
            t1, t2 = (-hh - oo) * inv, (hh - oo) * inv
            near = torch.maximum(near, torch.minimum(t1, t2))
            far = torch.minimum(far, torch.maximum(t1, t2))
        hit = (far >= near) & (near > 0.05)
        t = torch.where(hit, near, torch.full_like(near, float("inf")))
        value, index = t.min(dim=0)
        closer = value < best
        best = torch.where(closer, value, best)
        which = torch.where(closer, index + start, which)
    return best.cpu().numpy().astype(np.float64), which.cpu().numpy()


def edges(distance: np.ndarray, valid: np.ndarray, span: int = 3) -> np.ndarray:
    """Depth steps across `span` grid pixels (DA3 ramps an edge over a few pixels; a box edge is one step)."""
    out = np.zeros(distance.shape, dtype=bool)
    for axis in (0, 1):
        a = distance
        b = np.roll(distance, -span, axis=axis)
        both = valid & np.roll(valid, -span, axis=axis) & np.isfinite(a) & np.isfinite(b)
        with np.errstate(invalid="ignore"):
            jump = both & (np.abs(a - b) > np.maximum(EDGE_RATIO * np.minimum(a, b), 0.1))
        if axis == 0:
            jump[-span:, :] = False
        else:
            jump[:, -span:] = False
        out |= jump
    return out


def evaluate_shot(shot_dir: Path, every: int = 3) -> dict:
    geo = dict(np.load(shot_dir / "geometry.npz"))
    payload = json.loads((shot_dir / "scene.json").read_text())
    result, maps = score(geo, payload["primitives"], payload.get("floor") or {"z": payload.get("floor_z", 0.0)}, every)
    (shot_dir / "detail_eval.json").write_text(json.dumps(result, indent=1))
    # For comparing runs pixel by pixel (inspect.py --before): which shape got which pixel right.
    np.savez_compressed(shot_dir / "detail_maps.npz", **maps)
    return result


def score(geo: dict, primitives: list[dict], floor: dict, every: int = 3) -> tuple[dict, dict]:
    """All detail scores of a list of shapes against a shot's geometry, in seconds and without Blender:
    what auto.py uses to verify scene edits before keeping them."""
    from scipy import ndimage

    shape_group = np.array([group_shape(item) for item in primitives] + [0], dtype=int)  # last: floor
    label_group = np.array([group_label(str(name)) for name in geo["label_names"]], dtype=int)
    match = miss_model = ref_hit = ref_total = 0
    inter, union, model_area, ref_area = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    # Per shape: pixels where it is the first hit and its class is the video's class there.
    agree = np.zeros(len(primitives) + 1)
    valid_total = 0
    right_maps, owner_maps = [], []
    # Per shape: pixels where it stands in front of what the video sees (by more than max(0.15 m, 8 %)).
    ahead = np.zeros(len(primitives) + 1)
    # Depth agreement with DA3 (render-free stand-in for scene_eval's F against DA3 + Pi3): within max(0.15 m, 8 %).
    near_total = front_total = hit_total = 0
    for view in range(0, len(geo["keys"]), every):
        points = geo["points"][view].astype(np.float64)
        origin = geo["cams"][view].astype(np.float64)
        rays = points - origin
        reference = np.linalg.norm(rays, axis=-1)
        dirs = (rays / np.maximum(reference[..., None], 1e-6)).reshape(-1, 3)
        model, hit = cast(origin, dirs, primitives, floor)
        model = model.reshape(reference.shape)
        hit = hit.reshape(reference.shape)
        people = ndimage.binary_dilation(geo["people"][view], iterations=2)
        ref_group = label_group[geo["labels"][view]]
        # Far and grazing pixels (ceiling, the floor near the horizon) change depth fast from pixel to pixel
        # and would read as edges everywhere: keep the working range of the shot.
        reach = float(np.clip(3.0 * np.median(reference), 6.0, 40.0))
        valid = ~people & (ref_group >= 0) & (reference < reach) & (model < 1.5 * reach)
        # Edges: the model's and DA3's, each matched to the other within one grid pixel.
        model_edges = edges(model, valid)
        ref_edges = edges(reference, valid)
        near_ref = ndimage.binary_dilation(ref_edges, iterations=2)
        near_model = ndimage.binary_dilation(model_edges, iterations=2)
        match += int((model_edges & near_ref).sum())
        miss_model += int((model_edges & ~near_ref).sum())
        ref_hit += int((ref_edges & near_model).sum())
        ref_total += int(ref_edges.sum())
        # Layout: class of the first shape hit against Mask2Former's class.
        model_group = np.where(hit == -2, -1, np.where(hit == -1, 0, shape_group[np.clip(hit, 0, None)]))
        owner = np.where(hit >= 0, hit, len(primitives))
        right = valid & (model_group == ref_group) & (hit >= 0)
        np.add.at(agree, owner[right], 1)
        tau = np.maximum(0.15, 0.08 * reference)
        in_front = valid & (hit >= 0) & (model < reference - tau)
        np.add.at(ahead, owner[in_front], 1)
        modelled = valid & np.isfinite(model)
        near_total += int((modelled & (np.abs(model - reference) <= tau)).sum())
        front_total += int(in_front.sum())
        hit_total += int(modelled.sum())
        right_maps.append(right)
        owner_maps.append(owner.astype(np.int16))
        valid_total += int(valid.sum())
        for k in range(3):
            a = valid & (model_group == k)
            b = valid & (ref_group == k)
            inter[k] += (a & b).sum()
            union[k] += (a | b).sum()
            model_area[k] += a.sum()
            ref_area[k] += b.sum()
    precision = match / max(match + miss_model, 1)
    recall = ref_hit / max(ref_total, 1)
    iou = inter / np.maximum(union, 1)
    depth_p, depth_r = near_total / max(hit_total, 1), near_total / max(valid_total, 1)
    result = {"depth": {"precision": round(depth_p, 3), "recall": round(depth_r, 3),
                        "f": round(2 * depth_p * depth_r / max(depth_p + depth_r, 1e-9), 3),
                        "front": round(front_total / max(valid_total, 1), 4)},
              "edges": {"precision": round(precision, 3), "recall": round(recall, 3),
                        "f": round(2 * precision * recall / max(precision + recall, 1e-9), 3)},
              "layout": {name: round(float(value), 3) for name, value in zip(CLASSES, iou)} | {"mean": round(float(iou.mean()), 3)},
              # Objects: how much of what the model calls objects is an object in the video, and how much of the video's objects it has.
              "objects": {"precision": round(float(inter[2] / max(model_area[2], 1)), 3), "recall": round(float(inter[2] / max(ref_area[2], 1)), 3)},
              "shapes": len(primitives),
              # Shapes standing in front of what the video sees (share of scored pixels).
              "front_by_shape": {primitives[i]["name"]: round(float(ahead[i] / max(valid_total, 1)), 4)
                                 for i in np.argsort(-ahead)[:8] if i < len(primitives) and ahead[i] / max(valid_total, 1) >= 0.002},
              # Share of the scored pixels each shape gets right (its class agrees with the video's there).
              "agree_by_shape": {item["name"]: round(float(agree[i] / max(valid_total, 1)), 4)
                                 for i, item in enumerate(primitives) if agree[i] > 0}}
    maps = {"right": np.stack(right_maps), "owner": np.stack(owner_maps),
            "names": np.array([item["name"] for item in primitives] + ["(none)"]), "valid_total": valid_total}
    return result, maps


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        for shot_dir in sorted(Path(arg).glob("shot*")):
            print(arg, shot_dir.name, json.dumps(evaluate_shot(shot_dir)))

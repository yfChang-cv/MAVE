"""Score a shot's static scene against DA3 depth on keyframes (no second depth model).

The white model (boxes, cylinders and the floor plane) is ray cast from each
keyframe's camera and compared pixel by pixel to DA3:

- precision: of the pixels where the model shows a surface, the share at the
  reference depth (within tau = max(0.15 m, 8 %));
- recall: of the static pixels with a reference surface, the share the model
  shows at that depth; split into ground, structure (walls, buildings,
  ceiling) and objects by Mask2Former labels;
- front: of the model's pixels, the share with a surface in front of what the
  camera saw (something that is not there; it hides what is behind);
- hidden: of the person pixels, the share the scene covers.

Static pixels: no people, sky or depth edges, confident, nearer than the range
the scene is built for. Plus counts of the shapes themselves.

This is an internal fit check for observe / fuse. Official quality numbers for
the paper live in MAVEBench (`code/eval`), not here.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SKIP = {"sky", "person", "animal"}
KINDS = ("ground", "structure", "objects")


def unpack(packed: np.ndarray, height: int, width: int, size: tuple[int, int]) -> np.ndarray:
    import cv2

    eval_size = (320, int(round(height * 320 / width)))
    mask = np.unpackbits(packed)[: eval_size[0] * eval_size[1]].reshape(eval_size[1], eval_size[0])
    return cv2.resize(mask, (size[1], size[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def floating_shapes(primitives: list[dict], shape_parts) -> int:
    """Shapes meant to stand that touch neither the floor nor another shape's top."""
    from scene import FLOATING

    boxes = [(p, *zip(*[(lo, hi) for lo, hi in shape_parts(p)[0]])) for p in primitives if shape_parts(p)[0]]
    extents = []
    for primitive, lows, highs in boxes:
        extents.append((primitive, np.min(lows, axis=0), np.max(highs, axis=0)))
    count = 0
    for primitive, lo, hi in extents:
        if primitive.get("category") in {"wall", "building", "ceiling"} | FLOATING or lo[2] < 0.25:
            continue
        resting = any(other is not primitive and abs(lo[2] - ohi[2]) < 0.15 and np.all(lo[:2] < ohi[:2]) and np.all(hi[:2] > olo[:2])
                      for other, olo, ohi in extents)
        count += not resting
    return count


def tolerance(d):
    return np.maximum(0.15, 0.08 * d)


def evaluate_scene(primitives: list[dict], frames: np.ndarray, keys: list[int], depth: np.ndarray,
                   conf: np.ndarray, key_masks: np.ndarray, Ks: np.ndarray, frame_K: np.ndarray, cams: np.ndarray,
                   tracks: dict, max_range: float, floor: dict | float = 0.0) -> dict:
    """Scores of one shot's scene against DA3 on keyframes.

    depth/conf/key_masks are DA3 (in metres) and the static masks on keyframes;
    frame_K is per frame at DA3 resolution, cams per frame.
    """
    import torch
    from scipy import ndimage

    from scene_objects import segment_views
    from scene import FLOOR_LABELS, RAY_STEP, Caster, group_of, shape_parts

    height, width = depth.shape[1:]
    image_h, image_w = frames.shape[1:3]
    position = {frame: view for view, frame in enumerate(keys)}

    fit_keys = [keys[i] for i in np.linspace(0, len(keys) - 1, min(12, len(keys))).round().astype(int)]
    da3_views = [(frame, depth[position[frame]], conf[position[frame]], None) for frame in fit_keys]
    # The floor plane, tilted or not: z = h + sx (x - cx) + sy (y - cy).
    if not isinstance(floor, dict):
        floor = {"z": float(floor), "slope": [0.0, 0.0], "pivot": [0.0, 0.0]}
    (sx, sy), (cx, cy), h = floor["slope"], floor["pivot"], floor["z"]
    shapes = primitives + [None]

    def score(views: list, tag: str) -> dict:
        """Precision / recall of the shapes against one reference depth per view:
        (frame, depth, conf, trusted pixels or None for all)."""
        frame_ids = [frame for frame, _, _, _ in views]
        labels = segment_views([frames[i] for i in frame_ids], (height, width))
        caster = Caster(frame_K[frame_ids], cams[frame_ids], (height, width))
        sums = {key: 0.0 for key in ("model", "match", "front", "valid", "person", "hidden")}
        categories = [shape.get("category", "misc") for shape in shapes[:-1]] + ["floor"]
        front_by: dict = {}
        by_kind = {kind: [0.0, 0.0] for kind in KINDS}
        debug = {}
        for view, (frame, d, c, trusted) in enumerate(views):
            segmentation, info = labels[view]
            kind = np.full((height, width), -1, dtype=np.int8)
            skip = np.zeros((height, width), dtype=bool)
            for entry in info:
                region = segmentation == entry["id"]
                if entry["label"] in SKIP:
                    skip |= region
                elif entry["label"] in FLOOR_LABELS:
                    kind[region] = 0
                elif group_of(entry["label"]) in {"wall", "building", "ceiling"}:
                    kind[region] = 1
                else:
                    kind[region] = 2
            people = np.zeros((height, width), dtype=bool)
            for track in tracks.values():
                if frame in track["eval"]:
                    people |= unpack(track["eval"][frame], image_h, image_w, (height, width))
            grad_y, grad_x = np.gradient(d)
            static = (c >= np.percentile(c, 30)) & (d > 0.05) & (d < max_range) & (np.hypot(grad_x, grad_y) < 0.04 * d)
            static &= ~skip & ~ndimage.binary_dilation(people, iterations=3)
            if trusted is not None:
                static &= trusted
            person = ndimage.binary_erosion(people, iterations=1)

            t = torch.full((caster.dirs[view].shape[0],), float("inf"), device="cuda")
            owner = torch.full((caster.dirs[view].shape[0],), -1, dtype=torch.long, device="cuda")
            for start in range(0, len(primitives), 256):
                chunk_t, chunk_owner = caster.depth(view, primitives[start : start + 256]).min(dim=0)
                closer = chunk_t < t
                owner = torch.where(closer, chunk_owner + start, owner)
                t = torch.where(closer, chunk_t, t)
            o, rays = caster.origins[view], caster.dirs[view]
            along = -sx * rays[:, 0] - sy * rays[:, 1] + rays[:, 2]
            plane_t = (h - sx * cx - sy * cy - (-sx * o[0] - sy * o[1] + o[2])) / torch.where(along.abs() < 1e-9, torch.full_like(along, 1e-9), along)
            plane_t = torch.where(plane_t > 0.05, plane_t, torch.full_like(plane_t, float("inf")))
            closer = plane_t < t
            owner = torch.where(closer, torch.full_like(owner, len(primitives)), owner)
            t = torch.where(closer, plane_t, t)
            grid = (len(range(0, height, RAY_STEP)), len(range(0, width, RAY_STEP)))
            t = t.cpu().numpy().reshape(grid)
            owner = owner.cpu().numpy().reshape(grid)
            sub = (slice(None, None, RAY_STEP), slice(None, None, RAY_STEP))
            d, static, person, kind = d[sub], static[sub], person[sub], kind[sub]
            tau = tolerance(d)
            hit = np.isfinite(t)
            match = static & hit & (np.abs(t - d) < tau)
            sums["model"] += float((static & hit).sum())
            sums["match"] += float(match.sum())
            front = static & hit & (t < d - tau)
            sums["front"] += float(front.sum())
            for number in owner[front]:
                front_by[categories[number]] = front_by.get(categories[number], 0) + 1
            sums["valid"] += float(static.sum())
            sums["person"] += float(person.sum())
            sums["hidden"] += float((person & hit & (t < d - tau)).sum())
            if os.environ.get("SCENE_EVAL_DEBUG"):
                world = (caster.origins[view][None] + caster.dirs[view] * torch.tensor(d.ravel(), device="cuda")[:, None]).cpu().numpy()
                debug[str(frame)] = np.concatenate([np.stack([d, np.where(hit, t, 0.0), static, person, kind]),
                                                    world.T.reshape(3, *d.shape)]).astype(np.float32)
            for number, name in enumerate(KINDS):
                by_kind[name][0] += float((match & (kind == number)).sum())
                by_kind[name][1] += float((static & (kind == number)).sum())
        if debug:
            folder = Path(os.environ["SCENE_EVAL_DEBUG"])
            np.savez_compressed(folder / f"{os.environ.get('SCENE_EVAL_NAME', 'shot')}_{tag}.npz", **debug)
        precision = sums["match"] / max(sums["model"], 1.0)
        recall = sums["match"] / max(sums["valid"], 1.0)
        return {
            "f": round(2 * precision * recall / max(precision + recall, 1e-9), 3),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "front": round(sums["front"] / max(sums["model"], 1.0), 3),
            "hidden": round(sums["hidden"] / max(sums["person"], 1.0), 3) if sums["person"] else None,
            "recall_kind": {name: round(m / v, 3) if v > 0 else None for name, (m, v) in by_kind.items()},
            "share_kind": {name: round(v / max(sums["valid"], 1.0), 3) for name, (_, v) in by_kind.items()},
            # Share of the front pixels per category of the shape in front (the worst few).
            "front_by": {name: round(n / max(sums["model"], 1.0), 3)
                         for name, n in sorted(front_by.items(), key=lambda item: -item[1])[:4]},
        }

    out = score(da3_views, "da3")
    out.update({
        "frames": len(fit_keys),
        "shapes": len(primitives),
        "wall_pieces": sum(p.get("category") in {"wall", "building"} for p in primitives),
        "floating": floating_shapes(primitives, shape_parts),
    })
    return out

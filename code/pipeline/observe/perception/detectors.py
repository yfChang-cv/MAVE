"""Batch pipeline v2: target video in, white model out.

The video is split at hard cuts and every shot is fitted on its own:

- camera path and lens come from Depth Anything 3 (metric scale), so dolly,
  pan, tilt, height and the high or low angle all follow the source shot;
- the static scene is fused from DA3 depth and rebuilt from boxes and
  cylinders, so walls, tables, pillars and buildings sit where they are in the
  source, at blockout detail;
- people are found with RT-DETR, placed with DA3 depth (this works when the
  feet are out of frame) and tracked on the ground. DINOv2 features tie
  tracks to one identity across the whole video. Every identity is the same
  rigged doll in one solid color of its own (the VDN pipeline's palette, in
  its order), standing, sitting or crouching by the height of its head.

    ./run_v2.sh assets/targets/*.mp4 --output output/v2
    ./run_v2.sh --input-dir assets/targets --output output/v2

One folder per video: one sub folder per shot (scene.json, .blend, white-model
mp4, side-by-side compare mp4), report.json with shots and identities, plus
the shots joined back into one white-model mp4 and one compare mp4 at the
source frame rate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np


_HERE = Path(__file__).resolve().parent
BUILD = _HERE / "build_blockout.py"
BLENDER = os.environ.get("BLENDER") or str(_HERE / "bin" / "blender")
FFMPEG = os.environ.get("FFMPEG") or str(_HERE / "bin" / "ffmpeg")
# Paths come from env.sh (or the environment); no machine-local defaults here.
DA3_SRC = os.environ.get("DA3_SRC", "")
DA3_MODEL = os.environ.get("DA3_MODEL", "")
DETR_MODEL = os.environ.get("DETR_MODEL", "")
DINO_MODEL = os.environ.get("DINO_MODEL", "")

LOAD_WIDTH = 1280
MAX_VIEWS = 64
MIN_SHOT_FRAMES = 6
FALLBACK_CAMERA_HEIGHT = 1.6
PERSON_LABELS = {"person"}
VEHICLE_LABELS = {"car", "truck", "bus"}
CV_TO_BLENDER = np.diag([1.0, -1.0, -1.0])
# Doll colors in the order h3_vdn_whitebox's planner assigns them (sRGB).
PALETTE = [
    ("pastel blue", (0.56, 0.74, 0.93)), ("pastel coral", (0.96, 0.59, 0.53)),
    ("pastel yellow", (0.98, 0.88, 0.52)), ("pastel lavender", (0.76, 0.68, 0.90)),
    ("pastel mint", (0.62, 0.90, 0.78)), ("pastel orange", (1.00, 0.74, 0.50)),
    ("pastel cyan", (0.58, 0.88, 0.94)), ("pastel rose", (0.96, 0.66, 0.78)),
    ("slate blue", (0.42, 0.40, 0.80)), ("brick red", (0.71, 0.32, 0.23)),
    ("mustard yellow", (0.84, 0.67, 0.16)), ("deep violet", (0.36, 0.18, 0.56)),
    ("forest green", (0.18, 0.49, 0.20)), ("burnt orange", (0.80, 0.33, 0.00)),
    ("teal", (0.00, 0.50, 0.50)), ("magenta", (0.76, 0.09, 0.36)),
]
# Head height above the floor that separates the pose presets (m).
SIT_BELOW = 1.45
# Box top to ankle (plus 7 cm to the sole) of a standing adult, for the scale fix.
PERSON_SPAN = 1.62
# Adult proportions (m) for ranging a person by apparent size.
HEAD_TO_SHOULDER = 0.28
SHOULDER_TO_HIP = 0.50
# Similarity two non-overlapping tracks of the same shot need to be one person.
SAME_SHOT_MERGE = 0.70
CROUCH_BELOW = 1.0

# "objects": one whole primitive per segmented object; "voxels": coarse blocks only.
SCENE_MODE = os.environ.get("SCENE_MODE", "objects")

_MODELS: dict[str, object] = {}


# ---------------------------------------------------------------- video io


def read_video(path: Path) -> tuple[np.ndarray, float]:
    meta = iio.immeta(path, plugin="pyav")
    fps = float(meta.get("fps") or 24.0)
    frames = []
    for frame in iio.imiter(path, plugin="pyav"):
        height, width = frame.shape[:2]
        if width > LOAD_WIDTH:
            size = (LOAD_WIDTH, int(round(height * LOAD_WIDTH / width)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        frames.append(frame)
    return np.stack(frames), fps


def split_shots(frames: np.ndarray) -> list[tuple[int, int]]:
    """Hard cuts from color histogram jumps. Returns [start, end) per shot."""
    hists = []
    for frame in frames:
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        hists.append(hist / max(hist.sum(), 1.0))
    jumps = np.zeros(len(frames))
    for index in range(1, len(frames)):
        jumps[index] = 0.5 * float(np.abs(hists[index] - hists[index - 1]).sum())
    cuts = [0]
    for index in range(1, len(frames)):
        window = np.concatenate([jumps[max(1, index - 8) : index], jumps[index + 1 : index + 9]])
        local = float(np.median(window)) if len(window) else 0.0
        if jumps[index] > 0.3 and jumps[index] > 4.0 * local + 0.05 and index - cuts[-1] >= MIN_SHOT_FRAMES:
            cuts.append(index)
    cuts.append(len(frames))
    shots = list(zip(cuts[:-1], cuts[1:]))
    # A tail too short to fit joins the shot before it.
    if len(shots) > 1 and shots[-1][1] - shots[-1][0] < MIN_SHOT_FRAMES:
        shots[-2] = (shots[-2][0], shots[-1][1])
        shots.pop()
    return shots


# ---------------------------------------------------------------- models


def da3():
    if "da3" not in _MODELS:
        sys.path.insert(0, DA3_SRC)
        from depth_anything_3.api import DepthAnything3

        _MODELS["da3"] = DepthAnything3.from_pretrained(DA3_MODEL).to("cuda").eval()
    return _MODELS["da3"]


def detr():
    if "detr" not in _MODELS:
        import torch
        from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

        processor = AutoImageProcessor.from_pretrained(DETR_MODEL)
        model = RTDetrV2ForObjectDetection.from_pretrained(DETR_MODEL).to("cuda").eval()
        _MODELS["detr"] = (processor, model, torch)
    return _MODELS["detr"]


def detect(images: list[np.ndarray], threshold: float = 0.5) -> list[list[dict]]:
    processor, model, torch = detr()
    found: list[list[dict]] = []
    for start in range(0, len(images), 16):
        batch = images[start : start + 16]
        inputs = processor(images=batch, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
        sizes = torch.tensor([image.shape[:2] for image in batch], device="cuda")
        results = processor.post_process_object_detection(outputs, threshold=threshold, target_sizes=sizes)
        for result in results:
            items = []
            for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
                name = model.config.id2label[int(label)]
                if name in PERSON_LABELS:
                    kind = "person"
                elif name in VEHICLE_LABELS:
                    kind = "vehicle"
                else:
                    continue
                x0, y0, x1, y1 = [float(value) for value in box.tolist()]
                items.append({"kind": kind, "box": [x0, y0, x1, y1], "score": float(score)})
            found.append(suppress(items))
    return found


def box_iou(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1e-6)


def contained(inner: list[float], outer: list[float]) -> float:
    """Share of inner's area that lies inside outer."""
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return w * h / max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-6)


def same_head(inner: list[float], outer: list[float]) -> bool:
    height = outer[3] - outer[1]
    width = outer[2] - outer[0]
    return abs(inner[1] - outer[1]) < 0.1 * height and abs((inner[0] + inner[2]) - (outer[0] + outer[2])) / 2 < 0.25 * width


def suppress(items: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for item in sorted(items, key=lambda entry: entry["score"], reverse=True):
        if any(other["kind"] == item["kind"] and box_iou(item["box"], other["box"]) > 0.6 for other in kept):
            continue
        # A half-body box inside a full-body box of the same person is the same
        # person: same head, so the tops and the middles line up. A head in the
        # back row inside a front-row box does not, and stays.
        if item["kind"] == "person" and any(
            other["kind"] == "person" and contained(item["box"], other["box"]) > 0.8 and same_head(item["box"], other["box"])
            for other in kept
        ):
            continue
        kept.append(item)
    return kept


def dino():
    if "dino" not in _MODELS:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        processor = AutoImageProcessor.from_pretrained(DINO_MODEL)
        model = AutoModel.from_pretrained(DINO_MODEL).to("cuda").eval()
        _MODELS["dino"] = (processor, model, torch)
    return _MODELS["dino"]


def band_color(crop: np.ndarray, top: float, bottom: float) -> np.ndarray:
    """Median sRGB (0..1) of the middle of a horizontal band of a person crop."""
    height, width = crop.shape[:2]
    band = crop[int(top * height) : max(int(top * height) + 1, int(bottom * height)), int(0.35 * width) : max(1, int(0.65 * width))]
    return np.median(band.reshape(-1, 3), axis=0) / 255.0


def describe_people(frames: list[np.ndarray], detections: list[list[dict]]) -> None:
    """Adds an appearance embedding and a chest color (a weak identity cue only) to each person box."""
    processor, model, torch = dino()
    crops, owners = [], []
    for frame, items in zip(frames, detections):
        height, width = frame.shape[:2]
        for item in items:
            if item["kind"] != "person":
                continue
            x0, y0, x1, y1 = item["box"]
            crop = frame[max(0, int(y0)) : min(height, int(y1) + 1), max(0, int(x0)) : min(width, int(x1) + 1)]
            if crop.shape[0] < 8 or crop.shape[1] < 4:
                continue
            if y1 < 0.97 * height:
                item["top_rgb"] = band_color(crop, 0.22, 0.48)
                item["bottom_rgb"] = band_color(crop, 0.62, 0.88)
            else:
                # Cut off by the frame bottom: a close-up, so the chest sits low in the box.
                item["top_rgb"] = band_color(crop, 0.62, 0.95)
                item["bottom_rgb"] = None
            crops.append(crop)
            owners.append(item)
    for start in range(0, len(crops), 64):
        inputs = processor(images=crops[start : start + 64], return_tensors="pt").to("cuda")
        with torch.no_grad():
            features = model(**inputs).pooler_output
        features = torch.nn.functional.normalize(features, dim=-1).cpu().numpy()
        for item, feature in zip(owners[start : start + 64], features):
            item["embedding"] = feature


# ---------------------------------------------------------------- geometry


class Laps:
    """Seconds spent per named stage, for the report: lap("name") closes a stage."""

    def __init__(self) -> None:
        import time

        self._clock = time.perf_counter
        self._last = self._clock()
        self.times: dict[str, float] = {}

    def __call__(self, name: str) -> None:
        now = self._clock()
        self.times[name] = round(self.times.get(name, 0.0) + now - self._last, 2)
        self._last = now

    def done(self) -> dict[str, float]:
        self("rest")
        return self.times


def keyframe_indices(count: int) -> list[int]:
    stride = max(1, math.ceil(count / MAX_VIEWS))
    indices = list(range(0, count, stride))
    if indices[-1] != count - 1:
        indices.append(count - 1)
    return indices


def unproject(depth: np.ndarray, K: np.ndarray, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
    x = (us - K[0, 2]) / K[0, 0]
    y = (vs - K[1, 2]) / K[1, 1]
    return np.stack([x * depth, y * depth, depth], axis=-1)


def estimate_up(depth: np.ndarray, masks: np.ndarray, Ks: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Gravity from the scene's horizontal surfaces, starting from the cameras' up.

    Floors, tables and ceilings share one normal. Starting from the mean
    camera up, the mode of nearby surface normals is gravity, which keeps a
    steep low or high angle shot from tilting the whole world.
    """
    up = -c2w[:, :3, 1].mean(axis=0)
    up /= np.linalg.norm(up)
    normals = []
    for view in range(0, len(depth), max(1, len(depth) // 12)):
        height, width = depth[view].shape
        vs, us = np.mgrid[0:height, 0:width]
        cam = unproject(depth[view], Ks[view], us.astype(np.float64), vs.astype(np.float64))
        normal = np.cross(cam[1:-1, 2:] - cam[1:-1, :-2], cam[2:, 1:-1] - cam[:-2, 1:-1])
        length = np.linalg.norm(normal, axis=-1)
        keep = masks[view][1:-1, 1:-1] & (length > 1e-9)
        normal = (normal[keep] / length[keep][:, None])[::5] @ c2w[view][:3, :3].T
        normals.append(normal)
    normals = np.concatenate(normals) if normals else np.zeros((0, 3))
    if len(normals) < 500:
        return up
    normals *= np.sign(normals @ up)[:, None]
    guess = up
    for cone in (50, 30, 15, 10):
        near = normals[normals @ guess > math.cos(math.radians(cone))]
        if len(near) < 300:
            break
        guess = near.mean(axis=0)
        guess /= np.linalg.norm(guess)
    # Film cameras tilt but almost never roll: keep the cameras' right axis
    # level and take only the pitch from the surfaces, at most 35 degrees.
    right = c2w[:, :3, 0].mean(axis=0)
    right /= np.linalg.norm(right)
    guess = guess - (guess @ right) * right
    guess /= max(np.linalg.norm(guess), 1e-9)
    angle = math.degrees(math.acos(float(np.clip(guess @ up, -1.0, 1.0))))
    if angle > 35:
        return up
    return guess


def ransac_plane(points: np.ndarray, up: np.ndarray, rng: np.random.Generator, tolerance: float):
    best = None
    best_count = 0
    for _ in range(400):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        if normal @ up < 0:
            normal = -normal
        if normal @ up < math.cos(math.radians(25)):
            continue
        count = int((np.abs(points @ normal - a @ normal) < tolerance).sum())
        if count > best_count:
            best_count = count
            best = (normal, float(a @ normal))
    if best is None or best_count < max(300, 0.04 * len(points)):
        return None
    normal, offset = best
    inliers = points[np.abs(points @ normal - offset) < tolerance]
    center = inliers.mean(axis=0)
    _, _, vh = np.linalg.svd(inliers - center, full_matrices=False)
    refined = vh[2] if vh[2] @ up > 0 else -vh[2]
    if refined @ up > math.cos(math.radians(25)):
        normal = refined
    return normal, float(center @ normal), len(inliers)


def fit_ground(points: np.ndarray, up: np.ndarray, centers: np.ndarray, rng: np.random.Generator):
    """Floor plane n.p = d below the cameras, or None when no floor is seen.

    Desk tops and steps are horizontal too, so a plane only counts as the
    floor when almost nothing of the scene lies below it. Otherwise the search
    goes on under it.
    """
    height_all = points @ up
    ceiling = float(np.min(centers @ up)) - 0.3
    tolerance = max(0.03, 0.006 * float(np.median(np.abs(height_all - ceiling))))
    for _ in range(3):
        below = points[points @ up < ceiling]
        if len(below) < 400:
            return None
        if len(below) > 60000:
            below = below[rng.choice(len(below), 60000, replace=False)]
        plane = ransac_plane(below, up, rng, tolerance)
        if plane is None:
            return None
        normal, offset, hits = plane
        under = float(np.mean(points @ normal < offset - 3 * tolerance))
        if under < 0.02:
            return plane
        ceiling = offset - 3 * tolerance
    return None


def floor_from_feet(spots: list[dict], up: np.ndarray) -> float | None:
    """Floor height along up from the ankles ViTPose saw, when they agree."""
    feet = [float(spot["foot_da3"] @ up) for spot in spots if spot.get("foot_da3") is not None]
    if len(feet) < 2:
        return None
    low, high = np.percentile(feet, [25, 75])
    if high - low > 0.2:
        return None
    return float(np.median(feet))


def people_level(spots_per_view: list[list[dict]], up: np.ndarray) -> float | None:
    """Floor height from heads of people whose legs say they stand or sit."""
    head_above_floor = {"stand": 1.70, "sit": 1.28}
    levels = [
        float(spot["top_da3"] @ up) - head_above_floor[spot["leg_pose"]]
        for spots in spots_per_view for spot in spots
        if spot["kind"] == "person" and spot["leg_pose"] in head_above_floor and not spot["top_cut"]
    ]
    return float(np.median(levels)) if len(levels) >= 2 else None


def world_frame(normal: np.ndarray, offset: float, first_c2w: np.ndarray) -> np.ndarray:
    """4x4 from DA3 world to ours: z up off the floor, y along the first camera's view."""
    z = normal / np.linalg.norm(normal)
    forward = first_c2w[:3, 2] - (first_c2w[:3, 2] @ z) * z
    if np.linalg.norm(forward) < 1e-3:
        forward = -first_c2w[:3, 1] - (-first_c2w[:3, 1] @ z) * z
    y = forward / np.linalg.norm(forward)
    x = np.cross(y, z)
    rotation = np.stack([x, y, z])
    origin = first_c2w[:3, 3] - (first_c2w[:3, 3] @ z - offset) * z
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ origin
    return transform


def manhattan_yaw(depth: np.ndarray, masks: np.ndarray, Ks: np.ndarray, cams: np.ndarray) -> float:
    """Yaw that turns the dominant wall directions onto the x and y axes."""
    angles, weights = [], []
    for view in range(0, len(depth), max(1, len(depth) // 16)):
        height, width = depth[view].shape
        vs, us = np.mgrid[0:height, 0:width]
        cam = unproject(depth[view], Ks[view], us.astype(np.float64), vs.astype(np.float64))
        du = cam[1:-1, 2:] - cam[1:-1, :-2]
        dv = cam[2:, 1:-1] - cam[:-2, 1:-1]
        normal = np.cross(du, dv)
        length = np.linalg.norm(normal, axis=-1)
        keep = masks[view][1:-1, 1:-1] & (length > 1e-9)
        normal = normal[keep] / length[keep][:, None]
        normal = normal[::7] @ cams[view][:3, :3].T
        horizontal = np.abs(normal[:, 2]) < 0.2
        angles.append(np.arctan2(normal[horizontal, 1], normal[horizontal, 0]))
        weights.append(np.hypot(normal[horizontal, 0], normal[horizontal, 1]))
    angles = np.concatenate(angles) if angles else np.zeros(0)
    if len(angles) < 200:
        return 0.0
    # Fourfold symmetry: walls at right angles vote for the same yaw.
    vote = np.sum(np.concatenate(weights) * np.exp(4j * angles))
    if abs(vote) < 0.15 * len(angles):
        return 0.0
    return float(np.angle(vote) / 4.0)


def tsdf_volume(
    depth: np.ndarray,
    masks: np.ndarray,
    weights: np.ndarray,
    Ks: np.ndarray,
    cams: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    voxel: float,
) -> np.ndarray:
    """Fuse depth maps into a TSDF on the GPU. Returns a bool grid of solid cells.

    Free space seen through by any view carves away the noise one view adds,
    and a cell counts as solid when it lies just behind a fused surface.
    """
    import torch

    device = "cuda"
    dims = np.ceil((high - low) / voxel).astype(int) + 1
    # DA3 depth wobbles by a few percent between views; a band thinner than
    # that flips sign from view to view and the solid comes out full of holes.
    trunc = max(3.0 * voxel, 0.05 * float(np.median(depth)))
    axes = [torch.arange(n, device=device, dtype=torch.float32) * voxel + float(o) + 0.5 * voxel for n, o in zip(dims, low)]
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    del gx, gy, gz
    tsdf = torch.ones(grid.shape[0], device=device)
    weight = torch.zeros(grid.shape[0], device=device)
    height, width = depth.shape[1:]
    for view in range(len(depth)):
        w2c = torch.tensor(np.linalg.inv(cams[view]), device=device, dtype=torch.float32)
        cam = grid @ w2c[:3, :3].T + w2c[:3, 3]
        z = cam[:, 2]
        K = Ks[view]
        u = torch.round(cam[:, 0] / z.clamp(min=1e-6) * float(K[0, 0]) + float(K[0, 2])).long()
        v = torch.round(cam[:, 1] / z.clamp(min=1e-6) * float(K[1, 1]) + float(K[1, 2])).long()
        inside = (z > 0.05) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        index = torch.nonzero(inside).squeeze(1)
        flat = v[index] * width + u[index]
        d = torch.as_tensor(depth[view], device=device).reshape(-1)[flat]
        ok = torch.as_tensor(masks[view], device=device).reshape(-1)[flat]
        w = torch.as_tensor(weights[view], device=device).reshape(-1)[flat]
        sdf = d - z[index]
        keep = ok & (sdf > -trunc)
        index, sdf, w = index[keep], sdf[keep], w[keep]
        value = (sdf / trunc).clamp(-1.0, 1.0)
        total = weight[index] + w
        tsdf[index] = (tsdf[index] * weight[index] + value * w) / total
        weight[index] = total
    solid = (weight > 0.5) & (tsdf < 0.0)
    return solid.reshape(*dims).cpu().numpy()


def grow_box(occupied: np.ndarray, seed: np.ndarray, order: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    low = seed.copy()
    high = seed + 1
    for axis in order:
        while high[axis] < occupied.shape[axis]:
            index = [slice(low[i], high[i]) for i in range(3)]
            index[axis] = slice(high[axis], high[axis] + 1)
            if not occupied[tuple(index)].all():
                break
            high[axis] += 1
    return low, high


def blockout_primitives(solid: np.ndarray, low: np.ndarray, voxel: float, limit: int = 700) -> list[dict]:
    """Solid cells to a few hundred boxes, with thin tall parts as cylinders."""
    from scipy import ndimage

    solid = ndimage.binary_closing(solid, iterations=1)
    # The floor is one plane of its own.
    floor_cells = int(math.ceil(-low[2] / voxel + 0.6))
    solid[:, :, : max(0, floor_cells)] = False
    labels, count = ndimage.label(solid, structure=np.ones((3, 3, 3)))
    if count == 0:
        return []
    sizes = ndimage.sum(solid, labels, index=np.arange(1, count + 1))
    primitives = []
    remaining = np.zeros_like(solid)
    for number, (box, size) in enumerate(zip(ndimage.find_objects(labels), sizes), start=1):
        if size < 6:
            continue
        part = labels[box] == number
        extent = np.array([s.stop - s.start for s in box]) * voxel
        footprint = max(extent[0], extent[1])
        if (
            footprint <= 0.9
            and min(extent[0], extent[1]) >= 0.6 * footprint
            and extent[2] >= max(1.0, 2.2 * footprint)
        ):
            origin = low + np.array([s.start for s in box]) * voxel
            primitives.append(
                {
                    "kind": "cylinder",
                    "center": [round(float(v), 3) for v in origin + 0.5 * extent],
                    "radius": round(float(0.5 * (extent[0] + extent[1]) / 2), 3),
                    "height": round(float(extent[2]), 3),
                }
            )
            continue
        remaining[box] |= part
    boxes = []
    for seed in np.argwhere(remaining):
        if not remaining[tuple(seed)]:
            continue
        best = None
        for order in ((0, 1, 2), (1, 0, 2), (2, 0, 1), (2, 1, 0)):
            lo, hi = grow_box(remaining, seed, order)
            volume = int(np.prod(hi - lo))
            if best is None or volume > best[0]:
                best = (volume, lo, hi)
        volume, lo, hi = best
        remaining[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = False
        if volume >= 3:
            boxes.append((volume, lo, hi))
    boxes.sort(key=lambda entry: entry[0], reverse=True)
    for volume, lo, hi in boxes[: max(0, limit - len(primitives))]:
        size = (hi - lo) * voxel
        primitives.append(
            {
                "kind": "box",
                "center": [round(float(v), 3) for v in low + lo * voxel + 0.5 * size],
                "size": [round(float(v), 3) for v in size],
            }
        )
    return primitives


# ---------------------------------------------------------------- people


def place_detection(item: dict, depth: np.ndarray, K: np.ndarray, scale: tuple[float, float], image_hw) -> dict | None:
    """Ground position and height of one box, using DA3 depth inside the box."""
    sx, sy = scale
    x0, y0, x1, y1 = item["box"]
    u0, u1 = x0 * sx, x1 * sx
    v0, v1 = y0 * sy, y1 * sy
    height_px, width_px = depth.shape
    # The torso band: away from the box edges, where background leaks in.
    band = depth[
        int(np.clip(v0 + 0.15 * (v1 - v0), 0, height_px - 1)) : int(np.clip(v0 + 0.6 * (v1 - v0), 1, height_px)),
        int(np.clip(u0 + 0.3 * (u1 - u0), 0, width_px - 1)) : int(np.clip(u0 + 0.7 * (u1 - u0), 1, width_px)),
    ]
    if band.size < 4:
        return None
    distance = float(np.percentile(band, 35))
    center_u = 0.5 * (u0 + u1)
    center = unproject(np.array(distance), K, np.array(center_u), np.array(0.5 * (v0 + v1)))
    top = unproject(np.array(distance), K, np.array(center_u), np.array(v0))
    image_h = image_hw[0]
    from people_pose import leg_reading, lift_joints

    leg_pose, ankle = leg_reading(item.get("keypoints"), image_hw) if item["kind"] == "person" else (None, None)
    size_distance = None
    keypoints = item.get("keypoints")
    if keypoints is not None:
        estimates = []
        seen = keypoints[:, 2] >= 0.35
        if seen[5] and seen[6]:
            shoulder_y = 0.5 * (keypoints[5, 1] + keypoints[6, 1])
            if y0 > 0.01 * image_h and shoulder_y - y0 > 4:
                estimates.append(HEAD_TO_SHOULDER / ((shoulder_y - y0) * sy))
            if seen[11] and seen[12]:
                torso = np.linalg.norm((keypoints[5, :2] + keypoints[6, :2] - keypoints[11, :2] - keypoints[12, :2]) / 2 * np.array([sx, sy]))
                if torso > 6:
                    estimates.append(SHOULDER_TO_HIP / torso)
        if estimates:
            size_distance = float(K[1, 1] * np.median(estimates))
    joints_cam = lift_joints(keypoints, depth, K, scale, distance, image_hw) if item["kind"] == "person" else None
    foot = None
    if ankle is not None:
        # At the ankles' own depth (feet are often nearer than the torso, as for
        # someone sitting on the floor), a few centimetres above the sole.
        ankles = joints_cam[[15, 16]] if joints_cam is not None else None
        if ankles is not None and not np.isnan(ankles).any():
            foot = ankles.mean(axis=0) + np.array([0.0, 0.07, 0.0])
        else:
            foot = unproject(np.array(distance), K, np.array(ankle[0] * sx), np.array(ankle[1] * sy)) + np.array([0.0, 0.07, 0.0])
    return {
        "kind": item["kind"],
        "score": item["score"],
        "cam": center,
        "top_cam": top,
        "foot_cam": foot,
        "leg_pose": leg_pose,
        "size_distance": size_distance,
        "joints_cam": joints_cam,
        "top_cut": y0 < 0.01 * image_h,
        "embedding": item.get("embedding"),
        "top_rgb": item.get("top_rgb"),
        "bottom_rgb": item.get("bottom_rgb"),
    }


def appearance_gap(track: list[dict], item: dict) -> float:
    """0 for the same look, about 1 for unrelated looks."""
    if item.get("embedding") is None:
        return 0.0
    recent = [entry["embedding"] for entry in track[-4:] if entry.get("embedding") is not None]
    if not recent:
        return 0.0
    mean = np.mean(recent, axis=0)
    mean /= max(np.linalg.norm(mean), 1e-8)
    return float(np.clip(1.0 - mean @ item["embedding"], 0.0, 1.0)) * 2.0


def predict(track: list[dict], time: float) -> np.ndarray:
    """Where a track should be at time, from its last two positions (speed capped)."""
    last = track[-1]
    if len(track) < 2 or last["t"] <= track[-2]["t"]:
        return last["xy"]
    velocity = (last["xy"] - track[-2]["xy"]) / (last["t"] - track[-2]["t"])
    speed = np.linalg.norm(velocity)
    if speed > 3.0:
        velocity *= 3.0 / speed
    return last["xy"] + velocity * min(time - last["t"], 1.0)


def track_objects(observations: list[list[dict]], times: list[float], gate: float) -> list[list[dict]]:
    from scipy.optimize import linear_sum_assignment

    tracks: list[list[dict]] = []
    for time, items in zip(times, observations):
        live = [track for track in tracks if time - track[-1]["t"] < 1.5]
        for item in items:
            item["t"] = time
        if live and items:
            distance = np.array([[np.linalg.norm(predict(track, time) - item["xy"]) for item in items] for track in live])
            # Two people passing each other swap places but not clothes.
            looks = np.array([[appearance_gap(track, item) for item in items] for track in live])
            cost = distance + gate * looks
            rows, cols = linear_sum_assignment(cost)
            used = set()
            for row, col in zip(rows, cols):
                if distance[row, col] < gate and looks[row, col] < 1.1:
                    live[row].append(items[col])
                    used.add(col)
            new = [item for index, item in enumerate(items) if index not in used]
        else:
            new = items
        tracks.extend([[item] for item in new])
    return tracks


def track_look(track: list[dict]) -> np.ndarray | None:
    embeddings = [item["embedding"] for item in track if item.get("embedding") is not None]
    if not embeddings:
        return None
    mean = np.mean(embeddings, axis=0)
    return mean / max(np.linalg.norm(mean), 1e-8)


def stitch_tracks(tracks: list[list[dict]]) -> list[list[dict]]:
    """Join the pieces of one person that the tracker dropped and picked up again.

    A detection that echoes a longer track at the same time and place is
    dropped. A track that starts where and soon after another one ended, and
    looks like it, continues it.
    """
    tracks = sorted(tracks, key=len, reverse=True)
    kept: list[list[dict]] = []
    for track in tracks:
        times = {item["t"]: item["xy"] for item in track}
        echo = False
        for other in kept:
            shared = [np.linalg.norm(item["xy"] - times[item["t"]]) for item in other if item["t"] in times]
            if shared and len(shared) >= 0.5 * len(track) and float(np.median(shared)) < 0.35:
                echo = True
                break
        if not echo:
            kept.append(track)
    # Two tracks that take turns on one person: overlapping spans, never seen
    # at the same moment, close where they hand over. They are one.
    merged = True
    while merged:
        merged = False
        for a in range(len(kept)):
            for b in range(a + 1, len(kept)):
                first, second = kept[a], kept[b]
                if first[-1]["t"] < second[0]["t"] or second[-1]["t"] < first[0]["t"]:
                    continue
                if {item["t"] for item in first} & {item["t"] for item in second}:
                    continue
                joined = sorted(first + second, key=lambda item: item["t"])
                steps = [
                    np.linalg.norm(y["xy"] - x["xy"]) / max(y["t"] - x["t"], 1e-3)
                    for x, y in zip(joined, joined[1:])
                ]
                if max(steps) < 4.0:
                    kept[a] = joined
                    kept.pop(b)
                    merged = True
                    break
            if merged:
                break
    while True:
        best, best_cost = None, None
        for a, first in enumerate(kept):
            for b, second in enumerate(kept):
                if a == b:
                    continue
                gap = second[0]["t"] - first[-1]["t"]
                if gap <= 0 or gap > 2.5:
                    continue
                jump = float(np.linalg.norm(second[0]["xy"] - first[-1]["xy"]))
                if jump > 0.5 + 1.5 * gap:
                    continue
                looks = [track_look(first), track_look(second)]
                similarity = float(looks[0] @ looks[1]) if looks[0] is not None and looks[1] is not None else 0.5
                if similarity < 0.35:
                    continue
                cost = jump + gap - similarity
                if best_cost is None or cost < best_cost:
                    best, best_cost = (a, b), cost
        if best is None:
            return kept
        a, b = best
        kept[a] = kept[a] + kept[b]
        kept.pop(b)


def summarize_track(entry: dict, track: list[dict]) -> dict:
    embeddings = [item["embedding"] for item in track if item.get("embedding") is not None]
    mean = np.mean(embeddings, axis=0) if embeddings else None
    if mean is not None:
        mean /= max(np.linalg.norm(mean), 1e-8)
    tops = [item["top_rgb"] for item in track if item.get("top_rgb") is not None]
    bottoms = [item["bottom_rgb"] for item in track if item.get("bottom_rgb") is not None]
    return {
        "name": entry["name"],
        "embedding": mean,
        "top_rgb": np.median(tops, axis=0) if tops else None,
        "bottom_rgb": np.median(bottoms, axis=0) if bottoms else None,
        "span": (track[0]["t"], track[-1]["t"]),
        "seen": len(track),
    }


def assign_identities(shot_tracks: list[list[dict]], threshold: float = 0.55) -> list[dict]:
    """Group person tracks of all shots into identities by look.

    Average-linkage merging on DINOv2 similarity and chest color. Tracks seen
    at the same time in one shot never merge; pieces of one shot that
    stitch_tracks left apart merge only when they look clearly alike.
    """
    tracks = [dict(track, shot=shot) for shot, items in enumerate(shot_tracks) for track in items]
    clusters = [[index] for index in range(len(tracks))]

    def similar(a: dict, b: dict) -> float:
        if a["embedding"] is None or b["embedding"] is None:
            return -1.0
        score = float(a["embedding"] @ b["embedding"])
        if a["top_rgb"] is not None and b["top_rgb"] is not None:
            # Grading and light change between shots, so color only nudges.
            score -= 0.25 * float(np.linalg.norm(a["top_rgb"] - b["top_rgb"]))
        return score

    def clash(a: dict, b: dict) -> bool:
        # Seen at the same time in the same shot: two people.
        return a["shot"] == b["shot"] and a["span"][0] <= b["span"][1] and b["span"][0] <= a["span"][1]

    def bar(x: list[int], y: list[int]) -> float:
        # Pieces of one shot that the stitcher could not join need a closer look-alike.
        same_shot = any(tracks[i]["shot"] == tracks[j]["shot"] for i in x for j in y)
        return SAME_SHOT_MERGE if same_shot else threshold

    pair = {(i, j): similar(tracks[i], tracks[j]) for i in range(len(tracks)) for j in range(i + 1, len(tracks))}
    while True:
        best, best_margin = None, 0.0
        for x in range(len(clusters)):
            for y in range(x + 1, len(clusters)):
                if any(clash(tracks[i], tracks[j]) for i in clusters[x] for j in clusters[y]):
                    continue
                score = float(np.mean([pair[min(i, j), max(i, j)] for i in clusters[x] for j in clusters[y]]))
                margin = score - bar(clusters[x], clusters[y])
                if margin > best_margin:
                    best, best_margin = (x, y), margin
        if best is None:
            break
        x, y = best
        clusters[x] += clusters.pop(y)
    clusters.sort(key=lambda members: -sum(tracks[i]["seen"] for i in members))
    identities = []
    for number, members in enumerate(clusters):
        color_name, color = PALETTE[number % len(PALETTE)]
        identities.append(
            {
                "id": f"P{number + 1:02d}",
                "color_name": color_name,
                "color": list(color),
                "tracks": [(tracks[i]["shot"], tracks[i]["name"]) for i in members],
            }
        )
    return identities


def pose_segments(times: list[float], heads: np.ndarray | None, legs: list[str | None], floor_trusted: bool) -> list[list]:
    """Stand, sit or crouch, switching only after half a second.

    The legs' keypoints decide where they are seen; elsewhere the head height
    does, if the floor can be trusted; frames with neither copy their nearest.
    """
    labels: list[str | None] = []
    for index, leg in enumerate(legs):
        if leg is not None:
            labels.append(leg)
        elif floor_trusted and heads is not None:
            h = heads[index]
            labels.append("stand" if h >= SIT_BELOW else "sit" if h >= CROUCH_BELOW else "crouch")
        else:
            labels.append(None)
    known = [index for index, label in enumerate(labels) if label is not None]
    if not known:
        return [[round(times[0], 4), "stand"]]
    labels = [labels[min(known, key=lambda k: abs(k - index))] for index in range(len(labels))]
    segments = [[round(times[0], 4), labels[0]]]
    for index in range(1, len(labels)):
        if labels[index] == segments[-1][1]:
            continue
        ahead = [label for t, label in zip(times[index:], labels[index:]) if t - times[index] < 0.5]
        if all(label == labels[index] for label in ahead) and times[-1] - times[index] >= 0.5:
            segments.append([round(times[index], 4), labels[index]])
    return segments


def series_value(series: list[list], t: float) -> float | None:
    if not series:
        return None
    return float(np.interp(t, [row[0] for row in series], [row[1] for row in series]))


def pose_at_time(poses: list[list], t: float) -> str:
    current = poses[0][1] if poses else "stand"
    for start, name in poses:
        if start <= t:
            current = name
    return current


def people_up(spots_per_view: list[list[dict]], c2w: np.ndarray) -> np.ndarray | None:
    """Gravity from people's torsos (hips to shoulders), when enough are seen.

    People sit and stand upright, so in people-centred shots their torsos say
    which way is up more reliably than desks or shelves do. Roll stays level.
    """
    from people_pose import torso_up

    camera_up = -c2w[:, :3, 1].mean(axis=0)
    camera_up /= np.linalg.norm(camera_up)
    torsos = [torso_up(spot.get("joints_da3")) for spots in spots_per_view for spot in spots if spot["kind"] == "person"]
    torsos = [t for t in torsos if t is not None and t @ camera_up > math.cos(math.radians(40))]
    if len(torsos) < 4:
        return None
    guess = np.median(np.array(torsos), axis=0)
    right = c2w[:, :3, 0].mean(axis=0)
    right /= np.linalg.norm(right)
    guess = guess - (guess @ right) * right
    return guess / max(np.linalg.norm(guess), 1e-9)


def joint_series(track: list[dict]) -> list[list]:
    """[t, 17 x (xyz or None)] per keyframe, each joint smoothed over time."""
    stack = np.array([item["joints"] if item.get("joints") is not None else np.full((17, 3), np.nan) for item in track])
    smoothed = stack.copy()
    for index in range(len(track)):
        window = stack[max(0, index - 1) : index + 2]
        with np.errstate(all="ignore"):
            smoothed[index] = np.nanmedian(window, axis=0) if not np.isnan(window).all() else np.nan
        smoothed[index][np.isnan(stack[index]).any(axis=1)] = np.nan
    return [
        [round(item["t"], 4), [None if np.isnan(joint).any() else [round(float(v), 3) for v in joint] for joint in joints]]
        for item, joints in zip(track, smoothed)
    ]


def facing_series(track: list[dict], fallback: float) -> list[list]:
    """[t, yaw] the doll turns to: from shoulders and hips where seen, else fallback."""
    from people_pose import HIPS, SHOULDERS

    yaws = []
    for item in track:
        joints = item.get("joints")
        yaw = None
        if joints is not None:
            for left, right in (SHOULDERS, HIPS):
                if not (np.isnan(joints[left]).any() or np.isnan(joints[right]).any()):
                    across = joints[right][:2] - joints[left][:2]
                    if np.linalg.norm(across) > 0.12:
                        # Facing is up x (left -> right) in the horizontal plane.
                        forward = np.array([-across[1], across[0]])
                        yaw = math.atan2(-forward[0], forward[1])
                        break
        yaws.append(yaw)
    known = [y for y in yaws if y is not None]
    if not known:
        return [[round(track[0]["t"], 4), round(fallback, 4)]]
    unwrapped = np.unwrap([y if y is not None else np.nan for y in yaws if y is not None])
    times = [item["t"] for item, y in zip(track, yaws) if y is not None]
    smoothed = smooth(np.array(unwrapped), radius=2)
    return [[round(t, 4), round(float(y), 4)] for t, y in zip(times, smoothed)]


def smooth(values: np.ndarray, radius: int = 1) -> np.ndarray:
    if len(values) < 3:
        return values
    out = np.array(values, dtype=np.float64)
    for index in range(len(values)):
        out[index] = np.median(values[max(0, index - radius) : index + radius + 1], axis=0)
    kernel_out = out.copy()
    for index in range(len(values)):
        kernel_out[index] = out[max(0, index - 1) : index + 2].mean(axis=0)
    return kernel_out


# ---------------------------------------------------------------- one shot


def fit_shot(frames: np.ndarray, fps: float, name: str) -> tuple[dict, list[dict], dict]:
    """Camera, blockout and tracks for one shot. Person colors are set later, per identity."""
    from scipy.spatial.transform import Rotation, Slerp

    count, image_h, image_w = frames.shape[:3]
    keys = keyframe_indices(count)
    lap = Laps()
    prediction = da3().inference([frames[index] for index in keys], use_ray_pose=True)
    lap("da3")
    depth = prediction.depth
    conf = prediction.conf
    proc_h, proc_w = depth.shape[1:]
    w2c = np.tile(np.eye(4), (len(keys), 1, 1))
    w2c[:, :3, :4] = prediction.extrinsics
    c2w = np.linalg.inv(w2c)
    Ks = prediction.intrinsics
    scale = (proc_w / image_w, proc_h / image_h)

    detections = detect([frames[index] for index in keys])
    lap("detect")
    describe_people([frames[index] for index in keys], detections)
    lap("appearance")
    from people_pose import add_keypoints, pose_from_joints

    add_keypoints([frames[index] for index in keys], detections)
    lap("keypoints")
    people_boxes = [[item["box"] for item in items] for items in detections]

    # Static scene: confident pixels off depth edges, outside people and vehicles.
    rng = np.random.default_rng(0)
    vs, us = np.mgrid[0:proc_h, 0:proc_w]
    max_range = float(np.clip(3.0 * np.median(depth), 8.0, 80.0))
    segments = None
    if SCENE_MODE == "objects":
        from scipy import ndimage

        from scene_objects import MOVERS, segment_views

        segments = segment_views([frames[index] for index in keys], (proc_h, proc_w))
        lap("segment")
        movers = np.zeros(depth.shape, dtype=bool)
        for view, (segmentation, info) in enumerate(segments):
            ids = [entry["id"] for entry in info if entry["label"] in MOVERS]
            if ids:
                movers[view] = ndimage.binary_dilation(np.isin(segmentation, ids), iterations=3)
    masks = np.zeros(depth.shape, dtype=bool)
    for view in range(len(keys)):
        mask = conf[view] >= np.percentile(conf[view], 30)
        mask &= depth[view] < max_range
        grad_y, grad_x = np.gradient(depth[view])
        mask &= np.hypot(grad_x, grad_y) < 0.04 * depth[view]
        if segments is not None:
            # People and vehicles leave by their own outline, so a crowd does
            # not blank out the room behind it.
            mask &= ~movers[view]
        else:
            for x0, y0, x1, y1 in people_boxes[view]:
                pad_x = 0.08 * (x1 - x0)
                pad_y = 0.05 * (y1 - y0)
                mask[
                    max(0, int((y0 - pad_y) * scale[1])) : int(math.ceil((y1 + pad_y) * scale[1])),
                    max(0, int((x0 - pad_x) * scale[0])) : int(math.ceil((x1 + pad_x) * scale[0])),
                ] = False
        masks[view] = mask
    weights = conf / max(float(np.percentile(conf, 90)), 1e-6)
    step = 3
    world_points = []
    distances = []
    for view in range(len(keys)):
        sample = masks[view][::step, ::step]
        d = depth[view][::step, ::step][sample]
        cam = unproject(d, Ks[view], us[::step, ::step][sample].astype(np.float64), vs[::step, ::step][sample].astype(np.float64))
        world_points.append(cam @ c2w[view][:3, :3].T + c2w[view][:3, 3])
        distances.append(d)
    points = np.concatenate(world_points)
    distances = np.concatenate(distances)

    # People and vehicles in DA3 world first: standing feet help find the floor.
    lap("masks_points")
    spots_per_view = []
    for view, items in enumerate(detections):
        spots = []
        for item in items:
            spot = place_detection(item, depth[view], Ks[view], scale, (image_h, image_w))
            if spot is None:
                continue
            rotation, origin = c2w[view][:3, :3], c2w[view][:3, 3]
            spot["center_da3"] = rotation @ spot["cam"] + origin
            spot["top_da3"] = rotation @ spot["top_cam"] + origin
            spot["foot_da3"] = None if spot["foot_cam"] is None else rotation @ spot["foot_cam"] + origin
            spot["joints_da3"] = None if spot["joints_cam"] is None else spot["joints_cam"] @ rotation.T + origin
            spots.append(spot)
        spots_per_view.append(spots)

    # Gravity: the cameras' up, unless the scene's horizontal surfaces point
    # elsewhere and a real floor under the cameras backs them up (a steep low
    # or high angle). People's torsos are not used: depth on hips and laps is
    # too noisy and tilts the world.
    up = -c2w[:, :3, 1].mean(axis=0)
    up /= np.linalg.norm(up)
    surface_up = estimate_up(depth, masks, Ks, c2w)
    if float(surface_up @ up) < math.cos(math.radians(3)):
        floor = fit_ground(points, surface_up, c2w[:, :3, 3], rng)
        if floor is not None and floor[2] >= 1500 and floor[1] < float(np.min(c2w[:, :3, 3] @ floor[0])) - 0.5:
            up = surface_up
    # Scale: DA3's metres can be off by a fair margin; a standing person seen
    # from ankle to head top is close to PERSON_SPAN everywhere.
    spans = [
        float((spot["top_da3"] - spot["foot_da3"]) @ up)
        for spots in spots_per_view for spot in spots
        if spot["leg_pose"] == "stand" and spot["foot_da3"] is not None and not spot["top_cut"]
    ]
    world_scale = float(np.clip(PERSON_SPAN / np.median(spans), 0.6, 1.6)) if len(spans) >= 3 else 1.0
    if abs(world_scale - 1.0) > 0.05:
        depth = depth * world_scale
        c2w[:, :3, 3] *= world_scale
        points = points * world_scale
        distances = distances * world_scale
        for spots in spots_per_view:
            for spot in spots:
                for key in ("cam", "top_cam", "foot_cam", "joints_cam", "center_da3", "top_da3", "foot_da3", "joints_da3"):
                    if spot[key] is not None:
                        spot[key] = spot[key] * world_scale
    # A person's apparent size is a sturdier range than DA3 depth on close
    # subjects: where the two disagree a lot, size wins, so the fixed-size doll
    # covers the person on screen.
    for view, spots in enumerate(spots_per_view):
        for spot in spots:
            if spot.get("size_distance") is None:
                continue
            # Blend in log space, size weighted 0.6: one row of people should come
            # out at one depth, which DA3 alone does not always manage.
            current = max(float(spot["cam"][2]), 1e-3)
            ratio = math.exp(0.6 * math.log(spot["size_distance"] / current))
            if abs(ratio - 1.0) < 0.03:
                continue
            rotation, origin = c2w[view][:3, :3], c2w[view][:3, 3]
            for key in ("cam", "top_cam", "foot_cam"):
                if spot[key] is not None:
                    spot[key] = spot[key] * ratio
                    spot[key.replace("_cam", "_da3") if key != "cam" else "center_da3"] = rotation @ spot[key] + origin
            if spot["joints_cam"] is not None:
                spot["joints_cam"] = spot["joints_cam"] * ratio
                spot["joints_da3"] = spot["joints_cam"] @ rotation.T + origin
    centers = c2w[:, :3, 3]
    camera_level = float(np.mean(centers @ up))
    feet_level = floor_from_feet([spot for spots in spots_per_view for spot in spots], up)
    plane = fit_ground(points, up, centers, rng)
    if feet_level is not None and feet_level < camera_level - 0.3 and (plane is None or abs(plane[1] - feet_level) > 0.25):
        normal = plane[0] if plane is not None else up
        ground, ground_source = (normal, feet_level, 0), "feet"
    elif plane is not None and not (
        people_level(spots_per_view, up) is not None and plane[1] > people_level(spots_per_view, up) + 0.4
    ):
        # A "floor" well above where people's heads put it is a desk or a counter.
        ground, ground_source = plane, "plane"
    elif people_level(spots_per_view, up) is not None:
        # No floor in view: people's heads say where it is.
        ground, ground_source = (up, people_level(spots_per_view, up), 0), "people"
    else:
        lowest = float(np.percentile(points @ up, 1)) - 0.05
        ground, ground_source = (up, min(lowest, camera_level - 1.4), 0), "assumed"
    normal, offset, ground_hits = ground
    # Sanity check against the people in shot: heads well under a metre or over
    # two above the floor mean the "floor" is a cabinet top, a knee, or a step.
    heads = [float(spot["top_da3"] @ normal) for spots in spots_per_view for spot in spots
             if spot["kind"] == "person" and not spot["top_cut"]]
    if len(heads) >= 3:
        head_height = float(np.median(heads)) - offset
        if not 1.0 <= head_height <= 2.3:
            poses = [spot["leg_pose"] for spots in spots_per_view for spot in spots if spot["kind"] == "person" and spot["leg_pose"]]
            seated = poses and sum(pose != "stand" for pose in poses) > 0.5 * len(poses)
            offset = float(np.median(heads)) - (1.28 if seated else 1.62)
            ground_source = f"{ground_source}+people"
    to_world = world_frame(normal, offset, c2w[0])
    wall_yaw = manhattan_yaw(depth, masks, Ks, to_world[None] @ c2w)
    turn = np.eye(4)
    turn[:2, :2] = [[math.cos(-wall_yaw), -math.sin(-wall_yaw)], [math.sin(-wall_yaw), math.cos(-wall_yaw)]]
    to_world = turn @ to_world
    points = points @ to_world[:3, :3].T + to_world[:3, 3]
    cams = to_world[None] @ c2w

    median_distance = float(np.median(distances))
    low = np.percentile(points, 0.5, axis=0)
    high = np.percentile(points, 99.5, axis=0)
    low[2] = max(low[2], -0.2)
    span = high - low
    # Blockout detail: about 60 cells across the scene.
    voxel = float(np.clip(np.max(span) / 60.0, 0.08, 0.5))
    lap("place_ground")
    solid = tsdf_volume(depth, masks, weights, Ks, cams, low, high, voxel)
    lap("tsdf")
    if SCENE_MODE == "objects":
        from scene_objects import scene_primitives

        primitives, categories = scene_primitives(
            [frames[index] for index in keys], depth, masks, Ks, cams, solid, low, voxel, blockout_primitives, segments
        )
    else:
        primitives, categories = blockout_primitives(solid, low, voxel), {}

    # Tracks on the floor.
    times = [index / fps for index in keys]
    observations: dict[str, list[list[dict]]] = {"person": [], "vehicle": []}
    sightings = []
    for view, spots in enumerate(spots_per_view):
        placed = {"person": [], "vehicle": []}
        for spot in spots:
            center = to_world[:3, :3] @ spot["center_da3"] + to_world[:3, 3]
            top = to_world[:3, :3] @ spot["top_da3"] + to_world[:3, 3]
            spot["xy"] = center[:2]
            spot["head_z"] = None if spot["top_cut"] else float(top[2])
            spot["joints"] = None if spot.get("joints_da3") is None else spot["joints_da3"] @ to_world[:3, :3].T + to_world[:3, 3]
            seen_pose = pose_from_joints(spot["joints"])
            if seen_pose is not None:
                spot["leg_pose"] = seen_pose
            placed[spot["kind"]].append(spot)
            if spot["kind"] == "person":
                head = top - np.array([0.0, 0.0, 0.12])
                crown = top - np.array([0.0, 0.0, 0.02])
                sightings.append((cams[view][:3, 3], [center, crown, head]))
        for kind in placed:
            observations[kind].append(placed[kind])

    lap("scene_objects")
    objects = []
    person_tracks = []
    half_step = 0.5 * (times[1] - times[0]) if len(times) > 1 else 0.5 / fps
    camera_mean = cams[:, :3, 3].mean(axis=0)
    for kind, gate, limit in (("person", 0.9, 14), ("vehicle", 2.5, 4)):
        tracks = track_objects(observations[kind], times, gate)
        if kind == "person":
            tracks = stitch_tracks(tracks)
        need = 2 if len(keys) >= 4 else 1
        # A blip of a few keyframes in a longer shot is a false detection more often than a person.
        shortest = min(0.6, 0.25 * (times[-1] - times[0])) if len(times) > 1 else 0.0
        tracks = [track for track in tracks if len(track) >= need and track[-1]["t"] - track[0]["t"] >= shortest]
        tracks.sort(key=lambda track: (len(track), np.mean([item["score"] for item in track])), reverse=True)
        for number, track in enumerate(tracks[:limit], start=1):
            xy = smooth(np.array([item["xy"] for item in track]), radius=2)
            # Someone who stays put should not wobble with the depth noise.
            if len(xy) >= 3 and np.max(np.linalg.norm(xy - np.median(xy, axis=0), axis=1)) < 0.35:
                xy = np.repeat(np.median(xy, axis=0)[None], len(xy), axis=0)
            path = [[round(item["t"], 4), round(float(x), 3), round(float(y), 3), 0.0] for item, (x, y) in zip(track, xy)]
            travel = float(np.linalg.norm(xy[-1] - xy[0]))
            if kind == "person" and travel > 0.8:
                heading = xy[-1] - xy[0]
            else:
                heading = camera_mean[:2] - xy.mean(axis=0)
            yaw = math.atan2(-heading[0], heading[1])
            heads = [item["head_z"] for item in track if item["head_z"] is not None]
            entry = {
                "name": f"{kind}_{number}",
                "kind": kind,
                "path": path,
                "yaw": round(yaw, 4),
                "visible": [round(max(0.0, track[0]["t"] - half_step), 4), round(track[-1]["t"] + half_step, 4)],
            }
            if kind == "person":
                # The builder keeps the doll's head on these heights, so the subject
                # sits where it is in frame even when the floor guess is weak.
                head_series = [item["head_z"] for item in track]
                known = [value for value in head_series if value is not None]
                if known:
                    filled = np.interp(
                        np.arange(len(track)), [i for i, v in enumerate(head_series) if v is not None], known
                    )
                    filled = smooth(filled, radius=2)
                    entry["head_z"] = [[round(item["t"], 4), round(float(z), 3)] for item, z in zip(track, filled)]
                    entry["poses"] = pose_segments(
                        [item["t"] for item in track], filled, [item["leg_pose"] for item in track], ground_source in {"plane", "feet"}
                    )
                else:
                    entry["head_z"] = []
                    entry["poses"] = pose_segments(
                        [item["t"] for item in track], None, [item["leg_pose"] for item in track], False
                    )
                entry["joints"] = joint_series(track)
                entry["facing"] = facing_series(track, yaw)
                person_tracks.append(summarize_track(entry, track))
            else:
                entry["size"] = [1.9, 4.4, 1.5]
            objects.append(entry)

    # A car box around the camera or around the people means we are inside
    # that car: the interior is the scene, not a box to drop over everyone.
    people_xy = [np.array(point[1:3]) for entry in objects if entry["kind"] == "person" for point in entry["path"]]
    camera_xy = list(cams[:, :2, 3])
    def encloses(entry: dict) -> bool:
        half = np.array(entry["size"][:2]) / 2 + 0.3
        rotation = np.array([[math.cos(entry["yaw"]), math.sin(entry["yaw"])], [-math.sin(entry["yaw"]), math.cos(entry["yaw"])]])
        for point in entry["path"]:
            center = np.array(point[1:3])
            for xy in people_xy + camera_xy:
                if np.all(np.abs(rotation @ (xy - center)) <= half):
                    return True
        return False
    objects = [entry for entry in objects if entry["kind"] != "vehicle" or not encloses(entry)]

    if SCENE_MODE == "objects":
        from scene_objects import clear_furniture_for_people, keep_people_visible

        primitives = keep_people_visible(primitives, sightings, cams[:, :3, 3])
        standing_spots = [
            (np.array(point[1:3]), pose_at_time(entry["poses"], point[0]), series_value(entry["head_z"], point[0]))
            for entry in objects if entry["kind"] == "person" for point in entry["path"]
        ]
        primitives = clear_furniture_for_people(primitives, standing_spots, cams[:, :2, 3].mean(axis=0))

    lap("tracks_visibility")
    # Camera for every frame: slerp between keyframes.
    key_times = np.array(times)
    rotations = Rotation.from_matrix(cams[:, :3, :3] @ CV_TO_BLENDER)
    frame_times = np.arange(count) / fps
    if len(keys) > 1:
        frame_rot = Slerp(key_times, rotations)(np.clip(frame_times, key_times[0], key_times[-1]))
    else:
        frame_rot = Rotation.from_quat(np.repeat(rotations.as_quat(), count, axis=0))
    frame_pos = np.stack([np.interp(frame_times, key_times, cams[:, axis, 3]) for axis in range(3)], axis=1)
    out_w = image_w - image_w % 2
    out_h = image_h - image_h % 2
    fx = np.interp(frame_times, key_times, Ks[:, 0, 0] * out_w / proc_w)
    lens = fx * 36.0 / out_w
    quats = frame_rot.as_quat()  # x y z w
    camera = [
        [round(float(t), 4), *[round(float(v), 4) for v in pos], *[round(float(v), 6) for v in (q[3], q[0], q[1], q[2])], round(float(l), 3)]
        for t, pos, q, l in zip(frame_times, frame_pos, quats, lens)
    ]

    heights = cams[:, 2, 3]
    stats = {
        "frames": count,
        "views": len(keys),
        "ground": ground_source,
        "ground_points": int(ground_hits),
        "camera_height_m": round(float(np.median(heights)), 2),
        "world_scale": round(world_scale, 3),
        "camera_travel_m": round(float(np.linalg.norm(cams[-1, :3, 3] - cams[0, :3, 3])), 2),
        "camera_turn_deg": round(float(np.degrees((rotations[0].inv() * rotations[-1]).magnitude())), 1),
        "voxel_m": round(voxel, 3),
        "objects": categories,
        "boxes": sum(1 for item in primitives if item["kind"] == "box"),
        "cylinders": sum(1 for item in primitives if item["kind"] == "cylinder"),
        "people": sum(1 for item in objects if item["kind"] == "person"),
        "vehicles": sum(1 for item in objects if item["kind"] == "vehicle"),
        "median_depth_m": round(median_distance, 2),
        "seconds": lap.done(),
    }
    payload = {
        "name": name,
        "fps": fps,
        "frames": count,
        "width": out_w,
        "height": out_h,
        "sensor_width": 36.0,
        "camera": camera,
        "objects": objects,
        "primitives": primitives,
        "voxel": voxel,
        "stats": stats,
    }
    return payload, person_tracks, stats


# ---------------------------------------------------------------- render


def encode(pattern: str, fps: float, out: Path, extra: list[str] | None = None) -> None:
    command = [FFMPEG, "-loglevel", "error", "-y", "-framerate", f"{fps:.6f}", "-i", pattern]
    command += extra or []
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)]
    subprocess.run(command, check=True)


def render_shot(payload: dict, source: np.ndarray, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = out_dir / "scene.json"
    blend_path = out_dir / f"{payload['name']}.blend"
    video_path = out_dir / f"{payload['name']}.mp4"
    frames_dir = out_dir / "_frames"
    scene_path.write_text(json.dumps(payload), encoding="utf-8")
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    log = out_dir / "blender.log"
    # The CUDA compat libcuda on LD_LIBRARY_PATH fails cuInit with this driver,
    # which hides every GPU from Cycles. The system one has to come first.
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, ["/usr/lib/x86_64-linux-gnu", env.get("LD_LIBRARY_PATH")]))
    with log.open("w") as handle:
        subprocess.run(
            [BLENDER, "--background", "--python", str(BUILD), "--", str(scene_path), str(blend_path), str(frames_dir)],
            check=True,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
        )
    encode(str(frames_dir / "frame_%04d.png"), payload["fps"], video_path)
    shutil.rmtree(frames_dir)
    source_dir = out_dir / "_source"
    source_dir.mkdir(exist_ok=True)
    for index, frame in enumerate(source):
        cv2.imwrite(str(source_dir / f"frame_{index + 1:04d}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    compare = out_dir / f"{payload['name']}_compare.mp4"
    subprocess.run(
        [
            FFMPEG, "-loglevel", "error", "-y",
            "-framerate", f"{payload['fps']:.6f}", "-i", str(source_dir / "frame_%04d.jpg"),
            "-i", str(video_path),
            "-filter_complex", f"[0:v]scale={payload['width']}:{payload['height']}[a];[a][1:v]hstack",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(compare),
        ],
        check=True,
    )
    shutil.rmtree(source_dir)
    return video_path


def concat(parts: list[Path], out: Path, width: int, height: int) -> None:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{part}'\n" for part in parts), encoding="utf-8")
    subprocess.run(
        [FFMPEG, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-vf", f"scale={width}:{height}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)],
        check=True,
    )
    listing.unlink()


# ---------------------------------------------------------------- batch


def collect_inputs(args: argparse.Namespace) -> list[Path]:
    videos = [Path(item) for item in args.videos]
    if args.input_dir:
        videos.extend(sorted(Path(args.input_dir).glob("*.mp4")))
    unique = []
    seen = set()
    for video in videos:
        # Existence follows symlinks, but keep the *given* path for .stem / output
        # naming. Resolving would collapse names like C00002.mp4 -> 0006.mp4 and
        # break clip_id work dirs (geometry written under the wrong stem).
        resolved = video.resolve()
        if not resolved.exists():
            print(f"skip missing {video}")
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(video)
    if not unique:
        raise SystemExit("no input videos")
    return unique


def pick_gpu() -> None:
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True
        ).stdout
        used = [int(line) for line in out.split()]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(np.argmin(used)))
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Target videos in, white-model blends and playblasts out (v2).")
    parser.add_argument("videos", nargs="*", help="Target videos")
    parser.add_argument("--input-dir", help="Directory of mp4 files to batch")
    parser.add_argument("--output", default="output/v2", help="Directory for one folder per video")
    parser.add_argument("--no-render", action="store_true", help="Write scene.json only")
    parser.add_argument("--single-shot", action="store_true", help="Keep only the longest shot of each video")
    args = parser.parse_args()
    pick_gpu()
    output = Path(args.output)
    if not output.is_absolute():
        output = _HERE / output
    for video in collect_inputs(args):
        video_dir = output / video.stem
        fitted = fit_video(video, video_dir, args.single_shot)
        if args.no_render:
            continue
        renders, compares = [], []
        frames = fitted["frames"]
        for number, start, end, payload in fitted["shots"]:
            shot_dir = video_dir / f"shot{number:02d}"
            renders.append(render_shot(payload, frames[start:end], shot_dir))
            compares.append(shot_dir / f"{payload['name']}_compare.mp4")
        width = frames.shape[2] - frames.shape[2] % 2
        height = frames.shape[1] - frames.shape[1] % 2
        concat(renders, video_dir / f"{video.stem}_whitemodel.mp4", width, height)
        concat(compares, video_dir / f"{video.stem}_compare.mp4", 2 * width, height)
        print(f"wrote {video_dir / (video.stem + '_whitemodel.mp4')}")


def fit_video(video: Path, video_dir: Path, single_shot: bool = False) -> dict:
    """Fit every shot of one video, give people identities, write scene.json per shot and report.json.

    Returns {"frames", "fps", "report", "shots": [(number, start, end, payload)]}.
    """
    frames, fps = read_video(video)
    shots = split_shots(frames)
    if single_shot:
        shots = [max(shots, key=lambda shot: shot[1] - shot[0])]
    video_dir.mkdir(parents=True, exist_ok=True)
    print(f"{video.name}: {len(frames)} frames at {fps:.3f} fps, {len(shots)} shots {shots}")
    report = {"source": str(video), "fps": fps, "frames": len(frames), "width": int(frames.shape[2]), "height": int(frames.shape[1]), "shots": []}
    fitted = []
    for number, (start, end) in enumerate(shots, start=1):
        name = f"{video.stem}_shot{number:02d}"
        payload, person_tracks, stats = fit_shot(frames[start:end], fps, name)
        stats.update({"start": start, "end": end})
        report["shots"].append(stats)
        print(f"  {name} [{start}:{end}] {stats}")
        fitted.append((number, start, end, payload, person_tracks))
    identities = assign_identities([item[4] for item in fitted])
    lookup = {(shot, track): identity for identity in identities for shot, track in identity["tracks"]}
    for shot, (number, start, end, payload, _) in enumerate(fitted):
        for entry in payload["objects"]:
            identity = lookup.get((shot, entry["name"]))
            if identity is not None:
                entry["identity"] = identity["id"]
                entry["color"] = identity["color"]
        shot_dir = video_dir / f"shot{number:02d}"
        shot_dir.mkdir(parents=True, exist_ok=True)
        (shot_dir / "scene.json").write_text(json.dumps(payload), encoding="utf-8")
    report["identities"] = [
        {"id": item["id"], "shots": sorted({shot + 1 for shot, _ in item["tracks"]}), "tracks": len(item["tracks"]),
         "color": item["color_name"]}
        for item in identities
    ]
    print(f"  identities: {[(item['id'], item['shots']) for item in report['identities']]}")
    (video_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"frames": frames, "fps": fps, "report": report, "shots": [item[:4] for item in fitted]}


def make_compare(source: Path, start: int, end: int, render: Path, out: Path, width: int, height: int) -> None:
    """Source frames [start, end) beside the render, cut straight from the source file."""
    subprocess.run(
        [
            FFMPEG, "-loglevel", "error", "-y", "-threads", "4", "-i", str(source), "-i", str(render),
            "-filter_complex",
            f"[0:v]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,scale={width}:{height}[a];[a][1:v]hstack",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(out),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

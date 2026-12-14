#!/usr/bin/env python3
"""Target video in, white model out (v4): v3's people, a scene built to be scored.

v4 starts from v3 (pipeline_v3, frozen) and works on the scene. Each shot's
scene is now scored against an independent reconstruction (scene_eval.py:
depth precision / recall against Pi3 on frames between the keyframes, people
the scene hides, shape counts), so scene changes are measured like the people
were in v3.

v3's notes follow.

v2 placed people with a detector, a tracker, a pose model and many rules for
floor, scale, pose and identity. v3 takes all of that from two models and
lets the bodies settle the shot's geometry:

1. DA3 on keyframes: cameras, intrinsics, depth (as v2).
2. SAM 3 follows every person through the shot (one id, one mask per frame);
   SAM 3D Body gives each mask a full metric body in that frame's camera.
3. The bodies fix the world:
   - scale: a body's visible surface depth against DA3 depth in its mask;
   - gravity: the line from feet to neck of people standing upright;
   - floor: where the bodies' feet are (checked against a scene plane).
4. Scene blockout from fused depth (v2's object primitives, for now).
5. Every frame, the doll follows the body's joints; Blender renders it.
6. The render is checked against the source: each doll's silhouette against
   its person's SAM 3 mask (IoU), see evaluate.py.

    run_v4.sh video.mp4 [...] --output DIR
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

import numpy as np

_HERE = Path(__file__).resolve().parent
V2 = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(1, str(V2))

import detectors as v2  # noqa: E402  (read-only reuse: DA3, shots, TSDF, identities)
from people import FEET, DOLL_KEYPOINTS, embed_tracks, track_bodies  # noqa: E402

BUILD = _HERE / "build_blockout.py"
BLENDER = v2.BLENDER
FFMPEG = v2.FFMPEG

# A track shorter than this (s) is a flicker, not a person.
MIN_TRACK_SECONDS = 0.4
# Gaps a person may vanish for and still be drawn through (s).
BRIDGE_SECONDS = 1.0
# Doll keypoint slots (see people.DOLL_KEYPOINTS).
L_HIP, R_HIP, L_SHOULDER, R_SHOULDER, L_ANKLE, R_ANKLE, NECK, NOSE = 11, 12, 5, 6, 15, 16, 19, 0
L_KNEE, R_KNEE = 13, 14
# MHR70 neck: the point a body slides about when its distance changes.
ANCHOR = 69
# The doll's ankle-knee-hip-shoulder chain (m), to size it to each person.
DOLL_CHAIN = 1.32
# Smoothing of the doll's joints over time (frames, Gaussian sigma): the root (hip centre), the torso about the
# root, the head about the neck, everything else about the root. The doll hangs its whole upper body on the
# torso and the root, which SAM 3D Body fits from little in close shots (hips off screen, shoulders cut by the
# frame edge): smoothed harder than the limbs (2026-11-02; 1064a837 close-up shake 1.67 -> 0.61 px horizontally).
ROOT_SIGMA, TORSO_SIGMA, HEAD_SIGMA, LIMB_SIGMA = 4.5, 3.2, 3.2, 1.0
TORSO = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
HEAD = [0, 1, 2, 3, 4]  # nose, eyes, ears
# Gravity (solve_gravity) comes from what the scene shows upright or level, never from where people stand:
# - walls (wall_normals): labels that stand upright, how far from upright (deg) under the first guess a plane may be
#   and still count as a wall, and the sigma (deg) of "a wall is upright";
UPRIGHT_LABELS = {"wall", "building", "house", "skyscraper", "column", "pillar"}
WALL_GATE, WALL_SIGMA = 20.0, 3.0
# - level surfaces (ground_up on the ground, and on the ceiling): how far (deg) from the first guess a plane may lean and
#   still count; the cameras' up can be 20 degrees off when the camera looks down (F002, R080);
GROUND_GATE = 25.0
CEILING_LABELS = {"ceiling"}
# - upright people (body_up: ankles to neck) and the cameras' mean up, sigma (deg) of each.
BODY_UP_SIGMA, CAMERA_UP_SIGMA = 4.0, 10.0


# ---------------------------------------------------------------- cameras


def frame_cameras(c2w: np.ndarray, Ks: np.ndarray, keys: list[int], count: int, scale: tuple[float, float]):
    """Per-frame c2w (slerp between keyframes) and intrinsics at frame resolution."""
    from scipy.spatial.transform import Rotation, Slerp

    frames = np.arange(count)
    if len(keys) > 1:
        rotations = Slerp(keys, Rotation.from_matrix(c2w[:, :3, :3]))(np.clip(frames, keys[0], keys[-1])).as_matrix()
    else:
        rotations = np.repeat(c2w[:1, :3, :3], count, axis=0)
    out = np.tile(np.eye(4), (count, 1, 1))
    out[:, :3, :3] = rotations
    for axis in range(3):
        out[:, axis, 3] = np.interp(frames, keys, c2w[:, axis, 3])
    K = np.zeros((count, 3, 3))
    K[:, 2, 2] = 1.0
    sx, sy = scale
    K[:, 0, 0] = np.interp(frames, keys, Ks[:, 0, 0]) / sx
    K[:, 1, 1] = np.interp(frames, keys, Ks[:, 1, 1]) / sy
    K[:, 0, 2] = np.interp(frames, keys, Ks[:, 0, 2]) / sx
    K[:, 1, 2] = np.interp(frames, keys, Ks[:, 1, 2]) / sy
    return out, K


# ---------------------------------------------------------------- bodies -> world


def body_scale(tracks: dict, depth: np.ndarray, keys: list[int]) -> tuple[float, dict]:
    """DA3-to-metre scale from the bodies, and each track's own depth ratio with its uncertainty.

    A body's visible surface depth (SAM 3D Body, metric by the body prior)
    against DA3 depth inside its mask. The median over everyone sets the
    scale; what is left per track says how far DA3 and the body disagree about
    that one person. Mask pixels that are really background are always
    farther, so a low percentile reads the person. A small or unsteady mask
    reads less surely: the ratio's sigma grows as the mask shrinks and with
    the spread between frames.
    Returns scale, {track: (ratio, sigma of its log)}.
    """
    from scipy import ndimage

    position = {frame: view for view, frame in enumerate(keys)}
    samples, per_track = [], {}
    for track_id, track in tracks.items():
        for frame, surface in track["surface"].items():
            mask = ndimage.binary_erosion(track["key_masks"][frame], iterations=1)
            if mask.sum() < 8:
                continue
            da3 = float(np.percentile(depth[position[frame]][mask], 30))
            if da3 > 0.05:
                samples.append(surface / da3)
                per_track.setdefault(track_id, []).append((surface / da3, int(mask.sum())))
    if len(samples) < 3:
        return 1.0, {}
    scale = float(np.clip(np.median(samples), 0.3, 3.0))
    out = {}
    for track_id, values in per_track.items():
        logs = np.log([value for value, _ in values])
        spread = 1.4826 * float(np.median(np.abs(logs - np.median(logs))))
        size = 0.06 * math.sqrt(400.0 / max(float(np.median([n for _, n in values])), 1.0))
        out[track_id] = (float(np.exp(np.median(logs))) / scale, float(np.clip(max(0.06, spread, size), 0.06, 0.6)))
    return scale, out


def to_world(points_cam: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    return points_cam @ c2w[:3, :3].T + c2w[:3, 3]


def standing(points: np.ndarray) -> bool:
    """Legs straight under the hips: knees and hips both open past 155 degrees."""
    def angle(a, b, c):
        u, v = points[a] - points[b], points[c] - points[b]
        return math.degrees(math.acos(float(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9), -1, 1))))

    knees = min(angle(9, 11, 13), angle(10, 12, 14))
    hips = min(angle(5, 9, 11), angle(6, 10, 12))
    return knees > 155 and hips > 155


def body_up(tracks: dict, cams: np.ndarray, Ks: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray | None, int]:
    """Gravity from upright people: mean direction from mid-ankle to neck, in DA3 world.

    Only people whose ankles are in frame count: legs the model had to guess
    are upright by default and would tilt the world with the camera.
    """
    vectors = []
    for track in tracks.values():
        for frame, points in zip(track["frames"], track["keypoints"]):
            if not feet_seen(points, Ks[frame], size) or not standing(points):
                continue
            world = to_world(points, cams[frame])
            vector = world[69] - (world[13] + world[14]) / 2
            vectors.append(vector / max(np.linalg.norm(vector), 1e-9))
    if len(vectors) < 6:
        return None, len(vectors)
    vectors = np.array(vectors)
    guess = vectors.mean(axis=0)
    guess /= np.linalg.norm(guess)
    for cone in (25, 12):
        near = vectors[vectors @ guess > math.cos(math.radians(cone))]
        if len(near) < 4:
            break
        guess = near.mean(axis=0)
        guess /= np.linalg.norm(guess)
    return guess, len(vectors)


def feet_seen(points: np.ndarray, K: np.ndarray, size: tuple[int, int]) -> bool:
    height, width = size
    pixels = points[[13, 14]] @ K.T
    pixels = pixels[:, :2] / np.maximum(pixels[:, 2:], 1e-6)
    return bool(np.all((pixels[:, 0] > 0) & (pixels[:, 0] < width) & (pixels[:, 1] > 0) & (pixels[:, 1] < 0.98 * height)))


def slide(points: np.ndarray, factor: float) -> np.ndarray:
    """Move a body along the camera ray through its neck by `factor` of its distance.

    The neck stays on its pixel, so the head stays on the person's head; the
    rest of the body keeps its metric shape.
    """
    return points + (factor - 1.0) * points[:, ANCHOR][:, None]


def ground_points(segments: list, depth: np.ndarray, masks: np.ndarray, Ks: np.ndarray, c2w: np.ndarray,
                  labels: set[str] | None = None) -> np.ndarray:
    """World points (DA3 frame) of static pixels labelled as ground (or `labels`), every other pixel."""
    from scipy import ndimage

    from scene import FLOOR_LABELS

    labels = FLOOR_LABELS if labels is None else labels
    points = [np.zeros((0, 3))]
    for view, (segmentation, info) in enumerate(segments):
        ids = [entry["id"] for entry in info if entry["label"] in labels]
        if not ids:
            continue
        mask = ndimage.binary_erosion(np.isin(segmentation, ids) & masks[view], iterations=2)[::2, ::2]
        vs, us = np.nonzero(mask)
        if len(vs):
            cam = v2.unproject(depth[view][::2, ::2][mask], Ks[view], 2.0 * us, 2.0 * vs)
            points.append(to_world(cam, c2w[view]))
    return np.concatenate(points)


def wall_normals(segments: list, depth: np.ndarray, masks: np.ndarray, Ks: np.ndarray, c2w: np.ndarray, up: np.ndarray,
                 rng: np.random.Generator) -> list[np.ndarray]:
    """Normals of the big walls the camera sees (DA3 world), for the gravity solve: a wall stands upright.

    Static pixels labelled as walls / buildings / columns, every other pixel, become world points; up to four
    planes are taken from them (RANSAC, 5 cm). A plane counts when it is within WALL_GATE of upright under the
    first gravity guess `up` (a slanted roof or a ramp labelled wall does not) and holds at least a quarter of the
    biggest one's points. Indoors these are the room's walls; outdoors the house fronts.
    """
    from scipy import ndimage

    chunks = [np.zeros((0, 3))]
    for view, (segmentation, info) in enumerate(segments):
        ids = [entry["id"] for entry in info if entry["label"] in UPRIGHT_LABELS]
        if not ids:
            continue
        mask = ndimage.binary_erosion(np.isin(segmentation, ids) & masks[view], iterations=2)[::2, ::2]
        vs, us = np.nonzero(mask)
        if len(vs):
            cam = v2.unproject(depth[view][::2, ::2][mask], Ks[view], 2.0 * us, 2.0 * vs)
            chunks.append(to_world(cam, c2w[view]))
    points = np.concatenate(chunks)
    if len(points) < 3000:
        return []
    sample = points[rng.choice(len(points), min(30000, len(points)), replace=False)]
    least = max(500, 0.05 * len(sample))
    found, remaining = [], sample
    for _ in range(4):
        if len(remaining) < least:
            break
        best, best_count = None, 0
        for _ in range(200):
            a, b, c = remaining[rng.choice(len(remaining), 3, replace=False)]
            normal = np.cross(b - a, c - a)
            if np.linalg.norm(normal) < 1e-9:
                continue
            normal /= np.linalg.norm(normal)
            count = int((np.abs((remaining - a) @ normal) < 0.05).sum())
            if count > best_count:
                best, best_count = (normal, a), count
        if best is None or best_count < least:
            break
        inliers = np.abs((remaining - best[1]) @ best[0]) < 0.05
        centered = remaining[inliers] - remaining[inliers].mean(axis=0)
        normal = np.linalg.svd(centered, full_matrices=False)[2][2]
        if abs(float(normal @ up)) < math.sin(math.radians(WALL_GATE)):
            found.append((normal, int(inliers.sum())))
        remaining = remaining[~inliers]
    if not found:
        return []
    most = max(count for _, count in found)
    return [normal for normal, count in found if count >= 0.25 * most]


def ground_up(points: np.ndarray, up: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray | None, float]:
    """Normal of the ground planes the camera sees (a street, a terrace, a lawn), and its sigma in degrees.

    Up to three planes within GROUND_GATE degrees of `up`, each holding a real share
    of the ground points; their normals, weighted by inliers, give gravity
    as the ground has it. Two planes that agree make it surer than one.
    """
    if len(points) < 3000:
        return None, 0.0
    sample = points[rng.choice(len(points), min(20000, len(points)), replace=False)]
    normals, weights = [], []
    remaining = sample
    for _ in range(3):
        if len(remaining) < 0.15 * len(sample) or len(remaining) < 500:
            break
        best, best_count = None, 0
        for _ in range(200):
            a, b, c = remaining[rng.choice(len(remaining), 3, replace=False)]
            normal = np.cross(b - a, c - a)
            if np.linalg.norm(normal) < 1e-9:
                continue
            normal /= np.linalg.norm(normal)
            if normal @ up < 0:
                normal = -normal
            if normal @ up < math.cos(math.radians(GROUND_GATE)):
                continue
            count = int((np.abs((remaining - a) @ normal) < 0.05).sum())
            if count > best_count:
                best, best_count = (normal, a), count
        if best is None or best_count < max(500, 0.15 * len(sample)):
            break
        inliers = np.abs((remaining - best[1]) @ best[0]) < 0.05
        centered = remaining[inliers] - remaining[inliers].mean(axis=0)
        normal = np.linalg.svd(centered, full_matrices=False)[2][2]
        normals.append(normal if normal @ up > 0 else -normal)
        weights.append(float(inliers.sum()))
        remaining = remaining[~inliers]
    if not normals:
        return None, 0.0
    mean = np.average(normals, axis=0, weights=weights)
    mean /= np.linalg.norm(mean)
    agree = len(normals) > 1 and max(math.degrees(math.acos(float(np.clip(n @ mean, -1, 1)))) for n in normals) < 6.0
    return mean, 3.0 if agree else 5.0


def ground_level(points: np.ndarray, up: np.ndarray, tracks: dict, cams: np.ndarray) -> tuple[float | None, int]:
    """Height along up of the ground next to the people (for the report).

    Ground pixels within a few metres (across) of where anyone's feet are, or
    all of them when too few lie near people; the height is the densest level.
    Returns the level (None when the ground is barely seen) and the points used.
    """
    from scipy.spatial import cKDTree

    if len(points) < 300:
        return None, len(points)
    e1 = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    soles = []
    for track in tracks.values():
        for frame, keypoints in list(zip(track["frames"], track["keypoints"]))[:: max(1, len(track["frames"]) // 20)]:
            world = to_world(keypoints[FEET], cams[frame])
            soles.append(world[int(np.argmin(world @ up))])
    near = points
    if soles:
        tree = cKDTree(np.stack([np.array(soles) @ e1, np.array(soles) @ e2], axis=1))
        distance, _ = tree.query(np.stack([points @ e1, points @ e2], axis=1))
        if (distance < 2.5).sum() >= 300:
            near = points[distance < 2.5]
    if len(near) < 300:
        return None, len(near)
    heights = near @ up
    counts, edges = np.histogram(heights, bins=np.arange(heights.min() - 0.03, heights.max() + 0.06, 0.03))
    peak = int(np.argmax(np.convolve(counts, [1, 2, 3, 2, 1], mode="same")))
    level = 0.5 * (edges[peak] + edges[peak + 1])
    return float(np.median(heights[np.abs(heights - level) < 0.06])), len(near)


def _basis(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to `vector` and to each other."""
    first = np.cross(vector, [1.0, 0.0, 0.0] if abs(vector[0]) < 0.9 else [0.0, 1.0, 0.0])
    first /= np.linalg.norm(first)
    return first, np.cross(vector, first)


def solve_gravity(camera_up: np.ndarray, people_up: np.ndarray | None, ground: tuple[np.ndarray | None, float],
                  ceiling: tuple[np.ndarray | None, float], walls: list[np.ndarray]) -> tuple[np.ndarray, str]:
    """Which way is up, from everything the scene shows upright or level, in one robust least squares.

    Cues (each optional but the cameras'):
    - level surfaces: the ground planes' normal and the ceiling planes' normal are up      (sigma from ground_up)
    - upright walls: each wall normal is perpendicular to up                              (WALL_SIGMA, one each)
    - upright people: ankles to neck of people standing straight is up                   (BODY_UP_SIGMA)
    - the cameras: their mean up is roughly up (the one cue that is always there)          (CAMERA_UP_SIGMA)
    All but the cameras are robust (Cauchy): a ramp labelled ground, a slanted facade, a bent person drop out. Where
    people stand is not used: they may be on stairs, several floors, a horse, or in the air.
    Returns up and the names of the cues used.
    """
    from scipy.optimize import least_squares

    guess = people_up if people_up is not None else camera_up
    e1, e2 = _basis(guess)

    def cauchy(r, c=2.0):
        # Least squares on this minimises the Cauchy loss c^2 log(1 + r^2 / c^2).
        return np.sign(r) * c * np.sqrt(np.log1p((r / c) ** 2))

    def toward(u, v, sigma):
        off = u - v
        return [off @ e1 / math.radians(sigma), off @ e2 / math.radians(sigma)]

    used = ["camera"]
    if people_up is not None:
        used.append("bodies")
    if ground[0] is not None:
        used.append("ground")
    if ceiling[0] is not None:
        used.append("ceiling")
    if walls:
        used.append(f"walls{len(walls)}")

    def residuals(x):
        u = guess + x[0] * e1 + x[1] * e2
        u = u / np.linalg.norm(u)
        out = toward(u, camera_up, CAMERA_UP_SIGMA)
        if people_up is not None:
            out += list(cauchy(np.array(toward(u, people_up, BODY_UP_SIGMA))))
        for normal, sigma in (ground, ceiling):
            if normal is not None:
                out += list(cauchy(np.array(toward(u, normal, sigma))))
        out += [float(cauchy(float(wall @ u) / math.radians(WALL_SIGMA))) for wall in walls]
        return np.array(out)

    x = least_squares(residuals, np.zeros(2), bounds=([-0.6, -0.6], [0.6, 0.6])).x
    up = guess + x[0] * e1 + x[1] * e2
    return up / np.linalg.norm(up), "+".join(used)


def person_depths(tracks: dict, ratios: dict) -> dict:
    """Each person's distance along their camera ray, as a factor on the body model's distance: DA3's.

    The body model gives the pose, the metric size and the global scale (body_scale); the distance is DA3's depth inside
    the person's mask, factor 1 / ratio (ratio = body depth / DA3 depth). The place is built from the same DA3 depth,
    so people and place share one geometry: a person stands where the scene around them was measured, even where DA3
    is off. Clamped to [0.5, 2]; a person without a DA3 reading keeps the body model's distance. Where people stand is
    not used. A ratio far from 1 is a track-cleaning signal (inspect.triage), and a doll the agent finds in the
    wrong place is moved along its ray there (wm.set_person).
    """
    return {tid: float(np.clip(1.0 / ratios[tid][0], 0.5, 2.0)) if tid in ratios else 1.0 for tid in tracks}


# Per-frame distance from DA3 (place_people_on_da3).
DA3_WINDOW = 11  # keyframes in the running median: rejects an occluder over up to 5 keyframes in a row (R215: 4);
# a running median keeps steady motion (a monotone run) as it is
DA3_OUTLIER = math.log(1.2)  # a keyframe this far (log) from the running median is replaced: something stood in front
SMOOTH_FRAMES = 3.0  # Gaussian sigma (frames) of the per-frame distance
STATIC_WORLD, BODY_JUMPS = 0.3, 0.06  # "still in the world" (m, neck p95-p5 spread) while "the body model's depth
# jumps" (p95 log step between frames, after drop_stray_bodies: a few % for real people)


def place_people_on_da3(tracks: dict, depth: np.ndarray, keys: list[int], fallback: dict, cams: np.ndarray) -> dict:
    """Stand every person, frame by frame, at DA3's depth, with one size for the whole shot. Sets track["world_points"]
    (camera frame) and track["depth_factor"] (the size, relative to the body model's). Returns notes per track.

    The body model gives each frame's pose and the direction the person is seen in; its own distance jumps where the
    pose is hard (a sitting child: 13 % between two frames while nothing moved, R215). DA3 is read at each keyframe
    inside the person's mask (`depth` is already metric): the depth the place is built from, so people and place share
    one geometry. A keyframe far from the running median of its neighbours is an occluder in the mask: replaced by
    the median; then the readings are interpolated to every frame and smoothed (SMOOTH_FRAMES). The track itself is
    taken as the tracker gives it. Each frame, the body keeps its shape and is put with
    its neck on its own camera ray at that distance; its size, one value for the shot, is the median ratio of DA3's
    distance to the body model's, so the doll covers the person in the picture. A track with too few readings is scaled
    about the camera by `fallback` (1 / ratio): the picture is then exact. Where people stand is never used.
    Also flags a track that stays still in the world (placed by DA3) while the body model's depth jumps (an object
    taken for a person: R215's round newel post). Stillness is judged in the world, not in the picture: the camera
    may pan.
    """
    from scipy import ndimage

    position = {frame: view for view, frame in enumerate(keys)}
    notes = {}
    for tid, track in tracks.items():
        frames = np.asarray(track["frames"])
        note = {"occluded": [], "static_jitter": False}
        anchor_z = track["keypoints"][:, ANCHOR, 2]
        readings = []  # (frame, log DA3 distance of the visible surface, body surface depth / body neck depth)
        for frame in sorted(int(f) for f in track["key_masks"]):
            surface = track["surface"].get(frame)
            if surface is None or frame not in position:
                continue
            mask = ndimage.binary_erosion(track["key_masks"][frame], iterations=1)
            index = int(np.searchsorted(frames, frame))
            if mask.sum() < 8 or index >= len(frames) or frames[index] != frame or anchor_z[index] <= 0.05:
                continue
            da3 = float(np.percentile(depth[position[frame]][mask], 30))
            if da3 > 0.05:
                readings.append((frame, math.log(da3), surface / float(anchor_z[index])))
        if len(readings) >= 3:
            at = np.array([f for f, _, _ in readings], dtype=float)
            logs = np.array([lg for _, lg, _ in readings])
            median = ndimage.median_filter(logs, size=DA3_WINDOW, mode="nearest")
            bad = np.abs(logs - median) > DA3_OUTLIER
            logs = np.where(bad, median, logs)
            note["occluded"] = [int(f) for f in at[bad]]
            per_frame = ndimage.gaussian_filter1d(np.interp(frames, at, logs), SMOOTH_FRAMES, mode="nearest")
            neck = np.exp(per_frame) / float(np.median([ratio for _, _, ratio in readings]))  # surface -> neck depth
            factor = neck / anchor_z
            scale = float(np.median(factor))
            anchors = track["keypoints"][:, ANCHOR]
            track["world_points"] = scale * (track["keypoints"] - anchors[:, None]) + (anchors * factor[:, None])[:, None]
            # still in the world, while the body model's own depth jumps: maybe not a person
            steps = np.abs(np.diff(np.log(np.maximum(anchor_z, 1e-3))))
            necks = np.array([to_world(points[ANCHOR][None], cams[int(f)])[0]
                              for f, points in zip(frames, track["world_points"])])
            spread = float(np.max(np.percentile(necks, 95, axis=0) - np.percentile(necks, 5, axis=0)))
            note["static_jitter"] = bool(len(steps) and spread < STATIC_WORLD and np.percentile(steps, 95) > BODY_JUMPS)
        else:
            scale = float(fallback.get(tid, 1.0))
            track["world_points"] = track["keypoints"] * scale
        track["depth_factor"] = scale
        notes[tid] = note
    return notes


def sole_gaps(tracks: dict, cams: np.ndarray, up: np.ndarray, level: float) -> dict:
    """Per person, the median height of the lowest sole above `level` along `up` (for the report only)."""
    out = {}
    for tid, track in tracks.items():
        picks = np.linspace(0, len(track["frames"]) - 1, min(40, len(track["frames"]))).round().astype(int)
        heights = []
        for pick in picks:
            frame = int(track["frames"][pick])
            feet = to_world(track["world_points"][pick][FEET], cams[frame])
            heights.append(float(np.min(feet @ up)))
        out[tid] = float(np.median(heights)) - level if heights else 0.0
    return out


def taken_over_bodies(tracks: dict, cover: float = 0.6, free: float = 0.3, area_x: float = 1.8, shift: float = 0.5,
                      smaller: float = 0.3, near: int = 48, context: int = 8, longest: int = 48, margin: int = 1) -> dict:
    """{track: bool per frame} where SAM 3 handed the track's mask to another person (2026-11-02, people jumps).

    SAM 3 may grow one person's mask over a second person, or move it onto them, for a few frames
    (013d0295: P02 covers the ghost and the old man for frames 307-323); SAM 3D Body then fits the second
    person and the doll jumps onto them. A frame of track W is taken over by track O when W's box holds most of
    O's box (`cover` of O's area; O at least `smaller` of W's box, not someone small behind W) and W's box is
    not its usual self: area x `area_x` or more (or less), or its centre moved more than `shift` of its usual
    width, against W's usual box (median of its nearest frames within `near` that hold less than `free` of O).
    Runs of such frames (one-frame gaps joined), widened by `margin`; runs longer than `longest` frames are
    left alone (not a slip but a different track)."""

    def area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def inside(a, b):
        w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
        return max(0.0, w) * max(0.0, h) / max(area(b), 1e-6)

    index = {tid: {int(f): i for i, f in enumerate(track["frames"])} for tid, track in tracks.items()}
    taken = {tid: np.zeros(len(track["frames"]), dtype=bool) for tid, track in tracks.items()}
    for w, track in tracks.items():
        boxes, frames = track["boxes"], track["frames"].astype(int)
        for o in tracks:
            if o == w:
                continue
            shared = [f for f in frames if f in index[o]]
            held = {f: inside(boxes[index[w][f]], tracks[o]["boxes"][index[o][f]]) for f in shared}
            usual = np.array([f for f in frames if held.get(f, 0.0) < free])
            bad = []
            for f in shared:
                box, other = boxes[index[w][f]], tracks[o]["boxes"][index[o][f]]
                if held[f] < cover or area(other) < smaller * area(box):
                    continue
                around = usual[np.abs(usual - f) <= near]
                if len(around) < 3:
                    continue
                ref = np.median(boxes[[index[w][g] for g in around[np.argsort(np.abs(around - f))[:2 * context]]]], axis=0)
                ratio = area(box) / max(area(ref), 1e-6)
                moved = np.hypot((box[0] + box[2] - ref[0] - ref[2]) / 2, (box[1] + box[3] - ref[1] - ref[3]) / 2) / max(ref[2] - ref[0], 1e-6)
                if ratio >= area_x or ratio <= 1 / area_x or moved > shift:
                    bad.append(f)
            for start, end in segments_of(np.array(bad), 1) if bad else []:
                if end - start + 1 <= longest:
                    taken[w] |= (frames >= start - margin) & (frames <= end + margin)
    return taken


def drop_stray_bodies(tracks: dict, Ks: np.ndarray, size: tuple[int, int]) -> dict:
    """Replace each track's bodies that are not its person by interpolation from its good frames.

    A body is the wrong one when its neck does not project into its own
    mask's box (SAM 3D Body was handed a box over someone else), or when it
    jumps away from where the neighbouring frames put it (more than 0.3 m or
    10 % of its distance from their median). Those frames get the keypoints
    of the good frames around them, linearly in between, so the doll neither
    jumps onto someone else nor twitches (SAM 3D Body may be handed the wrong
    box on most frames of a track: the projection test decides, not a vote).
    So is a body on a frame where SAM 3 handed the track's mask to someone else (taken_over_bodies): the
    mask then spans that person, so the projection test passes, and the run can outlast the neighbours' test.
    A track with almost no good frame is left alone. Returns {track: frames replaced}.
    """
    from scipy import ndimage

    height, width = size
    small_h = int(round(height * 320 / width))
    taken = taken_over_bodies(tracks)
    replaced = {}
    for tid, track in tracks.items():
        frames, points = track["frames"], track["keypoints"]
        good = np.ones(len(frames), dtype=bool)
        for index, frame in enumerate(frames):
            packed = track["eval"].get(int(frame))
            if packed is None:
                continue
            mask = np.unpackbits(packed)[: small_h * 320].reshape(small_h, 320).astype(bool)
            labels, count = ndimage.label(mask)
            if count == 0:
                continue
            sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
            ys, xs = np.nonzero(np.isin(labels, 1 + np.flatnonzero(sizes >= 0.1 * sizes.max())))
            x0, x1 = xs.min() * width / 320, (xs.max() + 1) * width / 320
            y0, y1 = ys.min() * width / 320, (ys.max() + 1) * width / 320
            pad_x, pad_y = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
            neck = Ks[frame] @ points[index][ANCHOR]
            u, v = neck[:2] / max(neck[2], 1e-6)
            good[index] = x0 - pad_x <= u <= x1 + pad_x and y0 - pad_y <= v <= y1 + pad_y
        good &= ~taken[tid]
        necks = points[:, ANCHOR]
        for index in range(len(frames)):
            window = [j for j in range(max(0, index - 3), min(len(frames), index + 4)) if good[j] and j != index]
            if good[index] and len(window) >= 2:
                middle = np.median(necks[window], axis=0)
                if np.linalg.norm(necks[index] - middle) > max(0.3, 0.1 * float(middle[2])):
                    good[index] = False
        if good.all() or good.sum() < max(3, 0.1 * len(good)):
            continue
        keep = np.flatnonzero(good)
        fixed = points.copy()
        for index in np.flatnonzero(~good):
            fixed[index] = np.stack([np.stack([np.interp(frames[index], frames[keep], points[keep][:, joint, axis]) for axis in range(3)])
                                     for joint in range(points.shape[1])])
        track["keypoints"] = fixed
        bad = {int(frame) for frame in frames[~good]}
        track["surface"] = {frame: value for frame, value in track["surface"].items() if frame not in bad}
        replaced[tid] = len(bad)
    return replaced


def separate_people(tracks: dict, Ks: np.ndarray, size: tuple[int, int], gap: float = 0.25, apart: float = 0.4) -> dict:
    """Per frame, put people in the depth order their masks show, and never inside each other.

    SAM 3 masks hold only what is visible of a person, so when B's torso
    joints fall outside B's own mask and inside A's, A hides them: A stands in
    front of B there (a joint inside both masks proves nothing): A's neck must be
    at least `gap` nearer the camera than B's. People whose necks come closer
    than `apart` with no such evidence keep their order and are pushed apart.
    Each fix slides both bodies along their own camera rays (heads stay on
    their pixels), half each; the per-frame factors are then smoothed over
    time so the fix does not twitch. Works on track["world_points"] (camera
    space). Returns {track: frames changed}.
    """
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

    height, width = size
    small_h = int(round(height * 320 / width))
    torso = [69, 5, 6, 9, 10]
    ids = list(tracks)
    index = {tid: {int(f): i for i, f in enumerate(tracks[tid]["frames"])} for tid in ids}
    factor = {tid: np.ones(len(tracks[tid]["frames"])) for tid in ids}

    def mask_of(tid, frame):
        packed = tracks[tid]["eval"].get(frame)
        return None if packed is None else np.unpackbits(packed)[: small_h * 320].reshape(small_h, 320).astype(bool)

    def covered(front, back, frame):
        # B's torso joints that B's own mask lacks (hidden) and A's mask holds (A is over them).
        over, own = mask_of(front, frame), mask_of(back, frame)
        if over is None or own is None:
            return False
        points = tracks[back]["world_points"][index[back][frame]][torso] @ Ks[frame].T
        uv = points[:, :2] / np.maximum(points[:, 2:], 1e-6) * 320 / width
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < 320) & (uv[:, 1] >= 0) & (uv[:, 1] < small_h)
        u, v = uv[inside, 0].astype(int), uv[inside, 1].astype(int)
        return int((over[v, u] & ~own[v, u]).sum()) >= 2

    for a_pos, a in enumerate(ids):
        for b in ids[a_pos + 1 :]:
            for frame in set(index[a]) & set(index[b]):
                ia, ib = index[a][frame], index[b][frame]
                na, nb = tracks[a]["world_points"][ia][ANCHOR], tracks[b]["world_points"][ib][ANCHOR]
                a_front, b_front = covered(a, b, frame), covered(b, a, frame)
                if a_front == b_front:
                    if np.linalg.norm(na - nb) >= apart:
                        continue
                    a_front = na[2] <= nb[2]
                near, far, i_near, i_far = (a, b, ia, ib) if a_front else (b, a, ib, ia)
                zn, zf = tracks[near]["world_points"][i_near][ANCHOR][2], tracks[far]["world_points"][i_far][ANCHOR][2]
                short = zn - (zf - gap)
                if short <= 0:
                    continue
                factor[near][i_near] = min(factor[near][i_near], 1.0 - 0.5 * short / zn)
                factor[far][i_far] = max(factor[far][i_far], 1.0 + 0.5 * short / zf)
    changed = {}
    for tid in ids:
        f = factor[tid]
        if np.allclose(f, 1.0):
            continue
        changed[tid] = int((np.abs(f - 1.0) > 1e-6).sum())
        # Hold each fix a few frames either side, then smooth: no twitch where it starts or ends.
        nearer = gaussian_filter1d(minimum_filter1d(np.minimum(f, 1.0), 7), 2.0)
        deeper = gaussian_filter1d(maximum_filter1d(np.maximum(f, 1.0), 7), 2.0)
        f = nearer * deeper
        points = tracks[tid]["world_points"]
        tracks[tid]["world_points"] = points + (f[:, None, None] - 1.0) * points[:, ANCHOR][:, None]
    return changed


def segments_of(frames: np.ndarray, bridge: int) -> list[tuple[int, int]]:
    """Runs of frames, joining gaps up to `bridge` frames. Inclusive [start, end]."""
    runs = [[int(frames[0]), int(frames[0])]]
    for frame in frames[1:]:
        if frame - runs[-1][1] <= bridge + 1:
            runs[-1][1] = int(frame)
        else:
            runs.append([int(frame), int(frame)])
    return [tuple(run) for run in runs]


def person_entry(name: str, track: dict, cams: np.ndarray, fps: float) -> dict:
    """World joints per frame for the doll, smoothed, with facing yaw and a rough pose."""
    from scipy.ndimage import gaussian_filter1d

    frames = track["frames"]
    world = np.stack([to_world(points[DOLL_KEYPOINTS], cams[frame]) for frame, points in zip(frames, track["world_points"])])
    samples, segments = [], []
    for start, end in segments_of(frames, int(round(BRIDGE_SECONDS * fps))):
        span = np.arange(start, end + 1)
        inside = (frames >= start) & (frames <= end)
        known = frames[inside]
        filled = np.stack([np.stack([np.interp(span, known, world[inside][:, joint, axis]) for axis in range(3)], axis=-1)
                           for joint in range(world.shape[1])], axis=1)
        # The root wobbles with depth noise more than the limbs do around it; the torso and the head
        # carry the doll's upper body (see ROOT_SIGMA).
        root = (filled[:, L_HIP] + filled[:, R_HIP]) / 2
        relative = filled - root[:, None]
        if len(span) > 3:
            torso = gaussian_filter1d(relative[:, TORSO], TORSO_SIGMA, axis=0, mode="nearest")
            relative = gaussian_filter1d(relative, LIMB_SIGMA, axis=0, mode="nearest")
            relative[:, TORSO] = torso
            root = gaussian_filter1d(root, ROOT_SIGMA, axis=0, mode="nearest")
        filled = relative + root[:, None]
        if len(span) > 3:
            neck = filled[:, NECK][:, None]
            filled[:, HEAD] = gaussian_filter1d(filled[:, HEAD] - neck, HEAD_SIGMA, axis=0, mode="nearest") + neck
        for frame, joints in zip(span, filled):
            right = (joints[R_HIP] - joints[L_HIP]) + (joints[R_SHOULDER] - joints[L_SHOULDER])
            forward = np.cross([0.0, 0.0, 1.0], right)
            yaw = math.atan2(-forward[0], forward[1]) if np.linalg.norm(forward[:2]) > 1e-6 else 0.0
            hip_height = float((joints[L_HIP][2] + joints[R_HIP][2]) / 2 - min(joints[L_ANKLE][2], joints[R_ANKLE][2]))
            samples.append([int(frame), round(yaw, 4), "sit" if hip_height < 0.6 else "stand",
                            [[round(float(v), 4) for v in joint] for joint in joints]])
        segments.append([int(start), int(end)])
    # The doll keeps its shape but takes the person's size: ankle to shoulder.
    legs = [np.linalg.norm(world[:, a] - world[:, b], axis=1) for a, b in ((L_ANKLE, L_KNEE), (L_KNEE, L_HIP), (R_ANKLE, R_KNEE), (R_KNEE, R_HIP))]
    trunk = np.linalg.norm((world[:, L_HIP] + world[:, R_HIP]) / 2 - (world[:, L_SHOULDER] + world[:, R_SHOULDER]) / 2, axis=1)
    chain = float(np.median((legs[0] + legs[1] + legs[2] + legs[3]) / 2 + trunk))
    # 0.45..1.25: a 0.8 m child to a 2.2 m adult (the size now also carries DA3's distance, place_people_on_da3)
    scale = round(float(np.clip(chain / DOLL_CHAIN, 0.45, 1.25)), 3)
    # The unwrapped yaw keeps the doll from spinning the long way round.
    yaws = np.unwrap([sample[1] for sample in samples])
    for sample, yaw in zip(samples, yaws):
        sample[1] = round(float(yaw), 4)
    return {"name": name, "kind": "person", "track": int(track["id"]), "scale": scale, "segments": segments, "samples": samples,
            "visible": [segments[0][0] / fps, (segments[-1][1] + 1) / fps]}


# ---------------------------------------------------------------- shot


def observe_cache(name: str, observed: dict | None = None) -> dict | None:
    """DA3 and body tracks of a shot, kept under $V4_CACHE so later stages can be re-tuned without the models."""
    import pickle

    root = os.environ.get("V4_CACHE")
    if not root:
        return None
    path = Path(root) / f"{name}.pkl"
    if observed is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(observed))
        return observed
    return pickle.loads(path.read_bytes()) if path.exists() else None


def fit_shot(frames: np.ndarray, fps: float, name: str) -> tuple[dict, list[dict], dict, dict]:
    """Cameras, scene, bodies for one shot. Returns payload, person tracks (for identities), stats, eval masks."""
    from scipy import ndimage
    from scipy.spatial.transform import Rotation

    from scene_eval import agreement, eval_frames, evaluate_scene, reference
    from scene import build_scene
    from scene_objects import segment_views

    count, image_h, image_w = frames.shape[:3]
    keys = v2.keyframe_indices(count)
    lap = v2.Laps()
    cached = observe_cache(name)
    if cached is None:
        prediction = v2.da3().inference([frames[index] for index in keys], use_ray_pose=True)
        lap("da3")
        w2c = np.tile(np.eye(4), (len(keys), 1, 1))
        w2c[:, :3, :4] = prediction.extrinsics
        observed = {"depth": prediction.depth, "conf": prediction.conf, "c2w": np.linalg.inv(w2c), "Ks": prediction.intrinsics}
        proc_h, proc_w = observed["depth"].shape[1:]
        cams, frame_K = frame_cameras(observed["c2w"], observed["Ks"], keys, count, (proc_w / image_w, proc_h / image_h))
        observed["tracks"] = track_bodies(frames, frame_K, keys, (proc_h, proc_w))
        lap("bodies")
        observe_cache(name, observed)
    else:
        observed = cached
    depth, conf, c2w, Ks, tracks = (observed[key] for key in ("depth", "conf", "c2w", "Ks", "tracks"))
    ref = observe_cache(f"{name}_ref")
    if ref is None:
        ref = reference(frames, keys, eval_frames(count, keys))
        lap("reference")
        observe_cache(f"{name}_ref", ref)
    c2w = c2w.copy()
    proc_h, proc_w = depth.shape[1:]
    cams, frame_K = frame_cameras(c2w, Ks, keys, count, (proc_w / image_w, proc_h / image_h))
    shortest = max(3, int(MIN_TRACK_SECONDS * fps))
    tracks = {tid: track for tid, track in tracks.items() if len(track["frames"]) >= min(shortest, max(3, count // 2))}
    for tid, track in tracks.items():
        track["id"] = tid
    # Bodies that belong to someone else or jump: replaced from the track's good frames.
    stray = drop_stray_bodies(tracks, frame_K, (image_h, image_w))

    # Scale from the bodies; what DA3 and each body still disagree on is
    # settled with the floor below.
    world_scale, track_ratio = body_scale(tracks, depth, keys)
    depth = depth * world_scale
    c2w[:, :3, 3] *= world_scale
    cams[:, :3, 3] *= world_scale

    # Static scene: DA3 pixels off depth edges, outside people (their own SAM 3
    # masks, and Mask2Former's for anyone too small to track). Parked vehicles
    # stay: they are part of the scene.
    segments = segment_views([frames[index] for index in keys], (proc_h, proc_w))
    lap("segment")
    position = {frame: view for view, frame in enumerate(keys)}
    movers = np.zeros(depth.shape, dtype=bool)
    for view, (segmentation, info) in enumerate(segments):
        ids = [entry["id"] for entry in info if entry["label"] in {"person", "animal"}]
        if ids:
            movers[view] = np.isin(segmentation, ids)
    people_masks = np.zeros(depth.shape, dtype=bool)
    for track in tracks.values():
        for frame, mask in track["key_masks"].items():
            people_masks[position[frame]] |= mask
    movers |= people_masks
    masks = np.zeros(depth.shape, dtype=bool)
    max_range = float(np.clip(3.0 * np.median(depth), 8.0, 80.0))
    for view in range(len(keys)):
        mask = conf[view] >= np.percentile(conf[view], 30)
        mask &= depth[view] < max_range
        grad_y, grad_x = np.gradient(depth[view])
        mask &= np.hypot(grad_x, grad_y) < 0.04 * depth[view]
        mask &= ~ndimage.binary_dilation(movers[view], iterations=3)
        masks[view] = mask
    weights = conf / max(float(np.percentile(conf, 90)), 1e-6)
    vs, us = np.mgrid[0:proc_h, 0:proc_w]
    world_points = []
    for view in range(len(keys)):
        sample = masks[view][::3, ::3]
        cam = v2.unproject(depth[view][::3, ::3][sample], Ks[view], us[::3, ::3][sample].astype(np.float64),
                           vs[::3, ::3][sample].astype(np.float64))
        world_points.append(to_world(cam, c2w[view]))
    points = np.concatenate(world_points)
    lap("static_points")

    # Gravity from what the scene shows upright or level (solve_gravity): walls, the ground, the ceiling, upright
    # people (kept free of roll like the cameras are), the cameras. Where people stand is not used.
    rng = np.random.default_rng(0)
    camera_up = -c2w[:, :3, 1].mean(axis=0)
    camera_up /= np.linalg.norm(camera_up)
    people_up, upright = body_up(tracks, cams, frame_K, (image_h, image_w))
    if people_up is not None:
        right = c2w[:, :3, 0].mean(axis=0)
        right /= np.linalg.norm(right)
        level = people_up - (people_up @ right) * right
        level /= np.linalg.norm(level)
        people_up = level if level @ camera_up > math.cos(math.radians(40)) else None
    guess = people_up if people_up is not None else camera_up
    floor_points = ground_points(segments, depth, masks, Ks, c2w)
    ground = ground_up(floor_points, guess, rng)
    ceiling = ground_up(ground_points(segments, depth, masks, Ks, c2w, CEILING_LABELS), guess, rng)
    walls = wall_normals(segments, depth, masks, Ks, c2w, guess, rng)
    up, up_source = solve_gravity(camera_up, people_up, ground, ceiling, walls)
    ground_at, ground_count = ground_level(floor_points, up, tracks, cams)

    # Each person, frame by frame, at DA3's depth (the depth the place is built from), one size for the shot;
    # occluded keyframes replaced (place_people_on_da3). person_depths: the fallback for a track
    # with too few DA3 readings (the only tracks a depth_factor edit still acts on).
    factors = person_depths(tracks, track_ratio)
    person_notes = place_people_on_da3(tracks, depth, keys, factors, cams)
    # Depth order from the masks (v4r10). Off by default since v4r11: a body the
    # model sized or placed wrong (a back to the camera, close up) puts its own
    # joints outside its mask and fakes the evidence (#32 came out reversed).
    separated = separate_people(tracks, frame_K, (image_h, image_w)) if os.environ.get("V4_SEPARATE", "0") == "1" else {}
    # z = 0: the floor plane the scene shows; else a guess below the cameras. People do not set it.
    plane = v2.fit_ground(points, up, c2w[:, :3, 3], rng)
    floor = None
    if plane is not None:
        offset, ground_source = plane[1], "plane"
    else:
        offset = min(float(np.percentile(points @ up, 1)) - 0.05, float(np.mean(c2w[:, :3, 3] @ up)) - 1.4)
        ground_source = "assumed"
    for tid, gap in sole_gaps(tracks, cams, up, offset).items():
        tracks[tid]["sole_gap"] = gap
    transform = v2.world_frame(up, offset, c2w[0])
    wall_yaw = v2.manhattan_yaw(depth, masks, Ks, transform[None] @ c2w)
    turn = np.eye(4)
    turn[:2, :2] = [[math.cos(-wall_yaw), -math.sin(-wall_yaw)], [math.sin(-wall_yaw), math.cos(-wall_yaw)]]
    transform = turn @ transform
    points = to_world(points, transform)
    key_cams = transform[None] @ c2w
    cams = transform[None] @ cams
    lap("world")

    low = np.percentile(points, 0.5, axis=0)
    high = np.percentile(points, 99.5, axis=0)
    low[2] = max(low[2], -0.2)
    voxel = float(np.clip(np.max(high - low) / 60.0, 0.08, 0.5))
    objects, person_tracks, bodies = [], [], []
    ordered = sorted(tracks.values(), key=lambda track: -len(track["frames"]))
    for number, track in enumerate(ordered, start=1):
        entry = person_entry(f"person_{number}", track, cams, fps)
        objects.append(entry)
        person_tracks.append({"name": entry["name"], "embedding": None, "top_rgb": None, "bottom_rgb": None,
                              "span": (track["frames"][0] / fps, track["frames"][-1] / fps), "seen": len(track["frames"]),
                              "_track": track})
        picked = entry["samples"][:: max(1, int(fps // 4))]
        sitting = sum(sample[2] == "sit" for sample in picked) > 0.5 * len(picked)
        seen_feet = float(np.mean([feet_seen(points, frame_K[frame], (image_h, image_w))
                                   for frame, points in zip(track["frames"], track["keypoints"])]))
        bodies.append((np.concatenate([np.array(sample[3]) for sample in picked]), sitting, seen_feet))
    lap("people")

    # The scene comes last: every piece is checked against the views and the bodies.
    solid = v2.tsdf_volume(depth, masks, weights, Ks, key_cams, low, high, voxel)
    # Where DA3 and Pi3 agree: what the scene fit trusts most (v4r7).
    trusted = agreement(ref, depth, Ks, keys, masks)
    # How deep each doll stands on its person's pixels: at DA3's depth there (place_people_on_da3).
    doll_depth = np.zeros(depth.shape, dtype=np.float32)
    for track in tracks.values():
        for frame, mask in track["key_masks"].items():
            view = position[frame]
            doll_depth[view][mask] = np.maximum(doll_depth[view][mask], depth[view][mask])
    primitives, categories, scene_check = build_scene(
        [frames[index] for index in keys], depth, conf, masks, people_masks, Ks, key_cams, segments, solid, low, voxel,
        v2.blockout_primitives, bodies, trusted, doll_depth)
    lap("scene")
    proc_K = frame_K.copy()
    proc_K[:, 0] *= proc_w / image_w
    proc_K[:, 1] *= proc_h / image_h
    os.environ["SCENE_EVAL_NAME"] = name
    floor_z = scene_check.get("floor_z", 0.0)
    floor_plane = scene_check.get("floor") or {"z": floor_z, "slope": [0.0, 0.0], "pivot": [0.0, 0.0]}
    scene_eval = evaluate_scene(primitives, frames, keys, ref, depth, conf, masks, Ks, proc_K, cams, tracks, max_range, floor_plane)
    lap("scene_eval")

    out_w, out_h = image_w - image_w % 2, image_h - image_h % 2
    rotations = Rotation.from_matrix(cams[:, :3, :3] @ v2.CV_TO_BLENDER)
    quats = rotations.as_quat()
    lens = frame_K[:, 0, 0] * 36.0 / image_w
    camera = [[round(index / fps, 4), *[round(float(v), 4) for v in cams[index][:3, 3]],
               *[round(float(v), 6) for v in (q[3], q[0], q[1], q[2])], round(float(l), 3)]
              for index, (q, l) in enumerate(zip(quats, lens))]
    stats = {
        "frames": count,
        "views": len(keys),
        "ground": ground_source,
        "up": up_source,
        "upright_samples": upright,
        "up_tilt_deg": round(math.degrees(math.acos(float(np.clip(up @ camera_up, -1, 1)))), 1),
        "camera_height_m": round(float(np.median(cams[:, 2, 3])), 2),
        "world_scale": round(world_scale, 3),
        "camera_travel_m": round(float(np.linalg.norm(cams[-1, :3, 3] - cams[0, :3, 3])), 2),
        "camera_turn_deg": round(float(np.degrees((rotations[0].inv() * rotations[-1]).magnitude())), 1),
        "voxel_m": round(voxel, 3),
        "ground_points": ground_count,
        "ground_up_deg": None if ground[0] is None else round(math.degrees(math.acos(float(np.clip(ground[0] @ up, -1, 1)))), 1),
        "ground_level_gap": None if ground_at is None else round(float(ground_at - offset), 3),
        "scene_check": scene_check,
        "scene_eval": scene_eval,
        "objects": categories,
        "boxes": sum(1 for item in primitives if item["kind"] == "box"),
        "cylinders": sum(1 for item in primitives if item["kind"] == "cylinder"),
        "people": len(objects),
        "person_da3_ratio": {entry["name"]: [round(v, 3) for v in track_ratio.get(track["id"], (float("nan"), float("nan")))]
                             for entry, track in zip(objects, ordered)},
        "person_depth_factor": {entry["name"]: round(track["depth_factor"], 3) for entry, track in zip(objects, ordered)},
        "person_depth_notes": {entry["name"]: person_notes.get(track["id"], {}) for entry, track in zip(objects, ordered)},
        "person_sole_gap": {entry["name"]: round(track["sole_gap"], 3) for entry, track in zip(objects, ordered)},
        "person_scale": {entry["name"]: entry["scale"] for entry in objects},
        "person_frames_replaced": {entry["name"]: stray.get(track["id"], 0) for entry, track in zip(objects, ordered)},
        "person_frames_separated": {entry["name"]: separated.get(track["id"], 0) for entry, track in zip(objects, ordered)},
        "seconds": lap.done(),
    }
    payload = {"name": name, "fps": fps, "frames": count, "width": out_w, "height": out_h, "sensor_width": 36.0,
               "camera": camera, "objects": objects, "primitives": primitives, "floor_z": floor_z, "floor": floor_plane, "voxel": voxel, "stats": stats}
    eval_masks = {entry["name"]: {int(frame): packed for frame, packed in track["eval"].items()}
                  for entry, track in zip(objects, ordered)}
    return payload, person_tracks, stats, eval_masks


# ---------------------------------------------------------------- video


def fit_video(video: Path, video_dir: Path, single_shot: bool = False) -> dict:
    frames, fps = v2.read_video(video)
    shots = v2.split_shots(frames)
    if single_shot:
        shots = [max(shots, key=lambda shot: shot[1] - shot[0])]
    video_dir.mkdir(parents=True, exist_ok=True)
    print(f"{video.name}: {len(frames)} frames at {fps:.3f} fps, {len(shots)} shots {shots}", flush=True)
    report = {"source": str(video), "fps": fps, "frames": len(frames), "width": int(frames.shape[2]),
              "height": int(frames.shape[1]), "shots": [], "pipeline": "v4"}
    fitted = []
    for number, (start, end) in enumerate(shots, start=1):
        name = f"{video.stem}_shot{number:02d}"
        payload, person_tracks, stats, eval_masks = fit_shot(frames[start:end], fps, name)
        embed_tracks(frames[start:end], {i: item["_track"] for i, item in enumerate(person_tracks)}, v2.dino)
        for item in person_tracks:
            item["embedding"], item["top_rgb"] = item["_track"]["embedding"], item["_track"]["top_rgb"]
        stats.update({"start": start, "end": end})
        report["shots"].append(stats)
        print(f"  {name} [{start}:{end}] {stats}", flush=True)
        fitted.append((number, start, end, payload, person_tracks, eval_masks))
    identities = v2.assign_identities([item[4] for item in fitted])
    lookup = {(shot, track): identity for identity in identities for shot, track in identity["tracks"]}
    for shot, (number, start, end, payload, _, eval_masks) in enumerate(fitted):
        for entry in payload["objects"]:
            identity = lookup.get((shot, entry["name"]))
            if identity is not None:
                entry["identity"], entry["color"] = identity["id"], identity["color"]
        shot_dir = video_dir / f"shot{number:02d}"
        shot_dir.mkdir(parents=True, exist_ok=True)
        (shot_dir / "scene.json").write_text(json.dumps(payload), encoding="utf-8")
        np.savez_compressed(shot_dir / "masks.npz", **{f"{name}/{frame}": packed for name, per in eval_masks.items()
                                                       for frame, packed in per.items()})
    report["identities"] = [{"id": item["id"], "shots": sorted({shot + 1 for shot, _ in item["tracks"]}),
                             "tracks": len(item["tracks"]), "color": item["color_name"]} for item in identities]
    print(f"  identities: {[(item['id'], item['shots']) for item in report['identities']]}", flush=True)
    (video_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"frames": frames, "fps": fps, "report": report, "shots": [item[:4] for item in fitted]}


def load_fitted(video: Path, video_dir: Path) -> dict:
    """What fit_video returned, rebuilt from report.json and the shots' scene.json."""
    frames, fps = v2.read_video(video)
    report = json.loads((video_dir / "report.json").read_text())
    shots = [(number, shot["start"], shot["end"],
              json.loads((video_dir / f"shot{number:02d}" / "scene.json").read_text()))
             for number, shot in enumerate(report["shots"], start=1)]
    return {"frames": frames, "fps": fps, "report": report, "shots": shots}


def render_shot(payload: dict, source: np.ndarray, out_dir: Path) -> Path:
    """Blender render plus the per-doll silhouette pass, then source | render side by side."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = out_dir / "scene.json"
    blend_path = out_dir / f"{payload['name']}.blend"
    video_path = out_dir / f"{payload['name']}.mp4"
    frames_dir, eval_dir = out_dir / "_frames", out_dir / "_eval"
    scene_path.write_text(json.dumps(payload), encoding="utf-8")
    for folder in (frames_dir, eval_dir):
        if folder.exists():
            shutil.rmtree(folder)
    env = dict(os.environ)
    # The CUDA compat libcuda fails cuInit with this driver; the system one goes first.
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, ["/usr/lib/x86_64-linux-gnu", env.get("LD_LIBRARY_PATH")]))
    with (out_dir / "blender.log").open("w") as handle:
        subprocess.run([BLENDER, "--background", "--python", str(BUILD), "--", str(scene_path), str(blend_path),
                        str(frames_dir), str(eval_dir)], check=True, stdout=handle, stderr=subprocess.STDOUT, env=env)
    v2.encode(str(frames_dir / "frame_%04d.png"), payload["fps"], video_path)
    shutil.rmtree(frames_dir)
    source_dir = out_dir / "_source"
    source_dir.mkdir(exist_ok=True)
    for index, frame in enumerate(source):
        cv2.imwrite(str(source_dir / f"frame_{index + 1:04d}.jpg"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-framerate", f"{payload['fps']:.6f}", "-i",
                    str(source_dir / "frame_%04d.jpg"), "-i", str(video_path), "-filter_complex",
                    f"[0:v]scale={payload['width']}:{payload['height']}[a];[a][1:v]hstack", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", str(out_dir / f"{payload['name']}_compare.mp4")], check=True)
    shutil.rmtree(source_dir)
    return video_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Target videos in, white-model blends and renders out (v4).")
    parser.add_argument("videos", nargs="*")
    parser.add_argument("--input-dir")
    parser.add_argument("--output", default="out/default")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--single-shot", action="store_true")
    parser.add_argument("--rerender", action="store_true", help="Render the scene.json files already in --output")
    args = parser.parse_args()
    v2.pick_gpu()
    from evaluate import evaluate_video

    output = Path(args.output)
    if not output.is_absolute():
        output = _HERE / output
    for video in v2.collect_inputs(args):
        video_dir = output / video.stem
        if args.rerender:
            fitted = load_fitted(video, video_dir)
        else:
            fitted = fit_video(video, video_dir, args.single_shot)
        if args.no_render:
            print(f"scored {video_dir} {evaluate_video(video_dir)}", flush=True)
            continue
        renders, compares = [], []
        frames = fitted["frames"]
        for number, start, end, payload in fitted["shots"]:
            shot_dir = video_dir / f"shot{number:02d}"
            renders.append(render_shot(payload, frames[start:end], shot_dir))
            compares.append(shot_dir / f"{payload['name']}_compare.mp4")
        width = frames.shape[2] - frames.shape[2] % 2
        height = frames.shape[1] - frames.shape[1] % 2
        v2.concat(renders, video_dir / f"{video.stem}_whitemodel.mp4", width, height)
        v2.concat(compares, video_dir / f"{video.stem}_compare.mp4", 2 * width, height)
        scores = evaluate_video(video_dir)
        print(f"wrote {video_dir / (video.stem + '_whitemodel.mp4')} {scores}", flush=True)


if __name__ == "__main__":
    main()

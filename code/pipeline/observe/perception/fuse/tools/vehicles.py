"""Vehicles of one shot (pplagent_v3): tracked, moving or parked, placed in the white model.

v4 treats every car as static scene: a car driving through the shot leaves a
smear of boxes along its way, and there is no car in the white model. Here:

1. SAM 3 follows every "vehicle" through the shot (one id, a mask per frame;
   the same tracker v4 uses for people), masks kept at the DA3 keyframes;
2. moving or parked, in DA3's own 3D (cached depth and cameras, before the
   world solve): a track moves when the first and last thirds of its
   keyframes stand apart, more than its centre's own jitter, in steps rather
   than one jump (see moving()); RT-DETR names each track (classify()) and
   only cars, trucks and buses are built;
3. moving vehicles join the movers (their pixels leave the static scene, as
   people's do) and become animated objects: a path of (time, x, y, z, yaw)
   per keyframe on the floor (smoothed, the heading held where the car is
   slow, see steady()), a car-shaped body sized from what is seen;
   parked vehicles stay scene and are built as a car (body + cabin) in place
   of the coarse boxes they made.

The 3D of each vehicle comes from the run's own world points at the
keyframes (geometry: the static scene's frame), so it lines up with the scene
and the cameras.
"""

from __future__ import annotations

import math

import numpy as np

MIN_AREA = 0.002  # share of the frame
# A car as v4's add_vehicle draws it: width, length, height (m); clamps for what is measured.
CAR = (1.85, 4.5, 1.5)
LENGTH = (3.5, 12.0)
HEIGHT = (1.2, 3.5)
# Moving test (moving()): net move between the first and last thirds of the keyframes (DA3 units), against
# NOISE_X times the centre's jitter; no step over JUMP_SHARE of the net move; at least MIN_KEYS keyframes.
MIN_NET, NOISE_X, JUMP_SHARE, MIN_KEYS = 3.0, 3.0, 0.5, 4
# Heading of a moving vehicle (steady()): from the smoothed path where it moves at least MIN_SPEED m/s, else held.
MIN_SPEED = 1.0
# RT-DETR classes built as cars (classify()); other "vehicle" tracks are not built.
CARS = {"car", "truck", "bus"}


def track(frames: np.ndarray, keys: list[int], key_size: tuple[int, int], prompt: str = "vehicle") -> dict[int, dict]:
    """{track id: {"frames": [...], "key_masks": {keyframe: bool mask at key_size}, "area": [...]}}."""
    import cv2
    import torch

    from people import sam3

    processor, model, _ = sam3()
    count = len(frames)
    keyset = set(keys)
    key_h, key_w = key_size
    session = processor.init_video_session(video=list(frames), inference_device="cuda", video_storage_device="cpu",
                                           processing_device="cpu", dtype=torch.bfloat16)
    session = processor.add_text_prompt(session, prompt)
    tracks: dict[int, dict] = {}
    for output in model.propagate_in_video_iterator(session):
        frame = output.frame_idx
        result = processor.postprocess_outputs(session, output)
        ids = result["object_ids"].tolist()
        if not ids:
            continue
        masks = result["masks"].cpu().numpy()
        for i, tid in enumerate(ids):
            area = float(masks[i].mean())
            if area < MIN_AREA:
                continue
            ys, xs = np.nonzero(masks[i])
            entry = tracks.setdefault(int(tid), {"frames": [], "key_masks": {}, "area": [], "centroid": []})
            entry["frames"].append(int(frame))
            entry["area"].append(area)
            entry["centroid"].append((float(xs.mean() / masks[i].shape[1]), float(ys.mean() / masks[i].shape[0])))
            if frame in keyset:
                entry["key_masks"][int(frame)] = cv2.resize(masks[i].astype(np.uint8), (key_w, key_h),
                                                           interpolation=cv2.INTER_NEAREST).astype(bool)
    session = None
    torch.cuda.empty_cache()
    shortest = max(3, int(0.1 * count))
    tracks = split(tracks)
    return {tid: entry for tid, entry in tracks.items() if len(entry["frames"]) >= shortest and len(entry["key_masks"]) >= 2}


def split(tracks: dict) -> dict:
    """SAM 3 may hand a track to another vehicle (R123: the parked tractor's id moves to a car far down the road,
    which reads as 47 m of travel): split a track where its mask jumps between consecutive seen frames (centroid
    by more than a quarter of the frame, or area by more than 4x)."""
    out, next_id = {}, max(tracks, default=0) + 1000
    for tid, entry in tracks.items():
        pieces, current = [], [0]
        for i in range(1, len(entry["frames"])):
            (x0, y0), (x1, y1) = entry["centroid"][i - 1], entry["centroid"][i]
            ratio = entry["area"][i] / max(entry["area"][i - 1], 1e-9)
            if math.hypot(x1 - x0, y1 - y0) > 0.25 or not 0.25 <= ratio <= 4:
                pieces.append(current)
                current = []
            current.append(i)
        pieces.append(current)
        for number, piece in enumerate(pieces):
            frames = [entry["frames"][i] for i in piece]
            part = {"frames": frames, "area": [entry["area"][i] for i in piece], "centroid": [entry["centroid"][i] for i in piece],
                    "key_masks": {f: m for f, m in entry["key_masks"].items() if frames[0] <= f <= frames[-1]}}
            out[tid if number == 0 else next_id] = part
            if number:
                next_id += 1
    return out


def moving(tracks: dict, depth: np.ndarray, conf: np.ndarray, Ks: np.ndarray, c2w: np.ndarray, keys: list[int]) -> dict[int, dict]:
    """Per track: centre path in DA3's world at its keyframes, travel, size, and whether it moves."""
    position = {frame: view for view, frame in enumerate(keys)}
    out = {}
    for tid, entry in tracks.items():
        centres, spreads = [], []
        for frame, mask in entry["key_masks"].items():
            view = position[frame]
            keep = mask & (conf[view] >= np.percentile(conf[view], 20))
            if keep.sum() < 20:
                continue
            vs, us = np.nonzero(keep)
            z = depth[view][keep]
            K = Ks[view]
            cam = np.stack([(us - K[0, 2]) / K[0, 0] * z, (vs - K[1, 2]) / K[1, 1] * z, z], axis=1)
            world = cam @ c2w[view][:3, :3].T + c2w[view][:3, 3]
            centres.append(np.median(world, axis=0))
            spreads.append(float(np.linalg.norm(np.percentile(world, 90, axis=0) - np.percentile(world, 10, axis=0))))
        if len(centres) < 2:
            continue
        centres = np.array(centres)
        travel = float(np.max(np.linalg.norm(centres - centres[0], axis=1)))
        size = float(np.median(spreads))
        # Moving when the first and last thirds of the keyframes stand apart (MIN_NET, and NOISE_X times the
        # centre's own jitter), the move spread over the steps (no step over JUMP_SHARE of it: one jump is
        # SAM 3 handing the id to another vehicle) and seen on enough keyframes. v4's "farthest from the first
        # centre beyond 0.6 of the size" took parked cars, partly seen behind people, for movers (c7ef8664:
        # 4 parked cars spun in place); 2026-11-02.
        from scipy.ndimage import median_filter

        third = max(1, len(centres) // 3)
        net = float(np.linalg.norm(np.median(centres[-third:], axis=0) - np.median(centres[:third], axis=0)))
        noise = float(np.median(np.linalg.norm(centres - median_filter(centres, size=(5, 1), mode="nearest"), axis=1)))
        steps = np.linalg.norm(np.diff(median_filter(centres, size=(3, 1), mode="nearest"), axis=0), axis=1)
        jump = float(steps.max() / max(net, 1e-6))
        out[tid] = {"travel": round(travel, 2), "size": round(size, 2), "net": round(net, 2), "noise": round(noise, 2),
                    "jump_share": round(jump, 2),
                    "moving": net > max(MIN_NET, NOISE_X * noise) and jump < JUMP_SHARE and len(centres) >= MIN_KEYS}
    return out


def classify(frames: np.ndarray, tracks: dict, keys_per_track: int = 4, threshold: float = 0.3) -> dict[int, str]:
    """{track id: COCO class} by RT-DETR on the track's keyframes with the largest masks: the detection whose box
    best overlaps the mask's box (IoU >= 0.3) votes its class, weighted by score; "none" when nothing matches.
    SAM 3's "vehicle" also follows bicycles, motorbikes, boats and trains, and a few tracks drift onto people or
    walls; only CARS are built as cars (644c6c0d: two bicycles and a boat were cars, one at 2.7 m blocked the shot)."""
    from collections import Counter, defaultdict

    import detectors as v2

    processor, model, torch = v2.detr()
    names = model.config.id2label
    wanted: dict[int, list] = defaultdict(list)
    for tid, entry in tracks.items():
        for frame in sorted(entry["key_masks"], key=lambda f: -entry["key_masks"][f].sum())[:keys_per_track]:
            wanted[frame].append(tid)
    votes: dict[int, Counter] = defaultdict(Counter)
    for frame, tids in sorted(wanted.items()):
        image = frames[frame]
        height, width = image.shape[:2]
        with torch.no_grad():
            output = model(**processor(images=image, return_tensors="pt").to("cuda"))
        result = processor.post_process_object_detection(output, target_sizes=[(height, width)], threshold=threshold)[0]
        found = [(names[int(label)], float(score), box.tolist()) for label, score, box in zip(result["labels"], result["scores"], result["boxes"])]
        for tid in tids:
            mask = tracks[tid]["key_masks"][frame]
            ys, xs = np.nonzero(mask)
            if not len(xs):
                continue
            sx, sy = width / mask.shape[1], height / mask.shape[0]
            box = [xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy]
            best = max(found, key=lambda item: _iou(box, item[2]), default=None)
            if best is not None and _iou(box, best[2]) >= 0.3:
                votes[tid][best[0]] += best[1]
            else:
                votes[tid]["none"] += 0.3
    return {tid: votes[tid].most_common(1)[0][0] if votes[tid] else "none" for tid in tracks}


def _iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


def mover_segments(segments: list, tracks: dict, motion: dict, keys: list[int], size: tuple[int, int]) -> list:
    """Keyframe segmentations with each moving vehicle's mask as its own segment labelled "animal", the label
    v4 already keeps out of the static scene (with person)."""
    import cv2

    out = []
    for view, (segmentation, info) in enumerate(segments):
        segmentation = segmentation.copy()
        info = list(info)
        next_id = int(segmentation.max()) + 1
        for tid, entry in tracks.items():
            if not motion.get(tid, {}).get("moving"):
                continue
            mask = entry["key_masks"].get(keys[view])
            if mask is None:
                continue
            if mask.shape != segmentation.shape:
                mask = cv2.resize(mask.astype(np.uint8), segmentation.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
            segmentation[mask] = next_id
            info.append({"id": next_id, "label": "animal", "vehicle": tid})
            next_id += 1
        out.append((segmentation, info))
    return out


def measure(entry: dict, geo: dict, floor_z) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """(keyframe, visible-surface world points, camera position) per keyframe, from the run's world points."""
    keys = list(geo["keys"])
    out = []
    for frame, mask in sorted(entry["key_masks"].items()):
        if frame not in keys:
            continue
        view = keys.index(frame)
        small = mask[::2, ::2]
        grid = geo["points"][view]
        if small.shape != grid.shape[:2]:
            continue
        points = grid[small].astype(np.float64)
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) < 15:
            continue
        # Drop the far tail (depth bleeding past the silhouette).
        cam = geo["cams"][view].astype(np.float64)
        dist = np.linalg.norm(points - cam, axis=1)
        points = points[dist <= np.percentile(dist, 85)]
        out.append((int(frame), points, cam))
    return out


def body(points_by_key: list, heading: float | None, floor_z) -> dict:
    """Width, length, height and yaw (local y along the length, as v4's add_vehicle draws it)."""
    allpts = np.concatenate([p for _, p, _ in points_by_key])
    ground = float(np.median([floor_z(*p[:, :2].mean(axis=0)) for _, p, _ in points_by_key]))
    height = float(np.clip(np.percentile(allpts[:, 2], 95) - ground, *HEIGHT))
    if heading is None:
        # Parked: the footprint's long axis.
        xy = allpts[:, :2] - allpts[:, :2].mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(xy.T))
        axis = vectors[:, 1]
        heading = math.atan2(axis[1], axis[0])
    along = np.array([math.cos(heading), math.sin(heading)])
    side = np.array([-along[1], along[0]])
    length = float(np.clip(np.ptp(allpts[:, :2] @ along) if len(points_by_key) == 1 else
                           np.median([np.ptp(p[:, :2] @ along) for _, p, _ in points_by_key]), *LENGTH))
    width = float(np.clip(np.median([np.ptp(p[:, :2] @ side) for _, p, _ in points_by_key]), 1.6, 2.6))
    # Blender's add_vehicle puts the length along local y: yaw turns local y onto the heading.
    return {"size": [round(width, 2), round(length, 2), round(height, 2)], "yaw": heading - math.pi / 2, "ground": ground}


def centre(points: np.ndarray, cam: np.ndarray, width: float) -> np.ndarray:
    """The car's footprint centre: the visible surface's middle, pushed half a width away from the camera."""
    middle = np.median(points, axis=0)
    away = middle[:2] - cam[:2]
    away /= max(np.linalg.norm(away), 1e-6)
    return middle[:2] + away * width / 2


def steady(times: np.ndarray, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """A moving vehicle's footprint centres (median-filtered, then smoothed), heading per keyframe and overall.

    The heading follows the smoothed motion where it is at least MIN_SPEED and is held where it is slower; it
    never turns by more than 90 degrees from one keyframe to the next (a car's length has two ends: h or
    h + 180, the nearer), and is smoothed. v4 took each keyframe's heading from the step between noisy centres,
    so a slow car spun and flipped (715fb09c: 77-109 degree turns between keyframes; now 5-16)."""
    from scipy.ndimage import gaussian_filter1d, median_filter

    if len(centres) < 3:
        step = centres[-1] - centres[0]
        heading = math.atan2(step[1], step[0])
        return centres, np.full(len(centres), heading), heading
    xy = gaussian_filter1d(median_filter(centres, size=(5, 1), mode="nearest"), 1.0, axis=0, mode="nearest")
    velocity = np.gradient(xy, times, axis=0)
    fast = np.linalg.norm(velocity, axis=1) >= MIN_SPEED
    overall = np.median(velocity[fast], axis=0) if fast.any() else xy[-1] - xy[0]
    heading = math.atan2(overall[1], overall[0])
    headings, previous = [], heading
    for i in range(len(xy)):
        current = math.atan2(velocity[i, 1], velocity[i, 0]) if fast[i] else previous
        turn = (current - previous + math.pi) % (2 * math.pi) - math.pi
        if abs(turn) > math.pi / 2:
            turn -= math.copysign(math.pi, turn)
        previous += turn
        headings.append(previous)
    return xy, gaussian_filter1d(np.array(headings), 1.5, mode="nearest"), heading


def objects(tracks: dict, motion: dict, geo: dict, fps: float, floor_z, labels: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Animated objects for moving vehicles (scene.json "objects", kind vehicle) and car boxes for parked ones
    {name, center, size (w, l, h), yaw} to build as scene. With labels (classify()), only CARS are built; the
    rest keep their number (vehicle_N / car_N follow the sorted track ids either way)."""
    moving_objects, parked = [], []
    for number, (tid, entry) in enumerate(sorted(tracks.items()), start=1):
        info = motion.get(tid)
        if info is None:
            continue
        seen = measure(entry, geo, floor_z)
        if not seen:
            continue
        if labels is not None and labels.get(tid, "none") not in CARS:
            continue
        if info["moving"] and len(seen) >= 2:
            first = body(seen, None, floor_z)
            centres = np.array([centre(p, cam, first["size"][0]) for _, p, cam in seen])
            times = np.array([frame / fps for frame, _, _ in seen])
            centres, headings, heading = steady(times, centres)
            shape = body(seen, heading, floor_z)
            path = [[round(float(t), 3), round(float(x), 3), round(float(y), 3), round(float(floor_z(x, y)), 3),
                     round(float(h - math.pi / 2), 4)] for t, (x, y), h in zip(times, centres, headings)]
            moving_objects.append({"name": f"vehicle_{number}", "kind": "vehicle", "track": int(tid), "path": path,
                                   "yaw": path[0][4], "size": shape["size"],
                                   "visible": [entry["frames"][0] / fps, (entry["frames"][-1] + 1) / fps],
                                   "travel_m": info["travel"]})
        else:
            shape = body(seen, None, floor_z)
            frame, points, cam = max(seen, key=lambda item: len(item[1]))
            x, y = centre(points, cam, shape["size"][0])
            w, l, h = shape["size"]
            parked.append({"name": f"car_{number}", "center": [float(x), float(y), shape["ground"] + h / 2],
                           "size": [l, w, h], "yaw": shape["yaw"] + math.pi / 2})
    return moving_objects, parked

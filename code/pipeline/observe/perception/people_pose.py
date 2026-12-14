"""Body keypoints for the people in a shot, and what they say about pose and floor.

ViTPose (COCO 17 keypoints) runs on every person box. From the legs:

- stand / sit / crouch, when hips, knees and ankles are seen;
- the ankle pixel, when both ankles are seen inside the frame. Ankles are on
  the floor whatever the pose, so they place the floor, and together with the
  head they give the person's height, which fixes the scale of the whole shot.
"""

from __future__ import annotations

import math
import os

import numpy as np

# Path comes from env.sh (or the environment); no machine-local default here.
POSE_MODEL = os.environ.get("POSE_MODEL", "")
SHOULDERS, HIPS, KNEES, ANKLES = (5, 6), (11, 12), (13, 14), (15, 16)
SEEN = 0.35

_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        import torch
        from transformers import AutoProcessor, VitPoseForPoseEstimation

        processor = AutoProcessor.from_pretrained(POSE_MODEL)
        net = VitPoseForPoseEstimation.from_pretrained(POSE_MODEL).to("cuda").eval()
        _MODEL = (processor, net, torch)
    return _MODEL


def add_keypoints(frames: list[np.ndarray], detections: list[list[dict]]) -> None:
    """Adds item["keypoints"] (17 x [x, y, score], frame pixels) to every person box."""
    processor, net, torch = model()
    for frame, items in zip(frames, detections):
        people = [item for item in items if item["kind"] == "person"]
        if not people:
            continue
        boxes = [[[x0, y0, x1 - x0, y1 - y0] for x0, y0, x1, y1 in (item["box"] for item in people)]]
        inputs = processor(frame, boxes=boxes, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = net(**inputs)
        results = processor.post_process_pose_estimation(outputs, boxes=boxes)[0]
        for item, result in zip(people, results):
            points = result["keypoints"].cpu().numpy()
            scores = result["scores"].cpu().numpy()
            item["keypoints"] = np.concatenate([points, scores[:, None]], axis=1)


def _seen(keypoints: np.ndarray, index: int, size: tuple[int, int]) -> bool:
    x, y, score = keypoints[index]
    height, width = size
    return score >= SEEN and 0 <= x < width and 0 <= y < 0.985 * height


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at b, in degrees."""
    u, v = a - b, c - b
    cos = float(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def leg_reading(keypoints: np.ndarray | None, size: tuple[int, int]) -> tuple[str | None, np.ndarray | None]:
    """(pose or None, ankle pixel or None) from one person's keypoints."""
    if keypoints is None:
        return None, None
    ankle = None
    if all(_seen(keypoints, index, size) for index in ANKLES):
        ankle = keypoints[list(ANKLES), :2].mean(axis=0)
    sides = []
    for hip, knee, foot, shoulder in zip(HIPS, KNEES, ANKLES, SHOULDERS):
        if not (_seen(keypoints, hip, size) and _seen(keypoints, knee, size) and _seen(keypoints, shoulder, size)):
            continue
        h, k, s = keypoints[hip, :2], keypoints[knee, :2], keypoints[shoulder, :2]
        torso = max(np.linalg.norm(s - h), 1.0)
        thigh = k - h
        # A thigh pointing at the camera looks short; one along the image looks level.
        level = abs(thigh[1]) < 0.6 * abs(thigh[0]) or np.linalg.norm(thigh) < 0.45 * torso
        knee_angle = _angle(h, k, keypoints[foot, :2]) if _seen(keypoints, foot, size) else None
        if knee_angle is not None and knee_angle < 100 and level:
            sides.append("crouch")
        elif level:
            sides.append("sit")
        elif thigh[1] > 0 and (knee_angle is None or knee_angle > 140):
            sides.append("stand")
    if not sides:
        return None, ankle
    return max(set(sides), key=sides.count), ankle


def lift_joints(
    keypoints: np.ndarray | None,
    depth: np.ndarray,
    K: np.ndarray,
    scale: tuple[float, float],
    distance: float,
    size: tuple[int, int],
) -> np.ndarray | None:
    """17 x 3 camera-space joints (NaN where unseen) from keypoints and DA3 depth.

    Limbs are thin, so depth at a joint pixel often belongs to what is behind
    it; such samples fall back to the torso distance, which keeps the joint on
    the person's own depth layer.
    """
    if keypoints is None:
        return None
    sx, sy = scale
    height, width = depth.shape
    joints = np.full((17, 3), np.nan)
    for index, (x, y, score) in enumerate(keypoints):
        if not _seen(keypoints, index, size):
            continue
        u, v = x * sx, y * sy
        iu, iv = int(np.clip(u, 0, width - 1)), int(np.clip(v, 0, height - 1))
        window = depth[max(0, iv - 2) : iv + 3, max(0, iu - 2) : iu + 3]
        d = float(np.median(window)) if window.size else distance
        if abs(d - distance) > 0.45:
            d = distance
        joints[index] = [(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d]
    return joints


def pose_from_joints(joints: np.ndarray | None) -> str | None:
    """Stand, sit or crouch from world joints (z up), when hips and knees are known."""
    if joints is None:
        return None
    labels = []
    for hip, knee, foot in zip(HIPS, KNEES, ANKLES):
        if np.isnan(joints[hip]).any() or np.isnan(joints[knee]).any():
            continue
        thigh = joints[knee] - joints[hip]
        length = np.linalg.norm(thigh)
        if length < 0.15:
            continue
        tilt = math.degrees(math.acos(float(np.clip(-thigh[2] / length, -1.0, 1.0))))
        bend = None
        if not np.isnan(joints[foot]).any():
            bend = _angle(joints[hip], joints[knee], joints[foot])
        if tilt < 35 and (bend is None or bend > 140):
            labels.append("stand")
        elif tilt > 55 and bend is not None and bend < 100 and joints[hip][2] < 0.6:
            labels.append("crouch")
        elif tilt > 55:
            labels.append("sit")
    if not labels:
        return None
    return max(set(labels), key=labels.count)


def torso_up(joints: np.ndarray | None) -> np.ndarray | None:
    """Unit vector from hip middle to shoulder middle, in the joints' frame."""
    if joints is None:
        return None
    shoulders = joints[list(SHOULDERS)]
    hips = joints[list(HIPS)]
    if np.isnan(shoulders).any() or np.isnan(hips).any():
        return None
    vector = shoulders.mean(axis=0) - hips.mean(axis=0)
    length = np.linalg.norm(vector)
    return vector / length if length > 0.2 else None

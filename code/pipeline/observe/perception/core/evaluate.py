#!/usr/bin/env python3
"""Score a rendered white model against its source, without looking at it.

Per person: the doll's silhouette (Blender's flat pass) against that person's
SAM 3 mask, frame by frame. The doll is a fixed-size mannequin, so even a
perfect fit does not cover the mask exactly; what matters is the trend across
versions and the cases that fall far below the rest.

- iou: mean IoU over frames where the person is in the source;
- hit: share of those frames where the doll overlaps the person at all
  (a miss is a doll that is hidden, in the wrong place, or not drawn);
- free: the same IoU with the scene hidden, so free - iou is what the
  scene wrongly covers and 1 - free what the placement and pose miss.

    python evaluate.py <video_dir> [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def load_masks(path: Path, shape: tuple[int, int]) -> dict[str, dict[int, np.ndarray]]:
    data = np.load(path)
    out: dict[str, dict[int, np.ndarray]] = {}
    for key in data.files:
        name, frame = key.rsplit("/", 1)
        bits = np.unpackbits(data[key])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        out.setdefault(name, {})[int(frame)] = bits
    return out


def evaluate_shot(shot_dir: Path, keep_frames: bool = False) -> dict:
    """Scores of one rendered shot; writes eval.json and removes the silhouette frames."""
    eval_dir = shot_dir / "_eval"
    legend = json.loads((eval_dir / "legend.json").read_text())
    pngs = sorted(eval_dir.glob("frame_*.png"))
    if not pngs:
        return {}
    first = cv2.imread(str(pngs[0]))
    height, width = first.shape[:2]
    payload = json.loads((shot_dir / "scene.json").read_text())
    source_h = int(round(payload["height"] * width / payload["width"]))
    masks = load_masks(shot_dir / "masks.npz", (source_h, width)) if (shot_dir / "masks.npz").exists() else {}
    names = list(legend)
    colors = np.array([legend[name][::-1] for name in names], dtype=np.int32)  # BGR
    scores = {name: {"iou": [], "hit": [], "free": []} for name in names}
    for index, png in enumerate(pngs):
        image = cv2.imread(str(png)).astype(np.int32)
        free_png = eval_dir / png.name.replace("frame_", "free_")
        free = cv2.imread(str(free_png)).astype(np.int32) if free_png.exists() else None
        for name, color in zip(names, colors):
            doll = np.all(np.abs(image - color) <= 6, axis=-1)
            mask = masks.get(name, {}).get(index)
            if mask is None:
                continue
            if mask.shape != doll.shape:
                mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
            union = (doll | mask).sum()
            if mask.sum() < 4:
                continue
            scores[name]["iou"].append(float((doll & mask).sum() / max(union, 1)))
            scores[name]["hit"].append(float((doll & mask).any()))
            if free is not None:
                whole = np.all(np.abs(free - color) <= 6, axis=-1)
                scores[name]["free"].append(float((whole & mask).sum() / max((whole | mask).sum(), 1)))
    result = {"people": {}}
    for name, values in scores.items():
        if values["iou"]:
            result["people"][name] = {"iou": round(float(np.mean(values["iou"])), 3),
                                      "hit": round(float(np.mean(values["hit"])), 3), "frames": len(values["iou"])}
            if values["free"]:
                result["people"][name]["free"] = round(float(np.mean(values["free"])), 3)
    if result["people"]:
        weights = np.array([item["frames"] for item in result["people"].values()], dtype=float)
        result["iou"] = round(float(np.average([item["iou"] for item in result["people"].values()], weights=weights)), 3)
        result["hit"] = round(float(np.average([item["hit"] for item in result["people"].values()], weights=weights)), 3)
        if all("free" in item for item in result["people"].values()):
            result["free"] = round(float(np.average([item["free"] for item in result["people"].values()], weights=weights)), 3)
    (shot_dir / "eval.json").write_text(json.dumps(result, indent=2))
    if not keep_frames:
        for png in list(eval_dir.glob("frame_*.png")) + list(eval_dir.glob("free_*.png")):
            png.unlink()
    return result


def evaluate_video(video_dir: Path) -> dict:
    report_path = video_dir / "report.json"
    report = json.loads(report_path.read_text())
    totals = []
    for number, shot in enumerate(report["shots"], start=1):
        shot_dir = video_dir / f"shot{number:02d}"
        if not (shot_dir / "_eval" / "legend.json").exists():
            continue
        result = evaluate_shot(shot_dir)
        shot["eval"] = result
        if "iou" in result:
            frames = sum(item["frames"] for item in result["people"].values())
            totals.append((result["iou"], result["hit"], frames, result.get("free", float("nan"))))
    report["eval"] = {}
    if totals:
        frames = np.array([t[2] for t in totals], dtype=float)
        report["eval"] = {"iou": round(float(np.average([t[0] for t in totals], weights=frames)), 3),
                          "hit": round(float(np.average([t[1] for t in totals], weights=frames)), 3),
                          "free": round(float(np.average([t[3] for t in totals], weights=frames)), 3)}
    scene = [(shot["scene_eval"], shot["frames"]) for shot in report["shots"] if shot.get("scene_eval")]
    if scene:
        weights = np.array([frames for _, frames in scene], dtype=float)
        report["eval"]["scene"] = {}
        for key in ("f", "precision", "recall", "front", "hidden", "ceiling"):
            pairs = [(item[key], w) for (item, _), w in zip(scene, weights) if item.get(key) is not None]
            if pairs:
                report["eval"]["scene"][key] = round(float(np.average([v for v, _ in pairs], weights=[w for _, w in pairs])), 3)
        for part in ("fit", "pi3"):
            pairs = [(item[part]["f"], w) for (item, _), w in zip(scene, weights) if item.get(part)]
            if pairs:
                report["eval"]["scene"][f"{part}_f"] = round(float(np.average([v for v, _ in pairs], weights=[w for _, w in pairs])), 3)
        report["eval"]["scene"]["shapes"] = int(sum(item["shapes"] for item, _ in scene))
    report_path.write_text(json.dumps(report, indent=2))
    return report.get("eval", {})


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(arg, evaluate_video(Path(arg)))

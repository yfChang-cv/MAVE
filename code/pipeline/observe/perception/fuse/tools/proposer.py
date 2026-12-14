#!/usr/bin/env python3
"""Elements without an agent (pplagent_v5 test): the agent's list, made from the segmentation the pipeline has.

    python proposer.py <run video_dir> <video.mp4> --out elements.json

The agent's job in v2-v4 is one list: what is in the place (a type from
ELEMENTS_CARD) and a box on one frame. Mask2Former (ADE20K, run by v4 on every
keyframe; geometry.npz "labels") already names most of those things. Here:
per keyframe, the connected regions of each mapped label (at least 0.4 % of
the frame), their boxes in the video's pixels; the same thing seen on
several keyframes is kept once (the frame where it is largest; regions
whose 3D centres are within 1 m are the same element). Same output as the
agent's elements.json, so model.py measures, builds and verifies it the
same way.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

# ADE20K label → element type (ELEMENTS_CARD). Not listed: structure (walls, floor, ceiling), people,
# vehicles (vehicles), soft and small things (towels, bags, apparel, books).
TYPE_OF = {
    "table": "table", "desk": "table", "bench": "table", "coffee table": "table", "pool table": "table",
    "cabinet": "cabinet", "chest of drawers": "cabinet", "counter": "cabinet", "shelf": "cabinet", "bookcase": "cabinet",
    "wardrobe": "cabinet", "sideboard": "cabinet", "bed": "cabinet", "sofa": "cabinet", "armchair": "cabinet",
    "chair": "cabinet", "kitchen island": "cabinet", "buffet": "cabinet", "case": "cabinet", "refrigerator": "cabinet",
    "door": "door", "double door": "door", "screen door": "door",
    "windowpane": "window", "window": "window",
    "tree": "tree", "palm": "tree",
    "plant": "plant", "flower": "plant", "pot": "plant",
    "painting": "panel", "picture": "panel", "poster": "panel", "blind": "panel", "screen": "panel", "crt screen": "panel",
    "monitor": "panel", "television receiver": "panel", "mirror": "panel", "bulletin board": "panel", "signboard": "panel",
    "column": "pillar", "pillar": "pillar", "pole": "pole", "streetlight": "pole", "lamp": "lamp",
    "sculpture": "sculpture", "statue": "sculpture", "vase": "sculpture", "fountain": "sculpture",
    "box": "box", "ashcan": "box", "stove": "box", "fireplace": "box",
}
MIN_SHARE = 0.004


def propose(geo: dict, video_w: int, video_h: int, limit: int = 12) -> list[dict]:
    from scipy import ndimage

    names = [str(name) for name in geo["label_names"]]
    grid_h, grid_w = geo["labels"].shape[1:]
    sx, sy = video_w / grid_w, video_h / grid_h
    found = []
    for view, frame in enumerate(geo["keys"]):
        labels = geo["labels"][view]
        people = geo["people"][view]
        for index, name in enumerate(names):
            kind = TYPE_OF.get(name)
            if kind is None:
                continue
            mask = (labels == index) & ~people
            if mask.sum() < MIN_SHARE * mask.size:
                continue
            regions, count = ndimage.label(mask)
            for region in range(1, count + 1):
                part = regions == region
                area = int(part.sum())
                if area < MIN_SHARE * part.size:
                    continue
                ys, xs = np.nonzero(part)
                # Regions cut by the frame edge on three sides are background (a wall of windows behind).
                points = geo["points"][view][part].astype(np.float64)
                centre = np.median(points[np.isfinite(points).all(axis=1)], axis=0)
                found.append({"type": kind, "label": name, "frame": int(frame), "area": area, "centre": centre,
                              "box": [int(xs.min() * sx), int(ys.min() * sy), int((xs.max() + 1) * sx), int((ys.max() + 1) * sy)]})
    # One element per thing: the largest view of each, the same thing = same type, centres within 1 m.
    found.sort(key=lambda item: -item["area"])
    kept = []
    for item in found:
        if any(other["type"] == item["type"] and np.linalg.norm(other["centre"] - item["centre"]) < 1.0 for other in kept):
            continue
        # At most 3 of a type (outdoors the treeline breaks into a dozen "trees").
        if sum(other["type"] == item["type"] for other in kept) >= 3:
            continue
        kept.append(item)
    return [{"type": item["type"], "frame": item["frame"], "box": item["box"], "note": f"{item['label']} (Mask2Former)"}
            for item in kept[:limit]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    geo = dict(np.load(args.video_dir / "shot01" / "geometry.npz"))
    capture = cv2.VideoCapture(str(args.video))
    elements = propose(geo, int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"elements": elements}, indent=1))
    for element in elements:
        print(element)


if __name__ == "__main__":
    main()

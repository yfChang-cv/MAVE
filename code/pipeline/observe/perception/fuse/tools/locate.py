#!/usr/bin/env python3
"""Turn what an agent sees on a frame into metres: a box drawn on a frame -> a 3D box in the white model.

    python locate.py <video_dir> <video.mp4> --grid 40 120          frames with a pixel grid, to read boxes off
    python locate.py <video_dir> <video.mp4> --box 40 table 100 600 420 800 [--box FRAME NAME X0 Y0 X1 Y1 ...]

Boxes are in source-video pixels (the grid pictures' numbers), frames are shot
frame numbers. Each box reads the static scene's world points of the nearest
keyframe (shotNN/geometry.npz, written by run.sh) inside it and prints:
the points' 5-95 % extent (an axis-aligned box: center, size), a turned box
when the points lie along a line (yaw, for walls / long furniture), the main
Mask2Former labels, and the white model shapes already there. People pixels
are excluded; when an object label (table, column, sculpture...) covers a
tenth of the box only its pixels count, else the nearest depth layer does
(the wall or floor behind the object is left out). The numbers are what add_shape / set_shape take.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def grid(video: Path, frames: list[int], out: Path, start: int) -> None:
    capture = cv2.VideoCapture(str(video))
    index, wanted = 0, {start + frame: frame for frame in frames}
    while capture.grab():
        if index in wanted:
            image = capture.retrieve()[1]
            height, width = image.shape[:2]
            step = 100
            for x in range(0, width, step):
                cv2.line(image, (x, 0), (x, height), (0, 255, 255) if x % 500 == 0 else (0, 160, 160), 1)
                cv2.putText(image, str(x), (x + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            for y in range(0, height, step):
                cv2.line(image, (0, y), (width, y), (0, 255, 255) if y % 500 == 0 else (0, 160, 160), 1)
                cv2.putText(image, str(y), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(image, f"frame {wanted[index]}", (width - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            path = out / f"grid_{wanted[index]:03d}.jpg"
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(path)
        index += 1


def shapes_in(primitives: list[dict], low: np.ndarray, high: np.ndarray) -> list[str]:
    names = []
    for item in primitives:
        center = np.array(item["center"])
        size = np.array(item.get("size") or (item.get("bounds") or [[0, 0, 0], [0.4, 0.4, 0.4]])[1])
        if np.all(center + size / 2 >= low) and np.all(center - size / 2 <= high):
            names.append(item["name"])
    return names


def locate(geo: dict, primitives: list[dict], frame: int, box: list[float], video_w: int) -> dict:
    """box in the video's own pixels (the grid pictures); the pipeline's frames may be smaller."""
    keys = geo["keys"]
    view = int(np.argmin(np.abs(keys - frame)))
    src_h, src_w = geo["source_size"]
    box = [value * src_w / video_w for value in box]
    points, static, labels = geo["points"][view].astype(np.float32), geo["static"][view], geo["labels"][view]
    grid_h, grid_w = static.shape
    x0, y0, x1, y1 = box
    u0, u1 = int(x0 * grid_w / src_w), int(np.ceil(x1 * grid_w / src_w))
    v0, v1 = int(y0 * grid_h / src_h), int(np.ceil(y1 * grid_h / src_h))
    # Thin and small things (pillars, table tops, sculptures) are mostly depth-edge and low-confidence
    # pixels, which v4's static mask drops; use every pixel that is not a person, then pick the object out.
    people = geo["people"][view] if "people" in geo else ~static
    keep = ~people[v0:v1, u0:u1]
    inside = points[v0:v1, u0:u1][keep]
    found = labels[v0:v1, u0:u1][keep]
    result = {"keyframe": int(keys[view]), "points": int(len(inside))}
    if len(inside) < 10:
        result["note"] = "too few points (people or sky in the box); try a bigger box or another frame"
        return result
    names = geo["label_names"]
    background = {"wall", "floor", "ceiling", "?", "sky", "building", "windowpane", "person"}
    kinds, counts = np.unique(found, return_counts=True)
    things = [(c, k) for k, c in zip(kinds, counts) if str(names[k]) not in background and c >= 0.1 * len(found)]
    if things:
        # A labelled object covers the box: its pixels only, and of those the nearest depth layer (the "tree"
        # pixels in a box round one tree include the treeline on the horizon behind it: R123, 26 m wide).
        kind = max(things)[1]
        inside, found = inside[found == kind], found[found == kind]
        result["picked"] = f"pixels labelled {names[kind]}"
        distance = np.linalg.norm(inside - geo["cams"][view], axis=1)
        edges = np.arange(distance.min(), distance.max() + 0.25, 0.25)
        hist, _ = np.histogram(distance, edges)
        for start in range(len(hist)):
            if hist[start:start + 4].sum() >= 0.25 * len(distance):
                near = distance <= edges[start] + 1.0 + 0.15 * edges[start]
                inside, found = inside[near], found[near]
                result["picked"] += f", nearest layer ({edges[start]:.1f} m)"
                break
    else:
        # No label: the nearest depth layer with a fifth of the pixels is the object (the wall or floor is behind it).
        distance = np.linalg.norm(inside - geo["cams"][view], axis=1)
        edges = np.arange(distance.min(), distance.max() + 0.15, 0.15)
        hist, _ = np.histogram(distance, edges)
        for start in range(len(hist)):
            if hist[start:start + 3].sum() >= 0.2 * len(distance):
                near = distance <= edges[start] + 0.45 + 0.1 * edges[start]
                inside, found = inside[near], found[near]
                result["picked"] = f"nearest depth layer ({edges[start]:.1f} m from the camera)"
                break
    result["points"] = int(len(inside))
    low, high = np.percentile(inside, 5, axis=0), np.percentile(inside, 95, axis=0)
    result["box"] = {"center": [round(float(v), 2) for v in (low + high) / 2], "size": [round(float(v), 2) for v in high - low]}
    # Width across the line of sight (depth noise does not stretch it): what round things are sized by.
    sight = (low + high)[:2] / 2 - geo["cams"][view][:2]
    sight /= max(np.linalg.norm(sight), 1e-6)
    across = np.array([-sight[1], sight[0]])
    spread = inside[:, :2] @ across
    result["across"] = round(float(np.percentile(spread, 95) - np.percentile(spread, 5)), 2)
    xy = inside[:, :2] - inside[:, :2].mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(xy.T))
    if values[1] > 9 * max(values[0], 1e-9):
        axis = vectors[:, 1]
        yaw = float(np.arctan2(axis[1], axis[0]))
        turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        local = inside[:, :2] @ turn.T
        a, b = np.percentile(local, 5, axis=0), np.percentile(local, 95, axis=0)
        center = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ ((a + b) / 2)
        result["turned_box"] = {"center": [round(float(center[0]), 2), round(float(center[1]), 2), round(float((low[2] + high[2]) / 2), 2)],
                                "size": [round(float(b[0] - a[0]), 2), round(float(max(b[1] - a[1], 0.05)), 2), round(float(high[2] - low[2]), 2)],
                                "yaw": round(yaw, 3)}
    names, counts = np.unique(found, return_counts=True)
    order = np.argsort(-counts)[:3]
    result["labels"] = {str(geo["label_names"][names[i]]): round(float(counts[i] / counts.sum()), 2) for i in order}
    result["shapes_there"] = shapes_in(primitives, low - 0.1, high + 0.1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--shot", type=int, default=1)
    parser.add_argument("--grid", type=int, nargs="*")
    parser.add_argument("--box", nargs=6, action="append", metavar=("FRAME", "NAME", "X0", "Y0", "X1", "Y1"))
    args = parser.parse_args()
    shot_dir = args.video_dir / f"shot{args.shot:02d}"
    report = json.loads((args.video_dir / "report.json").read_text())
    start = report["shots"][args.shot - 1]["start"]
    if args.grid:
        out = args.video_dir / "inspect"
        out.mkdir(exist_ok=True)
        grid(args.video, args.grid, out, start)
    if args.box:
        geo = dict(np.load(shot_dir / "geometry.npz"))
        primitives = json.loads((shot_dir / "scene.json").read_text())["primitives"]
        video_w = int(cv2.VideoCapture(str(args.video)).get(cv2.CAP_PROP_FRAME_WIDTH))
        for frame, name, *box in args.box:
            print(json.dumps({"name": name, "frame": int(frame),
                              **locate(geo, primitives, int(frame), [float(v) for v in box], video_w)}))


if __name__ == "__main__":
    main()

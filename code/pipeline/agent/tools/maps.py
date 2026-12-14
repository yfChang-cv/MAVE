#!/usr/bin/env python3
"""What the video saw, in 3D, next to what the white model has (fuse_v2 agent tool).

    python maps.py <run video_dir> objects.json OUT.jpg

From the run's geometry.npz (DA3 world points of every keyframe, Mask2Former
labels) and scene.json (camera path, people paths): the point cloud from
above, from the front (x-z) and from the side (y-z), coloured floor (green) /
structure: walls, ceiling, columns (blue) / objects (orange), with the white
model's shapes outlined in black (objects.json from views.py or apply.py) and
the camera path in red, people's paths in purple. Grid every metre.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
from detail_eval import group_label  # noqa: E402

COLORS = {0: "#4caf50", 1: "#3f7fd6", 2: "#f08c2a"}


def main() -> None:
    import time as _time

    _started = _time.time()
    run, objects_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    geo = dict(np.load(run / "shot01" / "geometry.npz"))
    payload = json.loads((run / "shot01" / "scene.json").read_text())
    groups = np.array([group_label(str(name)) for name in geo["label_names"]])
    points, kinds = [], []
    for view in range(len(geo["keys"])):
        keep = ~geo["people"][view]
        p = geo["points"][view][keep][::6].astype(np.float32)
        k = groups[geo["labels"][view][keep][::6]]
        ok = np.isfinite(p).all(axis=1) & (k >= 0)
        points.append(p[ok])
        kinds.append(k[ok])
    points, kinds = np.concatenate(points), np.concatenate(kinds)
    cam = np.array([row[1:4] for row in payload["camera"]])
    near = np.linalg.norm(points[:, :2] - np.median(cam[:, :2], axis=0), axis=1) < np.percentile(
        np.linalg.norm(points[:, :2] - np.median(cam[:, :2], axis=0), axis=1), 97)
    points, kinds = points[near], kinds[near]
    objects = json.loads(objects_path.read_text())
    objects = objects.get("objects", objects)
    figure, axes = plt.subplots(1, 4, figsize=(32, 8.5))
    # Height map: the highest point seen in every 0.25 m cell, any label (a double-height space, a ceiling, a wall top).
    cell = 0.25
    lo2 = np.floor(points[:, :2].min(axis=0))
    ij = np.floor((points[:, :2] - lo2) / cell).astype(int)
    top = np.full(ij.max(axis=0) + 1, np.nan)
    order = np.argsort(points[:, 2])
    top[ij[order, 0], ij[order, 1]] = points[order, 2]
    shown = axes[3].imshow(top.T, origin="lower", cmap="viridis", extent=(lo2[0], lo2[0] + top.shape[0] * cell, lo2[1], lo2[1] + top.shape[1] * cell))
    figure.colorbar(shown, ax=axes[3], fraction=0.04, label="highest point seen (m)")
    axes[3].plot(cam[:, 0], cam[:, 1], "r-", lw=2)
    axes[3].set_title("height map: highest point seen per 0.25 m cell (double-height spaces, ceilings)")
    axes[3].set_aspect("equal")
    for axis, (a, b, title) in zip(axes[:3], ((0, 1, "from above (x, y)"), (0, 2, "front (x, z)"), (1, 2, "side (y, z)"))):
        for kind, color in COLORS.items():
            sel = kinds == kind
            axis.scatter(points[sel, a], points[sel, b], s=0.3, c=color, alpha=0.35, linewidths=0)
        for item in objects:
            low, high = item["min"], item["max"]
            if high[0] - low[0] > 150:
                continue
            axis.add_patch(plt.Rectangle((low[a], low[b]), high[a] - low[a], high[b] - low[b], fill=False, lw=0.7,
                                         ec="#00a" if item.get("agent") else "black"))
        axis.plot(cam[:, a], cam[:, b], "r-", lw=2)
        axis.plot(cam[0, a], cam[0, b], "r^", ms=8)
        for entry in payload["objects"]:
            if entry.get("kind") != "person":
                continue
            necks = np.array([sample[3][19] for sample in entry["samples"]])
            axis.plot(necks[:, a], necks[:, b], "-", color="purple", lw=1, alpha=0.6)
        axis.set_title(title)
        axis.set_aspect("equal")
        axis.grid(alpha=0.3)
        lo, hi = np.floor(points.min(axis=0)), np.ceil(points.max(axis=0))
        axis.set_xticks(np.arange(lo[a], hi[a] + 1, 1))
        axis.set_yticks(np.arange(lo[b], hi[b] + 1, 1))
        axis.tick_params(labelsize=6)
    figure.suptitle("video points: green floor, blue walls / ceiling / columns, orange objects · outlines: black = model shapes, "
                    "dark blue = added by you · red: camera path (triangle = start), purple: people", fontsize=11)
    figure.tight_layout()
    figure.savefig(out, dpi=90)
    with open(out.parent.parent / "tool_times.tsv", "a") as log:
        log.write(f"maps\t{_time.time() - _started:.1f}\n")
    print(out)


if __name__ == "__main__":
    main()

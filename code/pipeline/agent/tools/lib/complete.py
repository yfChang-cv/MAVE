#!/usr/bin/env python3
"""fuse_v2 completion: make the white model a whole place, measured by code, decided by one agent call.

    python complete.py auto   <run video_dir> <in.blend> WORK      measure, auto-complete, write the agent's summary
    python complete.py finish <run video_dir> WORK [decisions.json]  apply the agent's decisions (if any) → WORK/final.blend

What the multi-step Blender agent spent its minutes on (reading the 3D map by
eye, measuring, re-rendering) is done here in seconds:

measure (from the run's geometry.npz: every keyframe's world points and labels)
- walls: the structure points (Mask2Former wall / door / window / column ...)
  on axis-aligned planes (core turns the world to the walls), split
  where the points stop for more than 1 m; extent along the plane and height;
- ceilings: the ceiling and light points above 1.8 m, per 1 m cell, merged
  into rectangles of one height;
- unexplained clusters: object points (Mask2Former objects, not walls) no
  model shape is near (0.5 m voxels, connected), with their box and main
  label: what the far parts hold.

auto-complete (no agent)
- each measured wall stretch the model does not cover becomes a wall box
  (0.15 m thick, floor to the measured top); walls meeting near a corner are
  extended to it; ceilings where the model has none;
- every new shape is checked against all keyframes: cast from each camera
  through each pixel's point, it may not stand in front of what the video saw
  (> 10 % of the pixels it covers, at least 200); a wall that fails is cut
  into 1 m pieces and the stretches that pass are kept (glass, doorways and
  corridors the video sees through stay open); walls are extended to a
  corner only for major walls and gaps of 0.3-1 m.

one agent call (optional): the numbered summary (walls, ceilings, clusters
with suggested boxes) and two pictures → decisions.json: which clusters to
build and as what, a few extra shapes, shapes to delete. finish applies them
through the same check.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "blender_agent"
PYTHON = sys.executable
sys.path.insert(0, str(HERE))

WALL_LABELS = {"wall", "door", "double door", "screen door", "windowpane", "window", "column", "pillar", "building", "glass",
               "railing", "fence", "curtain", "blind", "stairway", "stairs"}
CEILING_LABELS = {"ceiling", "light", "chandelier"}
# Surfaces people can stand on (levels): grounds, floors and steps.
SUPPORT_LABELS = {"floor", "rug", "road", "sidewalk", "grass", "earth", "field", "sand", "path", "runway", "dirt track",
                  "land", "stairs", "stairway", "step"}
THICK = 0.15


def load(run: Path) -> tuple[np.ndarray, np.ndarray, list[str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """All non-person points (subsampled), their labels, label names, and per keyframe (camera, points, valid)."""
    geo = dict(np.load(run / "shot01" / "geometry.npz"))
    names = [str(n) for n in geo["label_names"]]
    points, labels, views = [], [], []
    for view in range(len(geo["keys"])):
        p = geo["points"][view].astype(np.float32)
        keep = ~geo["people"][view] & np.isfinite(p).all(axis=-1)
        points.append(p[keep][::3])
        labels.append(geo["labels"][view][keep][::3])
        views.append((geo["cams"][view].astype(np.float32), p[::2, ::2].reshape(-1, 3), np.isfinite(p[::2, ::2]).all(axis=-1).ravel()))
    return np.concatenate(points), np.concatenate(labels), names, views


def runs(values: np.ndarray, gap: float, least: float) -> list[tuple[float, float]]:
    """Intervals covered by sorted values, split at gaps > gap, at least `least` long (5-95 % trimmed ends)."""
    values = np.sort(values)
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] - values[i - 1] > gap:
            part = values[start:i]
            if len(part) >= 50:
                lo, hi = np.percentile(part, 2), np.percentile(part, 98)
                if hi - lo >= least:
                    out.append((float(lo), float(hi)))
            start = i
    return out


def walls(points: np.ndarray, labels: np.ndarray, names: list[str]) -> list[dict]:
    """Axis-aligned wall stretches: {axis (normal), at, along: (lo, hi), top, points}."""
    is_wall = np.isin(labels, [i for i, n in enumerate(names) if n in WALL_LABELS])
    p = points[is_wall & (points[:, 2] > 0.2)]
    # No / too few wall points (outdoor, bad seg, etc.): skip instead of np.min on empty.
    if len(p) < 50:
        return []
    out = []
    for axis in (0, 1):
        lo_a, hi_a = float(p[:, axis].min()), float(p[:, axis].max())
        if not np.isfinite(lo_a) or not np.isfinite(hi_a) or hi_a <= lo_a:
            continue
        bins = np.arange(lo_a - 0.05, hi_a + 0.1, 0.05)
        if len(bins) < 2:
            continue
        hist, edges = np.histogram(p[:, axis], bins)
        floor_count = max(800, 0.01 * len(p))
        taken = np.zeros(len(hist), bool)
        for index in np.argsort(-hist):
            if hist[index] < floor_count or taken[max(0, index - 4):index + 5].any():
                continue
            taken[index] = True
            at = float((edges[index] + edges[index + 1]) / 2)
            near = p[np.abs(p[:, axis] - at) < 0.12]
            if len(near) == 0:
                continue
            at = float(np.median(near[:, axis]))
            for lo, hi in runs(near[:, 1 - axis], gap=1.0, least=0.8):
                part = near[(near[:, 1 - axis] >= lo) & (near[:, 1 - axis] <= hi)]
                if len(part) == 0:
                    continue
                out.append({"axis": axis, "at": round(at, 2), "along": (round(lo, 2), round(hi, 2)),
                            "top": round(float(np.percentile(part[:, 2], 98)), 2), "points": int(len(part))})
    return out


def levels(points: np.ndarray, labels: np.ndarray, names: list[str], cell: float = 0.5, step: float = 0.15,
           least: int = 4) -> list[dict]:
    """Level surfaces people can stand on (grounds, floors, landings, steps): rectangles of one height.

    The points labelled as such are binned into `cell` m cells across; each cell with enough points takes its median
    height, rounded to `step` m. Cells of one height that touch become one region (at least `least` cells); each gives
    its bounding rectangle, its height and its main label. Several floors, a terrace over a street, the steps of a
    staircase each come out as their own level. Measurements for the agent, not shapes: it decides what to build.
    """
    from scipy import ndimage

    support = [i for i, n in enumerate(names) if n in SUPPORT_LABELS]
    sel = np.isin(labels, support)
    p, lab = points[sel], labels[sel]
    if len(p) < 200:
        return []
    lo = np.floor(p[:, :2].min(axis=0) / cell) * cell
    cells = np.floor((p[:, :2] - lo) / cell).astype(int)
    shape = cells.max(axis=0) + 1
    flat = cells[:, 0] * shape[1] + cells[:, 1]
    order = np.argsort(flat)
    flat, z, lab = flat[order], p[order, 2], lab[order]
    starts = np.flatnonzero(np.r_[True, np.diff(flat) > 0])
    height = np.full(shape, np.nan)
    main = np.full(shape, -1)
    for a, b in zip(starts, np.r_[starts[1:], len(flat)]):
        if b - a >= 10:
            i, j = divmod(int(flat[a]), int(shape[1]))
            height[i, j] = np.median(z[a:b])
            main[i, j] = np.bincount(lab[a:b]).argmax()
    rounded = np.round(height / step) * step
    out = []
    for level in np.unique(rounded[np.isfinite(rounded)]):
        regions, count = ndimage.label(rounded == level, structure=np.ones((3, 3)))
        for r in range(1, count + 1):
            ii, jj = np.nonzero(regions == r)
            if len(ii) < least:
                continue
            label = np.bincount(main[ii, jj][main[ii, jj] >= 0]).argmax()
            out.append({"z": round(float(np.median(height[ii, jj])), 2),
                        "min": [round(float(lo[0] + ii.min() * cell), 2), round(float(lo[1] + jj.min() * cell), 2)],
                        "max": [round(float(lo[0] + (ii.max() + 1) * cell), 2), round(float(lo[1] + (jj.max() + 1) * cell), 2)],
                        "cells": int(len(ii)), "label": names[label]})
    out.sort(key=lambda item: -item["cells"])
    return sorted(out[:16], key=lambda item: item["z"])


def _span(intervals: list[tuple[float, float]], lo: float, hi: float) -> float:
    """Length of [lo, hi] covered by the union of the intervals."""
    covered, edge = 0.0, lo
    for a, b in sorted((max(a, lo), min(b, hi)) for a, b in intervals if b > lo and a < hi):
        if b > edge:
            covered += b - max(a, edge)
            edge = b
    return covered


def uncovered(summary: dict, objects: list[dict], share: float = 0.5) -> list[tuple[str, str]]:
    """The measurements of summary.json no shape of the model stands for: (key, what it is).

    A measured wall counts as built when shapes stand in its plane (within 0.3 m) over `share` of its length; a
    measured level when shapes have their top within 0.2 m of its height over `share` of its area; a measured ceiling
    when shapes have their bottom within 0.3 m of its height over `share` of its area. The key (e.g. "wall x=3.20",
    "level z=0.45", "ceiling z=2.70") is what notes.md must name for one that is left out on purpose.
    """
    out = []
    for wall in summary.get("walls_measured", []):
        axis, at, (lo, hi) = wall["axis"], wall["at"], wall["along"]
        spans = [(o["min"][1 - axis], o["max"][1 - axis]) for o in objects
                 if o["min"][axis] - 0.3 <= at <= o["max"][axis] + 0.3 and o["max"][2] - o["min"][2] > 0.5]
        if _span(spans, lo, hi) < share * (hi - lo):
            out.append((f"wall {'xy'[axis]}={at:.2f}", f"{'xy'[1 - axis]} {lo:.1f}..{hi:.1f}, top {wall['top']:.1f} m"))

    def area_covered(rect, pick):
        (x0, y0), (x1, y1) = rect["min"], rect["max"]
        area = 0.0
        for o in objects:
            if pick(o):
                dx = min(x1, o["max"][0]) - max(x0, o["min"][0])
                dy = min(y1, o["max"][1]) - max(y0, o["min"][1])
                area += max(dx, 0.0) * max(dy, 0.0)
        return area >= share * (x1 - x0) * (y1 - y0)

    for level in summary.get("levels_measured", []):
        if not area_covered(level, lambda o, z=level["z"]: abs(o["max"][2] - z) <= 0.2):
            out.append((f"level z={level['z']:.2f}", f"{level['label']}, x {level['min'][0]:.1f}..{level['max'][0]:.1f}, "
                                                      f"y {level['min'][1]:.1f}..{level['max'][1]:.1f}"))
    for ceiling in summary.get("ceilings_measured", []):
        if not area_covered(ceiling, lambda o, z=ceiling["z"]: abs(o["min"][2] - z) <= 0.3):
            out.append((f"ceiling z={ceiling['z']:.2f}", f"x {ceiling['min'][0]:.1f}..{ceiling['max'][0]:.1f}, "
                                                          f"y {ceiling['min'][1]:.1f}..{ceiling['max'][1]:.1f}"))
    return out


def ceilings(points: np.ndarray, labels: np.ndarray, names: list[str]) -> list[dict]:
    """Ceiling rectangles of one height from the ceiling / light points above 1.8 m (1 m cells)."""
    from scipy import ndimage

    sel = np.isin(labels, [i for i, n in enumerate(names) if n in CEILING_LABELS]) & (points[:, 2] > 1.8)
    p = points[sel]
    if len(p) < 200:
        return []
    lo = np.floor(p[:, :2].min(axis=0))
    cells = np.floor(p[:, :2] - lo).astype(int)
    shape = cells.max(axis=0) + 1
    height = np.full(shape, np.nan)
    count = np.zeros(shape)
    np.add.at(count, (cells[:, 0], cells[:, 1]), 1)
    for (i, j) in {tuple(c) for c in cells}:
        mask = (cells[:, 0] == i) & (cells[:, 1] == j)
        if mask.sum() >= 15:
            height[i, j] = np.percentile(p[mask, 2], 90)
    out = []
    levels = np.round(height / 0.3) * 0.3
    for level in np.unique(levels[np.isfinite(levels)]):
        regions, n = ndimage.label(levels == level)
        for r in range(1, n + 1):
            ii, jj = np.nonzero(regions == r)
            if len(ii) < 2:
                continue
            z = float(np.nanmedian(height[ii, jj]))
            out.append({"min": [float(lo[0] + ii.min()), float(lo[1] + jj.min())], "max": [float(lo[0] + ii.max() + 1), float(lo[1] + jj.max() + 1)],
                        "z": round(z, 2), "cells": int(len(ii))})
    return out


def covered(interval: tuple[float, float], spans: list[tuple[float, float]], least: float = 0.5) -> list[tuple[float, float]]:
    """Parts of `interval` that no span covers, at least `least` long."""
    lo, hi = interval
    out, cursor = [], lo
    for a, b in sorted(spans):
        if b <= cursor or a >= hi:
            continue
        if a - cursor >= least:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if hi - cursor >= least:
        out.append((cursor, hi))
    return out


def front_share(box: dict, views: list) -> tuple[float, int]:
    """Share of the pixels an axis-aligned box covers where it stands in front of what the video saw (> max(0.15 m, 8 %))."""
    from detail_eval import _cast_boxes

    covered_px = front_px = 0
    for origin, points, valid in views:
        rays = points[valid] - origin
        dist = np.linalg.norm(rays, axis=1)
        dirs = rays / np.maximum(dist[:, None], 1e-6)
        t, _ = _cast_boxes(origin.astype(np.float64), dirs.astype(np.float64), [box])
        hit = np.isfinite(t)
        covered_px += int(hit.sum())
        front_px += int((hit & (t < dist - np.maximum(0.15, 0.08 * dist))).sum())
    return (front_px / covered_px if covered_px else 0.0), front_px


def passing_parts(item: dict, views: list) -> list[dict]:
    """The parts of a refused box the video does not see through: 1 m cells across its two largest extents,
    the passing cells merged back into rectangles (a ceiling stops where a double-height void begins, a wall
    where a doorway is). Boxes without yaw only."""
    import cleanup

    size = np.array(item["size"], float)
    axes = list(np.argsort(-size)[:2])
    counts = [max(1, int(round(size[a]))) for a in axes]
    low = np.array(item["center"], float) - size / 2
    grid = np.zeros(counts[::-1], int)  # rows along axes[1], columns along axes[0]
    for i in range(counts[0]):
        for j in range(counts[1]):
            cell = {"center": list(item["center"]), "size": list(size), "yaw": 0.0}
            cell["center"][axes[0]] = low[axes[0]] + (i + 0.5) * size[axes[0]] / counts[0]
            cell["center"][axes[1]] = low[axes[1]] + (j + 0.5) * size[axes[1]] / counts[1]
            cell["size"][axes[0]] = size[axes[0]] / counts[0]
            cell["size"][axes[1]] = size[axes[1]] / counts[1]
            share, pixels = front_share(cell, views)
            grid[j, i] = 0 if (share > 0.1 and pixels >= 50) else 1
    out = []
    for number, (j0, j1, i0, i1) in enumerate(cleanup.rectangles(grid)):
        part = {**item, "name": f"{item['name']}_{number:02d}", "center": list(item["center"]), "size": list(size)}
        for a, (k0, k1), n in ((axes[0], (i0, i1), counts[0]), (axes[1], (j0, j1), counts[1])):
            part["center"][a] = float(low[a] + (k0 + k1) / 2 * size[a] / n)
            part["size"][a] = float((k1 - k0) * size[a] / n)
        part["why"] = item.get("why", "") + " (the part the video does not see through)"
        out.append(part)
    return out


def model_boxes(objects: list[dict]) -> list[dict]:
    return [o for o in objects if o["max"][0] - o["min"][0] < 150]


def auto(run: Path, blend: Path, work: Path) -> None:
    started = time.time()
    work.mkdir(parents=True, exist_ok=True)
    # The model's shapes now (world bounds), through the views tool's Blender pass.
    subprocess.run([PYTHON, str(TOOLS / "views.py"), str(blend), str(work / "look_in"), "--frames"], check=True, capture_output=True)
    objects = model_boxes(json.loads((work / "look_in" / "objects.json").read_text())["objects"])
    points, labels, names, views = load(run)
    found_walls = walls(points, labels, names)
    found_ceilings = ceilings(points, labels, names)
    times = {"load_and_measure": round(time.time() - started, 1)}

    proposals = []
    # Wall stretches the model does not cover.
    for number, wall in enumerate(found_walls):
        axis, at = wall["axis"], wall["at"]
        spans = [(o["min"][1 - axis], o["max"][1 - axis]) for o in objects
                 if o["max"][axis] - o["min"][axis] < 0.6 and abs((o["min"][axis] + o["max"][axis]) / 2 - at) < 0.3
                 and o["max"][2] - o["min"][2] > 1.0]
        for lo, hi in covered(wall["along"], spans):
            center, size = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            center[axis], size[axis] = at, THICK
            center[1 - axis], size[1 - axis] = (lo + hi) / 2, hi - lo
            top = max(wall["top"], 2.4)
            center[2], size[2] = (top - 0.15) / 2, top + 0.15
            proposals.append({"name": f"auto_wall_{number:02d}_{len(proposals):02d}", "kind": "box", "center": center, "size": size,
                              "category": "wall", "why": f"wall points on {'xy'[axis]}={at} along {lo:.1f}..{hi:.1f} not covered"})
    # Walls meeting near a corner: extend the measured stretch to the other wall's plane (if within 1 m).
    for a in found_walls:
        for b in found_walls:
            if a["axis"] == b["axis"]:
                continue
            if a["points"] < 5000 or b["points"] < 5000:
                continue
            for end in a["along"]:
                if 0.3 <= abs(end - b["at"]) <= 1.0 and b["along"][0] - 1.0 <= a["at"] <= b["along"][1] + 1.0:
                    lo, hi = sorted((end, b["at"]))
                    center, size = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
                    center[a["axis"]], size[a["axis"]] = a["at"], THICK
                    center[1 - a["axis"]], size[1 - a["axis"]] = (lo + hi) / 2, hi - lo
                    top = max(a["top"], 2.4)
                    center[2], size[2] = (top - 0.15) / 2, top + 0.15
                    proposals.append({"name": f"auto_corner_{len(proposals):02d}", "kind": "box", "center": center, "size": size,
                                      "category": "wall", "why": f"extend wall {'xy'[a['axis']]}={a['at']} to meet {'xy'[b['axis']]}={b['at']}"})
    # Ceilings where the model has none.
    for ceiling in found_ceilings:
        lo, hi = ceiling["min"], ceiling["max"]
        has = any(o["min"][2] > 1.8 and o["max"][0] > lo[0] and o["min"][0] < hi[0] and o["max"][1] > lo[1] and o["min"][1] < hi[1]
                  and o["max"][0] - o["min"][0] > 0.8 * (hi[0] - lo[0]) for o in objects)
        if has:
            continue
        proposals.append({"name": f"auto_ceiling_{len(proposals):02d}", "kind": "box",
                          "center": [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, ceiling["z"] + 0.05],
                          "size": [hi[0] - lo[0], hi[1] - lo[1], 0.1], "category": "ceiling",
                          "why": f"ceiling points at z {ceiling['z']} over {ceiling['cells']} m²"})
    # Check every proposal against the video.
    kept, dropped = [], []
    for item in proposals:
        share, pixels = front_share(item, views)
        if not (share > 0.1 and pixels >= 200):
            kept.append({**item, "front_share": round(share, 3)})
            continue
        if item["category"] != "wall":
            dropped.append({**item, "front_share": round(share, 3)})
            continue
        # A wall the video sees through in places (glass, a doorway, a corridor): keep the stretches that pass.
        axis = 0 if item["size"][0] < item["size"][1] else 1
        along = 1 - axis
        lo = item["center"][along] - item["size"][along] / 2
        pieces = max(1, int(round(item["size"][along])))
        width = item["size"][along] / pieces
        good = []
        for k in range(pieces):
            piece = {**item, "center": list(item["center"]), "size": list(item["size"])}
            piece["center"][along], piece["size"][along] = lo + (k + 0.5) * width, width
            share_k, pixels_k = front_share(piece, views)
            good.append(not (share_k > 0.1 and pixels_k >= 100))
        start = None
        for k in range(pieces + 1):
            if k < pieces and good[k]:
                start = k if start is None else start
                continue
            if start is not None:
                piece = {**item, "name": f"{item['name']}_{start:02d}", "center": list(item["center"]), "size": list(item["size"]),
                         "why": item["why"] + f" (stretch {start}..{k} of {pieces} m pieces; the rest is seen through)"}
                piece["center"][along], piece["size"][along] = lo + (start + k) / 2 * width, (k - start) * width
                kept.append({**piece, "front_share": 0.0})
                start = None
        if not any(good):
            dropped.append({**item, "front_share": round(share, 3)})
    times["propose_and_check"] = round(time.time() - started - times["load_and_measure"], 1)

    # Unexplained clusters (for the agent): points far from every shape, above the floor.
    shapes = objects + [{"min": list(np.subtract(k["center"], np.divide(k["size"], 2))), "max": list(np.add(k["center"], np.divide(k["size"], 2)))}
                        for k in kept]
    lows = np.array([s["min"] for s in shapes]) - 0.4
    highs = np.array([s["max"] for s in shapes]) + 0.4
    from detail_eval import group_label

    is_object = np.isin(labels, [i for i, n in enumerate(names) if group_label(n) == 2])
    sample = points[(points[:, 2] > 0.15) & is_object]
    inside = np.zeros(len(sample), bool)
    for start in range(0, len(sample), 20000):
        block = sample[start:start + 20000]
        inside[start:start + 20000] = ((block[:, None, :] >= lows[None]) & (block[:, None, :] <= highs[None])).all(axis=2).any(axis=1)
    loose = sample[~inside]
    clusters = []
    if len(loose):
        from scipy import ndimage

        lo = loose.min(axis=0)
        vox = np.floor((loose - lo) / 0.5).astype(int)
        grid = np.zeros(vox.max(axis=0) + 1, int)
        np.add.at(grid, tuple(vox.T), 1)
        regions, n = ndimage.label(grid >= 3)
        label_of = labels[(points[:, 2] > 0.15) & is_object][~inside]
        for r in range(1, n + 1):
            member = regions[tuple(vox.T)] == r
            if member.sum() < 150:
                continue
            pts = loose[member]
            low, high = np.percentile(pts, 3, axis=0), np.percentile(pts, 97, axis=0)
            top_label = np.bincount(label_of[member]).argmax()
            clusters.append({"id": f"c{len(clusters):02d}", "min": [round(float(v), 2) for v in low], "max": [round(float(v), 2) for v in high],
                             "points": int(member.sum()), "label": names[top_label]})
        clusters.sort(key=lambda c: -c["points"])
        clusters = clusters[:15]
    times["clusters"] = round(time.time() - started - sum(times.values()), 1)

    script = ["# fuse_v2 auto completion (complete.py auto)"]
    for item in kept:
        script.append(f'box({item["name"]!r}, center={tuple(round(v, 3) for v in item["center"])}, size={tuple(round(v, 3) for v in item["size"])}, category={item["category"]!r})  # {item["why"]}')
    (work / "edit_auto.py").write_text("\n".join(script) + "\n")
    tick = time.time()
    subprocess.run([str(TOOLS / "bl.sh"), "--background", str(blend), "--python", str(TOOLS / "apply.py"), "--", str(work / "edit_auto.py"),
                    str(work / "auto.blend")], check=True, capture_output=True)
    times["apply"] = round(time.time() - tick, 1)
    summary = {"model_bounds": [[min(o["min"][i] for o in objects) for i in range(3)], [max(o["max"][i] for o in objects) for i in range(3)]],
               "walls_measured": found_walls, "ceilings_measured": found_ceilings,
               "added_by_code": [{k: item[k] for k in ("name", "center", "size", "why")} for item in kept],
               "dropped_by_check": [{k: item[k] for k in ("name", "why", "front_share")} for item in dropped],
               "unexplained_clusters": clusters}
    (work / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    tick = time.time()
    subprocess.run([PYTHON, str(TOOLS / "views.py"), str(work / "auto.blend"), str(work / "look_auto"), "--frames"], check=True, capture_output=True)
    subprocess.run([PYTHON, str(TOOLS / "maps.py"), str(run), str(work / "look_auto" / "objects.json"), str(work / "look_auto" / "maps.jpg")],
                   check=True, capture_output=True)
    times["views_for_agent"] = round(time.time() - tick, 1)
    times["total"] = round(time.time() - started, 1)
    (work / "auto_times.json").write_text(json.dumps(times))
    print(json.dumps({"times": times, "walls": len(found_walls), "ceilings": len(found_ceilings), "added": len(kept),
                      "dropped": len(dropped), "clusters": len(clusters)}))


def finish(run: Path, work: Path, decisions: Path | None) -> None:
    """Apply the agent's decisions with the same check; without decisions the auto result is final."""
    started = time.time()
    if decisions is None or not decisions.exists():
        (work / "final.blend").write_bytes((work / "auto.blend").read_bytes())
        print("final = auto")
        return
    plan = json.loads(decisions.read_text())
    points, labels, names, views = load(run)
    is_top = np.isin(labels, [i for i, n in enumerate(names) if n in CEILING_LABELS | WALL_LABELS])
    for item in plan.get("add", []):
        if item.get("category") != "ceiling" or item.get("kind", "box") != "box":
            continue
        # A ceiling snaps up to the ceiling points just above where it was put (coffers, light boxes): placed
        # a few tenths low, the cameras see those points above it and the check refuses it.
        c, sz = np.array(item["center"]), np.array(item["size"])
        inside = (np.abs(points[:, 0] - c[0]) <= sz[0] / 2) & (np.abs(points[:, 1] - c[1]) <= sz[1] / 2)
        above = inside & is_top & (points[:, 2] > c[2] - 0.6) & (points[:, 2] < c[2] + 1.2)
        if above.sum() >= 30:
            top = float(np.percentile(points[above, 2], 97))
            if top > c[2]:
                item["center"][2] = round(float(top + sz[2] / 2), 3)
                item["why"] = item.get("why", "") + f" (snapped up to the ceiling points at z {top:.2f})"
    script, report = ["# fuse_v2 agent decisions (complete.py finish)"], []
    for name in plan.get("delete", []):
        script.append(f"delete({name!r})")
    for item in plan.get("add", []):
        kind = item.get("kind", "box")
        size = item["size"] if kind != "cylinder" else [2 * item["radius"], 2 * item["radius"], item["height"]]
        share, pixels = front_share({"center": item["center"], "size": size, "yaw": item.get("yaw", 0.0)}, views)
        # force: the agent judged the surface reflective (glass, mirror, polished stone), where the video's depth
        # lies behind it and the check would wrongly refuse a solid wall.
        ok = bool(item.get("force")) or not (share > 0.1 and pixels >= 200)
        parts = [item] if ok else (passing_parts(item, views) if kind == "box" and not item.get("yaw") else [])
        report.append({"name": item["name"], "kept": ok, "parts_kept": 0 if ok else len(parts), "front_share": round(share, 3),
                       "forced": bool(item.get("force")), "why": item.get("why", "")})
        if not parts:
            continue
        if not ok:
            for part in parts:
                script.append(f'box({part["name"]!r}, center={tuple(float(v) for v in part["center"])}, size={tuple(float(v) for v in part["size"])}, '
                              f'category={part.get("category", "agent")!r})')
            continue
        category = item.get("category", "agent")
        if kind == "cylinder":
            script.append(f'cylinder({item["name"]!r}, center={tuple(float(v) for v in item["center"])}, radius={float(item["radius"])}, '
                          f'height={float(item["height"])}, category={category!r})')
        else:
            script.append(f'{kind}({item["name"]!r}, center={tuple(float(v) for v in item["center"])}, size={tuple(float(v) for v in item["size"])}, '
                          f'yaw={float(item.get("yaw", 0.0))}, category={category!r})')
    (work / "edit_agent.py").write_text("\n".join(script) + "\n")
    subprocess.run([str(TOOLS / "bl.sh"), "--background", str(work / "auto.blend"), "--python", str(TOOLS / "apply.py"), "--",
                    str(work / "edit_agent.py"), str(work / "final.blend")], check=True, capture_output=True)
    (work / "finish_report.json").write_text(json.dumps({"seconds": round(time.time() - started, 1), "adds": report,
                                                         "deleted": plan.get("delete", [])}, indent=1))
    print(json.dumps({"seconds": round(time.time() - started, 1), "kept": sum(r["kept"] for r in report), "of": len(report)}))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "auto":
        auto(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        finish(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]) if len(sys.argv) > 4 else None)

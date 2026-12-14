#!/usr/bin/env python3
"""Ask the video's 3D points a question (fuse_v2 agent toolkit). The questions the Blender agents wrote their
own code for, ready to run on the points already loaded (WORK/points.npz from prepare.py).

    python query.py WORK region X0 X1 Y0 Y1 [Z0 Z1] [--label a,b]   heights (percentiles, histogram from 2 m up) and
                                                                    labels in a box; --label keeps only those labels
    python query.py WORK wall x|y AT LO HI [Z0 Z1] [--bin 0.25]     is there a wall on the line x = AT (or y = AT)
                                                                    between LO and HI: per bin along it, how many points,
                                                                    median position, lowest and highest point (a doorway
                                                                    shows as a bin whose lowest point is high)
    python query.py WORK labels                                     every label: points, median, 5-95 % extent
    python query.py WORK labelmap [X0 X1 Y0 Y1]                     top and front views coloured by label (sky dropped)
                                                                    → WORK/query/labelmap.jpg
    python query.py WORK ground [x y ...] [--shapes N]              fit the ground plane (floor / road / grass ...);
                                                                    ground z at the given points; with --shapes, the gap
                                                                    between each shape of look_N and the ground under it
    python query.py WORK camera                                     the video camera per keyframe: position, where it
                                                                    looks (forward) and the video's right, in world axes
    python query.py WORK slices [X0 X1 Y0 Y1]                       top views in height bands (0.3-2, 2-3.2, 3.2+ m)
                                                                    → WORK/query/slices.jpg
    python query.py WORK side X0 X1 Y0 Y1                           side (y, z) and front (x, z) views of a box, coloured
                                                                    by label → WORK/query/side.jpg

Metres, z up. Prints numbers; pictures go to WORK/query/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

COLOURS = {"ceiling": "red", "light": "orange", "wall": "royalblue", "floor": "green", "column": "black", "door": "magenta",
           "windowpane": "cyan", "glass": "cyan", "table": "brown", "cabinet": "brown", "counter": "brown"}
PALETTE = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan", "black",
           "gold", "navy", "lime", "teal", "salmon"]


def load(work: Path):
    data = np.load(work / "points.npz")
    return data["P"], data["L"], [str(n) for n in data["names"]]


def option(args: list[str], name: str, default=None):
    """Pull `--name value` out of args."""
    if name in args:
        i = args.index(name)
        value = args[i + 1]
        del args[i:i + 2]
        return value
    return default


def inside(P, x0, x1, y0, y1, z0=-99.0, z1=99.0):
    return (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > z0) & (P[:, 2] < z1)


def region(P, L, names, args):
    wanted = option(args, "--label")
    x0, x1, y0, y1, *z = map(float, args)
    sel = inside(P, x0, x1, y0, y1, *(z or []))
    if wanted:
        sel &= np.isin(L, [names.index(n) for n in wanted.split(",") if n in names])
    if not sel.any():
        print("no points")
        return
    z = P[sel, 2]
    print(f"{sel.sum()} points; z percentiles 1/50/90/95/99/99.9: {np.percentile(z, [1, 50, 90, 95, 99, 99.9]).round(2)}")
    high = sel & (P[:, 2] > 2.0)
    print("z histogram from 2 m in 0.25 m bins:", np.histogram(P[high, 2], bins=np.arange(2, 8.01, 0.25))[0].tolist())
    for title, mask in (("labels (all)", sel), ("labels above 2.2 m", sel & (P[:, 2] > 2.2))):
        ids, counts = np.unique(L[mask], return_counts=True)
        order = np.argsort(-counts)[:6]
        print(f"{title}:", [(names[ids[i]], int(counts[i])) for i in order])
    print("extent (5-95 %):", np.percentile(P[sel], 5, axis=0).round(2), np.percentile(P[sel], 95, axis=0).round(2))


def wall(P, L, names, args):
    step = float(option(args, "--bin", 1.0))
    axis, at, lo, hi, *z = args
    axis = 0 if axis == "x" else 1
    at, lo, hi = float(at), float(lo), float(hi)
    from detail_eval import group_label

    z0, z1 = (float(z[0]), float(z[1])) if z else (-99.0, 99.0)
    not_floor = np.array([group_label(n) != 0 for n in names])[L]
    near = (np.abs(P[:, axis] - at) < 0.6) & (P[:, 2] > z0) & (P[:, 2] < z1) & not_floor
    print(f"points (not floor / ground) within 0.6 m of {'xy'[axis]} = {at}, per {step} m along {'yx'[axis]}:")
    for start in np.arange(lo, hi, step):
        part = near & (P[:, 1 - axis] >= start) & (P[:, 1 - axis] < start + step)
        if part.any():
            low, top = np.percentile(P[part, 2], [2, 98])
            ids, counts = np.unique(L[part], return_counts=True)
            print(f"  {start:6.2f}..{start + step:.2f}: {int(part.sum()):5d} points, median {'xy'[axis]} {np.median(P[part, axis]):.2f}, "
                  f"z {low:.2f}..{top:.2f}, mostly {names[ids[np.argmax(counts)]]}")
        else:
            print(f"  {start:6.2f}..{start + step:.2f}:     0 points (open, or not seen)")


def labels(P, L, names):
    ids, counts = np.unique(L, return_counts=True)
    for i in np.argsort(-counts):
        part = P[L == ids[i]]
        print(f"  {names[ids[i]]:14s} {int(counts[i]):7d} points, median {np.median(part, axis=0).round(2)}, "
              f"5-95 %: {np.percentile(part, 5, axis=0).round(1)} .. {np.percentile(part, 95, axis=0).round(1)}")


def labelmap(P, L, names, args, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keep = L != (names.index("sky") if "sky" in names else -1)
    box = list(map(float, args)) if args else [*np.percentile(P[keep, 0], [1, 99]), *np.percentile(P[keep, 1], [1, 99])]
    keep &= inside(P, *box)
    ids, counts = np.unique(L[keep], return_counts=True)
    figure, axes = plt.subplots(1, 2, figsize=(30, 13))
    for axis, (i, j, title) in zip(axes, ((0, 1, "from above (x, y)"), (0, 2, "front (x, z)"))):
        for colour, k in zip(PALETTE, ids[np.argsort(-counts)][:len(PALETTE)]):
            s = keep & (L == k)
            axis.scatter(P[s, i], P[s, j], s=0.4, c=colour, label=names[k])
        axis.set_aspect("equal")
        axis.grid(alpha=0.4)
        axis.legend(markerscale=12, fontsize=12)
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(out / "labelmap.jpg", dpi=55)
    print(out / "labelmap.jpg")


def ground_plane(P, L, names):
    from detail_eval import group_label

    floor = np.array([group_label(n) == 0 for n in names])[L]
    G = P[floor]
    A = np.c_[np.ones(len(G)), G[:, 0], G[:, 1]]
    keep = np.ones(len(G), bool)
    for _ in range(4):  # robust refit
        coef = np.linalg.lstsq(A[keep], G[keep, 2], rcond=None)[0]
        residual = np.abs(G[:, 2] - A @ coef)
        keep = residual < 2.5 * np.median(residual[keep]) + 0.02
    return coef, int(keep.sum()), float(np.median(residual[keep]))


def ground(P, L, names, args, work: Path):
    n = option(args, "--shapes")
    coef, count, residual = ground_plane(P, L, names)
    slope = np.degrees(np.arctan(np.hypot(coef[1], coef[2])))
    print(f"ground plane z = {coef[0]:.3f} + {coef[1]:.4f} x + {coef[2]:.4f} y  ({count} points, median residual {residual:.3f} m, "
          f"tilt {slope:.1f} degrees)")
    for x, y in zip(map(float, args[0::2]), map(float, args[1::2])):
        print(f"  ground z at ({x:.1f}, {y:.1f}) = {coef[0] + coef[1] * x + coef[2] * y:.2f}")
    if n is not None:
        objects = json.loads((work / f"look_{n}" / "objects.json").read_text())["objects"]
        print(f"shapes of look_{n} whose bottom is more than 0.1 m off the ground under them (gap = bottom - highest ground "
              f"under the footprint; > 0 floats, < 0 sinks):")
        for o in objects:
            corners = [(x, y) for x in (o["min"][0], o["max"][0]) for y in (o["min"][1], o["max"][1])]
            under = [coef[0] + coef[1] * x + coef[2] * y for x, y in corners]
            gap = o["min"][2] - max(under)
            if abs(gap) > 0.1:
                print(f"  {o['name']:28s} bottom {o['min'][2]:6.2f}, ground {min(under):6.2f}..{max(under):6.2f}, gap {gap:+.2f}")


def camera(work: Path):
    run = Path(json.loads((work / "case.json").read_text())["run"])
    geo = np.load(run / "shot01" / "geometry.npz")
    points, cams, keys = geo["points"].astype(np.float32), geo["cams"], geo["keys"]
    h, w = points.shape[1:3]
    print("keyframe (video frame): camera position, forward (where it looks), right (the video's right side), in world axes")
    for k in range(0, len(keys), max(1, len(keys) // 12)):
        centre = points[k, h // 3:2 * h // 3, w // 3:2 * w // 3].reshape(-1, 3)
        left, right = points[k, :, : w // 5].reshape(-1, 3), points[k, :, -w // 5:].reshape(-1, 3)
        rays = [np.nanmedian(((p - cams[k]) / np.linalg.norm(p - cams[k], axis=1, keepdims=True)), axis=0) for p in (centre, left, right)]
        forward = rays[0] / np.linalg.norm(rays[0])
        side = rays[2] - rays[1]
        side = side - forward * (side @ forward)
        side /= np.linalg.norm(side)
        print(f"  frame {int(keys[k]):4d}: at {cams[k].round(2)}, forward {forward.round(2)}, right {side.round(2)}")


def slices(P, L, names, args, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from detail_eval import group_label

    groups = np.array([group_label(n) for n in names])[L]
    box = list(map(float, args)) if args else [*np.percentile(P[:, 0], [1, 99]), *np.percentile(P[:, 1], [1, 99])]
    figure, axes = plt.subplots(1, 3, figsize=(30, 12))
    for axis, (z0, z1) in zip(axes, ((0.3, 2.0), (2.0, 3.2), (3.2, 9.0))):
        for k, c in ((0, "g"), (1, "b"), (2, "orange")):
            s = (groups == k) & (P[:, 2] > z0) & (P[:, 2] < z1)
            axis.scatter(P[s, 0], P[s, 1], s=0.4, c=c, alpha=0.35)
        axis.set_xlim(box[0], box[1])
        axis.set_ylim(box[2], box[3])
        axis.set_aspect("equal")
        axis.grid(alpha=0.4)
        axis.set_xticks(np.arange(np.floor(box[0]), box[1] + 1, max(1, round((box[1] - box[0]) / 30))))
        axis.set_yticks(np.arange(np.floor(box[2]), box[3] + 1, max(1, round((box[3] - box[2]) / 30))))
        axis.set_title(f"from above, points with z {z0}-{z1} m (green floor, blue structure, orange objects)")
    figure.tight_layout()
    figure.savefig(out / "slices.jpg", dpi=60)
    print(out / "slices.jpg")


def side(P, L, names, args, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, x1, y0, y1 = map(float, args)
    sel = inside(P, x0, x1, y0, y1)
    figure, axes = plt.subplots(2, 1, figsize=(22, 14))
    for axis, (i, j, title) in zip(axes, ((1, 2, "side (y, z)"), (0, 2, "front (x, z)"))):
        for name, colour in COLOURS.items():
            if name in names:
                s = sel & (L == names.index(name))
                axis.scatter(P[s, i], P[s, j], s=0.5, c=colour, label=name)
        axis.set_aspect("equal")
        axis.grid(alpha=0.4)
        axis.legend(markerscale=10)
        axis.set_title(f"{title} of x {x0}..{x1}, y {y0}..{y1}")
    figure.tight_layout()
    figure.savefig(out / "side.jpg", dpi=55)
    print(out / "side.jpg")


def main() -> None:
    started = time.time()
    work, command, *args = sys.argv[1:]
    work = Path(work)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))
    asked = " ".join(args)
    P, L, names = load(work)
    out = work / "query"
    out.mkdir(exist_ok=True)
    if command == "region":
        region(P, L, names, args)
    elif command == "wall":
        wall(P, L, names, args)
    elif command == "labels":
        labels(P, L, names)
    elif command == "labelmap":
        labelmap(P, L, names, args, out)
    elif command == "ground":
        ground(P, L, names, args, work)
    elif command == "camera":
        camera(work)
    elif command == "slices":
        slices(P, L, names, args, out)
    elif command == "side":
        side(P, L, names, args, out)
    else:
        print(__doc__)
    with open(work / "tool_times.tsv", "a") as log:
        log.write(f"query {command} {asked}\t{time.time() - started:.1f}\n")


if __name__ == "__main__":
    main()

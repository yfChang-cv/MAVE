"""Fewer, cleaner shapes (pplagent_v3): what v1's agent did by eye, as code.

v4 tiles walls and cuts holes where it sees through them, and leaves clutter
as many small boxes; v2 kept most of that (59 shapes on average against v1's
44). Here, all verified by detail_eval.score and undone when worse:

- rebuild_wall: the pieces of one wall plane → a grid of 0.2 m cells on the
  plane, each solid (the depth lies on the plane) or open (the cameras see
  through it), from the run's world points and cameras; the solid cells as a
  few rectangles (rows merged, then equal rows stacked). Windows and doorways
  stay open, tiles and their holes become one slab.
- merge_clutter: touching coarse boxes (not walls, floor, platforms or
  modelled elements) that fill at least half of their joint bounding box →
  that box.
- prune: coarse shapes the scene reads as well without, removed in batches
  (a failing batch is split in two), not one at a time.
"""

from __future__ import annotations

import math

import numpy as np

CELL = 0.2


def _plane_frame(pieces: list[dict]) -> tuple[float, int, np.ndarray, np.ndarray]:
    """yaw, thin axis, and the pieces' joint low / high corners in the plane's frame (x along, y thin, z up)."""
    from shapes import _local

    yaw = float(pieces[0].get("yaw", 0.0))
    lows, highs = [], []
    for item in pieces:
        c = _local(np.array(item["center"])[None], [0, 0, 0], yaw)[0]
        half = np.array(item["size"]) / 2
        lows.append(c - half)
        highs.append(c + half)
    low, high = np.min(lows, axis=0), np.max(highs, axis=0)
    thin = int(np.argmin((high - low)[:2]))
    return yaw, thin, low, high


def wall_cells(geo: dict, pieces: list[dict]) -> tuple[np.ndarray, dict] | None:
    """Solid (1) / open (0) / unknown (-1) cells over the wall's extent, and the frame to place them."""
    from shapes import _local

    yaw, thin, low, high = _plane_frame(pieces)
    along = 1 - thin
    plane = (low[thin] + high[thin]) / 2
    nx = max(1, int(math.ceil((high[along] - low[along]) / CELL)))
    nz = max(1, int(math.ceil((high[2] - low[2]) / CELL)))
    on = np.zeros((nz, nx))
    through = np.zeros((nz, nx))
    for view in range(0, len(geo["keys"]), 2):
        keep = ~geo["people"][view]
        points = _local(geo["points"][view][keep][::3].astype(np.float64), [0, 0, 0], yaw)
        origin = _local(geo["cams"][view].astype(np.float64)[None], [0, 0, 0], yaw)[0]
        side_o, side_p = origin[thin] - plane, points[:, thin] - plane
        with np.errstate(divide="ignore", invalid="ignore"):
            t = side_o / (side_o - side_p)
        cross = points * t[:, None] + origin * (1 - t[:, None])
        ix = np.floor((cross[:, along] - low[along]) / CELL).astype(int)
        iz = np.floor((cross[:, 2] - low[2]) / CELL).astype(int)
        inside = (t > 0) & (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
        at = inside & (np.abs(side_p) <= 0.3)
        beyond = inside & (np.sign(side_p) != np.sign(side_o)) & (np.abs(side_p) > 0.3)
        np.add.at(on, (iz[at], ix[at]), 1)
        np.add.at(through, (iz[beyond], ix[beyond]), 1)
    cells = np.full((nz, nx), -1)
    cells[(on >= 2) & (on >= through)] = 1
    cells[(through >= 2) & (through > on)] = 0
    # Unknown cells: what v4 built there (inside a piece) counts as solid.
    for item in pieces:
        c = _local(np.array(item["center"])[None], [0, 0, 0], yaw)[0]
        half = np.array(item["size"]) / 2
        x0, x1 = int((c[along] - half[along] - low[along]) / CELL), int(math.ceil((c[along] + half[along] - low[along]) / CELL))
        z0, z1 = int((c[2] - half[2] - low[2]) / CELL), int(math.ceil((c[2] + half[2] - low[2]) / CELL))
        block = cells[max(z0, 0):z1, max(x0, 0):x1]
        block[block == -1] = 1
    cells[cells == -1] = 0
    # Noise: holes under 0.2 m^2 (5 cells) are filled, solid specks under 0.12 m^2 (3 cells) dropped; window-
    # and door-sized openings stay.
    from scipy import ndimage

    for value, least in ((0, 5), (1, 3)):
        labels, count = ndimage.label(cells == value)
        if count:
            sizes = ndimage.sum(np.ones_like(labels), labels, index=np.arange(1, count + 1))
            for index in np.flatnonzero(sizes < least):
                cells[labels == index + 1] = 1 - value
    thickness = float(np.median([sorted(item["size"])[0] for item in pieces]))
    return cells, {"yaw": yaw, "thin": thin, "along": along, "low": low, "plane": plane, "thickness": thickness}


def rectangles(cells: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Solid cells as rectangles (z0, z1, x0, x1), exclusive ends: runs per row, equal runs in consecutive rows stacked."""
    rows = []
    for z in range(cells.shape[0]):
        runs, x = [], 0
        while x < cells.shape[1]:
            if cells[z, x] == 1:
                start = x
                while x < cells.shape[1] and cells[z, x] == 1:
                    x += 1
                runs.append((start, x))
            else:
                x += 1
        rows.append(runs)
    open_rects: dict = {}
    done = []
    for z, runs in enumerate(rows):
        current = {}
        for run in runs:
            if run in open_rects:
                current[run] = open_rects.pop(run)
            else:
                current[run] = z
        for run, z0 in open_rects.items():
            done.append((z0, z, *run))
        open_rects = current
    for run, z0 in open_rects.items():
        done.append((z0, len(rows), *run))
    return done


def rebuild_wall(geo: dict, pieces: list[dict], name: str, keep_small: float = 0.08) -> list[dict]:
    """The wall's pieces rebuilt as rectangles of solid cells (boxes named <name>_rN)."""
    from shapes import _world

    built = wall_cells(geo, pieces)
    if built is None:
        return []
    cells, frame = built
    out = []
    for number, (z0, z1, x0, x1) in enumerate(rectangles(cells)):
        width, height = (x1 - x0) * CELL, (z1 - z0) * CELL
        if width * height < keep_small:
            continue
        local = np.zeros(3)
        local[frame["along"]] = frame["low"][frame["along"]] + (x0 + x1) / 2 * CELL
        local[frame["thin"]] = frame["plane"]
        local[2] = frame["low"][2] + (z0 + z1) / 2 * CELL
        size = [0.0, 0.0, height]
        size[frame["along"]] = width
        size[frame["thin"]] = frame["thickness"]
        item = {**pieces[0], "name": f"{name}_r{number:02d}", "center": _world(local, [0, 0, 0], frame["yaw"]),
                "size": [float(v) for v in size], "fit": "rebuilt"}
        if not frame["yaw"]:
            item.pop("yaw", None)
        out.append(item)
    return out


def clutter_groups(primitives: list[dict], gap: float = 0.05, fill: float = 0.5) -> list[list[str]]:
    """Groups of touching coarse boxes (axis-aligned, not walls / floor / platforms / modelled) that fill at least
    `fill` of their joint bounding box."""
    boxes = [item for item in primitives if item["kind"] == "box" and not item.get("yaw")
             and item.get("fit") not in ("template", "agent", "agent_merge", "rebuilt")
             and not ("wall" in item["name"] or item.get("category") in ("wall", "building", "floor", "platform", "car"))]
    lows = np.array([np.subtract(b["center"], np.divide(b["size"], 2)) for b in boxes]).reshape(-1, 3)
    highs = np.array([np.add(b["center"], np.divide(b["size"], 2)) for b in boxes]).reshape(-1, 3)
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        touch = np.all((lows <= highs[i] + gap) & (highs >= lows[i] - gap), axis=1)
        for j in np.flatnonzero(touch):
            if j > i:
                parent[find(j)] = find(i)
    groups: dict = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        low, high = lows[members].min(axis=0), highs[members].max(axis=0)
        volume = float(np.prod(high - low))
        filled = float(sum(np.prod(highs[i] - lows[i]) for i in members))
        if volume > 0 and filled / volume >= fill:
            out.append([boxes[i]["name"] for i in members])
    return out


def prune(primitives: list[dict], geo: dict, floor: dict, current: dict, ok, batch: int = 16) -> tuple[list[dict], dict, list[str]]:
    """Remove coarse shapes in batches, fewest correct pixels first; `ok(new, current)` decides. A failing batch
    is split in two until single shapes are tried. Returns shapes, scores, dropped names."""
    from detail_eval import score

    agree = current.get("agree_by_shape", {})
    candidates = [item["name"] for item in primitives
                  if item.get("fit") not in ("template", "agent", "agent_merge", "rebuilt")
                  and not ("wall" in item["name"] or item.get("category") in ("wall", "building", "floor", "platform", "car"))]
    candidates.sort(key=lambda n: agree.get(n, 0.0))
    dropped = []
    queue = [candidates[i:i + batch] for i in range(0, len(candidates), batch)]
    while queue:
        group = queue.pop(0)
        names = set(group)
        trial = [item for item in primitives if item["name"] not in names]
        got, _ = score(geo, trial, floor)
        if ok(got, current):
            primitives, current = trial, got
            dropped += group
        elif len(group) > 1:
            queue[:0] = [group[: len(group) // 2], group[len(group) // 2:]]
    return primitives, current, dropped

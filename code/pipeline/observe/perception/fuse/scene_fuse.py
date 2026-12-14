"""fuse scene construction: build the static scene structure-first and by meaning, instead of fixing a coarse one.

The core scene stage proposes boxes for everything (walls as tiles,
objects as blocks, unexplained solid as "misc" blocks) and fits them all at
once; the pplagent stages then merged, rebuilt, pruned and replaced most of
them. Here the same pieces are used in a different order, so the fragments
are never made:

1. structure: the floor plane (core's fit), platforms, the ceiling;
   every wall plane rebuilt from its solid / open cells (cleanup), so walls
   are slabs with real openings from the start; parked cars (vehicles);
2. objects: element candidates (Mask2Former instances by proposer, plus
   the agent's list when there is one) measured, placed, built from templates
   and verified one by one (model.apply_elements) on the structure alone;
3. prune: core's coarse blocks stay until an object replaces them, then
   the ones the scene reads as well without are removed in batches (adding
   them back one by one from an empty scene lost depth: R089 F 0.936 → 0.91);

all scored by one function (detail_eval.score, GPU ray casting against
DA3 depth and Mask2Former labels).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PPLAGENT = Path(__file__).resolve().parent / "tools"
sys.path.insert(0, str(PPLAGENT))

import cleanup  # noqa: E402
from detail_eval import score  # noqa: E402
from scene_inspect import overlapping, see_through  # noqa: E402

STRUCTURE = ("wall", "building", "floor", "platform", "ceiling", "ground", "stairs")


def is_structure(item: dict) -> bool:
    kind = f"{item.get('category', '')} {item.get('label', '')} {item['name']}"
    return any(word in kind for word in STRUCTURE) or item.get("category") == "car"


def wall_planes(primitives: list[dict]) -> list[list[dict]]:
    """Wall boxes grouped by plane (same yaw, same thin axis, within 0.1 m), all groups (single pieces too)."""
    planes: dict = {}
    for item in primitives:
        if item["kind"] != "box" or not ("wall" in item["name"] or item.get("category") in ("wall", "building")):
            continue
        yaw = round(float(item.get("yaw", 0.0)), 2)
        turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        local = turn @ np.array(item["center"][:2])
        thin = int(np.argmin(item["size"][:2]))
        planes.setdefault((yaw, thin), []).append((float(local[thin]), item))
    groups = []
    for pieces in planes.values():
        pieces.sort(key=lambda piece: piece[0])
        current = [pieces[0]]
        for piece in pieces[1:]:
            if piece[0] - current[-1][0] <= 0.1:
                current.append(piece)
            else:
                groups.append([p[1] for p in current])
                current = [piece]
        groups.append([p[1] for p in current])
    return groups


def structure(primitives: list[dict], geo: dict, floor: dict) -> tuple[list[dict], list[dict], dict]:
    """(structure shapes, the rest of core's shapes, counts). Each wall plane becomes one slab when the cameras
    do not see through it (< 5 %), else slabs round its openings; either only when it does not cost depth (F within
    0.003, front within 0.002 of keeping core's pieces)."""
    rest = [item for item in primitives if not is_structure(item)]
    kept = [item for item in primitives if is_structure(item)]
    current, _ = score(geo, kept, floor)
    walls_in = sum(1 for item in kept if "wall" in item["name"] or item.get("category") in ("wall", "building"))
    rebuilt_planes = 0
    for number, pieces in enumerate(wall_planes(kept)):
        if len(pieces) < 2:
            continue
        names = {item["name"] for item in pieces}
        options = []
        # A wall the cameras do not see through becomes one slab; otherwise slabs round its openings.
        low = np.min([np.subtract(item["center"], np.divide(item["size"], 2)) for item in pieces], axis=0)
        high = np.max([np.add(item["center"], np.divide(item["size"], 2)) for item in pieces], axis=0)
        if see_through(geo, pieces, low, high) < 0.05:
            import solve as v5

            merged = [item for item in v5.edit_scene([dict(item) for item in pieces], [{"op": "merge_shapes", "names": sorted(names)}])]
            options.append(merged)
        rebuilt = cleanup.rebuild_wall(geo, pieces, f"{pieces[0]['name'].rsplit('_', 1)[0]}_p{number:02d}")
        if rebuilt and len(rebuilt) < len(pieces):
            options.append(rebuilt)
        for option in options:
            trial = [item for item in kept if item["name"] not in names] + option
            got, _ = score(geo, trial, floor)
            if got["depth"]["f"] >= current["depth"]["f"] - 0.003 and got["depth"]["front"] <= current["depth"]["front"] + 0.002:
                kept, current = trial, got
                rebuilt_planes += 1
                break
    # Plates left overlapping in one plane (z-fighting) merge into one.
    for a, b in overlapping(kept):
        items = [item for item in kept if item["name"] in (a, b)]
        if len(items) < 2:
            continue
        low = np.min([np.subtract(i["center"], np.divide(i["size"], 2)) for i in items], axis=0)
        high = np.max([np.add(i["center"], np.divide(i["size"], 2)) for i in items], axis=0)
        kept = [item for item in kept if item["name"] not in (a, b)]
        kept.append({**items[0], "center": [float(v) for v in (low + high) / 2], "size": [float(v) for v in high - low]})
    walls_out = sum(1 for item in kept if "wall" in item["name"] or item.get("category") in ("wall", "building"))
    return kept, rest, {"walls_in": walls_in, "walls_out": walls_out, "planes_rebuilt": rebuilt_planes, "structure": len(kept), "rest": len(rest)}


def add_back(primitives: list[dict], rest: list[dict], geo: dict, floor: dict, current: dict, original: dict) -> tuple[list[dict], dict, list[str]]:
    """core's coarse shapes back in, largest correct share in the original scene first, each only if depth F
    rises by more than 0.0005, front does not rise by more than 0.0005, and layout does not drop by more than 0.002."""
    agree = original.get("agree_by_shape", {})
    added = []
    for item in sorted(rest, key=lambda shape: -agree.get(shape["name"], 0.0)):
        trial = primitives + [item]
        got, _ = score(geo, trial, floor)
        if (got["depth"]["f"] > current["depth"]["f"] + 0.0005 and got["depth"]["front"] <= current["depth"]["front"] + 0.0005
                and got["layout"]["mean"] >= current["layout"]["mean"] - 0.002):
            primitives, current = trial, got
            added.append(item["name"])
    return primitives, current, added


def prune(primitives: list[dict], geo: dict, floor: dict, current: dict) -> tuple[list[dict], dict, list[str]]:
    """core's coarse blocks the scene reads as well without, removed in batches (cleanup.prune), capped
    against the scene before pruning: depth F within 0.005, front within 0.001, object recall within 0.01, layout not
    down at any step."""
    before = current

    def ok(new, now):
        return (new["depth"]["f"] >= before["depth"]["f"] - 0.005 and new["depth"]["front"] <= before["depth"]["front"] + 0.001
                and new["layout"]["mean"] >= now["layout"]["mean"] and new["objects"]["recall"] >= before["objects"]["recall"] - 0.01)

    return cleanup.prune(primitives, geo, floor, current, ok)

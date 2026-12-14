#!/usr/bin/env python3
"""pplagent_v2 modelling: a list of elements (type + a box on a frame) → verified shapes in the white model.

    python model.py <run video_dir> <video.mp4> elements.json --out edits_model.json

The agent only names what is there and where (elements.json):
    {"elements": [{"type": "cabinet", "frame": 222, "box": [x0, y0, x1, y1], "params": {...}, "note": "..."}]}
boxes in the video's own pixels (grid frames). This script does the rest on the
run's shapes and geometry (no Blender, seconds per element):

1. measure: the pixels in the box → a 3D box (locate.locate);
2. place: floor-standing things stand on the floor up to their measured top;
   orientation from the measured footprint (long side = width), or the wall
   they belong to (doors, windows: snapped onto the nearest wall plane);
3. build: a template (table, cabinet, door, window, tree, roof) or a primitive
   (box, pillar, wall, ellipsoid for plant / bush / sculpture / lamp, cylinder
   for column / pole);
4. replace: the coarse shapes (not walls, not floor) whose centre lies in the
   element's box are dropped; doors and windows cut their opening;
6. prune: v4's leftover coarse shapes that the scene reads as well without
   are dropped, one at a time, verified the same way.
5. verify (detail_eval.score): kept when depth F does not drop by more than
   0.008 (0.01 for all elements together), front does not rise by more than
   0.005 (0.012 with a clear semantic gain: layout +0.01 or object recall
   +0.05), layout and object recall do not drop, and one of layout, object
   recall or edges F improves. If not, the same element is tried without
   dropping the coarse shapes; else it is left out.

Writes the scene edits for run.sh (to append to the run's own edits) and a
log of every element: measurement, decision, scores.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from detail_eval import score  # noqa: E402
from locate import locate  # noqa: E402
import shapes  # noqa: E402

STANDING = {"table", "cabinet", "door", "tree", "box", "pillar", "plant", "bush", "sculpture", "lamp", "column", "pole", "wall"}
ELLIPSOID = {"plant", "bush", "sculpture", "lamp", "crown"}
CYLINDER = {"column", "pole"}
TYPES = sorted(set(shapes.TEMPLATES) | {"box", "pillar", "wall", "plant", "bush", "sculpture", "lamp", "column", "pole", "panel"})
ROUND = {"tree", "bush", "plant", "sculpture", "lamp", "column", "pole"}
# Largest believable size per type (width, depth, height in m): a measurement up to twice this is clamped,
# beyond it the element is left out as mismeasured (R123: a 26 m tree, a pole of 12.5 m radius).
LIMITS = {"tree": (15, 15, 30), "bush": (4, 4, 3), "plant": (2, 2, 2.5), "sculpture": (2, 2, 3), "lamp": (1, 1, 2.5),
          "column": (1.5, 1.5, 12), "pole": (0.5, 0.5, 15), "table": (4, 2, 1.2), "cabinet": (6, 1.5, 2.6),
          "pillar": (1.5, 1.5, 12), "box": (6, 6, 4), "door": (3, 0.4, 3.5), "window": (6, 0.5, 4), "panel": (6, 0.2, 4),
          "car": (6, 2.6, 3.5), "roof": (30, 30, 8), "wall": (30, 1, 12)}


SYNONYMS = {"desk": "table", "bench": "table", "console": "cabinet", "sideboard": "cabinet", "counter": "cabinet", "shelf": "cabinet",
            "sofa": "cabinet", "bed": "cabinet", "locker": "cabinet", "post": "pole", "lamp post": "pole", "doorway": "door",
            "column/pole": "column", "planter": "box", "car": "box", "blind": "panel", "blinds": "panel",
            "painting": "panel", "picture": "panel", "poster": "panel", "screen": "panel", "tv": "panel",
            "monitor": "panel", "whiteboard": "panel", "mirror": "panel", "board": "panel"}


def normalise(kind: str) -> str:
    """Weaker models copy a table row ("column / pole") or use a near word: map it to a type."""
    kind = kind.strip().lower()
    if kind in TYPES:
        return kind
    if kind in SYNONYMS:
        return SYNONYMS[kind]
    for part in kind.replace("/", " ").split():
        if part in TYPES:
            return part
    return kind


def prune(primitives: list[dict], geo: dict, floor: dict, current: dict, first: dict) -> tuple[list[dict], dict, list[str]]:
    """Drop v4's leftover coarse shapes (not walls, floor, platforms or modelled elements), one at a time, when the
    scene reads at least as well without them: layout not down at each step; against the scene before pruning, depth F
    within 0.005, front within 0.001 and object recall within 0.01
    (v1's agent did this by eye: R089 90 -> 17 shapes)."""
    dropped = []
    before = current
    candidates = [item["name"] for item in primitives
                  if item.get("fit") not in ("template", "agent", "agent_merge")
                  and not ("wall" in item["name"] or item.get("category") in ("wall", "building", "floor", "platform"))]
    by_name = {item["name"]: item for item in primitives}
    agree = current.get("agree_by_shape", {})
    # The shapes that get the fewest pixels right go first.
    for name in sorted(candidates, key=lambda n: agree.get(n, 0.0)):
        trial = [item for item in primitives if item["name"] != name]
        got, _ = score(geo, trial, floor)
        # Caps against the scene before pruning, not per step: many small losses add up (R238: 29 drops, F -0.026).
        if (got["depth"]["f"] >= before["depth"]["f"] - 0.005 and got["depth"]["front"] <= before["depth"]["front"] + 0.001
                and got["layout"]["mean"] >= current["layout"]["mean"] and got["objects"]["recall"] >= before["objects"]["recall"] - 0.01
                and within(got, first)):
            primitives, current = trial, got
            dropped.append(name)
    return primitives, current, dropped


def floor_z(payload: dict, x: float, y: float) -> float:
    floor = payload.get("floor") or {"z": payload.get("floor_z", 0.0)}
    sx, sy = floor.get("slope", [0.0, 0.0])
    px, py = floor.get("pivot", [0.0, 0.0])
    return float(floor.get("z", 0.0) + sx * (x - px) + sy * (y - py))


def nearest_wall(primitives: list[dict], center: np.ndarray) -> dict | None:
    """The wall box whose plane is nearest to `center` (and whose extent covers it, give or take 0.5 m)."""
    best, best_d = None, 1.0
    for item in primitives:
        if item["kind"] != "box" or not ("wall" in item["name"] or item.get("category") in ("wall", "building")):
            continue
        yaw = float(item.get("yaw", 0.0))
        local = shapes._local(center[None], item["center"], yaw)[0]
        half = np.array(item["size"]) / 2
        thin = int(np.argmin(half[:2]))
        along = 1 - thin
        if abs(local[along]) > half[along] + 0.5:
            continue
        if abs(local[thin]) < best_d:
            best, best_d = item, abs(local[thin])
    return best


def place(kind: str, found: dict, payload: dict, primitives: list[dict], camera: np.ndarray | None = None) -> dict | None:
    """The element's 3D box {center, size (w, d, h), yaw} from the measurement, within its type's limits."""
    box = placed(kind, found, payload, primitives, camera)
    if box is None:
        return None
    limit = LIMITS.get(kind)
    if limit:
        if any(v > 2 * m for v, m in zip(box["size"], limit)):
            return None
        box["size"] = [float(min(v, m)) for v, m in zip(box["size"], limit)]
    return box


def placed(kind: str, found: dict, payload: dict, primitives: list[dict], camera: np.ndarray | None = None) -> dict | None:
    box = found.get("box")
    if box is None:
        return None
    center = np.array(box["center"], dtype=float)
    size = np.array(box["size"], dtype=float)
    low, high = center - size / 2, center + size / 2
    if kind in ("door", "window", "panel"):
        wall = nearest_wall(primitives, center)
        if wall is None:
            return None
        yaw = float(wall.get("yaw", 0.0))
        half = np.array(wall["size"]) / 2
        thin = int(np.argmin(half[:2]))
        # The opening's own frame: x along the wall, y through it.
        frame_yaw = yaw + (math.pi / 2 if thin == 0 else 0.0)
        local = shapes._local(np.stack([low, high, center]), wall["center"], frame_yaw)
        local_wall = shapes._local(np.array(wall["center"])[None], wall["center"], frame_yaw)[0]
        width = float(abs(local[1, 0] - local[0, 0]))
        x_mid = float((local[1, 0] + local[0, 0]) / 2)
        bottom = floor_z(payload, *center[:2]) if kind == "door" else float(low[2])
        top = float(high[2])
        offset = local_wall[1]
        if kind == "panel":
            # Flat on the wall, on the camera's side: half the wall plus half the panel out from its middle.
            cam_side = 1.0
            if camera is not None:
                cam_side = 1.0 if shapes._local(camera[None], wall["center"], frame_yaw)[0][1] > 0 else -1.0
            offset = local_wall[1] + cam_side * (float(min(half[:2])) + 0.025)
        mid = shapes._world([x_mid, offset, (bottom + top) / 2 - wall["center"][2]], wall["center"], frame_yaw)
        if kind == "panel":
            return {"center": mid, "size": [max(width, 0.2), 0.04, max(top - bottom, 0.2)], "yaw": frame_yaw, "wall": wall["name"]}
        # Which side of the wall the camera is on: a door's "open" swings its leaf away from it.
        away = 1.0
        if camera is not None:
            away = -1.0 if shapes._local(camera[None], mid, frame_yaw)[0][1] > 0 else 1.0
        return {"center": mid, "size": [max(width, 0.4), float(min(half[:2]) * 2), top - bottom], "yaw": frame_yaw, "wall": wall["name"],
                "away": away}
    turned = found.get("turned_box")
    if turned is not None:
        yaw = float(turned["yaw"])
        w, d = float(turned["size"][0]), float(turned["size"][1])
        cx, cy = turned["center"][:2]
    else:
        # Footprint along the world axes (v4 turns the world to the walls): the long side is the width.
        if size[0] >= size[1]:
            yaw, w, d = 0.0, float(size[0]), float(size[1])
        else:
            yaw, w, d = math.pi / 2, float(size[1]), float(size[0])
        cx, cy = center[:2]
    if kind in ROUND and found.get("across"):
        # Round things: sized across the line of sight, as deep as wide (depth along the sight is mostly noise).
        w = d = float(found["across"])
    ground = floor_z(payload, cx, cy)
    if kind in STANDING and low[2] < ground + 0.3:
        # On the floor (things on a table or a console keep their measured bottom).
        bottom = ground
        top = float(high[2])
    else:
        bottom, top = float(low[2]), float(high[2])
    height = max(top - bottom, 0.1)
    if kind == "tree" and found.get("cut_top"):
        # The box reaches the top of the frame: the crown goes on above what is seen (R123: 2.3 m measured).
        height = max(height, 1.4 * max(w, d))
    return {"center": [float(cx), float(cy), bottom + height / 2], "size": [max(w, 0.05), max(d, 0.05), height], "yaw": yaw}


def build(kind: str, name: str, box: dict, params: dict) -> list[dict]:
    """Edits that add the element (before replacement)."""
    if kind in shapes.TEMPLATES:
        return [{"op": "add_template", "type": kind, "name": name, "box": {k: box[k] for k in ("center", "size", "yaw")}, "params": params}]
    w, d, h = box["size"]
    if kind in ELLIPSOID:
        return [{"op": "add_shape", "kind": "ellipsoid", "name": name, "center": box["center"], "size": [w, d, h],
                 "yaw": box["yaw"], "label": kind}]
    if kind in CYLINDER:
        return [{"op": "add_shape", "kind": "cylinder", "name": name, "center": box["center"], "radius": max(w, d) / 2,
                 "height": h, "label": kind}]
    if kind == "panel":
        return [{"op": "add_shape", "kind": "box", "name": name, "center": box["center"], "size": [w, d, h], "yaw": box["yaw"],
                 "label": "panel", "category": "panel"}]
    category = "wall" if kind == "wall" else "column" if kind == "pillar" else "box"
    return [{"op": "add_shape", "kind": "box", "name": name, "center": box["center"], "size": [w, d, h], "yaw": box["yaw"],
             "label": kind, "category": category}]


def replaced(primitives: list[dict], box: dict, kind: str) -> list[str]:
    """Coarse shapes the element stands in for: not walls, not the floor, centre inside its box (+0.15 m)."""
    if kind in ("door", "window", "wall", "panel"):
        return []
    local_half = np.array(box["size"]) / 2 + 0.15
    names = []
    for item in primitives:
        if "wall" in item["name"] or item.get("category") in ("wall", "building", "floor", "platform") or item.get("fit") == "template":
            continue
        local = shapes._local(np.array(item["center"])[None], box["center"], float(box.get("yaw", 0.0)))[0]
        if np.all(np.abs(local) <= local_half):
            names.append(item["name"])
    return names


def within(new: dict, start: dict) -> bool:
    """All elements together may not cost more than this against the scene they started from."""
    return new["depth"]["f"] >= start["depth"]["f"] - 0.01 and new["depth"]["front"] <= start["depth"]["front"] + 0.02


def better(new: dict, old: dict) -> bool:
    """Keep an element when depth holds, the place reads no worse (layout and object recall never drop) and
    something improves. A clear semantic gain (layout +0.01 or object recall +0.05) may cost a little more front
    (up to +0.012: a measured box's edge pixels stand a few centimetres proud of the surface)."""
    gain = new["layout"]["mean"] - old["layout"]["mean"]
    recall = new["objects"]["recall"] - old["objects"]["recall"]
    edges = new["edges"]["f"] - old["edges"]["f"]
    # The allowance grows with the gain (R115's bench: layout +0.08, object recall +0.27, front +0.0121 was
    # refused at a flat 0.012).
    front_room = 0.02 if gain >= 0.03 or recall >= 0.1 else 0.012 if gain >= 0.01 or recall >= 0.05 else 0.005
    return (new["depth"]["f"] >= old["depth"]["f"] - 0.008 and new["depth"]["front"] <= old["depth"]["front"] + front_room
            and gain >= -0.002 and recall >= -0.005 and (gain > 0.002 or recall > 0.005 or edges > 0.005))


def apply_elements(primitives: list[dict], elements: list[dict], geo: dict, payload: dict, floor: dict, video_w: int, video_h: int,
                   first: dict | None = None) -> tuple[list[dict], dict, dict, list[dict], list[dict]]:
    """Measure, place, build, replace and verify each element in turn. Returns the shapes, the scores now and at
    the start, the kept edits and a log entry per element. An element of the same type within 1 m of one kept
    already is the same thing seen again (several proposers, several frames) and is skipped."""
    import solve as v5

    current, _ = score(geo, primitives, floor)
    first = first or current
    kept_edits, log, placed_boxes = [], [], []
    for number, element in enumerate(elements):
        kind = normalise(element["type"])
        name = f"{kind}_{number:02d}"
        entry = {"element": element, "name": name}
        log.append(entry)
        if kind not in TYPES:
            entry["decision"] = f"unknown type (one of {TYPES})"
            continue
        found = locate(geo, primitives, int(element["frame"]), [float(v) for v in element["box"]], video_w)
        found["cut_top"] = float(element["box"][1]) <= 0.02 * video_h
        entry["measured"] = {k: found.get(k) for k in ("box", "turned_box", "across", "labels", "picked", "points", "note", "cut_top")}
        view = int(np.argmin(np.abs(geo["keys"] - int(element["frame"]))))
        box = place(kind, found, payload, primitives, geo["cams"][view].astype(float))
        if box is None:
            entry["decision"] = "not placed (" + found.get("note", "no wall near for a door / window / panel, or beyond the type's size limits") + ")"
            continue
        if any(other_kind == kind and np.linalg.norm(np.subtract(other["center"], box["center"])) < 1.0 for other_kind, other in placed_boxes):
            entry["decision"] = "same as an element kept already"
            continue
        entry["box"] = box
        params = dict(element.get("params") or {})
        if kind == "door" and "open" in params:
            params["open"] = float(params["open"]) * box.get("away", 1.0)
        adds = build(kind, name, box, params)
        drops = replaced(primitives, box, kind)
        options = [[*adds, {"op": "drop_shapes", "names": drops}], adds] if drops else [adds]
        if kind == "door" and params.get("open"):
            options.append(build(kind, name, box, {**params, "open": 0.0}))
        decided = False
        for edits in options:
            edits = [{**edit, "why": f"model: {kind} from frame {element['frame']} box {element['box']}"} for edit in edits]
            trial = v5.edit_scene(copy.deepcopy(primitives), edits)
            got, _ = score(geo, trial, floor)
            if better(got, current) and within(got, first):
                primitives, current = trial, got
                kept_edits += edits
                placed_boxes.append((kind, box))
                entry["decision"] = "kept" + (f", replacing {drops}" if any(e["op"] == "drop_shapes" for e in edits) else "")
                decided = True
                break
            entry.setdefault("rejected", []).append({k: got[k] for k in ("depth", "edges", "layout", "objects")})
        if not decided:
            entry["decision"] = "left out: made the scores worse"
        entry["scores"] = {k: current[k] for k in ("depth", "edges", "layout", "objects")}
    return primitives, current, first, kept_edits, log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir", type=Path, help="the run to model on (its shapes, geometry.npz)")
    parser.add_argument("video", type=Path)
    parser.add_argument("elements", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import solve as v5

    shot_dir = args.video_dir / "shot01"
    payload = json.loads((shot_dir / "scene.json").read_text())
    geo = dict(np.load(shot_dir / "geometry.npz"))
    floor = payload.get("floor") or {"z": payload.get("floor_z", 0.0)}
    video_w = int(cv2.VideoCapture(str(args.video)).get(cv2.CAP_PROP_FRAME_WIDTH))
    elements = json.loads(args.elements.read_text())["elements"]
    video_h = int(cv2.VideoCapture(str(args.video)).get(cv2.CAP_PROP_FRAME_HEIGHT))
    primitives, current, first, kept_edits, log = apply_elements(payload["primitives"], elements, geo, payload, floor, video_w, video_h)
    start = {k: first[k] for k in ("depth", "edges", "layout", "objects")}
    import cleanup

    before = current

    def ok(new, now):
        return (new["depth"]["f"] >= before["depth"]["f"] - 0.005 and new["depth"]["front"] <= before["depth"]["front"] + 0.001
                and new["layout"]["mean"] >= now["layout"]["mean"] and new["objects"]["recall"] >= before["objects"]["recall"] - 0.01)

    primitives, current, pruned = cleanup.prune(primitives, geo, floor, current, ok)
    if pruned:
        kept_edits.append({"op": "drop_shapes", "names": pruned, "why": "prune: coarse shapes the scene reads as well without"})
    args.out.write_text(json.dumps({"edits": kept_edits}, indent=1, ensure_ascii=False))
    end = {k: current[k] for k in ("depth", "edges", "layout", "objects")}
    args.out.with_suffix(".log.json").write_text(json.dumps({"start": start, "end": end, "elements": log}, indent=1, ensure_ascii=False, default=float))
    kept = sum(1 for entry in log if entry.get("decision", "").startswith("kept"))
    print(f"elements kept {kept}/{len(log)}, pruned {len(pruned)}; depth F {start['depth']['f']} -> {end['depth']['f']}, front {start['depth']['front']} -> "
          f"{end['depth']['front']}, edges F {start['edges']['f']} -> {end['edges']['f']}, layout {start['layout']['mean']} -> "
          f"{end['layout']['mean']}, object recall {start['objects']['recall']} -> {end['objects']['recall']}")
    for entry in log:
        print(f"  {entry['name']}: {entry.get('decision')}")


if __name__ == "__main__":
    main()

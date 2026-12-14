#!/usr/bin/env python3
"""Target video in, white model out (v5): v4 plus edits an agent (or a user) makes to its results.

v5 does not change v4's code. It runs v4 from v4's cache (DA3, SAM 3 tracks,
SAM 3D Body bodies, Pi3 reference: no model is re-run except Mask2Former) and
applies a list of edits at the points where v4 makes the decisions that go
wrong (see AGENT_CARD.md for the failure table):

  track edits (before the fit)   drop_track, cut_frames, merge_tracks
  world edits (in the fit)       gravity, separate, floor, depth_factor
  scene edits (after the scene)  drop_shapes, drop_region, merge_shapes, set_shape, add_box, add_shape

Each run also writes shotNN/geometry.npz: per keyframe the static scene's
world points (metres, the white model's frame) and Mask2Former labels, so
locate.py can turn a box drawn on a frame into a 3D box.

Edits are a JSON file: {"edits": [{"op": ..., ..., "why": "..."}, ...]}. They
apply in order; every edit says why. The run writes edits_applied.json next
to report.json with what each edit touched (or why it could not apply).

    run.sh video.mp4 --cache DIR --edits edits.json --output DIR [--no-render | --preview]

v5 also keeps every person in the scene through the gaps in their track
(edit "persist" off for v4's 1 s bridge).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
V4 = _HERE.parents[1] / "core"
sys.path.insert(0, str(V4))

import scene  # noqa: E402
import whitemodel as v4  # noqa: E402

v2 = v4.v2
TRACK_OPS = {"drop_track", "cut_frames", "merge_tracks"}
WORLD_OPS = {"gravity", "separate", "floor", "depth_factor", "persist", "vehicles"}
SCENE_OPS = {"drop_shapes", "drop_region", "merge_shapes", "set_shape", "add_box", "add_shape", "add_template", "rebuild_wall",
             "merge_boxes", "set_primitives"}
# Method version of pipeline + agent (pplagent_vN); kept in every report.json. Frozen versions live in
# versions/pplagent_vN/ (runnable copies) and are described in versions/README.md.
VERSION = os.environ.get("WHITEMODEL_VERSION", "pplagent_v5")  # fuse runs set it
APPLIED: list[dict] = []
GEOMETRY: list[dict] = []  # one per fitted shot, in order
SHOT: dict = {}  # the shot being fitted: frames, fps, name, vehicles
KEY_CALLS: list[list[int]] = []


def note(edit: dict, result: str) -> None:
    APPLIED.append({**edit, "result": result})
    print(f"  edit {edit['op']}: {result}", flush=True)


# ---------------------------------------------------------------- track edits


def take(track: dict, keep: np.ndarray) -> None:
    """Keep only the frames where `keep` is true (per-frame arrays and per-frame dicts alike)."""
    frames = track["frames"]
    kept = {int(frame) for frame in frames[keep]}
    for key in ("frames", "keypoints", "boxes", "scores"):
        track[key] = track[key][keep]
    for key in ("eval", "surface", "key_masks"):
        track[key] = {frame: value for frame, value in track[key].items() if frame in kept}


def edit_tracks(tracks: dict, edits: list[dict]) -> dict:
    tracks = copy.deepcopy(tracks)
    for edit in edits:
        op = edit["op"]
        if op == "drop_track":
            tid = int(edit["track"])
            note(edit, f"dropped track {tid} ({len(tracks.pop(tid)['frames'])} frames)" if tid in tracks else f"no track {tid}")
        elif op == "cut_frames":
            tid, start, end = int(edit["track"]), int(edit["start"]), int(edit["end"])
            if tid not in tracks:
                note(edit, f"no track {tid}")
                continue
            track = tracks[tid]
            keep = (track["frames"] < start) | (track["frames"] > end)
            note(edit, f"track {tid}: cut {int((~keep).sum())} frames in [{start}, {end}]")
            take(track, keep)
            if len(track["frames"]) == 0:
                tracks.pop(tid)
        elif op == "merge_tracks":
            into, other = int(edit["into"]), int(edit["from"])
            if into not in tracks or other not in tracks:
                note(edit, f"missing track {into if into not in tracks else other}")
                continue
            a, b = tracks[into], tracks.pop(other)
            # Frames both tracks have stay with `into`.
            extra = ~np.isin(b["frames"], a["frames"])
            take(b, extra)
            order = np.argsort(np.concatenate([a["frames"], b["frames"]]))
            for key in ("frames", "keypoints", "boxes", "scores"):
                a[key] = np.concatenate([a[key], b[key]])[order]
            for key in ("eval", "surface", "key_masks"):
                a[key].update(b[key])
            note(edit, f"track {other} into {into}: +{int(extra.sum())} frames")
    return tracks


# ---------------------------------------------------------------- world edits


def install(edits: list[dict]) -> None:
    """Patch v4 where the edits act. fit_shot looks these up at call time."""
    track_edits = [edit for edit in edits if edit["op"] in TRACK_OPS]
    world = {edit["op"]: edit for edit in edits if edit["op"] in {"gravity", "separate", "floor"}}
    factors = {int(edit["track"]): edit for edit in edits if edit["op"] == "depth_factor"}
    scene_edits = [edit for edit in edits if edit["op"] in SCENE_OPS]
    unknown = [edit for edit in edits if edit["op"] not in TRACK_OPS | WORLD_OPS | SCENE_OPS]
    for edit in unknown:
        note(edit, "unknown op, ignored")

    # pplagent_v2 shapes: Blender builds wedges, ellipsoids and template assemblies (build_blockout.py);
    # v4's caster and scene_eval see them through box stand-ins (shapes.as_boxes).
    import shapes

    v4.BUILD = _HERE / "render_blockout.py"
    oriented = scene.oriented_boxes
    parts_of = scene.shape_parts

    def oriented_boxes(primitive):
        stand_in = shapes.as_boxes(primitive)
        return stand_in if stand_in else oriented(primitive)

    def shape_parts(primitive):
        stand_in = shapes.as_boxes(primitive)
        if not stand_in:
            return parts_of(primitive)
        boxes = []
        for center, half, yaw in stand_in:
            c, s_ = abs(math.cos(yaw)), abs(math.sin(yaw))
            extent = np.array([c * half[0] + s_ * half[1], s_ * half[0] + c * half[1], half[2]])
            boxes.append((center - extent, center + extent))
        return boxes, []

    scene.oriented_boxes = oriented_boxes
    scene.shape_parts = shape_parts
    read_cache = v4.observe_cache

    def observe_cache(name, observed=None):
        result = read_cache(name, observed)
        if observed is None and result is not None and not name.endswith("_ref") and track_edits:
            result = dict(result)
            result["tracks"] = edit_tracks(result["tracks"], track_edits)
        return result

    v4.observe_cache = observe_cache

    # v5 keeps a person in the scene through every gap in their track (hidden behind someone,
    # or briefly lost by SAM 3), interpolated, so dolls do not blink out; v4 bridged 1 s.
    persist = next((edit for edit in edits if edit["op"] == "persist"), None)
    if persist is None or persist.get("on", True):
        v4.BRIDGE_SECONDS = 1e6
    else:
        note(persist, "people hidden in gaps longer than 1 s (v4 behaviour)")
    if "separate" in world:
        os.environ["V4_SEPARATE"] = "1" if world["separate"].get("on", True) else "0"
        note(world["separate"], f"V4_SEPARATE={os.environ['V4_SEPARATE']}")
    if "floor" in world:
        os.environ["V4_FLOOR"] = world["floor"].get("mode", "fit")
        note(world["floor"], f"V4_FLOOR={os.environ['V4_FLOOR']}")
    if "gravity" in world:
        source = world["gravity"]["source"]
        if source in ("camera", "surfaces"):
            # Without bodies, v4 falls back to the cameras' up, then to the surfaces when a floor backs them.
            body_up = v4.body_up
            v4.body_up = lambda *args, **kwargs: (None, body_up(*args, **kwargs)[1])
        if source == "camera":
            v2.estimate_up = lambda depth, masks, Ks, c2w: _camera_up(c2w)
        note(world["gravity"], f"gravity from {source} (v4 decides between the rest as before)")

    if factors:
        depths = v4.person_depths

        def person_depths(tracks, *args, **kwargs):
            solved = depths(tracks, *args, **kwargs)
            for tid, edit in factors.items():
                if tid in solved or tid in tracks:
                    note(edit, f"track {tid}: depth factor {solved.get(tid, 1.0):.3f} -> {float(edit['factor']):.3f}")
                    solved[tid] = float(edit["factor"])
                else:
                    note(edit, f"no track {tid}")
            return solved

        v4.person_depths = person_depths

    # Mask2Former segments of the keyframes do not depend on any edit: cache them with v4's cache
    # (they were 28 of a refit's 40 s, mostly loading the model).
    import scene_objects

    segment = scene_objects.segment_views

    def segment_views(images, size):
        import hashlib
        import pickle

        key = hashlib.sha1(b"".join(np.ascontiguousarray(image[::16, ::16]).tobytes() for image in images)
                           + repr(size).encode()).hexdigest()[:16]
        path = Path(os.environ["V4_CACHE"]) / f"segments_{key}.pkl"
        if path.exists():
            result = pickle.loads(path.read_bytes())
        else:
            result = segment(images, size)
            path.write_bytes(pickle.dumps(result))
        found = find_vehicles(size)
        if found:
            import vehicles as vmod

            result = vmod.mover_segments(result, found["tracks"], found["motion"], found["keys"], size)
        return result

    use_vehicles = next((edit.get("on", True) for edit in edits if edit["op"] == "vehicles"), True)

    def find_vehicles(size):
        """Vehicle tracks of the shot being fitted (SAM 3, cached) and which of them move (DA3, cached)."""
        import pickle

        if not use_vehicles or "frames" not in SHOT:
            return None
        if "vehicles" in SHOT:
            return SHOT["vehicles"]
        import vehicles

        frames, name = SHOT["frames"], SHOT["name"]
        keys = v2.keyframe_indices(len(frames))
        path = Path(os.environ["V4_CACHE"]) / f"{name}_vehicles.pkl"
        if path.exists():
            tracks = pickle.loads(path.read_bytes())
        else:
            tracks = vehicles.track(frames, keys, size)
            path.write_bytes(pickle.dumps(tracks))
        observed = read_cache(name)
        motion = vehicles.moving(tracks, observed["depth"], observed["conf"], observed["Ks"], observed["c2w"], keys) if observed else {}
        # What each track is (RT-DETR, cached next to the tracks): only cars are built (vehicles.CARS).
        label_path = Path(os.environ["V4_CACHE"]) / f"{name}_vehicle_labels.json"
        if label_path.exists():
            labels = {int(tid): label for tid, label in json.loads(label_path.read_text()).items()}
        else:
            labels = vehicles.classify(frames, tracks) if tracks else {}
            label_path.write_text(json.dumps({str(tid): label for tid, label in labels.items()}))
        SHOT["vehicles"] = {"tracks": tracks, "motion": motion, "keys": keys, "labels": labels}
        print(f"  vehicles: {len(tracks)} tracks, moving {[t for t, m in motion.items() if m['moving']]}", flush=True)
        return SHOT["vehicles"]

    fit = v4.fit_shot

    def fit_shot(frames, fps, name):
        SHOT.clear()
        SHOT.update({"frames": frames, "fps": fps, "name": name})
        payload, person_tracks, stats, eval_masks = fit(frames, fps, name)
        payload["objects"] += SHOT.get("vehicle_objects", [])
        stats["vehicles"] = {"moving": len(SHOT.get("vehicle_objects", [])), "parked": SHOT.get("parked", 0)}
        SHOT.clear()
        return payload, person_tracks, stats, eval_masks

    v4.fit_shot = fit_shot

    scene_objects.segment_views = segment_views
    keyframes = v2.keyframe_indices

    def keyframe_indices(count):
        keys = keyframes(count)
        KEY_CALLS.append(keys)
        return keys

    v2.keyframe_indices = keyframe_indices
    build = scene.build_scene

    def build_scene(images, depth, conf, masks, people_masks, Ks, cams, segments, *args, **kwargs):
        primitives, categories, check = build(images, depth, conf, masks, people_masks, Ks, cams, segments, *args, **kwargs)
        keys = next(keys for keys in reversed(KEY_CALLS) if len(keys) == len(images))
        GEOMETRY.append(geometry(images, depth, masks, people_masks, Ks, cams, segments, keys))
        if SHOT.get("vehicles"):
            primitives = place_vehicles(primitives, GEOMETRY[-1], check)
        return (edit_scene(primitives, scene_edits) if scene_edits else primitives), categories, check

    def place_vehicles(primitives, geo, check):
        """Moving vehicles become animated objects; parked ones a car in place of the coarse boxes they made."""
        import shapes
        import vehicles as vmod

        plane = check.get("floor") or {"z": check.get("floor_z", 0.0), "slope": [0.0, 0.0], "pivot": [0.0, 0.0]}
        sx, sy = plane.get("slope", [0.0, 0.0])
        px, py = plane.get("pivot", [0.0, 0.0])

        def floor_z(x, y):
            return float(plane.get("z", 0.0) + sx * (x - px) + sy * (y - py))

        found = SHOT["vehicles"]
        moving_objects, parked = vmod.objects(found["tracks"], found["motion"], geo, SHOT["fps"], floor_z,
                                              found.get("labels"))
        SHOT["vehicle_objects"] = moving_objects
        SHOT["parked"] = len(parked)
        for car in parked:
            half = np.array(car["size"]) / 2 + 0.2
            inside = [item["name"] for item in primitives
                      if not ("wall" in item["name"] or item.get("category") in ("wall", "building", "floor", "platform"))
                      and np.all(np.abs(shapes._local(np.array(item["center"])[None], car["center"], car["yaw"])[0]) <= half)]
            primitives = [item for item in primitives if item["name"] not in inside]
            primitives += shapes.template("car", car["name"], car)
        return primitives

    scene.build_scene = build_scene


def geometry(images, depth, masks, people_masks, Ks, cams, segments, keys) -> dict:
    """World points and labels per keyframe at half DA3 resolution (what locate.py reads)."""
    views, proc_h, proc_w = depth.shape
    vs, us = np.mgrid[0:proc_h:2, 0:proc_w:2].astype(np.float64)
    points = np.zeros((views, *us.shape, 3), dtype=np.float16)
    labels = np.zeros((views, *us.shape), dtype=np.int16)
    names: list[str] = []
    for view in range(views):
        cam = v2.unproject(depth[view][::2, ::2], Ks[view], us, vs)
        points[view] = v4.to_world(cam.reshape(-1, 3), cams[view]).reshape(*us.shape, 3)
        segmentation, info = segments[view]
        small = segmentation[::2, ::2]
        for entry in info:
            if entry["label"] not in names:
                names.append(entry["label"])
            labels[view][small == entry["id"]] = names.index(entry["label"]) + 1
    # static: the pixels v4 trusts for the scene fit (no low confidence, no depth edges); people: SAM 3 people.
    return {"keys": np.asarray(keys), "points": points, "static": masks[:, ::2, ::2], "people": people_masks[:, ::2, ::2], "labels": labels,
            "cams": cams[:, :3, 3].astype(np.float32),
            "label_names": np.array(["?"] + names), "source_size": np.array(images[0].shape[:2]),
            "proc_size": np.array([proc_h, proc_w])}


def _camera_up(c2w: np.ndarray) -> np.ndarray:
    up = -c2w[:, :3, 1].mean(axis=0)
    return up / np.linalg.norm(up)


# ---------------------------------------------------------------- scene edits


def edit_scene(primitives: list[dict], edits: list[dict]) -> list[dict]:
    """Shape names come from the previous run with the same track and world edits (shapes.json in inspect)."""
    by_name = {item["name"]: item for item in primitives}
    for edit in edits:
        op = edit["op"]
        if op == "drop_shapes":
            gone = [name for name in edit["names"] if by_name.pop(name, None) is not None]
            missing = sorted(set(edit["names"]) - set(gone))
            note(edit, f"dropped {len(gone)}" + (f", not found {missing}" if missing else ""))
        elif op == "set_shape":
            item = by_name.get(edit["name"])
            if item is None:
                note(edit, f"no shape {edit['name']}")
                continue
            if item["kind"] == "group":
                note(edit, f"{edit['name']} is a group of parts; drop it and add a box instead")
                continue
            for key in ("center", "size", "yaw"):
                if key in edit:
                    item[key] = [float(v) for v in edit[key]] if key != "yaw" else float(edit[key])
            note(edit, f"{edit['name']}: {', '.join(k for k in ('center', 'size', 'yaw') if k in edit)} set")
        elif op == "drop_region":
            low, high = np.array(edit["min"], float), np.array(edit["max"], float)
            keep = set(edit.get("keep", []))
            gone = [name for name, item in by_name.items() if name not in keep and np.all((low <= item["center"]) & (item["center"] <= high))]
            for name in gone:
                by_name.pop(name)
            note(edit, f"dropped {len(gone)} shapes with centre in the region")
        elif op == "merge_shapes":
            if "region" in edit:
                # Shape names change when track / world edits change the fit; a region does not.
                low, high = np.array(edit["region"][0], float), np.array(edit["region"][1], float)
                prefix = edit.get("only", "")
                names = [name for name, item in by_name.items() if name.startswith(prefix) and np.all((low <= item["center"]) & (item["center"] <= high))]
            else:
                names = edit["names"]
            items = [by_name[name] for name in names if name in by_name and by_name[name]["kind"] == "box"]
            if len(items) < 2:
                note(edit, f"needs 2+ boxes, found {len(items)}")
                continue
            yaw = float(items[0].get("yaw", 0.0))
            turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            low, high = np.full(3, np.inf), np.full(3, -np.inf)
            for item in items:
                # Corners of each box in the first box's frame (pieces of one wall share its yaw).
                half = np.array(item["size"]) / 2
                own = float(item.get("yaw", 0.0))
                own_turn = np.array([[np.cos(own), -np.sin(own)], [np.sin(own), np.cos(own)]])
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        xy = np.array(item["center"][:2]) + own_turn @ (half[:2] * [sx, sy])
                        local = turn.T @ xy
                        for sz in (-1, 1):
                            point = np.array([*local, item["center"][2] + sz * half[2]])
                            low, high = np.minimum(low, point), np.maximum(high, point)
            # Absorb every other box of the same kind in the same plane that overlaps the merged one,
            # until none is left: a piece left behind overlaps it exactly and flickers (z-fighting).
            thin = int(np.argmin(high[:2] - low[:2]))
            prefix = edit.get("only", items[0]["name"].split("_")[0])
            taken = {item["name"] for item in items}
            grew = True
            while grew:
                grew = False
                for name, other in by_name.items():
                    if name in taken or other["kind"] != "box" or not name.startswith(prefix) or \
                            abs(float(other.get("yaw", 0.0)) - yaw) > 0.02:
                        continue
                    local_center = np.array([*(turn.T @ np.array(other["center"][:2])), other["center"][2]])
                    half = np.array(other["size"]) / 2
                    if abs(local_center[thin] - (low[thin] + high[thin]) / 2) > 0.1:
                        continue
                    if np.all(local_center - half <= high + 0.05) and np.all(local_center + half >= low - 0.05):
                        low, high = np.minimum(low, local_center - half), np.maximum(high, local_center + half)
                        items.append(other)
                        taken.add(name)
                        grew = True
            # Through the thickness: the pieces' area-weighted middle plane and their median thickness, not
            # the union (pieces in near-parallel planes would otherwise thicken the wall toward the camera).
            locals_ = [np.array([*(turn.T @ np.array(item["center"][:2])), item["center"][2]]) for item in items]
            areas = np.array([np.prod(np.delete(np.array(item["size"]), thin)) for item in items])
            middle = float(np.average([c[thin] for c in locals_], weights=areas))
            depth = float(np.median([item["size"][thin] for item in items]))
            low[thin], high[thin] = middle - depth / 2, middle + depth / 2
            center_local = (low + high) / 2
            center = [*(turn @ center_local[:2]), center_local[2]]
            for item in items:
                by_name.pop(item["name"])
            name = edit.get("name") or items[0]["name"]
            merged = {**items[0], "name": name, "center": [float(v) for v in center], "size": [float(v) for v in high - low],
                      "fit": "agent_merge"}
            if "label" in edit:
                merged["label"] = edit["label"]
            by_name[name] = merged
            note(edit, f"merged {len(items)} boxes into {name} size {[round(float(v), 2) for v in high - low]}")
        elif op == "set_primitives":
            # The whole static scene as built elsewhere (fuse's scene construction), replayed as is.
            by_name = {item["name"]: item for item in edit["primitives"]}
            note(edit, f"scene set to {len(by_name)} shapes")
        elif op == "rebuild_wall":
            # A wall's pieces → the rectangles cleanup.rebuild_wall measured (solid cells; openings stay open).
            gone = [name for name in edit["names"] if by_name.pop(name, None) is not None]
            for box in edit["boxes"]:
                by_name[box["name"]] = box
            note(edit, f"rebuilt {len(gone)} pieces as {len(edit['boxes'])} boxes")
        elif op == "merge_boxes":
            items = [by_name.pop(name) for name in edit["names"] if name in by_name]
            if len(items) < 2:
                note(edit, f"needs 2+ boxes, found {len(items)}")
                for item in items:
                    by_name[item["name"]] = item
                continue
            low = np.min([np.subtract(i["center"], np.divide(i["size"], 2)) for i in items], axis=0)
            high = np.max([np.add(i["center"], np.divide(i["size"], 2)) for i in items], axis=0)
            name = edit.get("name") or items[0]["name"]
            by_name[name] = {**items[0], "name": name, "center": [float(v) for v in (low + high) / 2],
                             "size": [float(v) for v in high - low], "fit": "merged"}
            note(edit, f"merged {len(items)} boxes into {name}")
        elif op == "add_template":
            import shapes

            name = edit.get("name") or f"{edit['type']}_{len(by_name):02d}"
            parts = shapes.template(edit["type"], name, edit["box"], edit.get("params"))
            cut = []
            if edit["type"] in ("door", "window"):
                kept, cut = shapes.cut_opening(list(by_name.values()), edit["box"])
                by_name = {item["name"]: item for item in kept}
            for part in parts:
                by_name[part["name"]] = part
            note(edit, f"added {edit['type']} {name} ({len(parts)} parts)" + (f", opening cut in {cut}" if cut else ""))
        elif op == "add_shape":
            kind = edit.get("kind", "box")
            name = edit.get("name") or f"agent_{kind}_{len(by_name):02d}"
            shape = {"kind": kind, "category": edit.get("category", edit.get("label", "misc")), "label": edit.get("label", kind),
                     "fit": "agent", "center": [float(v) for v in edit["center"]], "name": name}
            if kind in ("box", "wedge", "ellipsoid"):
                shape["size"] = [float(v) for v in edit["size"]]
            elif kind == "cylinder":
                shape["radius"], shape["height"] = float(edit["radius"]), float(edit["height"])
            elif kind == "group":
                shape["parts"] = [{"name": part.get("name", f"part_{i}"), "center": [float(v) for v in part["center"]],
                                   "size": [float(v) for v in part["size"]]} for i, part in enumerate(edit["parts"])]
                low = np.min([np.subtract(p["center"], np.divide(p["size"], 2)) for p in shape["parts"]], axis=0) + shape["center"]
                high = np.max([np.add(p["center"], np.divide(p["size"], 2)) for p in shape["parts"]], axis=0) + shape["center"]
                shape["bounds"] = [[float(v) for v in (low + high) / 2], [float(v) for v in high - low]]
            else:
                note(edit, f"unknown kind {kind}")
                continue
            if "yaw" in edit and kind != "group":
                shape["yaw"] = float(edit["yaw"])
            by_name[name] = shape
            note(edit, f"added {kind} {name}")
        elif op == "add_box":
            name = edit.get("name") or f"agent_box_{len(by_name):02d}"
            by_name[name] = {"kind": "box", "category": edit.get("category", "box"), "label": edit.get("label", "box"),
                             "fit": "agent", "center": [float(v) for v in edit["center"]],
                             "size": [float(v) for v in edit["size"]], "name": name,
                             **({"yaw": float(edit["yaw"])} if "yaw" in edit else {})}
            note(edit, f"added {name}")
    return list(by_name.values())


# ---------------------------------------------------------------- run


def main() -> None:
    parser = argparse.ArgumentParser(description="v4 from its cache, with edits.")
    parser.add_argument("video")
    parser.add_argument("--cache", required=True, help="v4 cache (V4_CACHE) of a previous run of this video")
    parser.add_argument("--edits", help="edits.json; none = plain v4 from the cache")
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--preview", action="store_true", help="render at 640 px wide (checking only; about 4x faster)")
    args = parser.parse_args()
    if args.preview:
        render = v4.render_shot

        def render_shot(payload, source, out_dir):
            scale = 640 / payload["width"]
            small = {**payload, "width": 640, "height": int(round(payload["height"] * scale / 2)) * 2, "preview": True}
            return render(small, source, out_dir)

        v4.render_shot = render_shot
    edits = json.loads(Path(args.edits).read_text())["edits"] if args.edits else []
    os.environ["V4_CACHE"] = str(Path(args.cache).resolve())
    install(edits)
    output = Path(args.output).resolve()
    sys.argv = [sys.argv[0], args.video, "--output", str(output)] + (["--no-render"] if args.no_render else [])
    v4.main()
    video_dir = output / Path(args.video).stem
    for number, geo in enumerate(GEOMETRY, start=1):
        shot_dir = video_dir / f"shot{number:02d}"
        shot_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(shot_dir / "geometry.npz", **geo)
    report_path = video_dir / "report.json"
    report = json.loads(report_path.read_text())
    report["pipeline"] = VERSION
    report_path.write_text(json.dumps(report, indent=2))
    (video_dir / "edits_applied.json").write_text(json.dumps({"edits": APPLIED}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

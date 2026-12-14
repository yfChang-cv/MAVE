#!/usr/bin/env python3
"""What an agent looks at after a run: numbers, pictures, and the ids its edits refer to.

    python scene_inspect.py <video_dir> <video.mp4> [--frames 8]

Writes <video_dir>/inspect/:
- summary.md   scores (people IoU / hit / free per person, scene F / front /
               hidden), world decisions (gravity source, tilt, floor, scale),
               and one row per person: track id, frames, depth factor, jumps;
- shapes.json  every scene shape: name, kind, label, centre, size, yaw;
- people.jpg   source frames with each person's SAM 3 mask and "person_N / track T";
- compare.jpg  source | white model at the same frames;
- topdown.png  the scene from above: shapes, people's paths, the camera path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

NECK = 19  # doll keypoint slot (people.DOLL_KEYPOINTS)
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (170, 110, 40)]


def read_frames(video: Path, picks: list[int]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    out, index = {}, 0
    wanted = set(picks)
    while capture.grab():
        if index in wanted:
            out[index] = capture.retrieve()[1]
        index += 1
    return out


def masks_of(shot_dir: Path, shape: tuple[int, int]) -> dict[str, dict[int, np.ndarray]]:
    data = np.load(shot_dir / "masks.npz")
    out: dict[str, dict[int, np.ndarray]] = {}
    for key in data.files:
        name, frame = key.rsplit("/", 1)
        out.setdefault(name, {})[int(frame)] = np.unpackbits(data[key])[: shape[0] * shape[1]].reshape(shape).astype(bool)
    return out


def tile(images: list[np.ndarray], columns: int) -> np.ndarray:
    rows = [np.hstack(images[i:i + columns] + [np.zeros_like(images[0])] * (columns - len(images[i:i + columns])))
            for i in range(0, len(images), columns)]
    return np.vstack(rows)


def label(image: np.ndarray, text: str, at: tuple[int, int], color=(255, 255, 255), scale: float = 0.6) -> None:
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def people_rows(payload: dict, stats: dict, scores: dict) -> list[str]:
    rows = ["| person | track | frames seen | first-last | IoU | hit | free | depth factor | DA3 ratio | frames replaced | max jump (m/frame) | median xy |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for entry in [item for item in payload["objects"] if item.get("kind") == "person"]:
        name = entry["name"]
        necks = np.array([sample[3][NECK] for sample in entry["samples"]])
        frames = np.array([sample[0] for sample in entry["samples"]])
        steps = np.linalg.norm(np.diff(necks, axis=0), axis=1) / np.maximum(np.diff(frames), 1) if len(necks) > 1 else np.zeros(1)
        score = scores.get(name, {})
        rows.append(f"| {name} | {entry['track']} | {score.get('frames', '-')} | {frames.min()}-{frames.max()} | "
                    f"{score.get('iou', '-')} | {score.get('hit', '-')} | {score.get('free', '-')} | "
                    f"{stats['person_depth_factor'].get(name)} | {stats['person_da3_ratio'].get(name)} | "
                    f"{stats['person_frames_replaced'].get(name)} | {steps.max():.2f} | "
                    f"{np.median(necks[:, 0]):.2f}, {np.median(necks[:, 1]):.2f} |")
    return rows


def broken_walls(walls: list[dict], least: int = 4) -> list[tuple[list[dict], list[tuple[float, float]]]]:
    """Wall boxes that lie in one plane (same yaw, same thin axis, within 0.1 m), grouped; v4 tiles a wall
    and cuts openings where it sees through it, which on glass or glossy walls leaves a patchwork.

    Returns (pieces, gaps along the wall wider than 0.6 m) per plane with at least `least` pieces.
    """
    planes: dict = {}
    for item in walls:
        if item["kind"] != "box":
            continue
        yaw = round(float(item.get("yaw", 0.0)), 2)
        turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        local = turn @ np.array(item["center"][:2])
        thin = int(np.argmin(item["size"][:2]))
        key = (yaw, thin)
        planes.setdefault(key, []).append((float(local[thin]), float(local[1 - thin]), float(item["size"][1 - thin]), item))
    out = []
    for pieces in planes.values():
        pieces.sort(key=lambda piece: piece[0])
        groups, current = [], [pieces[0]]
        for piece in pieces[1:]:
            if piece[0] - current[-1][0] <= 0.1:
                current.append(piece)
            else:
                groups.append(current)
                current = [piece]
        groups.append(current)
        for group in groups:
            if len(group) < least:
                continue
            ordered = sorted(group, key=lambda piece: piece[1] - piece[2] / 2)
            # Split into solid runs at gaps wider than 0.6 m (doors, corridors stay open).
            runs, reach = [[ordered[0]]], ordered[0][1] + ordered[0][2] / 2
            gaps = []
            for piece in ordered[1:]:
                start = piece[1] - piece[2] / 2
                if start - reach > 0.6:
                    gaps.append((reach, start))
                    runs.append([])
                runs[-1].append(piece)
                reach = max(reach, piece[1] + piece[2] / 2)
            for run in runs:
                if len(run) >= 2:
                    out.append(([piece[3] for piece in run], gaps))
    return out


def overlapping(primitives: list[dict]) -> list[tuple[str, str]]:
    """Thin plates (walls, panels: thinnest side <= 0.2 m) lying in the same plane and overlapping over
    more than 0.05 m^2: their faces coincide and Blender draws the overlap as a dark flickering patch."""
    plates = [item for item in primitives if item["kind"] == "box" and min(item["size"]) <= 0.2]
    pairs = []
    for i, a in enumerate(plates):
        for b in plates[i + 1:]:
            if abs(float(a.get("yaw", 0.0)) - float(b.get("yaw", 0.0))) > 0.02:
                continue
            thin = int(np.argmin(a["size"]))
            if int(np.argmin(b["size"])) != thin:
                continue
            yaw = float(a.get("yaw", 0.0))
            turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
            d = np.subtract(b["center"], a["center"])
            d = np.array([*(turn @ d[:2]), d[2]])
            if abs(d[thin]) > 0.03:
                continue
            ha, hb = np.array(a["size"]) / 2, np.array(b["size"]) / 2
            overlap = np.minimum(d + hb, ha) - np.maximum(d - hb, -ha)
            others = [k for k in range(3) if k != thin]
            if np.all(overlap[others] > 0) and overlap[others[0]] * overlap[others[1]] > 0.05:
                pairs.append((a["name"], b["name"]))
    return pairs


def see_through(geo: dict, pieces: list[dict], low: np.ndarray, high: np.ndarray) -> float:
    """Share of the rays meeting the slab around `pieces` (one plane, axis-aligned in its own yaw) that
    end more than 0.3 m behind it: what a merged slab would wrongly close."""
    yaw = float(pieces[0].get("yaw", 0.0))
    turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    def local(points):
        return np.concatenate([points[..., :2] @ turn.T, points[..., 2:]], axis=-1)
    corners = [local(np.array([[*item["center"]]]))[0] for item in pieces]
    lo = np.min([c - np.array(sorted_size(item, turn)) / 2 for c, item in zip(corners, pieces)], axis=0)
    hi = np.max([c + np.array(sorted_size(item, turn)) / 2 for c, item in zip(corners, pieces)], axis=0)
    thin = int(np.argmin(hi - lo))
    plane = (lo[thin] + hi[thin]) / 2
    others = [k for k in range(3) if k != thin]
    behind = met = 0
    for view in range(0, len(geo["keys"]), 2):
        keep = ~geo["people"][view]
        points = local(geo["points"][view][keep][::4].astype(np.float64))
        origin = local(geo["cams"][view].astype(np.float64)[None])[0]
        side_o = origin[thin] - plane
        side_p = points[:, thin] - plane
        with np.errstate(divide="ignore", invalid="ignore"):
            t = side_o / (side_o - side_p)
        cross = points * t[:, None] + origin * (1 - t[:, None])
        inside = np.all((cross[:, others] >= lo[others]) & (cross[:, others] <= hi[others]), axis=1) & (t > 0)
        on = inside & (np.abs(side_p) <= 0.3)
        beyond = inside & (np.sign(side_p) != np.sign(side_o)) & (np.abs(side_p) > 0.3)
        met += int((on | beyond).sum())
        behind += int(beyond.sum())
    return behind / met if met else 0.0


def sorted_size(item: dict, turn: np.ndarray) -> list[float]:
    """The piece's size in the plane's frame (pieces share the plane's yaw, so it is the size itself)."""
    return list(item["size"])


def triage(payload: dict, stats: dict, scores: dict, scene: dict, count: int, geo: dict | None = None) -> tuple[list[str], list[dict]]:
    """Suspects from the known-failure table (AGENT_CARD.md §4), each with the edit that would fix it.

    The rules only propose; the agent confirms each against people.jpg / compare.jpg.
    """
    flags, edits = [], []
    walls = [item for item in payload["primitives"] if "wall" in item["name"] or item.get("category") in ("wall", "building")]
    necks_of = {}
    for entry in [item for item in payload["objects"] if item.get("kind") == "person"]:
        name, tid = entry["name"], entry["track"]
        frames = np.array([sample[0] for sample in entry["samples"]])
        necks = np.array([sample[3][NECK] for sample in entry["samples"]])
        necks_of[name] = dict(zip(frames.tolist(), necks))
        score = scores.get(name, {})
        factor = stats["person_depth_factor"].get(name, 1.0)
        ratio = (stats["person_da3_ratio"].get(name) or [1.0])[0]
        steps = np.linalg.norm(np.diff(necks, axis=0), axis=1) / np.maximum(np.diff(frames), 1) if len(necks) > 1 else np.zeros(1)
        reasons = []
        if score.get("iou", 1.0) < 0.2:
            reasons.append(f"IoU {score.get('iou')}")
        # The depth factor is now a function of the DA3 ratio alone (whitemodel.person_depths): counting both
        # would count one disagreement twice, so only the ratio is a reason.
        del factor
        if ratio == ratio and not 0.5 <= ratio <= 2.0:
            reasons.append(f"DA3 ratio {ratio}")
        jumps = np.flatnonzero(steps > 0.5)
        if len(jumps):
            reasons.append(f"{len(jumps)} jumps > 0.5 m/frame (max {steps.max():.2f})")
        inside = 0
        for wall in walls:
            half = np.array(wall["size"][:2]) / 2
            yaw = float(wall.get("yaw", 0.0))
            turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
            local = (necks[:, :2] - wall["center"][:2]) @ turn.T
            inside = max(inside, int(np.all(np.abs(local) <= half + 0.05, axis=1).sum()))
        if inside > 0.3 * len(necks):
            reasons.append(f"inside wall for {inside} frames (reflection?)")
        if not reasons:
            continue
        broken = len(reasons) >= 2 or score.get("iou", 1.0) < 0.2 or "reflection" in reasons[-1]
        if broken:
            edits.append({"op": "drop_track", "track": tid, "why": f"{name}: " + "; ".join(reasons)})
            flags.append(f"- **{name} / t{tid}** ({len(frames)} of {count} frames): {'; '.join(reasons)} → suggest `drop_track`")
        elif len(jumps):
            start, end = int(frames[jumps.min()]), int(frames[min(jumps.max() + 1, len(frames) - 1)])
            edits.append({"op": "cut_frames", "track": tid, "start": start, "end": end, "why": f"{name}: jumps in {start}-{end}"})
            flags.append(f"- **{name} / t{tid}**: {'; '.join(reasons)} → suggest `cut_frames` {start}-{end}")
        else:
            flags.append(f"- {name} / t{tid}: {'; '.join(reasons)} → check; no edit suggested")
    names = list(necks_of)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(necks_of[a]) & set(necks_of[b])
            close = sum(np.linalg.norm(necks_of[a][f][:2] - necks_of[b][f][:2]) < 0.3 for f in shared)
            if close > 10:
                flags.append(f"- {a} and {b} within 0.3 m for {close} frames (dolls inside each other?) → check compare.jpg; `separate` may help")
    # Track and world edits re-solve the world (scale, gravity, floor), which moves and renames the shapes:
    # wall merges are then taken from the run that has those edits.
    if edits and stats.get("up") == "camera" and not any(edit["op"] == "gravity" for edit in edits):
        # A track edit changes the upright-people evidence and can flip v4 to surface gravity (R098: 6° -> 7°,
        # front 0.007 -> 0.197): keep the baseline's level world.
        edits.append({"op": "gravity", "source": "camera", "why": "keep the baseline's gravity (camera) while the track edits re-solve the world"})
        flags.append("- track edits re-solve the world → draft also pins gravity to the baseline's (camera)")
    world_edit = bool(edits) or (stats.get("up") == "surfaces" and (stats.get("up_tilt_deg") or 0) > 6)
    for pieces, gaps in broken_walls(walls):
        names = [item["name"] for item in pieces]
        low = np.min([np.subtract(item["center"], np.divide(item["size"], 2)) for item in pieces], axis=0)
        high = np.max([np.add(item["center"], np.divide(item["size"], 2)) for item in pieces], axis=0)
        span = f"x {low[0]:.1f}..{high[0]:.1f}, y {low[1]:.1f}..{high[1]:.1f}, z {low[2]:.1f}..{high[2]:.1f}"
        gap_text = ", ".join(f"{a:.1f}-{b:.1f} m" for a, b in gaps) if gaps else "none"
        # Would the merged slab close something the video sees through (windows, glass, a doorway)?
        # Rays from the cameras to the scene points: crossing the slab to a point well behind it.
        through = see_through(geo, pieces, low, high) if geo is not None else None
        if through is not None and through > 0.15:
            flags.append(f"- wall with openings: {len(pieces)} pieces in one plane ({span}); the video sees through "
                         f"{through:.0%} of it (windows, glass, doorway) → no merge suggested; merge only solid runs, keep the openings")
            continue
        if world_edit:
            flags.append(f"- **broken wall** ({len(pieces)} pieces, {span}): merge after the people / gravity edits have run — "
                         f"they re-solve the world, so take the merge from that run's inspect")
            continue
        flags.append(f"- **broken wall**: {len(pieces)} pieces in one plane ({span}); openings along it: {gap_text}; seen through {through if through is None else f'{through:.0%}'} "
                     f"→ suggest `merge_shapes` for this solid run (check the openings are real)")
        # Region: the pieces' own extent (not their centres), so a refit that shifts pieces a little still finds them.
        region = [[round(float(v), 2) for v in low - 0.15], [round(float(v), 2) for v in high + 0.15]]
        # Walls are wall_* indoors and building_* outdoors: filter on the pieces' own prefix.
        prefixes = {item["name"].rsplit("_", 1)[0] for item in pieces}
        only = prefixes.pop() if len(prefixes) == 1 else "wall" if "wall" in prefixes else ""
        edits.append({"op": "merge_shapes", "region": region, "only": only, "label": pieces[0].get("category") or "wall",
                      "why": f"{len(pieces)} wall pieces in one plane ({span})"})
    for a, b in overlapping(payload["primitives"]):
        flags.append(f"- **{a} and {b} overlap in one plane**: renders as a dark flickering patch (z-fighting) → suggest `merge_shapes`")
        edits.append({"op": "merge_shapes", "names": [a, b], "why": f"{a} and {b} overlap in one plane (z-fighting)"})
    if stats.get("up") == "surfaces" and (stats.get("up_tilt_deg") or 0) > 6:
        flags.append(f"- gravity from surfaces, tilt {stats['up_tilt_deg']}° → suggest `gravity` camera")
        edits.append({"op": "gravity", "source": "camera", "why": f"up from surfaces, tilt {stats['up_tilt_deg']}°"})
    if (scene.get("hidden") or 0) > 0.05:
        flags.append(f"- scene hides {scene['hidden']:.0%} of people pixels → look for shapes in front of people (compare.jpg)")
    if (scene.get("front") or 0) > 0.05:
        flags.append(f"- scene front {scene['front']:.2f}: invented geometry in front → compare.jpg")
    return flags or ["- nothing flagged"], edits


def topdown(payload: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    figure, axis = plt.subplots(figsize=(9, 9))
    for item in payload["primitives"]:
        parts = item.get("parts") and [{**part, "center": np.add(item["center"], part["center"])} for part in item["parts"]] or [item]
        for part in parts:
            cx, cy = part["center"][:2]
            sx, sy = (part["size"][:2] if "size" in part else [2 * part.get("radius", 0.2)] * 2)
            yaw = float(item.get("yaw", 0.0))
            corners = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) / 2
            turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            axis.add_patch(Polygon(corners @ turn.T + [cx, cy], closed=True, fill=True, alpha=0.25,
                                   color="tab:red" if "wall" in item["name"] or item.get("category") in ("wall", "building") else "tab:gray"))
        if item.get("label") not in ("floor",):
            axis.text(item["center"][0], item["center"][1], item["name"].replace("box_", "b").replace("wall_", "w"), fontsize=5)
    for number, entry in enumerate([item for item in payload["objects"] if item.get("kind") == "person"]):
        necks = np.array([sample[3][NECK] for sample in entry["samples"]])
        color = np.array(PALETTE[number % len(PALETTE)]) / 255
        axis.plot(necks[:, 0], necks[:, 1], "-", color=color, lw=2)
        axis.plot(*necks[0, :2], "o", color=color)
        axis.text(*necks[0, :2], f"{entry['name']} (t{entry['track']}) start", color=color, fontsize=8)
    camera = np.array([row[1:4] for row in payload["camera"]])
    axis.plot(camera[:, 0], camera[:, 1], "k--", lw=1)
    axis.plot(*camera[0, :2], "k^")
    axis.text(*camera[0, :2], "camera start", fontsize=8)
    axis.set_aspect("equal")
    axis.set_title("top view (x, y in metres; red = wall/building, grey = other shapes)")
    axis.grid(alpha=0.3)
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--before", type=Path, help="the previous run's video_dir: lists dropped shapes that matched the video")
    args = parser.parse_args()
    report = json.loads((args.video_dir / "report.json").read_text())
    out = args.video_dir / "inspect"
    out.mkdir(exist_ok=True)
    lines = [f"# {args.video_dir.name}", "", f"overall: {json.dumps(report.get('eval', {}))}", ""]
    for number, shot in enumerate(report["shots"], start=1):
        shot_dir = args.video_dir / f"shot{number:02d}"
        payload = json.loads((shot_dir / "scene.json").read_text())
        scores = shot.get("eval", {}).get("people", {})
        scene = shot.get("scene_eval", {})
        lines += [f"## shot {number}: frames {shot['start']}-{shot['end']} ({shot['frames']} frames)", "",
                  "people: " + json.dumps({k: shot.get("eval", {}).get(k) for k in ("iou", "hit", "free")}),
                  "scene: " + json.dumps({k: scene.get(k) for k in ("f", "precision", "recall", "front", "hidden", "shapes", "ceiling")}),
                  "world: " + json.dumps({k: shot.get(k) for k in ("up", "up_tilt_deg", "ground", "ground_up_deg", "world_scale",
                                                                  "camera_height_m", "camera_travel_m", "camera_turn_deg")}),
                  f"floor: {json.dumps(payload.get('floor'))}", "",
                  *people_rows(payload, shot, scores), ""]
        if (shot_dir / "geometry.npz").exists():
            from detail_eval import evaluate_shot as detail_eval

            detail = detail_eval(shot_dir)
            lines += ["detail (does it look like the place): " + json.dumps({k: detail[k] for k in ("edges", "layout", "objects")}), ""]
            if detail["front_by_shape"]:
                lines += ["**shapes in front of what the video sees** (share of scored pixels; move them back or drop them): "
                          + ", ".join(f"{name} {share:.1%}" for name, share in detail["front_by_shape"].items()), ""]
            before = args.before / f"shot{number:02d}" / "detail_eval.json" if args.before else None
            if before and before.exists():
                old = json.loads(before.read_text())
                lines += ["vs before: " + ", ".join(f"{part} {key} {old[part][key]} -> {detail[part][key]}" for part, key in
                                                    (("edges", "f"), ("layout", "mean"), ("objects", "recall"))), ""]
                # Pixels the previous run got right and this one gets wrong, by the previous run's shape there.
                was, now = np.load(before.parent / "detail_maps.npz"), np.load(shot_dir / "detail_maps.npz")
                lost_pixels = was["right"] & ~now["right"]
                counts = np.bincount(was["owner"][lost_pixels], minlength=len(was["names"]))
                lost = [(str(was["names"][i]), counts[i] / max(int(was["valid_total"]), 1)) for i in np.argsort(-counts) if counts[i]]
                lost = [(name, share) for name, share in lost if share >= 0.002]
                if lost:
                    lines += ["**lost since before** (share of scored pixels the previous run's shape got right and this run gets wrong; "
                              "rebuild or undo): " + ", ".join(f"{name} {share:.1%}" for name, share in lost), ""]
        geo = dict(np.load(shot_dir / "geometry.npz")) if (shot_dir / "geometry.npz").exists() else None
        flags, suggested = triage(payload, shot, scores, scene, shot["frames"], geo)
        lines += ["### suspects (rules; confirm each on the pictures)", "", *flags,
                  "", f"draft edits: inspect/suggested_shot{number:02d}.json", ""]
        (out / f"suggested_shot{number:02d}.json").write_text(json.dumps({"edits": suggested}, indent=1, ensure_ascii=False))
        (out / f"shapes_shot{number:02d}.json").write_text(json.dumps(
            [{k: item.get(k) for k in ("name", "kind", "label", "category", "center", "size", "yaw", "fit") if k in item}
             for item in payload["primitives"]], indent=1))
        topdown(payload, out / f"topdown_shot{number:02d}.png")

        count = shot["frames"]
        picks = [int(round(v)) for v in np.linspace(0, count - 1, args.frames)]
        source = read_frames(args.video, [shot["start"] + p for p in picks])
        height, width = next(iter(source.values())).shape[:2]
        small_w = 320
        masks = masks_of(shot_dir, (int(round(height * small_w / width)), small_w))
        people, compare = [], []
        render = cv2.VideoCapture(str(shot_dir / f"{payload['name']}.mp4"))
        rendered, index = {}, 0
        while render.grab():
            if index in picks:
                rendered[index] = render.retrieve()[1]
            index += 1
        for pick in picks:
            frame = source[shot["start"] + pick].copy()
            for number2, entry in enumerate([item for item in payload["objects"] if item.get("kind") == "person"]):
                mask = masks.get(entry["name"], {}).get(pick)
                if mask is None:
                    continue
                big = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
                color = np.array(PALETTE[number2 % len(PALETTE)][::-1])
                frame[big] = (0.5 * frame[big] + 0.5 * color).astype(np.uint8)
                ys, xs = np.nonzero(big)
                label(frame, f"{entry['name']} / t{entry['track']}", (int(xs.min()), max(20, int(ys.min()) - 6)),
                      tuple(int(c) for c in color), 0.9)
            label(frame, f"frame {pick}", (10, 30), scale=1.0)
            people.append(cv2.resize(frame, (960, int(round(height * 960 / width)))))
            pair = [source[shot["start"] + pick], rendered.get(pick, np.zeros_like(frame))]
            pair = [cv2.resize(image, (640, int(round(height * 640 / width)))) for image in pair]
            label(pair[0], f"frame {pick} source", (8, 24))
            label(pair[1], "white model", (8, 24))
            compare.append(np.hstack(pair))
        cv2.imwrite(str(out / f"people_shot{number:02d}.jpg"), tile(people, 2), [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(out / f"compare_shot{number:02d}.jpg"), tile(compare, 2), [cv2.IMWRITE_JPEG_QUALITY, 85])
    applied = args.video_dir / "edits_applied.json"
    if applied.exists():
        lines += ["## edits applied", "", *[f"- {edit['op']}: {edit['result']} — {edit.get('why', '')}"
                                           for edit in json.loads(applied.read_text())["edits"]], ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"pictures in {out}")


if __name__ == "__main__":
    main()

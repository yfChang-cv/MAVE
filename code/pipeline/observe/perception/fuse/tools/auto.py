#!/usr/bin/env python3
"""pplagent_v2 auto stage: apply the edits the rules are sure of, verify each, undo what does not help.

    python auto.py <video.mp4> --cache DIR --baseline <baseline video_dir> --work DIR [--gpus 0 1 2 3] [--no-final]

No agent. Starts from the pipeline's baseline run (run.sh, inspected) and:

A. people / world: the triage's track edits that are sure (a track with two
   or more strong signals → drop; jumps → cut) plus the gravity pin. All at
   once in one refit without render; kept if scene F (v4's, against DA3 + Pi3)
   does not drop by more than 0.01 and front does not rise by more than 0.01.
   Otherwise each edit is tried alone (in parallel, one GPU each) and the ones
   that pass are kept together.
B. scene: on A's result, wall merges the video does not see through (< 5 %),
   other broken walls rebuilt cell by cell with their openings (cleanup),
   z-fighting plates and clutter groups merged, then a batched prune; each
   tried on the shapes in memory and
   scored without Blender (detail_eval.score): kept when depth F does not
   drop by more than 0.005, front does not rise by more than 0.003 and edges
   F does not drop by more than 0.01. Seconds per edit.
C. one run of everything kept, with the full render (unless --no-final), and
   its inspection.

Writes <work>/auto/: edits_auto.json (the kept edits), auto_log.json (every
candidate, its scores and the decision), times; the final run in <work>/auto_final.
Suspects it was not sure of are left in the final inspection's summary.md for
the agent.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from detail_eval import score  # noqa: E402
from scene_inspect import broken_walls, overlapping, see_through, triage  # noqa: E402

PYTHON = sys.executable
SURE_THROUGH = 0.05


def run(video: Path, cache: Path, edits: list[dict], out: Path, gpu: str, render: str = "none") -> subprocess.Popen:
    out.mkdir(parents=True, exist_ok=True)
    (out / "edits.json").write_text(json.dumps({"edits": edits}, indent=1, ensure_ascii=False))
    flags = {"none": ["--no-render"], "preview": ["--preview"], "full": []}[render]
    log = open(out / "run.log", "w")
    return subprocess.Popen([str(_HERE / "run.sh"), str(video), "--cache", str(cache), "--edits", str(out / "edits.json"),
                             "--output", str(out)] + flags, stdout=log, stderr=subprocess.STDOUT,
                            env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": gpu})


def scene_scores(video_dir: Path) -> dict:
    shot = json.loads((video_dir / "report.json").read_text())["shots"][0]["scene_eval"]
    return {"f": shot["f"], "front": shot["front"]}


def sure_people_edits(payload: dict, shot: dict, scores: dict, scene: dict, geo: dict) -> list[dict]:
    """The triage's track and world edits, keeping only those the rules are sure of."""
    _, edits = triage(payload, shot, scores, scene, shot["frames"], geo)
    keep = []
    for edit in edits:
        if edit["op"] == "drop_track" and edit["why"].count(";") >= 1:
            keep.append(edit)  # two or more strong signals
        elif edit["op"] in ("cut_frames", "gravity"):
            keep.append(edit)
    return keep


def scene_candidates(payload: dict, geo: dict) -> list[dict]:
    """Wall merges the video does not see through, and merges of z-fighting plates, on this run's shapes."""
    walls = [item for item in payload["primitives"] if "wall" in item["name"] or item.get("category") in ("wall", "building")]
    out = []
    for pieces, _ in broken_walls(walls):
        low = np.min([np.subtract(item["center"], np.divide(item["size"], 2)) for item in pieces], axis=0)
        high = np.max([np.add(item["center"], np.divide(item["size"], 2)) for item in pieces], axis=0)
        through = see_through(geo, pieces, low, high)
        if through < SURE_THROUGH:
            out.append({"op": "merge_shapes", "names": [item["name"] for item in pieces],
                        "why": f"auto: {len(pieces)} wall pieces in one plane, seen through {through:.0%}"})
    for a, b in overlapping(payload["primitives"]):
        out.append({"op": "merge_shapes", "names": [a, b], "why": f"auto: {a} and {b} overlap in one plane (z-fighting)"})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="the pipeline run's video_dir (inspected)")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", default=["0"])
    parser.add_argument("--no-final", action="store_true")
    args = parser.parse_args()
    import solve as v5

    stem = args.video.stem
    work = args.work / "auto"
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    times, log = {}, {"A": [], "B": []}

    # A. people / world
    base_dir = args.baseline
    report = json.loads((base_dir / "report.json").read_text())
    shot = report["shots"][0]
    payload = json.loads((base_dir / "shot01" / "scene.json").read_text())
    geo = dict(np.load(base_dir / "shot01" / "geometry.npz"))
    candidates = sure_people_edits(payload, shot, shot.get("eval", {}).get("people", {}), shot.get("scene_eval", {}), geo)
    base = scene_scores(base_dir)
    kept_a: list[dict] = []
    a_dir = base_dir
    if True:  # always one refit: vehicles and the segment cache apply even with no people / world edit
        together = work / "A_all"
        run(args.video, args.cache, candidates, together, args.gpus[0]).wait()
        got = scene_scores(together / stem)
        ok = got["f"] >= base["f"] - 0.01 and got["front"] <= base["front"] + 0.01
        log["A"].append({"edits": candidates, "scores": got, "baseline": base, "kept": ok})
        if ok:
            kept_a, a_dir = candidates, together / stem
        else:
            # One at a time, in parallel; keep those that pass, then run them together.
            procs = []
            for number, edit in enumerate(candidates):
                folder = work / f"A_{number:02d}"
                procs.append((edit, folder, run(args.video, args.cache, [edit], folder, args.gpus[number % len(args.gpus)])))
            for edit, folder, proc in procs:
                proc.wait()
                got = scene_scores(folder / stem)
                ok = got["f"] >= base["f"] - 0.01 and got["front"] <= base["front"] + 0.01
                log["A"].append({"edits": [edit], "scores": got, "kept": ok})
                if ok:
                    kept_a.append(edit)
            if kept_a:
                together = work / "A_kept"
                run(args.video, args.cache, kept_a, together, args.gpus[0]).wait()
                a_dir = together / stem
    times["A"] = round(time.time() - started, 1)

    # B. scene edits on A's shapes, verified without Blender.
    payload = json.loads((a_dir / "shot01" / "scene.json").read_text())
    geo = dict(np.load(a_dir / "shot01" / "geometry.npz"))
    floor = payload.get("floor") or {"z": payload.get("floor_z", 0.0)}
    primitives = payload["primitives"]
    current, _ = score(geo, primitives, floor)
    kept_b: list[dict] = []
    import cleanup

    candidates = scene_candidates(payload, geo)
    # Walls the merges cannot take (seen through: windows, doorways) are rebuilt cell by cell, openings kept.
    merged = {name for edit in candidates for name in edit.get("names", [])}
    walls = [item for item in primitives if "wall" in item["name"] or item.get("category") in ("wall", "building")]
    for number, (pieces, _) in enumerate(broken_walls(walls)):
        names = [item["name"] for item in pieces]
        if set(names) & merged:
            continue
        boxes = cleanup.rebuild_wall(geo, pieces, f"{pieces[0]['name'].rsplit('_', 1)[0]}_w{number:02d}")
        if boxes and len(boxes) < len(pieces):
            candidates.append({"op": "rebuild_wall", "names": names, "boxes": boxes,
                               "why": f"auto: {len(pieces)} wall pieces → {len(boxes)} boxes, openings kept"})
    for number, names in enumerate(cleanup.clutter_groups(primitives)):
        candidates.append({"op": "merge_boxes", "names": names, "why": f"auto: {len(names)} touching coarse boxes"})
    for edit in candidates:
        trial = v5.edit_scene(copy.deepcopy(primitives), [edit])
        got, _ = score(geo, trial, floor)
        ok = (got["depth"]["f"] >= current["depth"]["f"] - 0.005 and got["depth"]["front"] <= current["depth"]["front"] + 0.003
              and got["edges"]["f"] >= current["edges"]["f"] - 0.01)
        log["B"].append({"edit": edit, "before": {k: current[k] for k in ("depth", "edges")},
                         "after": {k: got[k] for k in ("depth", "edges")}, "kept": ok})
        if ok:
            primitives, current = trial, got
            kept_b.append(edit)
    # Prune: coarse shapes the scene reads as well without (batches), capped against the scene before pruning.
    before = current

    def ok(new, now):
        return (new["depth"]["f"] >= before["depth"]["f"] - 0.005 and new["depth"]["front"] <= before["depth"]["front"] + 0.001
                and new["layout"]["mean"] >= now["layout"]["mean"] and new["objects"]["recall"] >= before["objects"]["recall"] - 0.01)

    primitives, current, pruned = cleanup.prune(primitives, geo, floor, current, ok)
    if pruned:
        kept_b.append({"op": "drop_shapes", "names": pruned, "why": "auto prune: coarse shapes the scene reads as well without"})
    log["B"].append({"prune": pruned, "after": {k: current[k] for k in ("depth", "edges", "layout", "objects")}})
    times["B"] = round(time.time() - started - times["A"], 1)

    edits = kept_a + kept_b
    (work / "edits_auto.json").write_text(json.dumps({"edits": edits}, indent=1, ensure_ascii=False))
    print(f"auto: kept {len(kept_a)} people/world edits, {len(kept_b)} scene edits")
    if not args.no_final:
        final = args.work / "auto_final"
        run(args.video, args.cache, edits, final, args.gpus[0], "full").wait()
        subprocess.run([PYTHON, str(_HERE / "scene_inspect.py"), str(final / stem), str(args.video), "--before", str(base_dir)],
                       stdout=open(final / "inspect.txt", "w"), stderr=subprocess.STDOUT)
        times["final"] = round(time.time() - started - times["A"] - times["B"], 1)
    times["total"] = round(time.time() - started, 1)
    (work / "auto_log.json").write_text(json.dumps({"times": times, **log}, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(times))


if __name__ == "__main__":
    main()

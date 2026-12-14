#!/usr/bin/env python3
"""fuse: video in, white model out, with the pipeline and the agent designed together.

    python fuse.py <video.mp4> --cache DIR --work DIR [--gpu 0] [--elements agent_elements.json] [--no-final]

Stages (named by what they do; where each comes from in brackets):

1. perception + world solve [core models and solve, through the
   pplagent runner run.sh]: DA3 cameras and depth, SAM 3 people and
   vehicles, SAM 3D Body, Mask2Former, Pi3 (scoring only); scale, gravity,
   floor, people, vehicles. No render.
2. people / world fixes [pplagent triage, rules]: the sure track and gravity
   edits; one refit, kept only if scene F and front hold.
3. scene construction [new, scene_fuse.py]: structure (floor, platforms,
   walls rebuilt as slabs with openings, ceiling, parked cars), then objects
   (Mask2Former instances + the agent's list → templates, verified, each
   replacing core's coarse blocks inside it), then a batched prune of
   the coarse blocks the scene reads as well without.
4. final [pplagent runner + Blender]: one run with the people / world edits
   and the constructed scene, one full render, scored.

The agent is optional: without --elements the objects come from Mask2Former
alone. Writes <work>/fuse_log.json (times per stage, counts, scores) and the
final run in <work>/final.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PPLAGENT = HERE / "tools"  # frozen copies of the pplagent tools fuse ran with
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PPLAGENT))

VERSION = "fuse"


def run(video: Path, cache: Path, edits: list[dict], out: Path, gpu: str, render: bool = False) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "edits.json").write_text(json.dumps({"edits": edits}, ensure_ascii=False))
    command = [str(PPLAGENT / "run.sh"), str(video), "--cache", str(cache), "--edits", str(out / "edits.json"),
               "--output", str(out)] + ([] if render else ["--no-render"])
    with open(out / "run.log", "w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "WHITEMODEL_VERSION": VERSION})
    return out / video.stem


def build_blend(video_dir: Path) -> None:
    """Each shot's .blend from its scene.json, as the final render would save it (the build script saves before it
    renders), without rendering: what the agent data needs (agent-only)."""
    import shutil

    for shot_dir in sorted(video_dir.glob("shot*")):
        payload = json.loads((shot_dir / "scene.json").read_text())
        build = shot_dir / "_build_scene.json"
        build.write_text(json.dumps({**payload, "render": False}))
        env = {**os.environ, "LD_LIBRARY_PATH": ":".join(filter(None, ["/usr/lib/x86_64-linux-gnu", os.environ.get("LD_LIBRARY_PATH")]))}
        with open(shot_dir / "blender.log", "w") as log:
            subprocess.run([os.environ["BLENDER"], "--background", "--python", str(PPLAGENT / "render_blockout.py"), "--", str(build),
                            str(shot_dir / f"{payload['name']}.blend"), str(shot_dir / "_frames")],
                           check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
        build.unlink()
        shutil.rmtree(shot_dir / "_frames", ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--elements", type=Path, help="the agent's elements.json (optional)")
    parser.add_argument("--no-final", action="store_true", help="stop before the final render")
    parser.add_argument("--agent-only", action="store_true",
                        help="only what the empty-start agent data needs: stages 1-2, then the .blend of their run (no scene "
                             "construction, no final refit or render); <work>/final/<name> is a copy of that run")
    args = parser.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    import auto
    import model
    import proposer
    import scene_fuse
    from detail_eval import score

    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    log: dict = {"version": VERSION, "video": str(args.video), "times": {}}
    tick = time.time()

    # 1. perception + world solve
    base = run(args.video, args.cache, [], work / "base", args.gpu)
    log["times"]["perception_world"] = round(time.time() - tick, 1)

    # 2. people / world fixes (rules; no render, so the people IoU signal is not used)
    tick = time.time()
    report = json.loads((base / "report.json").read_text())
    shot = report["shots"][0]
    payload = json.loads((base / "shot01" / "scene.json").read_text())
    geo = dict(np.load(base / "shot01" / "geometry.npz"))
    fixes = auto.sure_people_edits(payload, shot, {}, shot.get("scene_eval", {}), geo)
    world = base
    if fixes:
        fixed = run(args.video, args.cache, fixes, work / "world", args.gpu)
        before, after = shot["scene_eval"], json.loads((fixed / "report.json").read_text())["shots"][0]["scene_eval"]
        # Missing keys (rare incomplete scene_eval) → reject the fix pass.
        if (
            "f" in after and "front" in after and "f" in before and "front" in before
            and after["f"] >= before["f"] - 0.01 and after["front"] <= before["front"] + 0.01
        ):
            world = fixed
        else:
            fixes = []
    log["people_world_edits"] = fixes
    log["times"]["people_world"] = round(time.time() - tick, 1)

    if args.agent_only:
        # The empty start keeps only the actors (camera, people) and reads the run's measurements: the coarse scene
        # (stage 3) and the final refit and render (stage 4) would be built only to be thrown away.
        import shutil

        tick = time.time()
        final = work / "final" / args.video.stem
        if final.exists():
            shutil.rmtree(final)
        shutil.copytree(world, final)
        build_blend(final)
        log["agent_only"] = True
        log["times"]["blend"] = round(time.time() - tick, 1)
        log["times"]["total"] = round(sum(log["times"].values()), 1)
        (work / "fuse_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False, default=float))
        print(json.dumps({"times": log["times"], "agent_only": True}))
        return

    # 3. scene construction
    tick = time.time()
    payload = json.loads((world / "shot01" / "scene.json").read_text())
    geo = dict(np.load(world / "shot01" / "geometry.npz"))
    floor = payload.get("floor") or {"z": payload.get("floor_z", 0.0)}
    original, _ = score(geo, payload["primitives"], floor)
    structural, rest, counts = scene_fuse.structure(payload["primitives"], geo, floor)
    # core's coarse blocks stay until an object replaces them or the prune shows the scene reads as well without.
    built = structural + rest
    structure_scores, _ = score(geo, built, floor)
    capture = cv2.VideoCapture(str(args.video))
    video_w, video_h = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    candidates = []
    if args.elements and args.elements.exists():
        candidates += json.loads(args.elements.read_text())["elements"]
    candidates += proposer.propose(geo, video_w, video_h)
    built, objects_scores, _, _, element_log = model.apply_elements(built, candidates, geo, payload, floor, video_w, video_h)
    built, final_scores, pruned = scene_fuse.prune(built, geo, floor, objects_scores)
    log["scene"] = {**counts, "elements": len(candidates), "elements_kept": sum(1 for e in element_log if e.get("decision", "").startswith("kept")),
                    "pruned": len(pruned), "shapes": len(built),
                    "scores": {name: {k: s[k] for k in ("depth", "edges", "layout", "objects")} for name, s in
                               (("core", original), ("structure", structure_scores), ("objects", objects_scores), ("final", final_scores))}}
    (work / "elements_log.json").write_text(json.dumps(element_log, indent=1, ensure_ascii=False, default=float))
    log["times"]["scene_construction"] = round(time.time() - tick, 1)

    # 4. final: one run, one render
    edits = fixes + [{"op": "set_primitives", "primitives": built, "why": "fuse scene construction"}]
    (work / "edits_fuse.json").write_text(json.dumps({"edits": edits}, ensure_ascii=False))
    if not args.no_final:
        tick = time.time()
        run(args.video, args.cache, edits, work / "final", args.gpu, render=True)
        log["times"]["final_render"] = round(time.time() - tick, 1)
    log["times"]["total"] = round(sum(log["times"].values()), 1)
    (work / "fuse_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({"times": log["times"], "scene": {k: v for k, v in log["scene"].items() if k != "scores"}}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prepare everything the Blender agent may want, before it starts (MAVE): it takes what it needs.

    python pack.py <run video_dir> <start.blend> <video.mp4> WORK [--start empty|coarse]

--start (default empty): the agent's starting scene step_0.blend. empty: the actors only (the camera, the people, the
moving vehicles) and the lights; every shape of the place, the floor included, is dropped (the coarse scene is kept as
step_0_coarse.blend);
coarse: the pipeline's whole coarse white model. Everything else is the same for both.

Writes into WORK: step_0.blend (the start), case.json, points.npz (the video's
3D points without people, labels; for query.py), look_0/ (source.jpg at six
moments, orbit.jpg, objects.json, maps.jpg with the height map), query/
slices.jpg (top views in height bands), query/side.jpg (side / front by
label, whole scene), query/labelmap.jpg (top / front by every label),
query/camera.txt, ground.txt, labels.txt (camera per keyframe, ground plane,
where each label is), summary.json (measured walls, ceilings, unexplained
clusters; complete's measurements, nothing added to the model), and three
grid frames of the video. About 30 s.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "agent" / "tools"  # the agent's tools: look_0 is made as every later look_N
PYTHON = sys.executable
sys.path.insert(0, str(TOOLS / "lib"))


def tool(script: Path, *args, text: bool = False) -> str:
    """One prepared-data tool. Run as its own process (as the frozen prepare.py did), or, inside a observe worker
    (WB_IN_PROCESS=1, imports already loaded), in this process: same script, same arguments, its print as the result."""
    args = [str(a) for a in args]
    if os.environ.get("WB_IN_PROCESS") != "1":
        return subprocess.run([PYTHON, str(script), *args], check=True, capture_output=True, text=True).stdout
    import contextlib
    import io
    import runpy

    saved, out = sys.argv, io.StringIO()
    sys.argv = [str(script), *args]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(script), run_name="__main__")
    except SystemExit as stop:
        if stop.code not in (0, None):
            raise RuntimeError(f"{script.name} {' '.join(args)} failed:\n{out.getvalue()[-2000:]}") from None
    finally:
        sys.argv = saved
    return out.getvalue()


def empty_start(work: Path) -> None:
    """step_0.blend → step_0_coarse.blend; step_0.blend becomes the empty start (floor, people, vehicles, camera, lights)."""
    shutil.move(str(work / "step_0.blend"), work / "step_0_coarse.blend")
    subprocess.run([str(TOOLS / "bl.sh"), "--background", str(work / "step_0_coarse.blend"), "--python", str(HERE / "_empty_start_bl.py"), "--",
                    str(work / "step_0.blend")], check=True, capture_output=True)
    if not (work / "step_0.blend").exists():
        raise RuntimeError("empty start: Blender wrote no step_0.blend")


def people_profile(run: Path) -> str:
    """query/people.txt: per person (doll name as in Blender), when it is seen, its posture over time, and how well the
    body model and DA3 agree on its distance. Posture is read from the joints' angles alone (thigh near upright:
    standing; near level: sitting), not from any floor."""
    payload = json.loads((run / "shot01" / "scene.json").read_text())
    report = json.loads((run / "report.json").read_text())["shots"][0]
    ratios = report.get("person_da3_ratio", {})
    depth_notes = report.get("person_depth_notes", {})
    lines = ["# people: doll, video frames seen, posture runs, body-model / DA3 distance ratio (dolls stand at DA3's distance"
             " frame by frame; a ratio far from 1: check this person), keyframes where something stood in front of the"
             " person (DA3 replaced), its height, and a person still in the world while the body model's depth jumps"
             " (maybe not a person: drop_person if the video shows so)"]
    for person in [o for o in payload["objects"] if o.get("kind") == "person"]:
        postures = []
        for frame, _, _, joints in person["samples"]:
            joints = np.asarray(joints, dtype=float)
            tilts = []
            for hip, knee in ((11, 13), (12, 14)):
                thigh = joints[knee] - joints[hip]
                if np.linalg.norm(thigh) > 0.15:
                    tilts.append(np.degrees(np.arccos(np.clip(-thigh[2] / np.linalg.norm(thigh), -1, 1))))
            posture = "?" if not tilts else "stand" if np.median(tilts) < 35 else "sit/crouch" if np.median(tilts) > 55 else "bent"
            if postures and postures[-1][0] == posture:
                postures[-1][2] = frame
            else:
                postures.append([posture, frame, frame])
        merged = []
        for p, a, b in [run for run in postures if run[2] - run[1] >= 5]:  # brief flickers dropped, then joined
            if merged and merged[-1][0] == p:
                merged[-1][2] = b
            else:
                merged.append([p, a, b])
        runs = ", ".join(f"{p} {a}-{b}" for p, a, b in merged) or "?"
        seen = ", ".join(f"{a}-{b}" for a, b in person["segments"])
        ratio = (ratios.get(person["name"]) or [float("nan")])[0]
        flag = "  <-- body model and DA3 disagree: check this person in source.jpg" if ratio == ratio and not 0.67 <= ratio <= 1.5 else ""
        line = f"{person['identity']}_{person['name']}: seen {seen}; posture {runs}; body / DA3 distance {ratio:.2f}{flag}"
        note = depth_notes.get(person["name"], {})
        if note.get("occluded"):
            line += f"; occluded at keyframes {', '.join(str(f) for f in note['occluded'][:12])}"
        tall = 1.76 * float(person.get("scale", 1.0))  # the doll's standing height (rest height 1.76 m x its size)
        line += f"; height {tall:.2f} m"
        if not 1.0 <= tall <= 2.1:
            line += "  <-- not a usual height for a person: a child (the video shows), else maybe not a person"
        if note.get("static_jitter"):
            line += "  <-- still in the world while the body model's depth jumps: maybe not a person"
        lines.append(line)
    return "\n".join(lines) + "\n"


def main() -> None:
    run, start, video, work = (Path(a).resolve() for a in sys.argv[1:5])
    mode = sys.argv[sys.argv.index("--start") + 1] if "--start" in sys.argv else "empty"
    if mode not in ("empty", "coarse"):
        raise SystemExit(f"--start is empty or coarse, not {mode}")
    started = time.time()
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(start, work / "step_0.blend")
    if mode == "empty":
        empty_start(work)
    (work / "case.json").write_text(json.dumps({"video": str(video), "run": str(run), "start": mode}))
    import complete

    points, labels, names, _ = complete.load(run)
    np.savez_compressed(work / "points.npz", P=points, L=labels, names=np.array(names))
    tool(TOOLS / "views.py", work / "step_0.blend", work / "look_0", "--video", video, "--masks", run / "shot01" / "masks.npz")
    tool(TOOLS / "maps.py", run, work / "look_0" / "objects.json", work / "look_0" / "maps.jpg")
    tool(TOOLS / "query.py", work, "slices")
    tool(TOOLS / "query.py", work, "labelmap")
    for command in ("camera", "ground", "labels"):
        (work / "query" / f"{command}.txt").write_text(tool(TOOLS / "query.py", work, command))
    (work / "query" / "people.txt").write_text(people_profile(run))
    lo, hi = np.percentile(points, 1, axis=0), np.percentile(points, 99, axis=0)
    tool(TOOLS / "query.py", work, "side", *[f"{v:.1f}" for v in (lo[0], hi[0], lo[1], hi[1])])
    summary = {"walls_measured": complete.walls(points, labels, names), "ceilings_measured": complete.ceilings(points, labels, names),
               "levels_measured": complete.levels(points, labels, names)}
    (work / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    tool(HERE / "perception" / "fuse" / "tools" / "locate.py", run.parent / run.name, video, "--grid", *[int(v) for v in np.linspace(20, 200, 3)])
    for grid in (run / "inspect").glob("grid_*.jpg"):
        shutil.move(str(grid), work / grid.name)
    print(f"prepared {work} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()

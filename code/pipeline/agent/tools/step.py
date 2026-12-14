#!/usr/bin/env python3
"""One round of the Blender agent in one call: apply an edit, look at the result, check it against the video.

    python step.py WORK N        (applies WORK/edit_N.py to WORK/step_{N-1}.blend → WORK/step_N.blend)

Then, in WORK/look_N/: source.jpg (video | white model from the video's camera,
six moments), orbit.jpg (four sides + top, ceilings hidden), maps.jpg (the
video's points with the model's shapes), objects.json; and printed: whatever
the edit script printed, the shapes this step added, changed or removed, and
for every added or changed shape the share of its pixels that stands in front
of what the video saw, with the video frames where it does most (a hint: it
can mean the shape hides something the video shows, but glass, mirrors,
lights, ceilings and edges also trigger it). About 15 s. WORK/case.json gives
the video and the run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable
sys.path.insert(0, str(HERE / "lib"))


def front_by_view(box: dict, views: list) -> list[tuple[int, int]]:
    """Per keyframe: (pixels the box covers, pixels where it stands in front of what the video saw), as complete.front_share."""
    import numpy as np
    from detail_eval import _cast_boxes

    out = []
    for origin, points, valid in views:
        rays = points[valid] - origin
        dist = np.linalg.norm(rays, axis=1)
        t, _ = _cast_boxes(origin.astype(np.float64), (rays / np.maximum(dist[:, None], 1e-6)).astype(np.float64), [box])
        hit = np.isfinite(t)
        out.append((int(hit.sum()), int((hit & (t < dist - np.maximum(0.15, 0.08 * dist))).sum())))
    return out


def spread(frames: list[int]) -> str:
    """[3, 6, 9, 30, 33] -> '3-9, 30-33' (runs of sampled frames)."""
    out, start, last = [], None, None
    for f in sorted(frames):
        if start is None:
            start = last = f
        elif f - last <= 4:
            last = f
        else:
            out.append(f"{start}-{last}" if last > start else f"{start}")
            start = last = f
    if start is not None:
        out.append(f"{start}-{last}" if last > start else f"{start}")
    return ", ".join(out)


def clock(work: Path) -> None:
    """The time used, against the run's target and hard limit (WORK/budget.json, written by run.py)."""
    path = work / "budget.json"
    if not path.exists():
        return
    from datetime import datetime

    budget = json.loads(path.read_text())
    used = (datetime.now().astimezone() - datetime.fromisoformat(budget["started"])).total_seconds()
    target, limit = budget["target_s"], budget["limit_s"]
    line = f"time: {used / 60:.1f} min used; budget {target / 60:g} min, hard limit {limit / 60:g} min"
    if used >= limit - 90:
        line += " -- HARD LIMIT NEAR: write notes.md and run finish.py now (in the last 60 s it submits even with items missing)"
    elif used >= target:
        line += f" -- past the {target / 60:g} min target: write notes.md and run finish.py now"
    print(line)


def main() -> None:
    work, n = Path(sys.argv[1]).resolve(), int(sys.argv[2])
    case = json.loads((work / "case.json").read_text())
    clock(work)
    started = time.time()
    previous = {o["name"]: o for o in json.loads((work / f"look_{n - 1}" / "objects.json").read_text())["objects"]}
    before = set(previous)
    result = subprocess.run([str(HERE / "bl.sh"), "--background", str(work / f"step_{n - 1}.blend"), "--python", str(HERE / "apply.py"), "--",
                             str(work / f"edit_{n}.py"), str(work / f"step_{n}.blend")], capture_output=True, text=True)
    if result.returncode != 0:
        print("EDIT FAILED (nothing saved):\n" + "\n".join(line for line in result.stdout.splitlines()[-25:] if "Read blend" not in line))
        sys.exit(1)
    # Mark apply success before views/maps so a kill mid-diagnostics still delivers step_N.blend.
    (work / f"step_{n}.applied").write_text(
        json.dumps({"n": n, "blend": f"step_{n}.blend", "t": time.time()}) + "\n"
    )
    print(f"step {n}: apply saved → step_{n}.blend (views/maps next)")
    printed = work / f"step_{n}_printed.txt"
    if printed.exists() and printed.read_text().strip():
        lines = printed.read_text().rstrip().splitlines()
        print(f"edit_{n}.py printed ({len(lines)} lines, all in {printed.name}):")
        print("\n".join(lines[:80]) + ("\n  ..." if len(lines) > 80 else ""))
    look = work / f"look_{n}"
    subprocess.run([PYTHON, str(HERE / "views.py"), str(work / f"step_{n}.blend"), str(look), "--video", case["video"],
                    "--masks", str(Path(case["run"]) / "shot01" / "masks.npz")], check=True,
                   capture_output=True)
    subprocess.run([PYTHON, str(HERE / "maps.py"), case["run"], str(look / "objects.json"), str(look / "maps.jpg")], check=True,
                   capture_output=True)
    objects = json.loads((look / "objects.json").read_text())["objects"]
    names = {o["name"] for o in objects}
    added = [o for o in objects if o["name"] not in before]
    changed = [o for o in objects if o["name"] in previous and
               max(abs(a - b) for a, b in zip(o["min"] + o["max"], previous[o["name"]]["min"] + previous[o["name"]]["max"])) > 0.01]
    removed = sorted(before - names)
    # Check added and changed shapes against the video: cast from every keyframe camera through every pixel's point.
    import complete
    import numpy as np

    _, _, _, views = complete.load(Path(case["run"]))
    keys = np.load(Path(case["run"]) / "shot01" / "geometry.npz")["keys"]
    lines = []
    for tag, items in (("added", added), ("changed", changed)):
        for o in items:
            center = [(a + b) / 2 for a, b in zip(o["min"], o["max"])]
            size = [b - a for a, b in zip(o["min"], o["max"])]
            per_view = front_by_view({"center": center, "size": size, "yaw": 0.0}, views)
            covered, pixels = sum(c for c, _ in per_view), sum(f for _, f in per_view)
            share = pixels / covered if covered else 0.0
            worst = sorted(((f, k) for k, (c, f) in enumerate(per_view) if f > 0.1 * c and f >= 50), reverse=True)[:4]
            frames = ", ".join(f"frame {int(keys[k])} ({per_view[k][1] / per_view[k][0]:.0%})" for _, k in worst)
            flag = f"  <-- in front of the video, most at {frames}" if share > 0.1 and pixels >= 200 else ""
            lines.append(f"  {tag} {o['name']}: min {o['min']} max {o['max']}, in front on {share:.0%} of its pixels{flag}")
    print(f"step {n}: {len(objects)} shapes, +{len(added)} added, ~{len(changed)} changed, -{len(removed)} removed ({time.time() - started:.0f} s)")
    print("added / changed (world bounds; turned shapes are checked by their bounds):")
    print("\n".join(lines) or "  none")
    print(f"removed: {removed or 'none'}")
    people = work / f"step_{n}_people.json"
    if people.exists():
        print("people against the place (video frames; deeper than 3 cm inside a shape; fix the shape, or the doll's distance "
              "with set_person):")
        for doll in json.loads(people.read_text()):
            if doll.get("dropped"):
                print(f"  {doll['doll']}: dropped " + "; ".join(
                    ("whole shot" if a is None else f"frames {a}-{b}") + f" ({why})" for a, b, why in doll["dropped"]))
            if "height" in doll and doll["height"] > 0:
                if not 0.8 <= doll["height"] <= 2.2:
                    odd = "  <-- not a plausible height for a person: the shape it stands on, or the track, is wrong"
                elif not 1.45 <= doll["height"] <= 2.0:
                    odd = "  <-- unusual for an adult: a child (the video shows), else check the shape it stands on"
                else:
                    odd = ""
                print(f"  {doll['doll']}: height {doll['height']:.2f} m, distance {doll['distance']} m, "
                      f"lambda {doll['lambda']:.2f} (1 = as prepared){odd}")
            elif "height" in doll:
                continue
            through = sorted(doll["through"].items(), key=lambda kv: -kv[1]["depth"])
            objects = [(k, v) for k, v in through if v.get("kind", "object") == "object"]
            structure = [k for k, v in through if v.get("kind") == "structure"]
            if objects:
                print(f"  {doll['doll']}: PASSES THROUGH OBJECTS (must not; fix): " + "; ".join(
                    f"{k} at frames {spread(v['frames'])} (up to {v['depth'] * 100:.0f} cm deep)" for k, v in objects[:8]))
            else:
                print(f"  {doll['doll']}: through no object")
            if structure:
                print(f"    crosses structure (a guessed wall, a doorway, off screen; fix only if wrong): {', '.join(structure[:8])}")
            if doll["feet_off"]:
                worst = max(doll["feet_off"], key=lambda g: abs(g[1]))
                print(f"    feet off the surface under them (> 0.15 m) at frames {spread([f for f, _ in doll['feet_off']])}, "
                      f"worst {worst[1]:+.2f} m at frame {worst[0]} (+ floats, - sinks)")
    if (work / "summary.json").exists():
        shapes = json.loads((look / "objects.json").read_text())["objects"]
        missing = complete.uncovered(json.loads((work / "summary.json").read_text()), shapes)
        print("measured but not built (summary.json; build it, or name its key in notes.md with why it is left out):")
        print("\n".join(f"  {key}: {what}" for key, what in missing) or "  none")
    print(f"look: {look}/source.jpg, orbit.jpg, maps.jpg")
    with open(work / "tool_times.tsv", "a") as log:
        log.write(f"step{n}\t{time.time() - started:.1f}\n")


class _Tee:
    """What the agent reads is also kept: WORK/step_N_report.txt (for the run's log)."""

    def __init__(self, path: Path):
        self.file, self.out = open(path, "w"), sys.stdout

    def write(self, text: str) -> None:
        self.out.write(text)
        self.file.write(text)

    def flush(self) -> None:
        self.out.flush()
        self.file.flush()


if __name__ == "__main__":
    sys.stdout = _Tee(Path(sys.argv[1]) / f"step_{int(sys.argv[2])}_report.txt")
    main()

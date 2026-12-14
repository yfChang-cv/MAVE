#!/usr/bin/env python3
"""Submit the white model: check what can be checked, then deliver (the agent's last step, TASK.md).

    python finish.py $WORK

Checks, in WORK:
1. at least two steps ran without error (the result of a first round was looked at and acted on);
2. notes.md has the three sections (## Summary, ## Checks, ## Known issues);
3. coverage: every label of the video's points that is an object or structure part (not floor, wall, ceiling,
   person, unknown) with at least max(100 points, 0.1 % of all points) is named in notes.md (modelled, or left out
   with the reason);
4. flags: every shape that the latest step report naming it flagged as standing in front of the video, and that is
   still in the model, is named in notes.md (fixed since, or why it is a false alarm).
5. people: no doll passes through an object (furniture, fixtures, plants, stairs, parked cars; more than 3 cm deep)
   in the last good step without one attempt to fix it: an object a doll passes through must have been reported
   in an earlier step too (so a step was made after seeing it); if it still remains after that one attempt, it is
   accepted when named in notes.md (no endless fixing). Dolls whose feet are off the surface are named in notes.md.
   Structure (walls, ceilings, doors, windows) a doll crosses is reported by step.py but not checked here.
   A doll may rightly be off every surface (jumping, riding, on something the video does not show): naming it with the
   reason is enough. Every doll dropped with drop_person (not a person) is named in notes.md with the reason.
6. measurements: every wall, level and ceiling of summary.json either has shapes standing for it in the last good
   step (complete.uncovered) or its key ("wall x=3.20", "level z=0.45", "ceiling z=2.70") is named in notes.md.
All pass: the last good step is copied to final.blend and finish.json says passed. Something missing: it is listed,
nothing is delivered, and the exit code is 1: fix it and run finish.py again. Within 60 s of the hard limit
(budget.json) the last good step is delivered anyway, and finish.json lists what was missing.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
SKIP = {"wall", "ceiling", "person", "?", "sky"}  # the main space is checked by the orbit / source views, not by name


def step_is_deliverable(work: Path, n: int) -> bool:
    blend = work / f"step_{n}.blend"
    if n <= 0 or not blend.exists():
        return False
    report = work / f"step_{n}_report.txt"
    if report.exists() and any(l.startswith(f"step {n}:") for l in report.read_text().splitlines()):
        return True
    if (work / f"step_{n}.applied").exists():
        return True
    if (work / f"look_{n}" / "objects.json").exists():
        return True
    return False


def good_steps(work: Path) -> list[int]:
    nums = set()
    for p in work.glob("step_*.blend"):
        try:
            n = int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if n >= 1:
            nums.add(n)
    return sorted(n for n in nums if step_is_deliverable(work, n))


def coverage(work: Path) -> list[str]:
    import numpy as np
    from detail_eval import group_label

    data = np.load(work / "points.npz")
    names, counts = list(data["names"]), np.bincount(data["L"], minlength=len(data["names"]))
    least = max(100, 0.001 * counts.sum())
    return [str(names[i]) for i in np.argsort(-counts) if counts[i] >= least and str(names[i]) not in SKIP
            and group_label(str(names[i])) > 0]


def flagged(work: Path, steps: list[int]) -> list[str]:
    """Shapes whose latest report line carries the in-front flag, and that are in the last step's model."""
    state: dict[str, bool] = {}
    for n in steps:
        for line in (work / f"step_{n}_report.txt").read_text().splitlines():
            match = re.match(r"\s+(added|changed) (\S+): .*in front on", line)
            if match:
                state[match.group(2)] = "<-- in front of the video" in line
    objects = json.loads((work / f"look_{steps[-1]}" / "objects.json").read_text())["objects"] if steps else []
    present = {o["name"] for o in objects}
    return sorted(name for name, flag in state.items() if flag and name in present)


def main() -> None:
    work = Path(sys.argv[1]).resolve()
    notes = (work / "notes.md").read_text() if (work / "notes.md").exists() else ""
    text = notes.lower()
    steps = good_steps(work)
    missing = []
    if len(steps) < 2:
        missing.append(f"steps: {len(steps)} step(s) ran without error; at least 2 (look at the first result, then correct it)")
    sections = [s for s in ("## summary", "## checks", "## known issues") if s not in text]
    if sections:
        missing.append(f"notes.md: missing section(s) {', '.join(sections)}" if notes else "notes.md: not written yet")
    labels = [label for label in coverage(work) if label.lower() not in text]
    if labels:
        missing.append("coverage: these labels of the points are not named in notes.md (say what you modelled for each, "
                       f"or why it is left out): {', '.join(labels)}")
    flags = [name for name in flagged(work, steps) if name.lower() not in text]
    if steps and (work / "summary.json").exists() and (work / f"look_{steps[-1]}" / "objects.json").exists():
        import complete

        shapes = json.loads((work / f"look_{steps[-1]}" / "objects.json").read_text())["objects"]
        unbuilt = [key for key, _ in complete.uncovered(json.loads((work / "summary.json").read_text()), shapes)
                   if key.lower() not in text]
        if unbuilt:
            missing.append("measurements: these measured walls / levels / ceilings have no shape and are not named in "
                           f"notes.md (build each, or name its key with why it is left out): {', '.join(unbuilt)}")
    people = work / f"step_{steps[-1]}_people.json" if steps else None
    if people is not None and people.exists():
        report = json.loads(people.read_text())
        first_seen = {}
        for n in steps:  # the first step whose report had each (doll, object)
            path = work / f"step_{n}_people.json"
            for doll in json.loads(path.read_text()) if path.exists() else []:
                for shape, v in doll["through"].items():
                    if v.get("kind", "object") == "object":
                        first_seen.setdefault((doll["doll"], shape), n)
        unattempted, unnamed = [], []
        for doll in report:
            for shape, v in doll["through"].items():
                if v.get("kind", "object") != "object":
                    continue
                if first_seen.get((doll["doll"], shape), steps[-1]) == steps[-1]:
                    unattempted.append(f"{doll['doll']} through {shape} (frames {v['frames'][0]}-{v['frames'][-1]}, "
                                       f"{v['depth'] * 100:.0f} cm)")
                elif shape.lower() not in text:
                    unnamed.append(shape)
        if unattempted:
            missing.append("people: new in the last step, not yet attempted (fix once: move / resize the object, or "
                           f"set_person; then run another step): {'; '.join(unattempted)}")
        if unnamed:
            missing.append("people: still passing through after one attempt; name each in notes.md (why it stays): "
                           f"{', '.join(sorted(set(unnamed)))}")
        dropped = [doll["doll"] for doll in report if doll.get("dropped") and doll["doll"].lower() not in text
                   and doll["doll"].split("_")[0].lower() not in text]
        if dropped:
            missing.append("people: dropped with drop_person, not named in notes.md (say why each is not a person, or "
                           f"not this person over those frames): {', '.join(dropped)}")
        feet = [doll["doll"] for doll in report if doll["feet_off"] and doll["doll"].lower() not in text
                and doll["doll"].split("_")[0].lower() not in text]
        if feet:
            missing.append(f"people: feet off the surface under them, not named in notes.md: {', '.join(feet)}")

    used, limit = None, None
    if (work / "budget.json").exists():
        budget = json.loads((work / "budget.json").read_text())
        used = (datetime.now().astimezone() - datetime.fromisoformat(budget["started"])).total_seconds()
        limit = budget["limit_s"]
    forced = bool(missing) and used is not None and used >= limit - 60
    if missing and not forced:
        print("NOT SUBMITTED. Still missing:")
        print("\n".join(f"- {m}" for m in missing))
        if used is not None:
            print(f"time: {used / 60:.1f} min used of the {limit / 60:g} min limit")
        sys.exit(1)
    if not steps:
        print("NOT SUBMITTED: no step ran without error")
        sys.exit(1)
    shutil.copy2(work / f"step_{steps[-1]}.blend", work / "final.blend")
    (work / "finish.json").write_text(json.dumps({"passed": not missing, "step": steps[-1], "steps": len(steps),
                                                  "seconds_used": round(used) if used is not None else None, "missing": missing}, indent=1))
    if missing:
        print(f"SUBMITTED AT THE LIMIT: step_{steps[-1]}.blend → final.blend, with missing items:\n" + "\n".join(f"- {m}" for m in missing))
    else:
        print(f"SUBMITTED: step_{steps[-1]}.blend → final.blend; all checks passed")


if __name__ == "__main__":
    main()

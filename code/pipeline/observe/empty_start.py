#!/usr/bin/env python3
"""Turn already prepared data (--start coarse, or prepared before --start existed) into the empty start.

    python empty_start.py WORK [WORK ...] [--redo]   (WORK = ROOT/<video> of run.py)

Per WORK/agent: step_0.blend → step_0_coarse.blend and look_0/ → look_0_coarse/; the new step_0.blend keeps the floor,
the people, the vehicles (moving and parked), the camera and the lights (pack.empty_start), and look_0/ is
rendered from it (views.py, maps.py).
case.json and WORK/data_ready.json then say "start": "empty". Everything else (points, queries, summary, grids)
is the same for both starts and stays. A WORK already empty is skipped; --redo builds its empty start again from
step_0_coarse.blend (after a change of _empty_start_bl.py). About 15 s each.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pack  # noqa: E402


def convert(work: Path, redo: bool = False) -> str:
    agent = work / "agent"
    case = json.loads((agent / "case.json").read_text())
    if case.get("start") == "empty" and not redo:
        return "already empty"
    started = time.time()
    run, video = Path(case["run"]), Path(case["video"])
    if case.get("start") == "empty":  # redo: start again from the kept coarse scene
        shutil.rmtree(agent / "look_0")
        (agent / "step_0.blend").unlink()
        shutil.copy(agent / "step_0_coarse.blend", agent / "step_0.blend")
        (agent / "step_0_coarse.blend").unlink()
    else:
        shutil.move(str(agent / "look_0"), agent / "look_0_coarse")
    pack.empty_start(agent)
    pack.tool(pack.TOOLS / "views.py", agent / "step_0.blend", agent / "look_0", "--video", video, "--masks",
                    run / "shot01" / "masks.npz")
    pack.tool(pack.TOOLS / "maps.py", run, agent / "look_0" / "objects.json", agent / "look_0" / "maps.jpg")
    (agent / "case.json").write_text(json.dumps({**case, "start": "empty"}))
    if (work / "data_ready.json").exists():
        ready = json.loads((work / "data_ready.json").read_text())
        (work / "data_ready.json").write_text(json.dumps({**ready, "start": "empty"}, indent=1))
    shapes = len(json.loads((agent / "look_0" / "objects.json").read_text())["objects"])
    return f"empty start in {time.time() - started:.0f} s ({shapes} shapes left)"


def main() -> None:
    redo = "--redo" in sys.argv
    for work in (Path(a).resolve() for a in sys.argv[1:] if a != "--redo"):
        print(f"{work.name}: {convert(work, redo)}", flush=True)


if __name__ == "__main__":
    main()

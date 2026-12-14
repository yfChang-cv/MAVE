"""Run one edit script on a white model and save the result (inside Blender).

    bl.sh --background in.blend --python apply.py -- edit_script.py out.blend

The edit script runs with bpy and the wm.py helpers (box, cylinder, wedge,
ellipsoid, move, resize, delete, objects, math) already imported. Afterwards
the scene is saved to out.blend and objects.json (every environment mesh,
its world bounds) is written next to it.
"""

import contextlib
import io
import json
import sys
import time

_started = time.time()
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy  # noqa: E402
import wm  # noqa: E402

script, out = sys.argv[sys.argv.index("--") + 1:][:2]
before = {item["name"] for item in wm.objects()}
namespace = {"bpy": bpy, **{name: getattr(wm, name) for name in wm.__all__}}
printed = io.StringIO()
try:
    with contextlib.redirect_stdout(printed):
        exec(compile(Path(script).read_text(), script, "exec"), namespace)
except Exception:
    print(printed.getvalue())
    traceback.print_exc()
    print("EDIT SCRIPT FAILED: nothing saved")
    sys.exit(1)
# What the edit script printed, for step.py to show (Blender's own log hides it otherwise).
(Path(out).resolve().parent / (Path(out).stem + "_printed.txt")).write_text(printed.getvalue())
after = wm.objects()
names = {item["name"] for item in after}
bpy.ops.wm.save_as_mainfile(filepath=str(Path(out).resolve()))
(Path(out).resolve().parent / "objects.json").write_text(json.dumps(after, indent=1))
with open(Path(out).resolve().parent / "tool_times.tsv", "a") as log:
    log.write(f"apply\t{time.time() - _started:.1f}\n")
print(f"saved {out}: {len(after)} environment meshes, +{len(names - before)} added, -{len(before - names)} removed")
# People against the place: dolls passing through shapes, feet off the surface under them (for step.py).
(Path(out).resolve().parent / (Path(out).stem + "_people.json")).write_text(json.dumps(wm.people_report(), indent=1))

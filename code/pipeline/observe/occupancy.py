#!/usr/bin/env python3
"""Occupancy coarse start: the agent's own point cloud, voxelized, occupied voxels greedily merged into boxes.

A plain automatic blockout for the ablations (no agent / coarse start). It uses exactly the measurements the
empty-start agent gets (agent/points.npz: static points, people removed, labels; z up, floor at z = 0) and nothing
else: no fitting to depth, no verification, no pruning, no completion.

    python occupancy.py --src PREPARE_ROOT --out COARSE_ROOT [--voxel 0.3] [--min-points 20] [--gpus 0,1] [--only F002,R104]

Per case (ROOT/<case>/ with data_ready.json in --src):

1. boxes: drop person / unlabelled points; a voxel (edge --voxel m, grid aligned to z = 0) is occupied when it holds at
   least --min-points points; occupied voxels are merged greedily (from each unused voxel: grow along x, then y, then z
   while the whole new row / layer is occupied and unused) into axis-aligned boxes; each box is then shrunk to the
   bounds of its own points (at least 5 cm thick, so a floor is not a whole voxel thick) and named by their majority
   label (occ_<label>_<n>, category <label>). Written to OUT/<case>/occupancy.json (outside agent/, so the agent
   never reads it).
2. scene: agent/ copied from --src (the empty start: camera, people, lights), the boxes added to step_0.blend with the
   agent's own wm.box (collection Environment/env_<label>, "agent" = False: these are the pipeline's shapes).
3. look_0/ (the round-0 diagnostic views) remade for the new start; agent/case.json and data_ready.json say
   "start": "coarse". Everything else in agent/ (points, query, summary, grids) is the empty start's, unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "agent" / "tools"
DROP = {"person", "?", "sky"}
MIN_THICK = 0.05  # m: the thinnest a box gets


def voxel_boxes(points: np.ndarray, labels: np.ndarray, names: list[str], voxel: float, min_points: int) -> tuple[list[dict], dict]:
    keep = ~np.isin(labels, [i for i, n in enumerate(names) if n in DROP])
    points, labels = points[keep], labels[keep]
    cells = np.floor(points / voxel).astype(np.int64)
    low = cells.min(axis=0)
    cells -= low
    shape = cells.max(axis=0) + 1
    flat = np.ravel_multi_index(cells.T, shape)
    ids, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    occupied_ids = ids[counts >= min_points]
    occ = np.zeros(shape, dtype=bool)
    occ[np.unravel_index(occupied_ids, shape)] = True

    used = np.zeros_like(occ)
    owner = np.full(shape, -1, dtype=np.int64)  # box index of each merged voxel
    cuts = []
    nx, ny, nz = shape
    for z0, y0, x0 in sorted((int(z), int(y), int(x)) for x, y, z in zip(*np.nonzero(occ))):
        if used[x0, y0, z0]:
            continue
        x1 = x0 + 1
        while x1 < nx and occ[x1, y0, z0] and not used[x1, y0, z0]:
            x1 += 1
        y1 = y0 + 1
        while y1 < ny and (occ[x0:x1, y1, z0] & ~used[x0:x1, y1, z0]).all():
            y1 += 1
        z1 = z0 + 1
        while z1 < nz and (occ[x0:x1, y0:y1, z1] & ~used[x0:x1, y0:y1, z1]).all():
            z1 += 1
        used[x0:x1, y0:y1, z0:z1] = True
        owner[x0:x1, y0:y1, z0:z1] = len(cuts)
        cuts.append((x0, y0, z0, x1, y1, z1))

    # Each box: tight bounds of its own points (at least MIN_THICK per axis, so a floor is not a voxel thick) and the
    # majority label of those points.
    box_of = owner[tuple(cells.T)]
    mine = box_of >= 0
    box_of, own_points, own_labels = box_of[mine], points[mine], labels[mine]
    lows = np.full((len(cuts), 3), np.inf)
    highs = np.full((len(cuts), 3), -np.inf)
    np.minimum.at(lows, box_of, own_points)
    np.maximum.at(highs, box_of, own_points)
    tally = np.zeros((len(cuts), len(names)), dtype=np.int64)
    np.add.at(tally, (box_of, own_labels), 1)
    boxes = []
    for index in range(len(cuts)):
        lo, hi = lows[index], highs[index]
        grow = np.maximum(MIN_THICK - (hi - lo), 0) / 2
        lo, hi = lo - grow, hi + grow
        boxes.append({"label": names[int(tally[index].argmax())], "center": [round(float(v), 4) for v in (lo + hi) / 2],
                      "size": [round(float(v), 4) for v in hi - lo]})
    numbers: dict[str, int] = {}
    for item in boxes:
        category = re.sub(r"[^a-z0-9]+", "_", item["label"].lower()).strip("_") or "misc"
        numbers[category] = numbers.get(category, 0) + 1
        item["category"] = category
        item["name"] = f"occ_{category}_{numbers[category]:03d}"
    stats = {"points_used": int(len(points)), "voxels_with_points": int(len(ids)), "voxels_occupied": int(occ.sum()),
             "boxes": len(boxes), "boxes_by_category": dict(sorted(numbers.items(), key=lambda kv: -kv[1]))}
    return boxes, stats


BLENDER_SCRIPT = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[sys.argv.index("--") + 1])
import bpy, wm
boxes_path, out = sys.argv[sys.argv.index("--") + 2:][:2]
for item in json.loads(Path(boxes_path).read_text())["boxes"]:
    wm.box(item["name"], center=item["center"], size=item["size"], category=item["category"])["agent"] = False
bpy.ops.wm.save_as_mainfile(filepath=out)
print(f"occupancy start: {len(wm.objects())} environment meshes")
'''


def build_case(src: Path, out: Path, voxel: float, min_points: int, gpu: str) -> dict:
    started = time.time()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copytree(src / "agent", out / "agent", ignore=shutil.ignore_patterns("step_0_coarse.blend"))
    agent = out / "agent"
    case = json.loads((agent / "case.json").read_text())

    data = np.load(agent / "points.npz")
    boxes, stats = voxel_boxes(data["P"], data["L"], [str(n) for n in data["names"]], voxel, min_points)
    (out / "occupancy.json").write_text(json.dumps({"voxel": voxel, "min_points": min_points, "stats": stats, "boxes": boxes}, indent=1))

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    script = out / "_occupancy_bl.py"
    script.write_text(BLENDER_SCRIPT)
    tmp = agent / "step_0.occupancy.blend"
    subprocess.run([str(TOOLS / "bl.sh"), "--background", str(agent / "step_0.blend"), "--python", str(script), "--",
                    str(TOOLS), str(out / "occupancy.json"), str(tmp)], check=True, capture_output=True, env=env)
    script.unlink()
    tmp.replace(agent / "step_0.blend")
    for leftover in agent.glob("step_0.blend[0-9]"):
        leftover.unlink()

    run = Path(case["run"])
    shutil.rmtree(agent / "look_0")
    subprocess.run([sys.executable, str(TOOLS / "views.py"), str(agent / "step_0.blend"), str(agent / "look_0"), "--video", case["video"],
                    "--masks", str(run / "shot01" / "masks.npz")], check=True, capture_output=True, env=env)
    subprocess.run([sys.executable, str(TOOLS / "maps.py"), str(run), str(agent / "look_0" / "objects.json"), str(agent / "look_0" / "maps.jpg")],
                   check=True, capture_output=True, env=env)

    (agent / "case.json").write_text(json.dumps({**case, "start": "coarse"}))
    ready = json.loads((src / "data_ready.json").read_text())
    ready.update({"ready": datetime.now().astimezone().isoformat(timespec="seconds"), "start": "coarse", "agent_only": False,
                  "coarse": {"method": "occupancy", "voxel": voxel, "min_points": min_points, "boxes": stats["boxes"],
                             "from": str(src)}})
    (out / "data_ready.json").write_text(json.dumps(ready, indent=1))
    return {"state": "ready", "boxes": stats["boxes"], "seconds": round(time.time() - started, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="the empty-start prepare root (ROOT/<case>/data_ready.json)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voxel", type=float, default=0.3)
    parser.add_argument("--min-points", type=int, default=20)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--only", default="", help="comma-separated case codes")
    parser.add_argument("--force", action="store_true", help="rebuild cases already ready")
    args = parser.parse_args()
    src_root, out_root = args.src.resolve(), args.out.resolve()
    # --src is only read; cases are rebuilt (rmtree) under --out, which must not be --src or inside / around it.
    if out_root == src_root or src_root in out_root.parents or out_root in src_root.parents:
        raise SystemExit(f"--out {out_root} must be separate from --src {src_root}")
    only = [c for c in args.only.split(",") if c]
    cases = only or sorted(d.name for d in src_root.iterdir() if d.is_dir() and (d / "data_ready.json").is_file())
    missing = [c for c in cases if not (src_root / c / "data_ready.json").is_file()]
    if missing:
        raise SystemExit(f"not prepared in {src_root}: {missing}")
    out_root.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "coarse_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    gpus: queue.Queue = queue.Queue()
    for gpu in args.gpus.split(","):
        gpus.put(gpu)

    def one(code: str) -> None:
        out = out_root / code
        ready = out / "data_ready.json"
        if ready.exists() and not args.force:
            coarse = json.loads(ready.read_text()).get("coarse", {})
            if coarse.get("voxel") == args.voxel and coarse.get("min_points") == args.min_points:
                print(f"{code}: ready, kept", flush=True)
                return
        gpu = gpus.get()
        try:
            status[code] = build_case(src_root / code, out, args.voxel, args.min_points, gpu)
        except Exception as error:
            detail = error.stderr.decode(errors="replace")[-1500:] if isinstance(error, subprocess.CalledProcessError) and error.stderr else ""
            status[code] = {"state": "failed", "error": f"{type(error).__name__}: {error}"}
            out.mkdir(parents=True, exist_ok=True)
            (out / "prepare_error.txt").write_text(traceback.format_exc() + "\n" + detail)
        finally:
            gpus.put(gpu)
            status_path.write_text(json.dumps(status, indent=1))
        print(f"{code}: {status[code]}", flush=True)

    started = time.time()
    with ThreadPoolExecutor(gpus.qsize()) as pool:
        list(pool.map(one, cases))
    failed = [c for c in cases if status.get(c, {}).get("state") == "failed"]
    print(f"{len(cases)} cases in {time.time() - started:.0f} s; failed: {failed or 'none'}; status in {status_path}")


if __name__ == "__main__":
    main()

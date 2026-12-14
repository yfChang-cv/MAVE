#!/usr/bin/env python3
"""One GPU's data preparation worker: the models are loaded once, then videos are prepared one after another.

    python worker.py --gpu 0 --out ROOT VIDEO [VIDEO ...]       (run.py starts one per GPU)

Same stages and outputs as run.prepare_one (pipeline/fuse → pack.py), but fuse and its three
pipeline runs (base, world, final) happen inside this process instead of one new process each, so DA3, SAM 3,
SAM 3D Body, Pi3, Mask2Former, ViTPose, RT-DETR and DINOv2 load once per worker (about 85 s) instead of up to
three times per video. Videos are claimed through ROOT/<name>/.claim, so several workers share one list.

solve.install() patches core / detectors functions for every run; the patches would pile up in
one process. So every module of the pipeline is snapshotted right after import (before any patch), and restored
before each run; the model caches (_MODELS, _PI3, _SEGMENTER ...) are kept across videos.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import runpy
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE / "perception"
TOOLS = PIPELINE / "fuse" / "tools"
for path in (PIPELINE / "fuse", TOOLS, PIPELINE / "core", PIPELINE):
    sys.path.insert(0, str(path))
KEEP = {"_MODELS", "_PI3", "_SEGMENTER", "_MODEL"}  # model caches: loaded once, kept across videos


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Snapshot:
    """The module-level state of every pipeline module, to put back before each run (except the model caches)."""

    def __init__(self):
        root = str(PIPELINE)
        self.modules = {name: dict(module.__dict__) for name, module in sys.modules.items()
                        if getattr(module, "__file__", None) and str(module.__file__).startswith(root)}
        self.lists = {}
        import solve

        for name in ("APPLIED", "GEOMETRY", "KEY_CALLS"):
            self.lists[name] = getattr(solve, name)

    def restore(self) -> None:
        for name, saved in self.modules.items():
            module = sys.modules[name]
            for key in list(module.__dict__):
                if key not in saved and key not in KEEP:
                    del module.__dict__[key]
            for key, value in saved.items():
                if key not in KEEP:
                    module.__dict__[key] = value
        for value in self.lists.values():
            value.clear()
        import solve

        solve.SHOT.clear()


def load_models() -> dict:
    import torch

    import people_pose
    import people
    import scene_eval
    import scene_objects
    import detectors as v2

    times = {}
    for name, load in (("DA3", v2.da3), ("SAM 3", people.sam3), ("SAM 3D Body", people.body), ("Pi3", scene_eval.pi3),
                       ("Mask2Former", scene_objects.segmenter), ("ViTPose", people_pose.model), ("RT-DETR", v2.detr), ("DINOv2", v2.dino)):
        tick = time.time()
        load()
        torch.cuda.synchronize()
        times[name] = round(time.time() - tick, 1)
    return times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--render-final", action="store_true", help="also fuse's final video, silhouettes and compare video")
    parser.add_argument("--start", choices=["empty", "coarse"], default="empty", help="the agent's starting scene (pack.py)")
    parser.add_argument("--agent-only", action="store_true",
                        help="fuse --agent-only: stages 1-2 and the .blend only (no coarse scene, no final refit); empty start")
    args = parser.parse_args()
    started = time.time()
    import auto  # noqa: F401  (everything fuse imports, so the snapshot covers it)
    import fuse
    import model  # noqa: F401
    import proposer  # noqa: F401
    import scene_fuse  # noqa: F401
    import solve
    from detail_eval import score  # noqa: F401

    snapshot = Snapshot()
    loads = load_models()
    ready_at = time.time()
    print(f"[worker gpu {args.gpu}] models loaded in {ready_at - started:.0f} s {loads}", flush=True)
    worker_log = {"gpu": args.gpu, "started": now(), "load_seconds": round(ready_at - started, 1), "loads": loads, "videos": []}

    def run(video: Path, cache: Path, edits: list[dict], out: Path, gpu: str, render: bool = False) -> Path:
        """fuse.run, in this process: run.sh → solve.main, with the models already loaded.

        The final run (render=True) only builds the .blend: the agent data needs the scene, not fuse's video,
        silhouette pass and compare video (about 90 s of a 400-frame video); --render-final keeps them."""
        out.mkdir(parents=True, exist_ok=True)
        (out / "edits.json").write_text(json.dumps({"edits": edits}, ensure_ascii=False))
        snapshot.restore()
        fuse.run = run  # fuse is a pipeline module too: the restore put back its own (subprocess) run
        argv = ["solve.py", str(video), "--cache", str(cache), "--edits", str(out / "edits.json"), "--output", str(out)]
        saved = sys.argv
        sys.argv = argv + ([] if render and args.render_final else ["--no-render"])
        try:
            with open(out / "run.log", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                solve.main()
                if render and not args.render_final:
                    build_blend(out / video.stem)
        finally:
            sys.argv = saved
        return out / video.stem

    def build_blend(video_dir: Path) -> None:
        """Each shot's .blend, as the render would save it (the build script saves before it renders), not rendered."""
        import whitemodel as v4

        for shot_dir in sorted(video_dir.glob("shot*")):
            payload = json.loads((shot_dir / "scene.json").read_text())
            build = shot_dir / "_build_scene.json"
            build.write_text(json.dumps({**payload, "render": False}))
            env = {**os.environ, "LD_LIBRARY_PATH": ":".join(filter(None, ["/usr/lib/x86_64-linux-gnu", os.environ.get("LD_LIBRARY_PATH")]))}
            with open(shot_dir / "blender.log", "w") as log:
                subprocess.run([v4.BLENDER, "--background", "--python", str(v4.BUILD), "--", str(build), str(shot_dir / f"{payload['name']}.blend"),
                                str(shot_dir / "_frames")], check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
            build.unlink()

    fuse.run = run
    root = args.out.resolve()
    # Keep given path stem (symlink name / clip_id); do not resolve before .stem.
    for video in (Path(v) for v in args.videos):
        work = root / video.stem
        work.mkdir(parents=True, exist_ok=True)
        if (work / "data_ready.json").exists():
            continue
        try:
            os.mkdir(work / ".claim")  # one worker per video
        except FileExistsError:
            continue
        entry = {"video": video.stem, "started": now()}
        tick = time.time()
        try:
            run_dir = work / "pipeline" / "final" / video.stem
            blend = run_dir / "shot01" / f"{video.stem}_shot01.blend"
            (work / "case.json").write_text(json.dumps({"video": str(video), "run": str(run_dir)}))
            if not blend.exists():
                sys.argv = ["fuse.py", str(video), "--cache", str(work / "cache"), "--work", str(work / "pipeline"), "--gpu", args.gpu] + (["--agent-only"] if args.agent_only else [])
                with open(work / "pipeline.log", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    fuse.main()
            entry["1 pipeline"] = round(time.time() - tick, 1)
            entry["pipeline_stages"] = json.loads((work / "pipeline" / "fuse_log.json").read_text())["times"]
            tick2 = time.time()
            # pack.py and its tools (maps, query, locate) in this process: no new Python per tool
            os.environ["WB_IN_PROCESS"] = "1"
            saved = sys.argv
            sys.argv = [str(HERE / "pack.py"), str(run_dir), str(blend), str(video), str(work / "agent"), "--start", args.start]
            try:
                with open(work / "agent_data.log", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    runpy.run_path(str(HERE / "pack.py"), run_name="__main__")
            finally:
                sys.argv = saved
                os.environ.pop("WB_IN_PROCESS", None)
            entry["2 agent data"] = round(time.time() - tick2, 1)
            report = json.loads((run_dir / "report.json").read_text())
            entry["source"] = {key: report[key] for key in ("frames", "width", "height", "fps")}
            entry["shots"] = len(report["shots"])
            entry["finished"] = now()
            entry["seconds"] = round(time.time() - tick, 1)
            (work / "prepare_log.json").write_text(json.dumps({**entry, "gpu": args.gpu, "worker_load_seconds": worker_log["load_seconds"],
                                                               "stages": {k: entry[k] for k in ("1 pipeline", "2 agent data")}}, indent=1))
            (work / "data_ready.json").write_text(json.dumps({"ready": entry["finished"], "run": str(run_dir), "blend": str(blend), "start": args.start,
                                                              "agent_only": args.agent_only, "source": entry["source"], "shots": entry["shots"]}, indent=1))
            entry["state"] = "ready" if entry["shots"] == 1 else f"ready, {entry['shots']} shots: only shot 1 prepared"
        except Exception as error:  # one failed video does not stop the worker
            entry.update(state="failed", error=f"{type(error).__name__}: {error}", seconds=round(time.time() - tick, 1))
            (work / "prepare_error.txt").write_text(traceback.format_exc())
        worker_log["videos"].append(entry)
        (root / f"worker_gpu{args.gpu}.json").write_text(json.dumps(worker_log, indent=1))
        print(f"[worker gpu {args.gpu}] {video.stem}: {entry['state']} in {entry['seconds']:.0f} s", flush=True)
    worker_log["finished"] = now()
    (root / f"worker_gpu{args.gpu}.json").write_text(json.dumps(worker_log, indent=1))


if __name__ == "__main__":
    main()

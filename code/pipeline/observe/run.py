#!/usr/bin/env python3
"""Data preparation (all the scripted steps of MAVE), for many videos at once: everything the agent then queries.

    python run.py VIDEO [VIDEO ...] --out ROOT [--gpus 0,1,2,3]
    python run.py --list videos.txt --out ROOT [--gpus 0,1,2,3]      one video path per line

Per video, into ROOT/<video name>/ (the WORK that agent/run.py takes):

1. pipeline [pipeline/fuse]: perception (DA3, SAM 3, SAM 3D Body, Mask2Former), world solve, people fixes,
   structure, objects, prune; the coarse white model pipeline/final/<name>/shot01/<name>_shot01.blend.
   Perception is cached in cache/. About 7 min for 400 frames on one GPU, from scratch.
2. agent data [pack.py]: agent/ (step_0.blend, points.npz, look_0/, query/, summary.json, grid frames),
   made with the agent's own tools (../agent/tools). About 25 s. --start empty (default): step_0.blend is the
   actors only: the camera, the people, the moving vehicles and the lights (no floor; the coarse scene kept as
   step_0_coarse.blend);
   --start coarse: the pipeline's whole coarse white model.
   --agent-only (with --start empty): only what that start needs. fuse stops after the people / world fixes and
   builds the .blend of that run (pipeline/final/<name> is a copy of it): no scene construction, no final refit, no
   render. The agent gets the same actors and measurements; the coarse white model and its videos are not made.

One worker per GPU (worker.py): it loads the models once (about 85 s) and then prepares videos one after another,
claiming them from the whole list (worker logs: ROOT/worker_gpu<N>.log / .json). --per-process instead starts a
new process per video and per pipeline run, as fuse does on its own. A video whose data is complete (data_ready.json) is skipped, so a stopped batch
resumes; a video that fails is recorded (prepare_error.txt) and the rest go on. Times per stage in
WORK/prepare_log.json; one entry per video in ROOT/prepare_status.json. Single shot only: a video the pipeline
cuts into several shots is marked, and only its first shot is prepared.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
PIPELINE = HERE / "perception"


def load_env() -> None:
    """The variables env.sh sets, into this process and every stage it starts."""
    out = subprocess.run(["bash", "-c", f"source {RELEASE / 'env.sh'} && env -0"], capture_output=True, check=True).stdout
    os.environ.update(dict(item.split("=", 1) for item in out.decode().split("\0") if "=" in item))


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def prepare_one(video: Path, work: Path, gpu: str, start: str = "empty", agent_only: bool = False) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    log = {"video": str(video), "gpu": gpu, "started": now(), "stages": {}}
    run = work / "pipeline" / "final" / video.stem
    blend = run / "shot01" / f"{video.stem}_shot01.blend"
    (work / "case.json").write_text(json.dumps({"video": str(video), "run": str(run)}))

    tick = time.time()
    if not blend.exists():
        with open(work / "pipeline.log", "w") as out:
            subprocess.run([os.environ["WB_PYTHON"], str(PIPELINE / "fuse" / "fuse.py"), str(video), "--cache", str(work / "cache"),
                            "--work", str(work / "pipeline"), "--gpu", gpu] + (["--agent-only"] if agent_only else []), stdout=out, stderr=subprocess.STDOUT, check=True, env=env)
    log["stages"]["1 pipeline"] = round(time.time() - tick, 1)
    report = json.loads((run / "report.json").read_text())
    log["source"] = {key: report[key] for key in ("frames", "width", "height", "fps")}
    log["shots"] = len(report["shots"])

    tick = time.time()
    with open(work / "agent_data.log", "w") as out:
        subprocess.run([os.environ["WB_PYTHON"], str(HERE / "pack.py"), str(run), str(blend), str(video), str(work / "agent"), "--start", start],
                       stdout=out, stderr=subprocess.STDOUT, check=True, env=env)
    log["stages"]["2 agent data"] = round(time.time() - tick, 1)
    log["finished"] = now()
    (work / "prepare_log.json").write_text(json.dumps(log, indent=1))
    (work / "data_ready.json").write_text(json.dumps({"ready": log["finished"], "run": str(run), "blend": str(blend), "start": start, "agent_only": agent_only,
                                                      "source": log["source"], "shots": log["shots"]}, indent=1))
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", type=Path, nargs="*")
    parser.add_argument("--list", type=Path, help="a text file, one video path per line (# for comments)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--start", choices=["empty", "coarse"], default="empty",
                        help="the agent's starting scene: empty (floor, people, camera; default) or coarse (the pipeline's white model)")
    parser.add_argument("--agent-only", action="store_true",
                        help="only what the empty-start agent needs: perception, world solve, people fixes and the .blend of "
                             "that run (no coarse scene construction, no final refit or render); needs --start empty")
    parser.add_argument("--per-process", action="store_true",
                        help="a new process per video and per pipeline run (models reload each time); default: one worker per GPU")
    args = parser.parse_args()
    if args.agent_only and args.start != "empty":
        raise SystemExit("--agent-only builds no coarse scene: use it with --start empty")
    videos = list(args.videos)
    if args.list:
        videos += [Path(line.strip()) for line in args.list.read_text().splitlines() if line.strip() and not line.startswith("#")]
    # Keep the given path (e.g. symlink named by clip_id). Do NOT resolve before
    # taking .stem — resolve would follow to the real file and collide on names
    # like 0006.mp4. is_file() still follows the symlink for existence checks.
    videos = [Path(video) for video in videos]
    stems = [video.stem for video in videos]
    if len(set(stems)) != len(stems):
        raise SystemExit("two videos have the same name; each one's WORK is ROOT/<name>")
    missing = [str(video) for video in videos if not video.is_file()]
    if missing:
        raise SystemExit(f"missing videos: {missing}")
    load_env()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    gpus: queue.Queue = queue.Queue()
    for gpu in args.gpus.split(","):
        gpus.put(gpu)
    workers = gpus.qsize()
    status_path = root / "prepare_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}

    def one(video: Path) -> None:
        work = root / video.stem
        if (work / "data_ready.json").exists():
            status[video.stem] = {**status.get(video.stem, {}), "state": status.get(video.stem, {}).get("state", "ready")}
            print(f"{video.stem}: data ready, kept", flush=True)
            return
        gpu = gpus.get()
        try:
            log = prepare_one(video, work, gpu, args.start, args.agent_only)
            state = "ready" if log["shots"] == 1 else f"ready, {log['shots']} shots: only shot 1 prepared"
            status[video.stem] = {"state": state, "work": str(work), **log["stages"]}
        except Exception as error:  # one failed video does not stop the batch
            status[video.stem] = {"state": "failed", "work": str(work), "error": f"{type(error).__name__}: {error}"}
            (work / "prepare_error.txt").write_text(traceback.format_exc())
        finally:
            gpus.put(gpu)
            status_path.write_text(json.dumps(status, indent=1))
        print(f"{video.stem}: {status[video.stem]}", flush=True)

    started = time.time()
    if args.per_process:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, videos))
    else:
        # one worker per GPU, models loaded once each; the workers claim videos from the whole list
        for video in videos:
            claim = root / video.stem / ".claim"
            if claim.exists() and not (root / video.stem / "data_ready.json").exists():
                claim.rmdir()  # left by a stopped batch
        procs = []
        for gpu in args.gpus.split(","):
            log = open(root / f"worker_gpu{gpu}.log", "w")
            procs.append(subprocess.Popen([os.environ["WB_PYTHON"], str(HERE / "worker.py"), "--gpu", gpu, "--out", str(root), "--start", args.start]
                                          + (["--agent-only"] if args.agent_only else [])
                                          + [str(v) for v in videos],
                                          stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}))
        for proc in procs:
            proc.wait()
        for video in videos:
            work = root / video.stem
            if (work / "prepare_log.json").exists() and (work / "data_ready.json").exists():
                log = json.loads((work / "prepare_log.json").read_text())
                state = "ready" if log.get("shots", 1) == 1 else f"ready, {log['shots']} shots: only shot 1 prepared"
                status[video.stem] = {"state": state, "work": str(work), "seconds": log.get("seconds"), **log.get("stages", {})}
            else:
                error = (work / "prepare_error.txt").read_text().strip().splitlines()[-1] if (work / "prepare_error.txt").exists() else "no result"
                status[video.stem] = {"state": "failed", "work": str(work), "error": error}
        status_path.write_text(json.dumps(status, indent=1))
    failed = [name for name, item in status.items() if item["state"] == "failed"]
    print(f"{len(videos)} videos in {time.time() - started:.0f} s; failed: {failed or 'none'}; status in {status_path}")


if __name__ == "__main__":
    main()

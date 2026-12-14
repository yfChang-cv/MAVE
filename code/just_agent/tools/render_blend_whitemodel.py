#!/usr/bin/env python3
"""Post-render unfinished agent cases: scene.blend → frames/ → whitemodel.mp4.

Runs outside Blender. Launches Blender headless with an inline render script.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

BLENDER = Path(os.environ.get("BLENDER", "blender"))
FFMPEG = Path(os.environ.get("FFMPEG", "ffmpeg"))
PY = Path(os.environ.get("WB_PYTHON", sys.executable))

BLENDER_INLINE = r'''
import bpy, os, sys
from pathlib import Path
out = Path(os.environ["WB_OUT"])
frames = out / "frames_post"
frames.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
# GPU Cycles: OptiX first (override with WB_CYCLES_BACKEND=cuda|optix)
prefs = bpy.context.preferences.addons["cycles"].preferences
backend = (os.environ.get("WB_CYCLES_BACKEND") or "optix").strip().lower()
kinds = ["CUDA", "OPTIX"] if backend == "cuda" else ["OPTIX", "CUDA"]
chosen = None
for kind in kinds:
    try:
        prefs.compute_device_type = kind
        if hasattr(prefs, "refresh_devices"):
            prefs.refresh_devices()
        else:
            prefs.get_devices()
    except Exception:
        continue
    devs = [d for d in prefs.devices if d.type == kind]
    if not devs:
        continue
    chosen = kind
    # Enable only the first device of this backend (CVD already isolates the card).
    seen = 0
    for d in prefs.devices:
        if d.type == kind:
            d.use = (seen == 0)
            seen += 1
        else:
            d.use = False
    scene.cycles.device = "GPU"
    break
print(f"[post_render] cycles_backend={chosen} CVD={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
scene.render.engine = "CYCLES"
scene.cycles.samples = int(os.environ.get("WB_SAMPLES", "12"))
scene.cycles.use_denoising = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.resolution_percentage = 100
if os.environ.get("WB_SIZE"):
    w, h = os.environ["WB_SIZE"].split()
    scene.render.resolution_x = int(w)
    scene.render.resolution_y = int(h)
if os.environ.get("WB_FPS"):
    scene.render.fps = int(round(float(os.environ["WB_FPS"])))
    scene.render.fps_base = 1.0
if os.environ.get("WB_FRAME_END"):
    scene.frame_start = 1
    scene.frame_end = int(os.environ["WB_FRAME_END"])
# ensure camera
if scene.camera is None:
    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    if cams:
        scene.camera = cams[0]
    else:
        raise SystemExit("no camera in blend")
scene.render.filepath = str(frames / "frame_")
print(f"[post_render] res={scene.render.resolution_x}x{scene.render.resolution_y} "
      f"fps={scene.render.fps} frames={scene.frame_start}-{scene.frame_end} cam={scene.camera.name}")
bpy.ops.render.render(animation=True)
print("[post_render] animation done")
'''


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def probe_video(path: Path) -> dict:
    code = (
        "import cv2,json,sys; "
        "c=cv2.VideoCapture(sys.argv[1]); "
        "n=int(c.get(cv2.CAP_PROP_FRAME_COUNT)); "
        "w=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)); "
        "h=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)); "
        "fps=float(c.get(cv2.CAP_PROP_FPS) or 24); "
        "print(json.dumps({'n':n,'w':w,'h':h,'fps':fps}))"
    )
    out = subprocess.check_output([str(PY), "-c", code, str(path)], text=True).strip()
    return json.loads(out)


def find_ffmpeg() -> str:
    if FFMPEG.is_file():
        return str(FFMPEG)
    which = subprocess.run(["bash", "-lc", "command -v ffmpeg"], capture_output=True, text=True)
    if which.returncode == 0 and which.stdout.strip():
        return which.stdout.strip()
    raise FileNotFoundError("ffmpeg not found (set FFMPEG or put ffmpeg on PATH)")


def render_one(case_dir: Path, gpu: str, samples: int, force: bool = False) -> dict:
    case_dir = case_dir.resolve()
    blend = case_dir / "scene.blend"
    video = case_dir / "video.mp4"
    row = {"case": case_dir.name, "gpu": gpu, "started": utc(), "force": force}
    if not blend.is_file():
        row.update(status="skip_no_blend", finished=utc())
        return row
    mp4_existing = case_dir / "whitemodel.mp4"
    if (
        not force
        and mp4_existing.is_file()
        and mp4_existing.stat().st_size > 1000
    ):
        row.update(status="skip_exists", finished=utc())
        return row
    if force and mp4_existing.is_file():
        mp4_existing.unlink()

    meta = probe_video(video) if video.is_file() else {"n": 0, "w": 1280, "h": 720, "fps": 24.0}
    # even dims for x264
    w = meta["w"] - (meta["w"] % 2)
    h = meta["h"] - (meta["h"] % 2)
    n = max(1, int(meta["n"]))
    fps = float(meta["fps"] or 24.0)

    frames = case_dir / "frames_post"
    if frames.exists():
        import shutil
        shutil.rmtree(frames)
    frames.mkdir(parents=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["WB_OUT"] = str(case_dir)
    env["WB_SIZE"] = f"{w} {h}"
    env["WB_FPS"] = str(fps)
    env["WB_FRAME_END"] = str(n)
    env["WB_SAMPLES"] = str(samples)
    # Same OptiX/CUDA JIT caches as env.sh / application (avoid cold compile per case).
    user_root = Path(os.environ.get("WB_USER_ROOT", os.path.expanduser("~")))
    optix_cache = Path(env.get("OPTIX_CACHE_PATH") or (user_root / "cache" / "optix_cache"))
    cuda_cache = Path(env.get("CUDA_CACHE_PATH") or (user_root / "cache" / "nv_compute_cache"))
    optix_cache.mkdir(parents=True, exist_ok=True)
    cuda_cache.mkdir(parents=True, exist_ok=True)
    env["OPTIX_CACHE_PATH"] = str(optix_cache)
    env["CUDA_CACHE_PATH"] = str(cuda_cache)
    env.setdefault("CUDA_CACHE_MAXSIZE", "4294967296")
    script = case_dir / "_post_render_bl.py"
    script.write_text(BLENDER_INLINE)

    log_path = case_dir / "post_render.log"
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        log.write(f"[post_render] case={case_dir.name} gpu={gpu} size={w}x{h} n={n} fps={fps}\n")
        log.flush()
        proc = subprocess.run(
            [str(BLENDER), "-b", str(blend), "--python", str(script)],
            cwd=str(case_dir),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    render_s = time.perf_counter() - t0
    pngs = sorted(frames.glob("frame_*.png"))
    if proc.returncode != 0 or not pngs:
        row.update(status="render_fail", rc=proc.returncode, n_pngs=len(pngs), render_s=round(render_s, 3), finished=utc())
        return row

    ff = find_ffmpeg()
    mp4 = case_dir / "whitemodel.mp4"
    # Blender names frame_0001.png etc; use glob sequence via concat or pattern
    # Prefer start_number from first frame
    first = pngs[0].name
    # frame_XXXX.png
    import re
    m = re.search(r"(\d+)\.png$", first)
    start = int(m.group(1)) if m else 1
    pattern = str(frames / "frame_%04d.png")
    cmd = [
        ff, "-y",
        "-framerate", str(fps),
        "-start_number", str(start),
        "-i", pattern,
        "-frames:v", str(len(pngs)),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(mp4),
    ]
    enc = subprocess.run(cmd, capture_output=True, text=True)
    if enc.returncode != 0 or not mp4.is_file():
        row.update(status="ffmpeg_fail", stderr=enc.stderr[-500:], render_s=round(render_s, 3), finished=utc())
        return row

    # annotate run.json if present
    run_path = case_dir / "run.json"
    if run_path.is_file():
        try:
            run = json.loads(run_path.read_text())
            run["post_render"] = {
                "finished": utc(),
                "gpu": gpu,
                "samples": samples,
                "n_pngs": len(pngs),
                "render_s": round(render_s, 3),
                "whitemodel.mp4": True,
                "source_blend": "scene.blend",
            }
            run.setdefault("output_exists", {})["whitemodel.mp4"] = True
            run_path.write_text(json.dumps(run, indent=2) + "\n")
        except Exception:
            pass

    row.update(
        status="ok",
        rc=0,
        n_pngs=len(pngs),
        render_s=round(render_s, 3),
        mp4=str(mp4),
        mp4_bytes=mp4.stat().st_size,
        finished=utc(),
    )
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help=".../agent_only/<model>")
    ap.add_argument("--gpus", default="1,2,3,4,5,6,7")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--only", default="", help="comma cases")
    args = ap.parse_args()

    only = [x.strip() for x in args.only.split(",") if x.strip()] or None
    cases = []
    for d in sorted(args.root.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        if only and d.name not in only:
            continue
        if (d / "scene.blend").is_file():
            cases.append(d)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not cases:
        print(json.dumps({"event": "empty", "root": str(args.root)}))
        return 0

    print(json.dumps({"event": "post_render_start", "n": len(cases), "cases": [c.name for c in cases], "gpus": gpus}), flush=True)
    results = []
    # assign round-robin GPUs; run up to len(gpus) concurrent
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = {}
        for i, case in enumerate(cases):
            gpu = gpus[i % len(gpus)]
            futs[ex.submit(render_one, case, gpu, args.samples)] = case.name
        for fut in as_completed(futs):
            row = fut.result()
            results.append(row)
            print(json.dumps({"event": "case_done", **row}, ensure_ascii=False), flush=True)

    out = args.root / "_batch" / "post_render_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"finished": utc(), "results": results}
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "post_render_done", "summary": str(out), "ok": sum(1 for r in results if r.get("status") == "ok")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

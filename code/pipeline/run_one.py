#!/usr/bin/env python3
"""Run one GT50 pipeline case via MAVE agent + dsh|codex|claude harness."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shared"))
from util import (  # noqa: E402
    guard_out_root,
    key_fingerprint,
    load_env_file,
    load_paths,
    out_dir,
    resolve_key_file,
    wipe_dir,
    write_json,
)
from timing_util import load_blender_tsv_with_cmd, split_wall  # noqa: E402

AW = ROOT / "agent" / "run.py"
DSH_HARNESS = ROOT / "harness" / "dsh" / "agent.sh"
CODEX_HARNESS = ROOT / "harness" / "codex" / "agent.sh"
CLAUDE_HARNESS = ROOT / "harness" / "claude" / "agent.sh"
WRAP = ROOT / "shared" / "blender_wrap" / "blender"

HARNESS_MAP = {
    "dsh": DSH_HARNESS,
    "codex": CODEX_HARNESS,
    "claude": CLAUDE_HARNESS,
}


def main() -> int:
    paths = load_paths()
    py = Path(paths["wb_python"])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True)
    ap.add_argument(
        "--harness",
        choices=("dsh", "codex", "claude"),
        default="dsh",
    )
    ap.add_argument(
        "--model",
        default="",
        help="default: deepseek-flash (dsh), claude-opus-5-5 (claude), or CODEX_MODEL",
    )
    ap.add_argument("--data-root", type=Path, default=Path(paths["data_gt50"]))
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--target", type=float, default=900.0)
    ap.add_argument("--limit", type=float, default=1800.0)
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--formal", action="store_true")
    args = ap.parse_args()

    if args.model:
        model = args.model
    elif args.harness == "dsh":
        model = "deepseek-flash"
    elif args.harness == "claude":
        model = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
    else:
        model = os.environ.get("CODEX_MODEL", "")
    if not model:
        print("--model required for codex (or set CODEX_MODEL)", file=sys.stderr)
        return 2

    env_file = args.env_file or resolve_key_file(
        "pipeline", args.harness, model, formal=args.formal
    )
    load_env_file(env_file)
    fp = key_fingerprint(env_file)

    out_root = (args.out_root or out_dir("pipeline", args.harness, model, formal=args.formal)).resolve()
    try:
        guard_out_root(out_root, formal=args.formal)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 2
    work = args.data_root / args.case
    if not (work / "data_ready.json").is_file():
        print(f"missing prepare {work}", file=sys.stderr)
        return 2

    dest = out_root / args.case
    if (dest / "run.json").is_file() and (dest / "whitemodel.mp4").is_file() and not args.force:
        print(json.dumps({"status": "skip_done", "out": str(dest)}))
        return 0
    if dest.exists():
        wipe_dir(dest)

    harness = HARNESS_MAP[args.harness]
    os.chmod(harness, 0o755)
    agent_cmd = f"{harness} {{prompt_file}} {{work}} {{gpu}}"

    env = os.environ.copy()
    env["PATH"] = f"{WRAP.parent}:{env.get('HOME','')}/.local/bin:" + env.get("PATH", "")
    env["MAVE_CODE"] = str(ROOT)
    env["BLENDER"] = str(WRAP)
    env["BLENDER_BIN"] = str(WRAP)
    env["WHITEBOX_BLENDER_REAL"] = paths["blender_real"]
    env["WHITEBOX_BLENDER_TIMES"] = str(dest / "blender_times.tsv")
    env["WHITEBOX_CYCLES_GPU_PY"] = str(ROOT / "agent" / "tools" / "cycles_gpu.py")
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["WHITEBOX_GPU"] = str(args.gpu)
    if paths.get("dsh_bin"):
        env["DSH_BIN"] = paths["dsh_bin"]
    if paths.get("wb_python"):
        env["WB_PYTHON"] = paths["wb_python"]
    env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu" + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    if args.harness == "dsh":
        env["WHITEBOX_DSH_ENV"] = str(env_file)
        env["DEEPSEEK_MODEL"] = model
    elif args.harness == "claude":
        env["WHITEBOX_CLAUDE_ENV"] = str(env_file)
        env["CLAUDE_MODEL"] = model
        env["ANTHROPIC_MODEL"] = model
    else:
        env["WHITEBOX_CODEX_ENV"] = str(env_file)
        env["CODEX_MODEL"] = model
        env["OPENROUTER_MODEL"] = model

    log_dir = out_root / "_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{args.case}.log"
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        log.write(
            f"[pipeline/run_one] case={args.case} harness={args.harness} model={model} "
            f"gpu={args.gpu} env={env_file} key={fp.get('key_prefix')}...\n"
        )
        log.flush()
        proc = subprocess.run(
            [
                str(py), str(AW), str(work),
                "--out", str(out_root.resolve()),
                "--run-id", args.case,
                "--name", model,
                "--gpu", str(args.gpu),
                "--target", str(args.target),
                "--limit", str(args.limit),
                "--agent-cmd", agent_cmd,
            ],
            stdout=log, stderr=subprocess.STDOUT, env=env,
        )
    wall = time.perf_counter() - t0

    row = {
        "task": "pipeline",
        "harness": args.harness,
        "model": model,
        "case": args.case,
        "gpu": args.gpu,
        "rc": proc.returncode,
        "wall_s": round(wall, 3),
        "status": "ok" if proc.returncode == 0 and (dest / "whitemodel.mp4").is_file() else "failed",
        "out": str(dest),
        "env_file": str(env_file),
        "key_prefix": fp.get("key_prefix"),
    }

    tsv = load_blender_tsv_with_cmd(dest / "blender_times.tsv")
    agent_tsv = dest / "agent" / "blender_times.tsv"
    if agent_tsv.is_file():
        extra = load_blender_tsv_with_cmd(agent_tsv)
        for k in ("render_final_s", "render_mid_s", "render_s", "render_all_s", "other_s"):
            tsv[k] = round(float(tsv.get(k) or 0) + float(extra.get(k) or 0), 3)
        for k in ("n_render_final", "n_render_mid", "n_render", "n_other"):
            tsv[k] = int(tsv.get(k) or 0) + int(extra.get(k) or 0)
        tsv["calls"] = list(tsv.get("calls") or []) + list(extra.get("calls") or [])
    split = split_wall(wall, tsv)

    run_json = dest / "run.json"
    if run_json.is_file():
        info = json.loads(run_json.read_text())
        sec = info.get("seconds") or {}
        row["agent_s"] = sec.get("agent")
        row["render_s"] = sec.get("render")
        row["ended"] = info.get("ended")
        row["render_final_s"] = split.get("render_final_s")
        row["render_mid_s"] = split.get("render_mid_s")
        info["mode"] = "pipeline"
        info["harness"] = args.harness
        info["wall_s"] = row["wall_s"]
        info["render_final_s"] = row["render_final_s"]
        info["render_mid_s"] = row["render_mid_s"]
        info["blender_tsv"] = {k: tsv[k] for k in tsv}
        run_json.write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str) + "\n")
        write_json(dest / "timing.json", {
            "task": "pipeline", "harness": args.harness, "model": model, "case": args.case,
            "status": row["status"], "wall_s": row["wall_s"],
            "agent_s": row.get("agent_s"), "render_s": row.get("render_s"),
            "render_final_s": row.get("render_final_s"), "render_mid_s": row.get("render_mid_s"),
            "ended": row.get("ended"), "env_file": str(env_file), "key_prefix": fp.get("key_prefix"),
            "blender_tsv": info["blender_tsv"], "out": str(dest),
        })
    else:
        write_json(dest / "timing.json", {
            "task": "pipeline", "harness": args.harness, "model": model, "case": args.case,
            "status": row["status"], "wall_s": row["wall_s"], **split, "out": str(dest),
        })

    print(json.dumps(row, ensure_ascii=False))
    return 0 if row["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

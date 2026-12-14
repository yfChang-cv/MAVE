#!/usr/bin/env python3
"""Run one pure-prompt case (isolated from pipeline agent tools)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent / "pipeline"
sys.path.insert(0, str(PIPELINE / "shared"))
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
from timing_util import load_blender_tsv_with_cmd, utc  # noqa: E402

DSH_HARNESS = PIPELINE / "harness" / "dsh" / "agent.sh"
CODEX_HARNESS = PIPELINE / "harness" / "codex" / "agent.sh"
CLAUDE_HARNESS = PIPELINE / "harness" / "claude" / "agent.sh"
WRAP = PIPELINE / "shared" / "blender_wrap" / "blender"
PROMPT_DEFAULT = HERE / "prompts" / "whitemodel.txt"
PIPELINE_TOOLS = PIPELINE / "agent" / "tools"
# Path fragments banned from PATH (isolation: no pipeline agent toolkit).
UPSTREAM_TOOLS = "agent/tools"

HARNESS_MAP = {
    "dsh": DSH_HARNESS,
    "codex": CODEX_HARNESS,
    "claude": CLAUDE_HARNESS,
}


def assert_isolation(env: dict, work: Path) -> None:
    path = env.get("PATH", "")
    for bad in (str(PIPELINE_TOOLS), UPSTREAM_TOOLS, "pipeline/agent/tools", "agent_work/tools"):
        if bad and bad in path:
            raise RuntimeError(f"just_agent isolation violated: PATH contains {bad}")
    for name in ("agent_tools", "step_0.blend", "data_ready.json", "AGENT_TASK.md", "BLENDER_AGENT_TOOLS_CARD.md"):
        if (work / name).exists() or (work / "agent" / name).exists():
            raise RuntimeError(f"just_agent isolation violated: workdir has {name}")


def fill_prompt(prompt_file: Path, case_dir: Path, fill_py: Path) -> str:
    if fill_py.is_file():
        return subprocess.check_output(
            [sys.executable, str(fill_py), str(case_dir), "--prompt", str(prompt_file), "--lang", "en"],
            text=True,
        )
    text = prompt_file.read_text(encoding="utf-8")
    video = case_dir / "video.mp4"
    for a, b in (
        ("<video_path>", str(video)),
        ("<VIDEO_PATH>", str(video)),
        ("<output_dir>", str(case_dir)),
        ("<OUTPUT_DIR>", str(case_dir)),
    ):
        text = text.replace(a, b)
    return text if text.endswith("\n") else text + "\n"


def main() -> int:
    paths = load_paths()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True)
    ap.add_argument("--harness", choices=("dsh", "codex", "claude"), default="dsh")
    ap.add_argument("--model", default="")
    ap.add_argument("--videos-json", type=Path, default=None,
                    help="JSON list of {code,path}; default paths.yaml videos_json")
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument(
        "--limit",
        type=float,
        default=1800.0,
        help="hard limit on the agent process only (seconds); post-render is not timed out",
    )
    ap.add_argument("--prompt", type=Path, default=PROMPT_DEFAULT)
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument(
        "--no-post-render",
        action="store_true",
        help="do not run scene.blend→whitemodel.mp4 after the agent stops",
    )
    ap.add_argument("--post-samples", type=int, default=12, help="Cycles samples for harness post-render (aligned with pipeline orbit/final convention)")
    args = ap.parse_args()

    if args.model:
        model = args.model
    elif args.harness == "dsh":
        model = "deepseek-flash"
    elif args.harness == "claude":
        model = "claude-sonnet-5-5"
    else:
        model = os.environ.get("CODEX_MODEL", "")
    if not model:
        print("--model required for codex", file=sys.stderr)
        return 2

    env_file = args.env_file or resolve_key_file(
        "pure", args.harness, model, formal=args.formal
    )
    load_env_file(env_file)
    fp = key_fingerprint(env_file)

    videos_json = args.videos_json or Path(paths.get("videos_json") or "")
    if not videos_json.is_file():
        print("set paths.yaml videos_json or pass --videos-json", file=sys.stderr)
        return 2
    videos = {r["code"]: r for r in json.loads(videos_json.read_text())}
    if args.case not in videos:
        print(f"unknown case {args.case}", file=sys.stderr)
        return 2
    video = Path(videos[args.case]["path"])
    if not video.is_file():
        print(f"missing video {video}", file=sys.stderr)
        return 2

    out_root = (args.out_root or out_dir("pure", args.harness, model, formal=args.formal)).resolve()
    try:
        guard_out_root(out_root, formal=args.formal)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 2
    dest = out_root / args.case
    if (dest / "whitemodel.mp4").is_file() and (dest / "run.json").is_file() and not args.force:
        print(json.dumps({"status": "skip_done", "out": str(dest)}))
        return 0
    if dest.exists():
        wipe_dir(dest)
    dest.mkdir(parents=True)
    (dest / "video.mp4").symlink_to(video.resolve())

    prompt_text = fill_prompt(args.prompt, dest, Path(paths.get("fill_prompt", "")))
    # Strip accidental pipeline tool mentions from filled prompt (defense in depth)
    for banned in ("step.py", "query.py", "agent_work", "BLENDER_AGENT_TOOLS", "look_N", "fuse_v3"):
        if banned in prompt_text:
            print(f"warning: prompt contains '{banned}' — check just_agent prompts", file=sys.stderr)
    (dest / "prompt_filled.txt").write_text(prompt_text)

    harness = HARNESS_MAP[args.harness]
    os.chmod(harness, 0o755)

    env = os.environ.copy()
    # Minimal PATH: blender wrap + dsh/codex/claude only — NEVER pipeline tools
    dsh_bin = Path(paths["dsh_bin"])
    path_parts = [
        str(WRAP.parent),
        str(dsh_bin.parent),
        f"{env.get('HOME','')}/.local/codex-runtime/bin",
        f"{env.get('HOME','')}/.local/bin",
        "/usr/bin",
        "/bin",
    ]
    env["PATH"] = ":".join(path_parts)
    env["BLENDER"] = str(WRAP)
    env["BLENDER_BIN"] = str(WRAP)
    env["WHITEBOX_BLENDER_REAL"] = paths["blender_real"]
    env["WHITEBOX_BLENDER_TIMES"] = str(dest / "blender_times.tsv")
    # cycles_gpu is injected by wrap via -P; do not put tools dir on PATH
    env["WHITEBOX_CYCLES_GPU_PY"] = str(PIPELINE_TOOLS / "cycles_gpu.py")
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["WHITEBOX_GPU"] = str(args.gpu)
    env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu"
    env.pop("WHITEBOX_AGENT_TOOLS", None)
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

    try:
        assert_isolation(env, dest)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 3

    budget = {
        "started": utc(),
        "limit_s": args.limit,
        "limit_scope": "agent_only",
        "post_render": not args.no_post_render,
        "task": "pure",
        "harness": args.harness,
        "model": model,
        "prompt": str(args.prompt),
        "isolation": True,
    }
    write_json(dest / "budget.json", budget)

    log_path = dest / "agent.log"
    cmd = [str(harness), str(dest / "prompt_filled.txt"), str(dest), str(args.gpu)]
    t0 = time.perf_counter()
    ended = "finished"
    rc = 1
    with open(log_path, "w") as log:
        log.write(
            f"[pure/run_one] case={args.case} harness={args.harness} model={model} "
            f"gpu={args.gpu} env={env_file} key={fp.get('key_prefix')} "
            f"limit_s={args.limit} (agent_only) post_render={not args.no_post_render}...\n"
        )
        log.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(dest), stdout=log, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        try:
            # --limit applies only to the agent process group (not harness post-render).
            rc = proc.wait(timeout=args.limit)
        except subprocess.TimeoutExpired:
            ended = "limit"
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                rc = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = proc.wait()
    agent_s = time.perf_counter() - t0

    # Blend convention: edit work.blend; scene.blend = best snapshot (aliases accepted).
    # Agent completion signal = log.md (+ process exit). Never promote work unless timed out.
    blend_source = None
    if (dest / "scene.blend").is_file():
        blend_source = "scene.blend"
    else:
        for cand in ("final.blend", "whitemodel.blend", "white_model.blend"):
            if (dest / cand).is_file():
                shutil.copy2(dest / cand, dest / "scene.blend")
                blend_source = cand
                break
        if blend_source is None and ended == "limit" and (dest / "work.blend").is_file():
            # Timed out with no scene — salvage draft for post-render, mark source.
            shutil.copy2(dest / "work.blend", dest / "scene.blend")
            blend_source = "work.blend_salvaged"

    # Agent-phase Blender TSV (previews / any in-agent final attempt) — before harness post-render.
    tsv_agent = load_blender_tsv_with_cmd(dest / "blender_times.tsv")
    render_mid_s = float(tsv_agent.get("render_mid_s") or 0.0)
    render_final_agent_s = float(tsv_agent.get("render_final_s") or 0.0)
    blender_other_s = float(tsv_agent.get("other_s") or 0.0)
    # Cap TSV buckets to agent wall so killed mid-render cannot exceed agent_s.
    render_mid_s = min(render_mid_s, agent_s)
    render_final_agent_s = min(render_final_agent_s, max(0.0, agent_s - render_mid_s))
    agent_net_s = max(0.0, agent_s - render_mid_s - render_final_agent_s)

    post_row: dict | None = None
    post_s = 0.0
    post_source = "none"
    has_blend = (dest / "scene.blend").is_file()
    has_work = (dest / "work.blend").is_file()
    has_log = (dest / "log.md").is_file() and (dest / "log.md").stat().st_size > 0
    # Unified product path: always harness-fixed post-render from scene.blend (ignore any agent mp4).
    if has_blend and not args.no_post_render:
        import importlib.util

        mod_path = HERE / "tools" / "render_blend_whitemodel.py"
        spec = importlib.util.spec_from_file_location("wb_post_render", mod_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {mod_path}")
        post_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(post_mod)
        os.environ["BLENDER"] = paths["blender_real"]
        os.environ["WB_PYTHON"] = paths["wb_python"]
        t_post = time.perf_counter()
        with open(log_path, "a") as log:
            log.write(
                f"\n[pure/run_one] fixed post-render start gpu={args.gpu} samples={args.post_samples} "
                f"force=1 (not under agent --limit)\n"
            )
            log.flush()
        post_row = post_mod.render_one(
            dest, str(args.gpu), args.post_samples, force=True
        )
        post_s = time.perf_counter() - t_post
        with open(log_path, "a") as log:
            log.write(f"[pure/run_one] post-render done {json.dumps(post_row, ensure_ascii=False)}\n")
        if post_row and post_row.get("status") == "ok":
            post_source = "harness_post_render"
            tsv_path = dest / "blender_times.tsv"
            with open(tsv_path, "a") as tsvf:
                tsvf.write(
                    f"{utc()}\t{post_s:.3f}\trender_final\t{int(post_row.get('rc') or 0)}\t"
                    f"post_render scene.blend->whitemodel.mp4 samples={args.post_samples}\n"
                )
        elif post_row:
            post_source = f"harness_{post_row.get('status')}"

    has_mp4 = (dest / "whitemodel.mp4").is_file() and (dest / "whitemodel.mp4").stat().st_size > 1000
    # Harness product encode only (not part of agent metric).
    if post_source == "harness_post_render":
        render_final_s = round(float(post_row.get("render_s") or post_s) if post_row else post_s, 3)
    else:
        render_final_s = 0.0
    # Agent work time: process wall under --limit, minus accidental full-timeline encodes.
    # (Previews / mid checks stay inside agent — those are real agent work.)
    leak_s = round(render_final_agent_s, 3)
    agent_work_s = round(max(0.0, agent_s - leak_s), 3)
    total_s = round(agent_work_s + render_final_s, 3)

    # Exactly three headline numbers (+ small diagnostics).
    seconds = {
        "agent": agent_work_s,
        "render_final": render_final_s,
        "total": total_s,
        # diagnostics (not needed for scoring)
        "agent_wall": round(agent_s, 3),
        "render_final_leak": leak_s,
        "render_mid": round(render_mid_s, 3),
        "blender_other": round(blender_other_s, 3),
        "agent_net": round(agent_net_s, 3),
    }
    phases = {
        "limit_s": args.limit,
        "limit_scope": "agent_only",
        "agent_ended": ended,
        "render_final_source": post_source,
        "seconds": seconds,
        "note": (
            "agent = agent work under --limit excluding accidental full encodes (leak); "
            "previews stay in agent. "
            "render_final = harness scene.blend→mp4 only. "
            "total = agent + render_final. "
            "agent done = non-empty log.md + scene.blend + exit (mp4 not required). "
            "agent_wall/render_final_leak are diagnostics."
        ),
        "has_log": has_log,
    }
    with open(log_path, "a") as log:
        log.write(f"[pure/run_one] phases {json.dumps(phases, ensure_ascii=False)}\n")

    # Agent status only (mp4 is harness product — separate from agent completion / agent time).
    # Done = non-empty log.md + scene.blend + process exit (or limit + scene for salvaged runs).
    if ended == "limit":
        if has_blend:
            status = "limit_ok" if blend_source != "work.blend_salvaged" else "limit_ok_salvaged"
        elif has_work:
            status = "limit_work_only"
        else:
            status = "limit"
        if has_log and status in ("limit_work_only", "limit"):
            status = f"{status}_with_log"
    elif not has_log:
        if has_blend or has_work:
            status = "incomplete_no_log"
        elif rc == 0:
            status = "incomplete_no_log"
        else:
            status = f"fail_rc{rc}"
    elif has_blend:
        status = "ok"
    elif has_work:
        status = "incomplete_no_scene"
    elif rc == 0:
        status = "incomplete"
    else:
        status = f"fail_rc{rc}"

    if has_mp4:
        product_status = "ok"
    elif post_row and post_row.get("status"):
        product_status = str(post_row.get("status"))
    elif has_blend:
        product_status = "no_mp4"
    else:
        product_status = "no_blend"

    # post-isolation check
    leaked = []
    for p in dest.rglob("*"):
        if p.name in ("step.py", "query.py", "AGENT_TASK.md", "BLENDER_AGENT_TOOLS_CARD.md"):
            leaked.append(str(p.relative_to(dest)))
    if leaked:
        status = "isolation_leak"
        print(f"isolation leak: {leaked}", file=sys.stderr)

    tsv_all = load_blender_tsv_with_cmd(dest / "blender_times.tsv")
    timing = {
        "task": "pure",
        "harness": args.harness,
        "model": model,
        "case": args.case,
        "gpu": args.gpu,
        "status": status,
        "ended": ended,
        "rc": rc,
        "limit_s": args.limit,
        "limit_scope": "agent_only",
        "phases": phases,
        "seconds": seconds,
        "agent_s": seconds["agent"],
        "render_final_s": seconds["render_final"],
        "wall_s": seconds["total"],
        "total_s": seconds["total"],
        "agent_wall_s": seconds["agent_wall"],
        "render_final_leak_s": seconds["render_final_leak"],
        "render_s": seconds["render_final"],
        "render_final_source": post_source,
        "blend_source": blend_source,
        "has_work_blend": has_work,
        "has_log": has_log,
        "has_mp4": has_mp4,
        "product_status": product_status,
        "post_render": post_row,
        "env_file": str(env_file),
        "key_prefix": fp.get("key_prefix"),
        "isolation": True,
        "leaked": leaked,
        "blender_tsv_agent": {k: tsv_agent[k] for k in tsv_agent},
        "blender_tsv": {k: tsv_all[k] for k in tsv_all},
        "out": str(dest),
    }
    write_json(dest / "timing.json", timing)
    write_json(dest / "run.json", {
        "task": "pure", "harness": args.harness, "name": model, "case": args.case,
        "status": status, "ended": ended, "rc": rc,
        "limit_scope": "agent_only",
        "agent_s": timing["agent_s"],
        "render_final_s": timing["render_final_s"],
        "wall_s": timing["wall_s"],
        "seconds": {
            "agent": seconds["agent"],
            "render_final": seconds["render_final"],
            "total": seconds["total"],
        },
        "phases": phases,
        "render_final_source": post_source,
        "blend_source": blend_source,
        "has_log": has_log,
        "has_mp4": has_mp4,
        "product_status": product_status,
        "post_render": post_row,
        "out": str(dest),
    })
    budget.update({
        "finished": utc(),
        "ended": ended,
        "status": status,
        "product_status": product_status,
        "seconds": {
            "agent": seconds["agent"],
            "render_final": seconds["render_final"],
            "total": seconds["total"],
        },
        "render_final_source": post_source,
        "blend_source": blend_source,
        "has_log": has_log,
    })
    write_json(dest / "budget.json", budget)

    row = {
        "task": "pure", "harness": args.harness, "model": model, "case": args.case,
        "gpu": args.gpu, "status": status, "ended": ended,
        "agent_s": timing["agent_s"],
        "render_final_s": timing["render_final_s"],
        "wall_s": timing["wall_s"],
        "rc": rc, "out": str(dest),
        "key_prefix": fp.get("key_prefix"),
    }
    print(json.dumps(row, ensure_ascii=False))
    return 0 if status in ("ok", "limit_ok", "limit_ok_salvaged") else 1


if __name__ == "__main__":
    raise SystemExit(main())

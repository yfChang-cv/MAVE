#!/usr/bin/env python3
"""Agent work (MAVE's agent part): an agent finishes the white model from the prepared data, then the products.

    python run.py DATA_WORK [--out OUTPUT] [--name NAME] [--gpu 0] [--agent-cmd CMD] [--extras]
    python run.py DATA_WORK --no-agent      products only: the agent already wrote OUTPUT/<video>/agent/final.blend

DATA_WORK is one video's folder from prepare (e.g. video-white-test/pilot/query_data_MAVE/R098); it is only
read. Everything of this run goes to OUTPUT/<video>/ (OUTPUT defaults to output/ next to this file):

- agent/           the agent's work: a copy of the prepared data (DATA_WORK/agent), then edit_N.py, step_N.blend,
                   look_N/, step_N_report.txt, agent.log, prompt.txt, notes.md, final.blend, agent_tools/, tools_log.md
- scene.blend      the editable white-model scene (the agent's final.blend)
- whitemodel.mp4   the whole timeline from the video's camera, every frame, the video's resolution and fps
- log.md           start / end times; N, W x H, fps measured on whitemodel.mp4 (against the video); the agent's
                   summary; checks (the program's and the agent's); known issues
- run.json         the same, for scripts
With --extras also compare.mp4 (video | white model) and orbit.mp4 (around the scene, ceilings hidden). A video
whose OUTPUT/<video>/agent exists is refused (earlier runs are kept): give another --out.

The agent works by TOOLS_CARD.md (query.py to ask the points, step.py for one edit round). --agent-cmd
is a shell command template with {prompt_file} (the prompt, as a file), {work} (the agent's folder, also the working
directory) and {gpu}; the default is the Claude CLI with Opus.

Time budget (TASK.md): --target (default 900 s) and --limit (default 1800 s). WORK/budget.json holds the start
and both; every step.py report starts with the time used. At the limit the agent's process group is stopped; if it
wrote no final.blend, the last step that ran without error (the latest step_N.blend, else step_0.blend) is
delivered. log.md says whether the agent finished within the target, after it, or was stopped at the limit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
TOOLS = HERE / "tools"
CARD = HERE / "TOOLS_CARD.md"
TASK = HERE / "TASK.md"
CLAUDE = ("claude -p \"$(cat {prompt_file})\" --model opus --allowedTools Bash,Read,Write,Edit,Glob,Grep "
          "--permission-mode acceptEdits")
# the prepared data the agent's folder starts from (step_N, look_N, edits, notes of an earlier run are not copied)
PREPARED = re.compile(r"^(case\.json|points\.npz|summary\.json|step_0\.blend|look_0|query|grid_.*\.jpg|tool_times\.tsv|objects\.json)$")

PROMPT = """You are the Blender agent. Read and follow these two files exactly:
{task}   (the task, its requirements, the checklist before submitting, the time: target {target} min to complete)
{card}   (the prepared data and the tools)

WORK={work}
GPU={gpu}
Everything the card lists is already prepared in WORK (step_0.blend is the start; look_0/ is its look). Your first
edit script is WORK/edit_1.py, run with `step.py $WORK 1` (from the card's tools folder), then edit_2.py / step 2,
and so on.

**Priority: land `step.py $WORK 1` within ~5 minutes.** First actions: read summary/labels/look_0 → write coarse
edit_1 (card skeleton) → step 1. No long region-query loop before step 1. Empty step_0 at the limit is failure.

Do not read or modify pipeline code; the card's tools are all you need, and if they are not, build your own as the
card says (in WORK/agent_tools/, logged in WORK/tools_log.md). When finished, final.blend and notes.md are written
in WORK; reply with a short report."""


def load_env() -> None:
    """The variables env.sh sets, into this process and every stage it starts."""
    out = subprocess.run(["bash", "-c", f"source {RELEASE / 'env.sh'} && env -0"], capture_output=True, check=True).stdout
    os.environ.update(dict(item.split("=", 1) for item in out.decode().split("\0") if "=" in item))


def now() -> datetime:
    return datetime.now().astimezone()


def measure(video: Path) -> dict:
    """N counted by decoding every frame (not the container's count), W x H, fps."""
    import cv2

    capture, frames = cv2.VideoCapture(str(video)), 0
    while capture.grab():
        frames += 1
    return {"frames": frames, "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(capture.get(cv2.CAP_PROP_FPS), 3)}


def render(blend: Path, video: Path, masks: Path, out: Path, extras: bool) -> None:
    """whitemodel.mp4 from the video's camera (each doll only while the video shows that person); --extras: all of final.py."""
    size = measure(video)
    os.environ["WB_SIZE"] = f"{size['width'] - size['width'] % 2} {size['height'] - size['height'] % 2}"  # the video's (even) size
    if extras:
        subprocess.run([os.environ["WB_PYTHON"], str(TOOLS / "final.py"), str(blend), str(video), str(out), "--masks", str(masks)], check=True)
        (out / "whitemodel.blend").unlink()
        return
    with open(out / "blender.log", "w") as log:
        subprocess.run([str(TOOLS / "bl.sh"), "--background", str(blend), "--python", str(TOOLS / "_final_bl.py"), "--", str(out), str(masks)],
                       check=True, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "WB_ORBIT": "0"})
    fps = measure(video)["fps"]
    subprocess.run([os.environ["FFMPEG"], "-loglevel", "error", "-y", "-framerate", f"{fps:.6f}", "-i", str(out / "frames" / "frame_%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "whitemodel.mp4")], check=True)
    shutil.rmtree(out / "frames")


def stop(agent: subprocess.Popen) -> None:
    """End the agent's whole process group (the CLI and every tool it started)."""
    import signal

    for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(agent.pid, sig)
        except ProcessLookupError:
            return
        try:
            agent.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def step_is_deliverable(folder: Path, n: int) -> bool:
    """True if step_N.blend is safe to deliver (full report, or apply finished before views/maps)."""
    blend = folder / f"step_{n}.blend"
    if n <= 0 or not blend.exists():
        return False
    report = folder / f"step_{n}_report.txt"
    if report.exists() and any(l.startswith(f"step {n}:") for l in report.read_text().splitlines()):
        return True
    if (folder / f"step_{n}.applied").exists():
        return True
    if (folder / f"look_{n}" / "objects.json").exists():
        return True
    return False


def last_good_step(folder: Path) -> Path | None:
    """Latest deliverable step_N.blend (N>=1), else step_0.

    Prefer a full `step N:` report line; also accept apply-saved markers / look_N so a
    kill during views/maps does not discard geometry that already landed on disk.
    """
    nums = set()
    for p in folder.glob("step_*.blend"):
        try:
            n = int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if n >= 1:
            nums.add(n)
    for n in sorted(nums, reverse=True):
        if step_is_deliverable(folder, n):
            return folder / f"step_{n}.blend"
    return folder / "step_0.blend" if (folder / "step_0.blend").exists() else None


def sections(notes: str) -> dict:
    """The card's three notes sections (## Summary / ## Checks / ## Known issues); anything else counts as the summary."""
    found, key = {"summary": [], "checks": [], "issues": []}, "summary"
    for line in notes.splitlines():
        head = line.strip().lower()
        if head.startswith("## "):
            key = "checks" if "check" in head else "issues" if "issue" in head or "uncertain" in head else "summary"
            if head[3:].strip() in ("summary", "checks", "known issues"):
                continue
        found[key].append(line)
    return {k: "\n".join(v).strip() for k, v in found.items()}


def write_log(path: Path, info: dict) -> None:
    out, src = info["output"], info["source"]
    # an odd width or height is rendered one pixel smaller (H.264 needs even sizes), as the task allows
    same = {"frames": out["frames"] == src["frames"], "width": out["width"] == src["width"] - src["width"] % 2,
            "height": out["height"] == src["height"] - src["height"] % 2, "fps": abs(out["fps"] - src["fps"]) < 0.01}
    notes = sections(info["notes"])
    rounds = info["rounds"]
    issues = [f"- whitemodel.mp4 does not match the video in: {', '.join(k for k, ok in same.items() if not ok)}"] if not all(same.values()) else []
    if info["agent_exit"] not in (0, None):
        issues.append(f"- the agent command exited with {info['agent_exit']}")
    budget, agent_s = info["budget"], info["seconds"]["agent"]
    if info["ended"] == "limit":
        verdict = f"到上限被停止（{agent_s:.0f} s）"
        issues.append(f"- the agent was stopped at the {budget['limit_s'] / 60:g} min limit; delivered: {info['delivered']}")
    elif agent_s > budget["limit_s"]:
        verdict = f"超过上限（{agent_s:.0f} s，agent 在别处运行，没有被停止）"
        issues.append(f"- the agent took {agent_s:.0f} s, over the {budget['limit_s'] / 60:g} min limit")
    elif agent_s > budget["target_s"]:
        verdict = f"超过目标，在上限内完成（{agent_s:.0f} s）"
    else:
        verdict = f"在目标内完成（{agent_s:.0f} s）"
    finish = info.get("finish")
    if finish is None:
        gate = "没有运行（agent 没用 finish.py 交付）"
        issues.append("- the agent did not submit with finish.py: its checklist was not checked")
    elif finish["passed"]:
        gate = f"通过（{finish['steps']} 步）"
    else:
        gate = "到上限时未通过，缺：" + "；".join(finish["missing"])
        issues.append("- submitted at the limit without passing finish.py: " + "; ".join(finish["missing"]))
    if info["shots"] > 1:
        issues.append(f"- the pipeline found {info['shots']} shots; only shot 1 was prepared and modelled")
    lines = [
        f"# {Path(info['video']).stem} · {info['name']}", "",
        "## 时间", "",
        f"- 开始：{info['started']}",
        f"- 结束：{info['finished']}",
        f"- 用时：共 {info['seconds']['total']:.0f} s；agent {info['seconds']['agent']:.0f} s（{len(rounds)} 轮）；渲染 {info['seconds']['render']:.0f} s",
        f"- 时间预算：目标 {budget['target_s'] / 60:g} min，上限 {budget['limit_s'] / 60:g} min；{verdict}",
        f"- 交付的场景：{info['delivered']}",
        f"- 交付检查（finish.py）：{gate}",
        f"- agent 命令：`{info['agent_cmd']}`", "",
        "## 实测（whitemodel.mp4，逐帧解码计数）", "",
        "| | N | W×H | fps |", "|---|---|---|---|",
        f"| whitemodel.mp4 | {out['frames']} | {out['width']}×{out['height']} | {out['fps']} |",
        f"| 原视频 | {src['frames']} | {src['width']}×{src['height']} | {src['fps']} |",
        "", f"与原视频一致：{'是' if all(same.values()) else '否'}" + ("（奇数边长按编码要求减 1）" if src["width"] % 2 or src["height"] % 2 else ""), "",
        "## 实现摘要", "", notes["summary"] or "（agent 没有写）", "",
        "## 检查记录", "", "程序检查：", "",
        f"- 帧数、分辨率、fps 与原视频{'一致' if all(same.values()) else '不一致'}",
        f"- scene.blend 环境形状：{info['shapes']} 个（其中 agent 新建 {info['agent_shapes']} 个；按最后一轮 look 的 objects.json）",
        f"- agent 每轮（step.py 的结果，完整的在 agent 目录 step_N_report.txt）：",
        *[f"  - {line}" for line in rounds], "",
        "agent 的检查：", "", notes["checks"] or "（agent 没有写）", "",
        "## 已知问题", "", *((issues + ([notes["issues"]] if notes["issues"] else [])) or ["（无）"]), "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "output", help="OUTPUT: one folder per video")
    parser.add_argument("--run-id", default=None,
                        help="OUTPUT subfolder name (default: DATA_WORK directory name; avoids video.stem collisions)")
    parser.add_argument("--name", default="claude", help="this run's name in log.md (agent / model)")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--agent-cmd", default=CLAUDE, help="shell template with {prompt_file} {work} {gpu}")
    parser.add_argument("--no-agent", action="store_true", help="the agent already wrote OUTPUT/<video>/agent/final.blend")
    parser.add_argument("--extras", action="store_true", help="also compare.mp4 and orbit.mp4")
    parser.add_argument("--prepare-only", action="store_true",
                        help="only set up OUTPUT/<video>/agent (prepared data, prompt.txt, budget.json; the clock starts now)")
    parser.add_argument("--target", type=float, default=900, help="target agent time, seconds")
    parser.add_argument("--limit", type=float, default=1800, help="hard limit: the agent is stopped, seconds")
    args = parser.parse_args()
    load_env()
    work = args.work.resolve()
    ready = json.loads((work / "data_ready.json").read_text())
    case = json.loads((work / "agent" / "case.json").read_text())
    video, masks = Path(case["video"]), Path(case["run"]) / "shot01" / "masks.npz"
    run_id = args.run_id or work.name
    out = args.out.resolve() / run_id
    folder = out / "agent"
    started, wall0 = now(), time.perf_counter()
    info = {"video": str(video), "name": args.name, "started": started.isoformat(timespec="seconds"), "shots": ready.get("shots", 1),
            "agent_cmd": "(own harness, --no-agent)" if args.no_agent else args.agent_cmd, "agent_exit": None,
            "seconds": {"setup": 0.0, "agent": 0.0, "render": 0.0, "total": 0.0, "wall": 0.0},
            "budget": {"target_s": args.target, "limit_s": args.limit}, "ended": None, "delivered": "final.blend"}

    if not args.no_agent:
        if folder.exists():
            raise SystemExit(f"{folder} exists: give this run another --out (earlier runs are kept)")
        folder.mkdir(parents=True)
        for item in (work / "agent").iterdir():
            if PREPARED.match(item.name):
                (shutil.copytree if item.is_dir() else shutil.copy2)(item, folder / item.name)
        # Toolkit on PATH (+ $MAVE_CODE/agent/tools); do not put a tools/ entry in WORK
        # (same as final-cvpr27 agent_work: output stays data-only).
        prompt = folder / "prompt.txt"
        prompt.write_text(PROMPT.format(task=TASK, card=CARD, work=folder, gpu=args.gpu, target=f"{args.target / 60:g}"))
        (folder / "budget.json").write_text(json.dumps({"started": now().isoformat(timespec="seconds"), "target_s": args.target,
                                                        "limit_s": args.limit}))
        info["seconds"]["setup"] = round(time.perf_counter() - wall0, 3)
        if args.prepare_only:
            print(prompt)
            return
        tick_agent = time.perf_counter()
        agent_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": args.gpu,
            "MAVE_CODE": str(RELEASE),
            "PATH": f"{TOOLS}:{folder}:{os.environ.get('PATH', '')}",
        }
        with open(folder / "agent.log", "w") as log:
            agent = subprocess.Popen(args.agent_cmd.format(prompt_file=prompt, work=folder, gpu=args.gpu), shell=True, stdout=log,
                                     stderr=subprocess.STDOUT, cwd=str(folder), start_new_session=True,
                                     env=agent_env)
            try:
                info["agent_exit"] = agent.wait(timeout=args.limit)
                info["ended"] = "finished"
            except subprocess.TimeoutExpired:  # the hard limit: stop the agent and everything it started
                stop(agent)
                info["agent_exit"], info["ended"] = agent.returncode, "limit"
        info["seconds"]["agent"] = round(time.perf_counter() - tick_agent, 3)
    if args.no_agent and (folder / "agent_time.json").exists():  # written by whoever ran the agent: {"started", "seconds"}
        timing = json.loads((folder / "agent_time.json").read_text())
        info["started"], info["seconds"]["agent"] = timing["started"], float(timing["seconds"])
        info["agent_cmd"] = timing.get("agent", info["agent_cmd"])
        info["ended"] = "finished" if float(timing["seconds"]) <= args.limit else "over the limit (run elsewhere)"
        # optional: agent_time.json may also carry render seconds from blender_wrap
        if "render" in timing:
            info["seconds"]["render_from_agent"] = float(timing["render"])
    if not (folder / "final.blend").exists() or info["ended"] == "limit":
        # stopped (or ended) without its own final.blend: the last step that ran without error is delivered
        step = last_good_step(folder)
        if step is None:
            tail = (folder / "agent.log").read_text()[-1500:] if (folder / "agent.log").exists() else ""
            raise SystemExit(f"no final.blend and no finished step in {folder} (agent exit {info['agent_exit']}); end of agent.log:\n{tail}")
        if not (folder / "final.blend").exists():
            shutil.copy2(step, folder / "final.blend")
            info["delivered"] = f"{step.name} (the agent wrote no final.blend)"

    tick_render = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    render(folder / "final.blend", video, masks, out, args.extras)
    shutil.copy2(folder / "final.blend", out / "scene.blend")
    info["seconds"]["render"] = round(time.perf_counter() - tick_render, 3)
    # Phase sum (never use stale wall tick for --no-agent; that historically under-counted render).
    info["seconds"]["total"] = round(float(info["seconds"]["agent"]) + float(info["seconds"]["render"]), 3)
    info["seconds"]["wall"] = round(time.perf_counter() - wall0, 3)
    info["finished"] = now().isoformat(timespec="seconds")
    info["output"], info["source"] = measure(out / "whitemodel.mp4"), measure(video)
    reports = sorted(folder.glob("step_*_report.txt"), key=lambda p: int(p.stem.split("_")[1]))
    info["rounds"] = [next((l for l in p.read_text().splitlines() if l.startswith(("step ", "EDIT FAILED"))), f"{p.stem}: (no summary line)")
                      for p in reports]
    # Structured per-round seconds parsed from "step N: ... (12 s)"
    import re as _re
    round_times = []
    for line in info["rounds"]:
        m = _re.search(r"^step\s+(\d+):.*\((\d+)\s*s\)", str(line))
        if m:
            round_times.append({"step": int(m.group(1)), "seconds": int(m.group(2))})
    info["round_times"] = round_times
    looks = sorted(folder.glob("look_*/objects.json"), key=lambda p: int(p.parent.name.split("_")[1]))
    objects = json.loads(looks[-1].read_text())["objects"] if looks else []
    info["shapes"], info["agent_shapes"] = len(objects), sum(1 for o in objects if o.get("agent"))
    info["notes"] = (folder / "notes.md").read_text() if (folder / "notes.md").exists() else ""
    info["finish"] = json.loads((folder / "finish.json").read_text()) if (folder / "finish.json").exists() else None
    write_log(out / "log.md", info)
    (out / "run.json").write_text(json.dumps({k: v for k, v in info.items() if k != "notes"}, indent=1, default=str))
    print(out)


if __name__ == "__main__":
    main()

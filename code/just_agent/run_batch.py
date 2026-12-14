#!/usr/bin/env python3
"""Batch GT50 pure-prompt (isolated) via dsh|codex|claude."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent / "pipeline"
sys.path.insert(0, str(PIPELINE / "shared"))
from batch import run_pool  # noqa: E402
from util import (  # noqa: E402
    guard_out_root,
    key_fingerprint,
    load_env_file,
    load_paths,
    out_dir,
    resolve_key_file,
    write_json,
)


def list_cases(videos_json: Path, out_root: Path, only: list[str] | None) -> list[str]:
    codes = [r["code"] for r in json.loads(videos_json.read_text())]
    # Prefer GT50 subset if data_ready tree exists
    data = Path(load_paths()["data_gt50"])
    if data.is_dir():
        gt = {
            d.name for d in data.iterdir()
            if d.is_dir() and (d / "data_ready.json").is_file()
        }
        if gt:
            codes = [c for c in codes if c in gt]
    if only:
        allow = set(only)
        codes = [c for c in codes if c in allow]
    todo = []
    for c in codes:
        dest = out_root / c
        if (dest / "whitemodel.mp4").is_file() and (dest / "run.json").is_file():
            continue
        todo.append(c)
    return todo


def main() -> int:
    paths = load_paths()
    py = Path(paths["wb_python"])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--harness", choices=("dsh", "codex", "claude"), default="dsh")
    ap.add_argument("--model", default="")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--out-root", type=Path, default=None)
    ap.add_argument("--limit", type=float, default=1800.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--prompt", type=Path, default=HERE / "prompts" / "whitemodel.txt")
    ap.add_argument("--videos-json", type=Path, default=None)
    args = ap.parse_args()

    if args.model:
        model = args.model
    elif args.harness == "dsh":
        model = "deepseek-flash"
    elif args.harness == "claude":
        model = "claude-sonnet-5-5"
    else:
        model = ""
    if not model:
        print("--model required for codex", file=sys.stderr)
        return 2

    env_file = args.env_file or resolve_key_file(
        "pure", args.harness, model, formal=args.formal
    )
    load_env_file(env_file)
    fp = key_fingerprint(env_file)

    out_root = (args.out_root or out_dir("pure", args.harness, model, formal=args.formal)).resolve()
    try:
        guard_out_root(out_root, formal=args.formal)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    only = [x.strip() for x in args.only.split(",") if x.strip()] or None
    videos_json = args.videos_json or Path(paths.get("videos_json") or "")
    if not videos_json.is_file():
        print("set paths.yaml videos_json or pass --videos-json", file=sys.stderr)
        return 2
    cases = list_cases(videos_json, out_root, only)
    if args.max and len(cases) > args.max:
        cases = cases[: args.max]

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    batch_dir = out_root / "_batch"
    write_json(batch_dir / "key_check.json", {
        "task": "pure", "harness": args.harness, "model": model, **fp,
    })

    def build_cmd(case: str, gpu: str) -> list[str]:
        cmd = [
            str(py), str(HERE / "run_one.py"),
            "--case", case, "--harness", args.harness, "--model", model,
            "--out-root", str(out_root), "--gpu", str(gpu),
            "--limit", str(args.limit), "--env-file", str(env_file),
            "--prompt", str(args.prompt),
            "--videos-json", str(videos_json),
        ]
        if args.force:
            cmd.append("--force")
        if args.formal:
            cmd.append("--formal")
        return cmd

    run_pool(
        cases, gpus, args.per_gpu, build_cmd, batch_dir / "rows.jsonl",
        meta={
            "task": "pure", "harness": args.harness, "model": model,
            "out_root": str(out_root), "env_file": str(env_file),
            "key_prefix": fp.get("key_prefix"), "limit_s": args.limit,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

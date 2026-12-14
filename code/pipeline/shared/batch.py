"""Simple 8×1 GPU batch helper used by pipeline/pure run_batch.py."""
from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_stdout_json(text: str) -> dict:
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {}


def run_pool(
    cases: list[str],
    gpus: list[str],
    per_gpu: int,
    build_cmd,
    rows_path: Path,
    meta: dict,
) -> dict:
    """build_cmd(case, gpu) -> list[str] argv."""
    batch_dir = rows_path.parent
    batch_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / f"batch_{utc().replace(':', '')}.json").write_text(
        json.dumps({**meta, "started": utc(), "cases": cases, "n_todo": len(cases)}, indent=2) + "\n"
    )
    print(json.dumps({"event": "batch_start", **{k: meta.get(k) for k in (
        "task", "harness", "model", "n_todo", "gpus", "out_root"
    )}, "n_todo": len(cases), "gpus": gpus}, ensure_ascii=False), flush=True)

    if not cases:
        summary = {"finished": utc(), "stats": {"n": 0}, "rows": str(rows_path)}
        (batch_dir / "summary_latest.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"event": "batch_empty"}), flush=True)
        return summary

    gpu_q: queue.Queue = queue.Queue()
    for g in gpus:
        for _ in range(max(1, per_gpu)):
            gpu_q.put(g)
    case_q: queue.Queue = queue.Queue()
    for c in cases:
        case_q.put(c)

    lock = threading.Lock()
    stats: dict = {"n": 0}

    def worker() -> None:
        while True:
            try:
                case = case_q.get_nowait()
            except queue.Empty:
                return
            gpu = gpu_q.get()
            started = utc()
            t0 = time.perf_counter()
            row: dict = {
                "task": meta.get("task"),
                "harness": meta.get("harness"),
                "model": meta.get("model"),
                "case": case,
                "gpu": gpu,
                "started": started,
            }
            try:
                cmd = build_cmd(case, gpu)
                proc = subprocess.run(cmd, capture_output=True, text=True)
                wall = time.perf_counter() - t0
                parsed = parse_stdout_json(proc.stdout)
                row.update({k: parsed[k] for k in parsed if k != "out"})
                row["rc"] = proc.returncode
                row["wall_s"] = round(float(parsed.get("wall_s", wall)), 3)
                row["finished"] = utc()
                row["status"] = parsed.get("status") or ("ok" if proc.returncode == 0 else "failed")
                if proc.stderr:
                    row["stderr_tail"] = proc.stderr[-400:]
            except Exception as e:  # noqa: BLE001
                row["status"] = "error"
                row["error"] = str(e)
                row["wall_s"] = round(time.perf_counter() - t0, 3)
                row["finished"] = utc()
            finally:
                with lock:
                    append_row(rows_path, row)
                    stats["n"] = stats.get("n", 0) + 1
                    st = row.get("status", "?")
                    stats[st] = stats.get(st, 0) + 1
                    print(
                        f"[{utc()}] {meta.get('task')}/{meta.get('harness')} {case} "
                        f"gpu={gpu} status={row.get('status')} wall={row.get('wall_s')}",
                        flush=True,
                    )
                gpu_q.put(gpu)
                case_q.task_done()

    n_workers = min(len(cases), len(gpus) * max(1, per_gpu))
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    summary = {"finished": utc(), "stats": stats, "rows": str(rows_path), "out_root": meta.get("out_root")}
    (batch_dir / "summary_latest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "batch_done", **summary}, ensure_ascii=False), flush=True)
    return summary

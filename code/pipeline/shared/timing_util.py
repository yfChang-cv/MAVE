#!/usr/bin/env python3
"""Accurate timing helpers for GT50 pipeline / pure-agent runs.

Distinguishes:
  render_final — product / full-timeline render (whitemodel, frames/, -a, _final_bl)
  render_mid   — agent intermediate peeks (look_*, _views_bl, still checks)
"""
from __future__ import annotations

import json
import time
from pathlib import Path


def utc() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_kind(kind: str) -> str:
    k = (kind or "").strip().lower()
    if k in ("render_final", "final"):
        return "render_final"
    if k in ("render_mid", "mid", "preview", "look"):
        return "render_mid"
    # legacy single bucket → treat as final (conservative for "render_s")
    if k == "render":
        return "render_final"
    return "other"


def sum_blender_tsv(path: Path) -> dict:
    """Aggregate blender_wrap TSV: iso, dur_s, kind, rc, cmdline."""
    final = mid = other = 0.0
    n_final = n_mid = n_other = 0
    rows = []
    if path.is_file():
        for line in path.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                dur = float(parts[1])
            except ValueError:
                continue
            kind = _norm_kind(parts[2])
            rows.append({
                "iso": parts[0],
                "dur_s": dur,
                "kind": kind,
                "rc": parts[3] if len(parts) > 3 else None,
            })
            if kind == "render_final":
                final += dur
                n_final += 1
            elif kind == "render_mid":
                mid += dur
                n_mid += 1
            else:
                other += dur
                n_other += 1
    render_all = final + mid
    return {
        "render_final_s": round(final, 3),
        "render_mid_s": round(mid, 3),
        "render_s": round(final, 3),  # headline "render" = final product only
        "render_all_s": round(render_all, 3),
        "other_s": round(other, 3),
        "n_render_final": n_final,
        "n_render_mid": n_mid,
        "n_render": n_final,  # alias
        "n_other": n_other,
        "rows": rows,
    }


def split_wall(wall_s: float, tsv: dict) -> dict:
    """Split wall into agent / mid-render / final-render.

    Accounting:
      render_s       = final product render only
      render_mid_s   = intermediate peeks (counted inside agent_s for totals)
      agent_s        = wall - render_final  (mid peeks stay in agent)
      agent_net_s    = wall - render_final - render_mid  (LLM+edit only)
    """
    final = float(tsv.get("render_final_s") or tsv.get("render_s") or 0.0)
    mid = float(tsv.get("render_mid_s") or 0.0)
    if wall_s is not None:
        final = min(final, float(wall_s))
        mid = min(mid, max(0.0, float(wall_s) - final))
    agent = max(0.0, round(float(wall_s) - final, 3))
    agent_net = max(0.0, round(float(wall_s) - final - mid, 3))
    has_tsv = bool(tsv.get("n_render_final") or tsv.get("n_render_mid") or tsv.get("n_render"))
    return {
        "wall_s": round(float(wall_s), 3),
        "agent_s": agent,
        "agent_net_s": agent_net,
        "render_s": round(final, 3),
        "render_final_s": round(final, 3),
        "render_mid_s": round(mid, 3),
        "render_all_s": round(final + mid, 3),
        "total_s": round(float(wall_s), 3),
        "blender_other_s": float(tsv.get("other_s") or 0.0),
        "source": "blender_times.tsv" if has_tsv else "wall_only_no_render_tsv",
        "seconds": {
            "agent": agent,
            "agent_net": agent_net,
            "render": round(final, 3),
            "render_final": round(final, 3),
            "render_mid": round(mid, 3),
            "total": round(float(wall_s), 3),
        },
    }


class PhaseTimer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> float:
        now = time.perf_counter()
        prev = self.marks.get("_last", self.t0)
        dur = now - prev
        self.marks[name] = self.marks.get(name, 0.0) + dur
        self.marks["_last"] = now
        return dur

    def wall(self) -> float:
        return time.perf_counter() - self.t0


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def blender_summary(tsv: dict, cmdline_max: int = 400) -> dict:
    """Full record block: aggregates + every call (cmdlines truncated)."""
    calls = []
    # re-read raw cmdlines from rows if present; sum_blender_tsv drops cmdline — keep counts only
    for r in tsv.get("rows") or []:
        calls.append({
            "iso": r.get("iso"),
            "dur_s": r.get("dur_s"),
            "kind": r.get("kind"),
            "rc": r.get("rc"),
        })
    return {
        "render_final_s": tsv.get("render_final_s", 0.0),
        "render_mid_s": tsv.get("render_mid_s", 0.0),
        "render_s": tsv.get("render_s", 0.0),
        "render_all_s": tsv.get("render_all_s", 0.0),
        "other_s": tsv.get("other_s", 0.0),
        "n_render_final": tsv.get("n_render_final", 0),
        "n_render_mid": tsv.get("n_render_mid", 0),
        "n_render": tsv.get("n_render", 0),
        "n_other": tsv.get("n_other", 0),
        "calls": calls,
    }


def load_blender_tsv_with_cmd(path: Path) -> dict:
    """Like sum_blender_tsv but also keep truncated cmdline on each call."""
    base = sum_blender_tsv(path)
    calls = []
    if path.is_file():
        for line in path.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            try:
                dur = float(parts[1])
            except ValueError:
                continue
            kind = _norm_kind(parts[2])
            cmd = parts[4] if len(parts) > 4 else ""
            if len(cmd) > 400:
                cmd = cmd[:400] + "…"
            calls.append({
                "iso": parts[0],
                "dur_s": dur,
                "kind": kind,
                "rc": parts[3] if len(parts) > 3 else None,
                "cmd": cmd,
            })
    base["calls"] = calls
    # drop internal rows to keep JSON lean; calls is the public list
    base.pop("rows", None)
    return base

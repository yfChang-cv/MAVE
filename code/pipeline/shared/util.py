"""Shared helpers for MAVE runners."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS_YAML = ROOT / "shared" / "paths.yaml"


def load_paths() -> dict:
    # minimal YAML (key: value) without PyYAML dependency
    out: dict = {}
    for line in PATHS_YAML.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def load_env_file(path: Path) -> None:
    """Load KEY=VAL; env-file wins over ambient."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip("'\"")
        if k:
            os.environ[k] = v


def model_slug(model: str) -> str:
    """Filesystem-safe model id (OpenRouter ids contain '/')."""
    return model.strip().replace("/", "__")


def key_path(
    task: str,
    harness: str,
    model: str,
    keys_root: Path | None = None,
) -> Path:
    """keys/<task>/<harness>/<model_slug>.env"""
    paths = load_paths()
    root = Path(keys_root or paths["keys_root"])
    return root / task / harness / f"{model_slug(model)}.env"


def _env_file_has_api_key(path: Path) -> bool:
    if not path.is_file():
        return False
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() in (
            "DEEPSEEK_API_KEY",
            "OPENROUTER_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
        ) and v.strip().strip("'\""):
            return True
    return False


def resolve_key_file(
    task: str,
    harness: str,
    model: str,
    formal: bool = False,
) -> Path:
    """Prefer keys/<task>/<harness>/<model>.env; empty slots fall back to _test/ (non-formal)."""
    paths = load_paths()
    root = Path(paths["keys_root"])
    p = key_path(task, harness, model)
    if p.is_file() and _env_file_has_api_key(p):
        if formal and "_test" in str(p.resolve()):
            raise FileNotFoundError(f"formal refuses _test key path: {p}")
        return p

    # smoke / bootstrap: use filled _test keys when slot missing or empty
    if harness == "dsh":
        t = root / "_test" / "deepseek.env"
    elif harness == "claude":
        t = root / "_test" / "anthropic.env"
    else:
        t = root / "_test" / "openrouter.env"
    if (not formal) and t.is_file() and _env_file_has_api_key(t):
        return t

    if formal:
        raise FileNotFoundError(
            f"formal requires non-empty key at {p} (no _test fallback)"
        )
    raise FileNotFoundError(
        f"no usable key for task={task} harness={harness} model={model}; "
        f"fill {p} or {t}"
    )


def wipe_dir(path: Path, retries: int = 5) -> None:
    """Remove a case output dir; NFS often needs retry / rm -rf after shutil.rmtree."""
    if not path.exists():
        return
    last: Exception | None = None
    for i in range(retries):
        try:
            shutil.rmtree(path)
            if not path.exists():
                return
        except OSError as e:
            last = e
        # NFS "Directory not empty" / stale handles
        subprocess.run(["rm", "-rf", str(path)], check=False)
        if not path.exists():
            return
        time.sleep(0.2 * (i + 1))
    raise RuntimeError(f"failed to wipe {path}: {last}")


def key_fingerprint(env_file: Path) -> dict:
    load_env_file(env_file)
    # after load, pick whichever was set
    for var in (
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_API_KEY",
    ):
        k = os.environ.get(var, "")
        if k:
            return {
                "env_file": str(env_file),
                "var": var,
                "key_prefix": k[:12],
                "key_suffix": k[-8:] if len(k) >= 8 else k,
                "key_len": len(k),
            }
    return {"env_file": str(env_file), "var": None, "key_prefix": "", "key_suffix": "", "key_len": 0}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _under(base: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def outputs_base(formal: bool = False) -> Path:
    """Formal 50× → out_root; smoke/stress/debug → out_root_dev."""
    paths = load_paths()
    key = "out_root" if formal else "out_root_dev"
    if key not in paths:
        raise KeyError(f"paths.yaml missing {key}")
    return Path(paths[key])


def out_dir(task: str, harness: str, model: str, formal: bool = False) -> Path:
    return outputs_base(formal) / task / harness / model_slug(model)


def _formal_bases(paths: dict) -> list[Path]:
    bases = [Path(paths["out_root"]).resolve()]
    if paths.get("out_root_pfs"):
        bases.append(Path(paths["out_root_pfs"]).resolve())
    return bases


def guard_out_root(out_root: Path, formal: bool) -> None:
    """Refuse mixing: non-formal must not write into formal tree; formal must not use _dev.

    Formal may write under out_root (NFS) or out_root_pfs (local PFS, same layout).
    """
    paths = load_paths()
    formal_bases = _formal_bases(paths)
    dev_base = Path(paths["out_root_dev"]).resolve()
    r = out_root.resolve()
    if formal:
        if _under(dev_base, r):
            raise RuntimeError(f"--formal refuses out_root_dev: {r}")
        if not any(_under(b, r) for b in formal_bases):
            raise RuntimeError(
                f"--formal requires out under one of {formal_bases}, got {r}"
            )
        return
    # smoke / stress / default
    for formal_base in formal_bases:
        if _under(formal_base, r) and not _under(dev_base, r):
            raise RuntimeError(
                f"refusing non-formal write into formal tree {formal_base}; "
                f"use out_root_dev ({dev_base}) or pass --formal"
            )

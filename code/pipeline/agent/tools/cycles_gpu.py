"""Cycles GPU backend + card pin for the white-model release tools.

Why OptiX vs CUDA
-----------------
Both drive the same NVIDIA GPU through Cycles, but different APIs:

- **OptiX** (preferred): NVIDIA's ray-tracing API (RT cores / optimized BVH).
  On H800-class cards this is typically several× faster for path tracing.
- **CUDA**: Generic GPU compute path. Works everywhere CUDA does, but Cycles
  kernels are usually slower than OptiX for the same sample count.

`_final_bl.py` historically tried OPTIX then CUDA. A bench-only CUDA pin once
overrode that and made finals ~10× slower — keep OptiX first here.

Multi-GPU
---------
Blender/NVML may list every card and enable them all. When
`CUDA_VISIBLE_DEVICES` / `WHITEBOX_GPU` is set, only that physical index is
enabled so parallel jobs do not steal each other's GPUs.

Usage
-----
- Imported by `_final_bl.py` via `select_cycles_gpu()`.
- Also safe as `blender -P cycles_gpu.py` (installs load/render hooks) — used
  by `bl.sh` and the GT50 `bin_wrap/blender` timing wrapper.
"""
from __future__ import annotations

import os

_PINNED = False
_IN_PIN = False


def allowed_gpu_indices() -> set[int] | None:
    for key in ("WHITEBOX_GPU", "CUDA_VISIBLE_DEVICES"):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        out: set[int] = set()
        for part in raw.split(","):
            part = part.strip()
            if part.isdigit():
                out.add(int(part))
        if out:
            return out
    return None


def _refresh(prefs) -> None:
    refresh = getattr(prefs, "refresh_devices", None)
    get = getattr(prefs, "get_devices", None)
    orig_refresh = getattr(refresh, "_wb_orig", refresh)
    orig_get = getattr(get, "_wb_orig", get)
    if callable(orig_refresh):
        orig_refresh()
    elif callable(orig_get):
        orig_get()


def select_cycles_gpu(prefer: tuple[str, ...] = ("OPTIX", "CUDA"), reason: str = "") -> str | None:
    """Pick OptiX (else CUDA), enable only the assigned GPU, set scene to GPU.

    Returns the backend name ("OPTIX"/"CUDA") or None if nothing usable.
    """
    global _IN_PIN
    if _IN_PIN:
        return None
    try:
        import bpy  # noqa: WPS433
    except Exception:
        return None

    _IN_PIN = True
    try:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            scene = bpy.context.scene
        except Exception as e:
            print(f"[cycles_gpu] no cycles prefs: {e}", flush=True)
            return None

        allowed = allowed_gpu_indices()
        cur = (getattr(prefs, "compute_device_type", None) or "").upper()
        kinds: list[str] = []
        for k in (cur, *prefer):
            k = (k or "").upper()
            if k in ("OPTIX", "CUDA") and k not in kinds:
                kinds.append(k)

        chosen = None
        for kind in kinds:
            try:
                prefs.compute_device_type = kind
                _refresh(prefs)
            except Exception:
                continue
            if any(getattr(d, "type", None) == kind for d in prefs.devices):
                chosen = kind
                break
        if not chosen:
            print(f"[cycles_gpu] skip (no OPTIX/CUDA yet) ({reason})", flush=True)
            return None

        gpu_devs = [d for d in prefs.devices if getattr(d, "type", None) == chosen]
        if allowed is None:
            want = set(range(len(gpu_devs)))  # no pin requested → keep all of this backend
        elif len(gpu_devs) <= 1:
            want = {0}
        else:
            want = set(allowed)

        enabled = []
        gpu_i = 0
        for d in prefs.devices:
            dtype = getattr(d, "type", None)
            if dtype == chosen:
                use = gpu_i in want
                try:
                    d.use = use
                except Exception:
                    pass
                if use:
                    enabled.append(f"{chosen}[{gpu_i}]:{getattr(d, 'name', '?')}")
                gpu_i += 1
            else:
                try:
                    d.use = False
                except Exception:
                    pass

        try:
            scene.cycles.device = "GPU"
        except Exception:
            pass

        tag = f" ({reason})" if reason else ""
        print(
            f"[cycles_gpu] CVD={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
            f"WHITEBOX_GPU={os.environ.get('WHITEBOX_GPU')!r} "
            f"backend={chosen} enabled={enabled or 'NONE'}{tag}",
            flush=True,
        )
        return chosen
    finally:
        _IN_PIN = False


def _install_hooks() -> None:
    global _PINNED
    if _PINNED:
        return
    _PINNED = True
    try:
        import bpy
        from bpy.app.handlers import persistent
    except Exception:
        select_cycles_gpu(reason="import-only")
        return

    @persistent
    def _load_post(_dummy):  # noqa: WPS430
        select_cycles_gpu(reason="load_post")

    @persistent
    def _render_init(_dummy):  # noqa: WPS430
        select_cycles_gpu(reason="render_init")

    if _load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_load_post)
    if _render_init not in bpy.app.handlers.render_init:
        bpy.app.handlers.render_init.append(_render_init)

    def _timer():  # noqa: WPS430
        select_cycles_gpu(reason="timer")
        return 5.0

    try:
        if not bpy.app.timers.is_registered(_timer):
            bpy.app.timers.register(_timer, first_interval=0.2)
    except Exception:
        pass

    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for meth_name in ("get_devices", "refresh_devices"):
            meth = getattr(prefs, meth_name, None)
            if meth is None or getattr(meth, "_wb_pinned", False):
                continue
            orig = meth

            def _make(o, name):
                def _wrapped(*args, **kwargs):
                    ret = o(*args, **kwargs)
                    select_cycles_gpu(reason=f"after_{name}")
                    return ret

                _wrapped._wb_pinned = True  # type: ignore[attr-defined]
                _wrapped._wb_orig = o  # type: ignore[attr-defined]
                return _wrapped

            setattr(prefs, meth_name, _make(orig, meth_name))
    except Exception:
        pass

    select_cycles_gpu(reason="startup")


# Blender `-P cycles_gpu.py` runs this as __main__ → install hooks.
# `import cycles_gpu` from _final_bl only uses select_cycles_gpu().
if __name__ == "__main__":
    _install_hooks()

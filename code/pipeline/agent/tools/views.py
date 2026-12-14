#!/usr/bin/env python3
"""Look at a white model from the video's camera and from around it (fuse_v2 agent tool).

    python views.py scene.blend OUTDIR [--frames 20 110 200] [--video source.mp4] [--masks run/shot01/masks.npz]

Writes OUTDIR/source.jpg (source frame | white model at the same camera, per
frame), OUTDIR/orbit.jpg (four views from 45° up around the scene, and the
top view with the ceiling lifted), OUTDIR/objects.json. About 10-20 s.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def label(image: np.ndarray, text: str) -> np.ndarray:
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def main() -> None:
    import time as _time

    _started = _time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("blend", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, nargs="*", default=None)
    parser.add_argument("--video", type=Path, help="the source video, for side-by-side source views")
    parser.add_argument("--masks", type=Path, help="people masks: from the video's camera, show dolls only where the video shows them")
    args = parser.parse_args()
    out = args.out
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    frames = args.frames
    if frames is None and args.video:
        count = int(cv2.VideoCapture(str(args.video)).get(cv2.CAP_PROP_FRAME_COUNT))
        frames = [int(v) for v in np.linspace(count * 0.05, count * 0.95, 6)]
    spec = raw / "spec.json"
    spec.write_text(json.dumps({"frames": frames or [], "orbit": 4, "top": True, "width": 960,
                                "masks": str(args.masks.resolve()) if args.masks else None}))
    result = subprocess.run([str(HERE / "bl.sh"), "--background", str(args.blend), "--python", str(HERE / "_views_bl.py"), "--",
                             str(raw), str(spec)], capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:], result.stderr[-3000:])
        sys.exit(1)
    rows = []
    source = {}
    if args.video and frames:
        capture, index = cv2.VideoCapture(str(args.video)), 0
        while capture.grab():
            if index in frames:
                source[index] = capture.retrieve()[1]
            index += 1
    for frame in frames or []:
        model = cv2.imread(str(raw / f"source_{frame:04d}.png"))
        if model is None:
            continue
        pair = [label(model, f"white model, video camera, frame {frame}")]
        if frame in source:
            pair.insert(0, label(cv2.resize(source[frame], (model.shape[1], model.shape[0])), f"video frame {frame}"))
        rows.append(np.hstack(pair))
    if rows:
        cv2.imwrite(str(out / "source.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    orbit = [label(cv2.imread(str(path)), path.stem.replace("_", " ")) for path in sorted(raw.glob("orbit_*.png"))]
    top = cv2.imread(str(raw / "top.png"))
    if top is not None:
        orbit.append(label(top, "top view (ceiling lifted)"))
    while len(orbit) % 2:
        orbit.append(np.zeros_like(orbit[0]))
    cv2.imwrite(str(out / "orbit.jpg"), np.vstack([np.hstack(orbit[i:i + 2]) for i in range(0, len(orbit), 2)]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    (out / "objects.json").write_text((raw / "objects.json").read_text())
    with open(args.out.parent / "tool_times.tsv", "a") as log:
        log.write(f"views\t{_time.time() - _started:.1f}\n")
    print(out / "source.jpg", out / "orbit.jpg", out / "objects.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The products of a white model: the .blend, the shot from the video's camera, side by side with the video, and
an orbit around the whole scene (fuse_v2).

    python final.py scene.blend source.mp4 OUTDIR [--masks run/shot01/masks.npz]

Without --masks, the masks of the run named in case.json next to scene.blend (the agent's WORK) are used. With
them, the shot from the video's camera shows each doll only while the video shows that person.

Writes OUTDIR/whitemodel.blend (a copy), whitemodel.mp4, compare.mp4 (video | white model), orbit.mp4.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
FFMPEG = str(HERE.parents[1] / "bin" / "ffmpeg")


def main() -> None:
    blend, source, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    masks = Path(sys.argv[sys.argv.index("--masks") + 1]) if "--masks" in sys.argv else None
    case = blend.resolve().parent / "case.json"
    if masks is None and case.exists():
        masks = Path(json.loads(case.read_text())["run"]) / "shot01" / "masks.npz"
    shutil.copy(blend, out / "whitemodel.blend")
    subprocess.run([str(HERE / "bl.sh"), "--background", str(blend), "--python", str(HERE / "_final_bl.py"), "--", str(out)]
                   + ([str(masks.resolve())] if masks and masks.exists() else []),
                   check=True, stdout=open(out / "blender.log", "w"), stderr=subprocess.STDOUT)
    fps = cv2.VideoCapture(str(source)).get(cv2.CAP_PROP_FPS)
    for name, pattern in (("whitemodel", "frames/frame_%04d.png"), ("orbit", "orbit/orbit_%04d.png")):
        subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-framerate", f"{fps:.6f}", "-i", str(out / pattern), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", str(out / f"{name}.mp4")], check=True)
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", str(source), "-i", str(out / "whitemodel.mp4"), "-filter_complex",
                    "[0:v]scale=-2:404,setsar=1[a];[1:v]scale=-2:404,setsar=1[b];[a][b]hstack", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-crf", "20", "-an", str(out / "compare.mp4")], check=True)
    shutil.rmtree(out / "frames")
    shutil.rmtree(out / "orbit")
    print(out)


if __name__ == "__main__":
    main()

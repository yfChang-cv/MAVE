"""Fast views of a white model (inside Blender; driven by views.py).

    bl.sh --background scene.blend --python _views_bl.py -- outdir spec.json

spec: {"frames": [...] source-camera frames, "orbit": 4, "top": true, "width": 960, "frame": mid frame for orbits,
       "video": {"kind": "orbit", "frames": N} for a turntable video instead}
Cycles on the GPU, 6 samples + denoiser (the scene's own grey look, people in
their colours): about a second a view. Writes PNGs and objects.json.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy  # noqa: E402
import wm  # noqa: E402
from mathutils import Vector  # noqa: E402

outdir, spec_path = sys.argv[sys.argv.index("--") + 1:][:2]
out = Path(outdir)
out.mkdir(parents=True, exist_ok=True)
spec = json.loads(Path(spec_path).read_text())
scene = bpy.context.scene
source_camera = scene.camera
width = int(spec.get("width", 960))
aspect = scene.render.resolution_y / scene.render.resolution_x
# Cycles on the GPU with a few samples and the denoiser: Workbench / EEVEE need an OpenGL display, which a
# headless node does not have (each view then waits ~3 minutes and comes out blank).
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.refresh_devices()
    except (TypeError, ValueError):
        continue
    if any(device.type == kind for device in prefs.devices):
        for device in prefs.devices:
            device.use = device.type == kind
        scene.cycles.device = "GPU"
        break
scene.cycles.samples = int(spec.get("samples", 6))
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 2
scene.render.use_persistent_data = True
scene.render.resolution_x = width
scene.render.resolution_y = int(round(width * aspect / 2)) * 2
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

# Scene bounds: the environment without the 200 m floor plane.
objects = wm.objects()
boxes = [item for item in objects if (item["max"][0] - item["min"][0]) < 150]
low = [min(item["min"][i] for item in boxes) for i in range(3)] if boxes else [-5, -5, 0]
high = [max(item["max"][i] for item in boxes) for i in range(3)] if boxes else [5, 5, 3]
cams = [obj for obj in bpy.data.objects if obj.type == "CAMERA"]
center = Vector([(low[i] + high[i]) / 2 for i in range(3)])
radius = max(high[0] - low[0], high[1] - low[1], 4.0) * 0.5
(out / "objects.json").write_text(json.dumps({"bounds": [low, high], "objects": objects}, indent=1))

viewer = bpy.data.objects.new("_viewer", bpy.data.cameras.new("_viewer"))
scene.collection.objects.link(viewer)
viewer.data.lens = 24
viewer.data.clip_end = 1000


def look(position: Vector, target: Vector) -> None:
    viewer.location = position
    viewer.rotation_euler = (target - position).to_track_quat("-Z", "Y").to_euler()


def render(path: Path) -> None:
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


if "video" in spec:
    # Turntable while the shot plays: one turn over the shot.
    frames = scene.frame_end - scene.frame_start + 1
    scene.camera = viewer
    distance = radius * 2.2
    for index, frame in enumerate(range(scene.frame_start, scene.frame_end + 1)):
        angle = 2 * math.pi * index / frames
        scene.frame_set(frame)
        look(center + Vector((distance * math.cos(angle), distance * math.sin(angle), distance * 0.6)), center)
        render(out / f"orbit_{index + 1:04d}.png")
    sys.exit(0)

if spec.get("masks"):  # from the video's camera, people only where the video shows them
    for line in wm.people_as_video(spec["masks"]):
        print(line)
for frame in spec.get("frames", []):
    scene.camera = source_camera
    scene.frame_set(int(frame) + 1)
    render(out / f"source_{int(frame):04d}.png")

wm.clear_people_as_video()
scene.frame_set(int(spec.get("frame", (scene.frame_start + scene.frame_end) // 2)))
scene.camera = viewer
distance = radius * 2.2
for index in range(int(spec.get("orbit", 4))):
    angle = math.radians(45 + 90 * index)
    look(center + Vector((distance * math.cos(angle), distance * math.sin(angle), distance * 0.7)), center)
    render(out / f"orbit_{index:02d}_az{int(math.degrees(angle))}.png")
if spec.get("top", True):
    viewer.data.type = "ORTHO"
    # Ortho scale spans the image width: fit the x extent, and the y extent through the aspect.
    viewer.data.ortho_scale = max(high[0] - low[0], (high[1] - low[1]) / aspect) * 1.15
    viewer.location = (center.x, center.y, high[2] + 30)
    viewer.rotation_euler = (0.0, 0.0, 0.0)
    # Lift the ceiling off for the top view.
    hidden = [obj for obj in bpy.data.objects if obj.type == "MESH" and "ceiling" in (obj.users_collection[0].name + obj.name)]
    for obj in hidden:
        obj.hide_render = True
    render(out / "top.png")
    for obj in hidden:
        obj.hide_render = False

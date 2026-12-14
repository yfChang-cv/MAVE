"""Final products of a white model (inside Blender; driven by final.py).

    bl.sh --background scene.blend --python _final_bl.py -- outdir

frames/: the shot from the video's camera with the scene's own render settings
(Cycles, full resolution); orbit/: one turn around the scene while the shot
plays (Cycles on the GPU, 12 samples, 960 px), ceilings hidden (dollhouse view).
"""

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy  # noqa: E402
import cycles_gpu  # noqa: E402
import wm  # noqa: E402
from mathutils import Vector  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
out = Path(args[0])
masks = args[1] if len(args) > 1 else None
scene = bpy.context.scene
# OptiX first (fast path-tracing on NVIDIA), else CUDA; pin to WHITEBOX_GPU / CVD.
if cycles_gpu.select_cycles_gpu(reason="_final_bl") is None:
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
scene.render.image_settings.file_format = "PNG"
# The deliverable is at the video's own resolution (WB_SIZE = "W H", even), which can be larger than the pipeline's
# working size (it reads videos at most 1280 wide); the camera keeps its horizontal field of view.
if os.environ.get("WB_SIZE"):
    scene.render.resolution_x, scene.render.resolution_y = (int(v) for v in os.environ["WB_SIZE"].split())
    scene.render.resolution_percentage = 100
scene.render.filepath = str(out / "frames" / "frame_")
# From the video's camera, each person's doll only while the video shows that person (the pipeline keeps dolls
# through occlusions, which can put one in view where the video shows nobody); the orbit shows them throughout.
if masks:
    for line in wm.people_as_video(masks):
        print(line)
bpy.ops.render.render(animation=True)
wm.clear_people_as_video()
if os.environ.get("WB_ORBIT", "1") == "0":  # run.py without --extras: the source view only
    sys.exit(0)

objects = [item for item in wm.objects() if item["max"][0] - item["min"][0] < 150]
low = [min(item["min"][i] for item in objects) for i in range(3)]
high = [max(item["max"][i] for item in objects) for i in range(3)]
center = Vector([(low[i] + high[i]) / 2 for i in range(3)])
radius = max(high[0] - low[0], high[1] - low[1], 4.0) * 0.5
viewer = bpy.data.objects.new("_orbit", bpy.data.cameras.new("_orbit"))
scene.collection.objects.link(viewer)
viewer.data.lens = 24
viewer.data.clip_end = 1000
scene.camera = viewer
# Dollhouse view: ceilings off for the orbit, so the inside of an enclosed place shows.
for obj in bpy.data.objects:
    if obj.type == "MESH" and obj.users_collection and "ceiling" in (obj.users_collection[0].name + obj.name):
        obj.hide_render = True
scene.cycles.samples = 12
width = 960
scene.render.resolution_y = int(round(width * scene.render.resolution_y / scene.render.resolution_x / 2)) * 2
scene.render.resolution_x = width
frames = scene.frame_end - scene.frame_start + 1
distance = radius * 2.2
for index, frame in enumerate(range(scene.frame_start, scene.frame_end + 1)):
    angle = math.radians(45) + 2 * math.pi * index / frames
    scene.frame_set(frame)
    position = center + Vector((distance * math.cos(angle), distance * math.sin(angle), distance * 0.6))
    viewer.location = position
    viewer.rotation_euler = (center - position).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(out / "orbit" / f"orbit_{index + 1:04d}.png")
    bpy.ops.render.render(write_still=True)

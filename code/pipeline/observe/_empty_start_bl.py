"""Empty start (inside Blender): keep the actors (the camera, the people, the moving vehicles) and the lights; drop every
shape of the place, the floor included.

    bl.sh --background coarse.blend --python _empty_start_bl.py -- empty.blend

Data preparation measures the place (points, walls, ceilings, support levels) but builds none of it: the agent builds
the floor (or several floors, stairs, platforms) like every other part of the place. The place's shapes are the objects
in the Environment collection and its sub-collections (env_wall, env_car, ...; the floor lies directly in Environment).
Moving vehicles are in the Vehicles collection (animated) and stay with the people.
"""

import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1]
root = bpy.data.collections.get("Environment")
gone = [o for o in (root.all_objects if root else []) if o.type == "MESH"]
names = sorted(o.name for o in gone)
for obj in gone:
    bpy.data.objects.remove(obj, do_unlink=True)
for collection in [c for c in bpy.data.collections if c.name.startswith("env_") and not c.all_objects]:
    bpy.data.collections.remove(collection)
print(f"empty start: dropped {len(names)} shapes ({', '.join(names[:12])}{' ...' if len(names) > 12 else ''}); "
      f"kept {sorted(o.name for o in bpy.data.objects)}")
bpy.ops.wm.save_as_mainfile(filepath=out)

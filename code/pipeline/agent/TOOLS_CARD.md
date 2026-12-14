# Blender agent card with tools (MAVE): complete the white model as a whole place

A white model of one video shot is open in Blender: dolls for the people and an animated camera that match the
video, nothing else (no floor: you build it). With the empty start (the default, `case.json` "start": "empty") the place is yours to build
from the prepared data; with "start": "coarse" the pipeline's grey shapes for the place are there too, matching the
video from its camera but incomplete from anywhere else (walls stop where the camera stopped looking, no ceiling,
far parts missing, objects only front faces). **Make it one complete, coherent white model of the place**, as a set
designer blocks it out from this footage, so a camera can go anywhere and still see a believable space. Simple grey
boxes, cylinders, wedges, ellipsoids; no detail work.

Work as you judge best: look, measure, edit, as many times as you need. The
data and tools below are already prepared so you do not have to write
extraction code; use what helps, ignore what does not, and write your own
code on `points.npz` if a question needs it.

## Already prepared in WORK (read what you need)

- `look_0/`: `source.jpg` (video | model from the video's camera, six
  moments), `orbit.jpg` (the model from four sides and above, ceilings
  hidden), `maps.jpg` (the video's 3D points from above / front / side plus a
  height map of the highest point per 0.25 m cell; green floor, blue
  structure, orange objects; the model's shapes outlined; red camera path),
  `objects.json` (every shape: name, min, max).
- `query/slices.jpg`: top views of the points in height bands 0.3-2, 2-3.2,
  3.2+ m (where walls are at eye height, where the ceiling is low, where the
  space goes double height). `query/side.jpg`: side and front views of the
  whole place coloured by label (ceiling red, wall blue, door magenta, glass
  cyan, ...). `query/labelmap.jpg`: top and front views coloured by every
  label (sky dropped; for outdoor scenes: road, field, tree, house ...).
- `query/people.txt`: each doll (its name in Blender), the video frames it is
  seen, its posture over time (stand / sit, from its joints), and its
  body-model / DA3 distance ratio, with a warning where they disagree.
- `query/camera.txt`: the video camera per keyframe (position, forward = where
  it looks, right = the video's right side, in world axes).
  `query/ground.txt`: the fitted ground plane (the reconstructed ground can be
  tilted, especially outdoors: then "floor at z = 0" does not hold and shapes
  must stand on the plane). `query/labels.txt`: every label with its median
  and extent.
- `summary.json`: measured axis-aligned wall planes (axis 0: a wall at x =
  `at` running along y over `along`; axis 1: at y = `at` along x; `top` its
  highest point), ceiling rectangles with their height, and `levels_measured`:
  level surfaces people can stand on (ground, floors, landings, steps), each a
  rectangle `min`..`max` at height `z` with its main label. Measurements, not
  decisions: walls behind glass or reflections can be measured too deep. Each
  step report lists the measurements no shape stands for yet, by a key
  (`wall x=3.20`, `level z=0.45`, `ceiling z=2.70`): build them, or name the key
  in notes.md with why it is left out.
- `grid_*.jpg`: three video frames with a pixel grid. `points.npz`: P (N x 3
  points, people removed), L (label index per point), names.

## Tools (from `$MAVE_CODE/agent/tools/`, also on PATH in the agent WORK)

```bash
# From repo: source code/pipeline/env.sh   # machine paths (Python, Blender, models)
P=$WB_PYTHON
# ask the points (about 2 s each)
$P query.py $WORK region X0 X1 Y0 Y1 [Z0 Z1] [--label wall,door]  # heights, labels, extent (only those labels)
$P query.py $WORK wall x 0.2 3 16 [--bin 0.25]  # wall on x = 0.2 for y 3..16: per bin points, median x, lowest..highest z
                                                 # (a doorway: a bin whose lowest point is high)
$P query.py $WORK ground [x y ...] --shapes N   # ground plane, ground z at points, shapes of look_N floating / sinking
$P query.py $WORK labels | camera               # as the prepared .txt files
$P query.py $WORK labelmap X0 X1 Y0 Y1          # zoomed top / front by label → $WORK/query/labelmap.jpg
$P query.py $WORK slices X0 X1 Y0 Y1            # zoomed height-band top views → $WORK/query/slices.jpg
$P query.py $WORK side X0 X1 Y0 Y1              # zoomed side / front by label → $WORK/query/side.jpg
# one edit round: apply WORK/edit_N.py to step_{N-1}.blend → step_N.blend, render look_N/, report (about 15 s)
CUDA_VISIBLE_DEVICES=$GPU $P step.py $WORK N
# submit: checks the task's checklist items it can check, then copies the last step to final.blend (or says what is missing)
$P finish.py $WORK
```

`step.py` prints whatever your edit script prints (so a probe, e.g. printing
`objects()` or a camera matrix, works inside an edit script; Blender cannot
start on its own here), and every shape you added or changed with the share of
its pixels that stands in front of what the video saw and the frames where it
does most. A high share can mean the shape hides
something the video shows, but it is often wrong near glass, mirrors, polished
floors, lights, ceilings and edges: a hint to look at, not an order.

An edit script is Blender Python with helpers already imported:

```python
box("lobby_back_wall", center=(0.0, 15.2, 1.5), size=(6.0, 0.15, 3.0), category="wall")
cylinder("lobby_column", center=(0.1, 15.3, 3.5), radius=0.3, height=7.0, category="column")
wedge("ramp", center=(1, 2, 0.25), size=(2, 3, 0.5), yaw=0.0, category="ramp")
ellipsoid("plant_2", center=(...), size=(0.8, 0.8, 1.2), category="plant")
move("wall_09", center=(...)); resize("wall_09", size=(...)); delete("misc_03")
```

### Minimal `edit_1.py` skeleton (land step 1 first)

Read `summary.json` / `query/labels.txt` / `look_0/`, then write a **coarse** enclosing place and run `step.py $WORK 1` before more region queries. Example pattern (numbers from your measurements):

```python
# edit_1.py — coarse place only; refine in edit_2+
box("main_floor", center=(0, 4, -0.05), size=(12, 14, 0.1), category="floor")
box("back_wall", center=(0, 10, 1.5), size=(10, 0.2, 3.0), category="wall")
box("left_wall", center=(-5, 5, 1.5), size=(0.2, 10, 3.0), category="wall")
box("right_wall", center=(5, 5, 1.5), size=(0.2, 10, 3.0), category="wall")
# add 1–3 main props as whole boxes; do not polish yet
```

Metres, z up, the main ground near z = 0 (unless `ground.txt` says it is tilted; build each level at its
measured height),
size = full extents, yaw in radians about z. Ceilings use category `ceiling`.
A `wedge` with yaw = 0 is high on its -y side and slopes down to +y; yaw = pi
is high at +y, yaw = pi/2 high at +x, yaw = -pi/2 high at -x (a gable roof =
two wedges back to back).

## People against the place

`step.py` also reports, for every doll, the objects it passes through more than
3 cm deep (video frames, how deep; exact for the helpers' shapes), the structure
it crosses (walls, ceilings, doors, windows: listed, fix only if wrong) and the
frames where its feet float above or sink into the surface under them, and each
doll's height, distance and lambda. The video is right about how a person moves
and where they are in the picture; the doll's lambda (near and short, or far and
tall) and the shapes' places are estimates. Fix what is wrong:

- a shape in the wrong place (stairs not under the person who stands on them in
  the video, a table the person walks through in the 3D but behind it in the
  video): move or resize the shape;
- the doll at the wrong place: set its lambda in an edit script, one judgement
  per call (the doll is scaled about the camera: distance and height change
  together, the video's camera sees exactly the same doll):

  ```python
  print(set_person("P01_person_1", stand_on="landing_upper"))   # stands on that shape: soles on its top
  print(set_person("P04_person_4", height=1.30))                # is this tall (a child the video shows)
  print(set_person("P02_person_2", scale=1.0))                  # lambda itself: 1 = as prepared
  ```
  One lambda for the whole shot. `frames=(first, last)` (video frames, 0-based)
  for stand_on only chooses the frames where the person is on that shape (the fit
  uses them); the lambda still holds for the whole shot. It prints lambda, the
  height and distance it gives, and the gap left to the shape; it refuses a
  lambda outside 0.5..2 or a height outside 0.8..2.2 m. Where they stand and how
  tall they are check each other: an implausible height from stand_on means the
  shape (or the track) is wrong, not the doll;
- not a person (a statue, a reflection, a post taken for a head), or not this
  person over some frames: `print(drop_person("P03_person_3", why="the newel
  post", frames=None))` hides it (the whole shot, or `frames=(a, b)`); name it in
  notes.md; `undrop_person(name)` undoes a whole-shot drop;
- the person really is off every surface (jumping, riding, carried, or on
  something the video does not show): leave the doll, name it in notes.md with
  why.

## When the tools are not enough: make your own

If you need something the prepared data and tools do not give (another
view, a measurement, a check), build it yourself: put each tool in
`WORK/agent_tools/` as a small script with a docstring (what question it
answers, how to run it), and use it like the others. Do not edit the
toolkit's own files. Record every tool you make in `WORK/tools_log.md`: its
name, the question it answers, why the prepared tools did not answer it, and
whether it was worth it. We use this log to extend the toolkit for the next
scenes, so be specific.

## What makes it good

- Indoors, every space the video shows is enclosed: walls continue to where
  they end or meet, the far areas (a lobby, the other side of a corridor) have
  their walls at the measured places, ceilings at the measured heights, and real
  openings and double-height voids stay open. Outdoors, the ground, the
  buildings and what stands there are built; the place need not be closed in.
- Furniture and pillars are whole; what clearly repeats is repeated.
- From the video's camera nothing new stands in front of what the video
  shows, and the people stay visible.
- No floating or duplicate fragments.

## Rules

Do not touch people (except `set_person` and `drop_person`), moving vehicles (the `Vehicles` collection) or the
camera; parked vehicles are part of the place (build them); add only what the video shows or clearly implies; name shapes by what they are; write only in WORK; do
not modify any code. At the end write `WORK/notes.md` with these three sections (they go into the run's log.md), then
submit with `finish.py $WORK` (it copies the last good step to `WORK/final.blend`):

```
## Summary        the place; what you built or changed and why; which prepared data and query commands you used
## Checks         what you checked and how (views, frames, queries, step reports) and what you saw
## Known issues   what is still wrong or uncertain
```

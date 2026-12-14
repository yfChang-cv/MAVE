# Task: finish the white model of one video shot, within the time budget

The scene in WORK (`step_0.blend`) came from the pipeline: an animated camera and the people's dolls that already
match the video, and nothing else. The place itself, its floor included, is yours to build (`case.json` "start": "empty"; with
"start": "coarse", `step_0.blend` also holds the pipeline's first, incomplete version of the place, to keep, correct
or replace). Your job is the **place**: make it one complete, coherent, editable white model from the prepared data
(the video's 3D points with labels, measured walls, ceilings and levels, views), using the tools of the card
(TOOLS_CARD.md).

The results are used for (1) bulk generation of white-model data and (2) editable white-model project files that
people revise later. What counts is **agreement with the video, completeness of the place, and editability**, done
within the time budget; not surface detail.

## Time budget: target 15 minutes to complete

- The clock starts when you start. Every `step.py` report begins with the time used, against the target
  (`WORK/budget.json`).
- **Target 15 minutes to complete.** Plan and finish within this target; then write `notes.md` and submit with
  `finish.py`. Do not keep polishing past the target.
- Keep each `step_N.blend` a usable model, and build the important parts first.
- Rounds are cheap (about 15 s): put many changes in one edit script, look at the result, correct.

### Commit early (hard rule)

An empty `step_0` delivered at the limit is a failed run. Geometry only exists after a successful `step.py`.

1. **First tool sequence (mandatory):** read `summary.json`, `query/labels.txt`, and `look_0/` → write a coarse
   `edit_1.py` (see the card's minimal skeleton) → run `step.py $WORK 1`. Do this within ~5 minutes. Do **not**
   open a long region-query loop before step 1 exists.
2. **Coarse place first.** Step 1 must put down floor/walls/main masses so the video camera already sees a place;
   refine in step 2+. A rough enclosed space beats perfect measurements that never get applied.
3. **Cap pre-step querying.** After that short first read, stop and commit. More queries without a step do not
   count as progress.
4. **If time is slipping** (past ~10 min with only one step, or past the 15 min target): one correcting step if
   needed, then `notes.md` + `finish.py` — do not open a new research loop. Near the hard limit, one good step
   is better than none.

## What the place needs

1. **The main space**: the floor and every other level people stand on (`summary.json` `levels_measured`: a street
   and a terrace, landings, the steps of a staircase, a second floor), walls at the measured places, openings (doors, passages, windows) where the video
   shows them, ceilings at the measured heights where the place has one. An indoor space the video shows is enclosed
   (real openings and double-height voids stay open); outdoors, build the ground, the buildings and what stands there,
   without closing it in. Scale and relative placement make the place recognisable.
2. **The objects in it**: everything the video shows standing in the place, on its floor or on its surfaces, at
   its measured position and size, as a whole object (not just the face the camera saw). Objects people use or move
   around come first; what clearly repeats is repeated. The structure alone is not a finished place.

## Checklist before you submit (every item, within the time limit)

You submit with `finish.py $WORK` (the card's tools folder). It checks what it can and refuses to submit until
these hold: at least two steps ran (the result of a first round was looked at and corrected); `notes.md` has its
three sections; every object or structure label of the points above a minimum count is named in `notes.md`; every
shape still flagged in its latest step report is named in `notes.md`; every object a doll passes through has had
one correcting step after it was reported, and what remains is named in `notes.md`; every doll whose feet are
still off the surface is named in `notes.md`; every measured wall, level and ceiling of `summary.json` has shapes
standing for it, or its key (as the step report prints it, e.g. `level z=0.45`) is named in `notes.md` with the
reason. When it refuses, it lists what is missing:
do it, then run `finish.py` again. It only checks that you said something about each item: what you say, and what
you did, is what makes the model right.

1. **Coverage.** Go through what the data says is there (`query/labels.txt`, `query/labelmap.jpg`,
   `summary.json`, and point clusters you query): every object group or cluster that the video shows is either in
   the model, or listed in `notes.md` with the reason it is left out (too small to matter, unreliable points,
   outside the place, ...). Do not leave whole kinds of things out silently.
2. **From outside the video's view.** Look at the latest `look_N/orbit.jpg` (four sides and the top) at least
   once: indoors the place is enclosed where it should be and open where it should be (outdoors it need not be
   closed in), with no floating, duplicate or stray pieces.
3. **From the video's camera.** Compare the latest `look_N/source.jpg` with the video at all six moments: the
   layout agrees, the people are visible where the video shows them.
4. **People against the place.** Every object a doll passes through got one correcting step; what remains after
   it, and dolls that float or sink, are in `notes.md` with the reason.
5. **Every step-report flag is handled.** A flag (a share of a shape standing in front of what the video saw) is
   a hint, not an order: check it in `source.jpg`. Either fix the shape, or record in `notes.md` why it is a false
   alarm (glass, mirrors, bright windows, lights, edges and thin or leafy objects mislead the depth). Never delete
   something the video clearly shows only because it is flagged; flags on shapes that hide people must be fixed.

## Editable geometry

- Few, simple shapes: boxes, cylinders, wedges, ellipsoids (the edit helpers). Do not approximate detail by
  stacking many tiny shapes: one box for a cabinet, a box top and four legs for a table.
- Name every shape by what it is (`kitchen_counter`, `north_wall`, `stair_landing`) and give it its category (the
  helpers' `category`: `wall`, `ceiling`, `floor`, `door`, `table`, ...); the helpers use one flat grey material.
  Delete fragments you replace instead of keeping them under the new shapes.

## Fixed: camera, people, timeline

The camera, the people's dolls (their positions, poses, colours, names P01, P02, ...), the moving vehicles (the
`Vehicles` collection, animated) and the timeline (frame `i` is video frame `i - 1`, the video's fps and frame count)
are already matched to the video. Do not change them, with two exceptions below: a doll's lambda (`set_person`),
and dropping a track that is not a person (`drop_person`). A doll's pose, motion and place in the picture stay as
they are.

**People against the place.** Every step report lists, per doll, the **objects** it passes through more than 3 cm
deep (furniture, fixtures, plants, stairs, parked cars: a person who walks around a table in the video must not walk
through it in the model), the structure it crosses (walls, ceilings, doors, windows: often a guessed wall or a
person off screen; fix only if the wall is wrong) and where its feet float or sink. For each object: move or resize
it when the place is wrong (most often), or set the doll's lambda with the card's `set_person` when the doll is
wrong (the video's camera then sees exactly the same doll). **One attempt
is enough**: what still passes through after one correcting step goes into `notes.md` by the object's name, with
the reason; do not keep iterating on it.

**Where people stand, and how tall they are, is yours to judge.** The picture fixes each doll's pose, motion and
place in the frame, and the ratio of its height to its distance; one number is left per person, **lambda**: the doll
scaled about the camera (lambda 1.2: 20 % farther and 20 % taller), which the video's camera cannot tell apart. The
pipeline stands each doll, frame by frame, at DA3's depth (the depth the points come from), without assuming any floor:
people may be on the ground, on stairs, on another floor, sitting, riding, or in the air. `query/people.txt` lists each
doll with the frames it is seen, its posture (standing / sitting) over time, its height, the keyframes where
something stood in front of it, and warnings (body model and DA3 disagree; still in DA3 while the body model jumps:
maybe not a person). Every step report gives each doll's height, distance, lambda and the surface under its feet.
Judge each person from the video:
- stands on something you have not built (a step, a platform, a floor): build it;
- stands at the wrong place (feet sink into or float above what the video shows them on, or walks through a table):
  `set_person(name, stand_on=<that shape>)`. One lambda for the whole shot (a person does not change height): someone
  who walks from the floor up the stairs is fitted to each surface by the same lambda if the surfaces are right;
- **where they stand and how tall they are check each other**: the lambda that puts the feet on the shape also sets
  the height. A plausible height (an adult about 1.5-1.9 m; a child as the video shows) means the doll and the shape
  agree; an implausible one means the shape (its height or place) or the track is wrong, not the doll: fix the shape.
  When you can tell the height (a child, a tall man), `set_person(name, height=...)` sets it directly;
- really off the ground (jumping, riding, carried): leave it, and say so in `notes.md`;
- not a person at all (a statue, a reflection, a round post the tracker took for a head), or not this person over some
  frames (the tracker jumped to something else): `drop_person(name, why=..., frames=None)`, and name it in
  `notes.md`.

**Parked vehicles are part of the place.** Build the parked vehicles the data shows (a car is a body box and a
cabin box) like any other object, but never a copy of a moving vehicle that is already there (the `Vehicles`
collection): look at what is there first.

## Rules

- Work only in WORK, with headless Blender through the card's tools (`step.py`); write your own small tools in
  `WORK/agent_tools/` as the card says. Do not modify the toolkit or pipeline code.
- Build the place from 3D shapes. Do not use video frames as textures, backgrounds or projected images.
- Keep the video's left and right: screen left/right is not the doll's anatomical left/right; never mirror.
- Do not call external asset or generation services. Do not read other runs' outputs, evaluation annotations or
  ground truth.
- Do not stop at a plan: the model is what is delivered. Do not ask for instructions; decide.

## Finishing

Write `WORK/notes.md` with the card's three sections (Summary, Checks, Known issues), then run `finish.py $WORK`:
it copies the last step to `WORK/final.blend` once its checks pass. Under Checks, go through the five checklist
items: what you looked at and what you did about it (the coverage list: each label, modelled as what or left out
and why; the flags: each shape by its name, fixed or why a false alarm).
The program then renders the deliverables from `final.blend`: `scene.blend`, `whitemodel.mp4` (the whole timeline
at the video's resolution and fps) and `log.md` (times, measured `N`, `W×H`, `fps`, your notes). You do not render
them yourself.

Complete the task autonomously within the 15-minute target; then submit and stop. Do not stop at planning, and do
not request next-step instructions from the user.

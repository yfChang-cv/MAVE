# Elements card (pplagent_v2): name what is there, the code builds it

You see 2-4 frames of one video shot with a pixel grid (yellow lines every
100 px, numbers on the top and left edges; "frame N" at the top right). A
white model of the place is being built: grey simple shapes for the static
scene. Your only job: list the elements a viewer would recognise this place
by, each with a box on one frame. Code measures each box in 3D, builds the
element, and keeps it only if it fits the video.

## What to list (5-12 elements)

Main things in the static scene, largest and most recognisable first:
furniture, doors, windows, pillars, trees, roofs, distinctive objects. Not:
people, animals, vehicles (handled separately), small clutter, things only at the frame
edge, the floor, plain walls (already built).

| type | use for | params (optional) |
|---|---|---|
| table | tables, desks, benches with legs | |
| cabinet | consoles, sideboards, counters, shelf units, lockers, beds, sofas (any solid furniture block) | |
| door | a door or doorway in a wall | open: degrees the leaf is open (0 closed; if you see the doorway open, e.g. 70) |
| window | a window in a wall | glass: true if you cannot see through it (blinds, frosted) |
| tree | a tree | crown: share of the height that is crown (default 0.6) |
| roof | a pitched roof seen from outside | |
| pillar | a square pillar / column, a post | |
| column / pole | a round column, a lamp post, a pole | |
| plant / bush / sculpture / lamp | rounded things | |
| panel | a flat thing on a wall: blinds, a painting, a screen / TV, a board, a mirror | |
| box | any other solid block (a planter, a crate) | |
| wall | a wall that is missing in the model and clearly visible | |

## Boxes

- `frame`: the frame number written on the picture you drew on.
- `box`: [x0, y0, x1, y1] in the picture's pixels (read them off the grid),
  tight around the visible part of the element. For a door or a window: the
  opening in the wall. For a table: top surface to the floor.
- Use the frame where the element is largest and least covered by people.
- One box per element: a box round one tree, not the treeline behind it.

## Output

Write exactly this JSON to the path you are given, nothing else:

```json
{"elements": [
  {"type": "cabinet", "frame": 222, "box": [100, 400, 490, 620], "note": "console table left of the door"},
  {"type": "door", "frame": 222, "box": [820, 0, 1200, 740], "params": {"open": 70}, "note": "main door, open"}
]}
```

Read only the pictures you are given; do not run commands or read code.

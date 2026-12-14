"""Pick a shot's scene shapes all at once: the set whose render best matches the views.

v3 (and v4 up to v4r6) kept or dropped each proposal on its own, by
thresholds: how much of a shape may be seen through, how many people rays it
may stand in front of, when a wall cell opens. Each threshold was right for
some shots and wrong for others. Here every proposal goes into one pool and
one objective chooses among them, over every fit view at once:

- each pixel whose rendered depth (first hit of the chosen shapes and the
  floor) matches what the camera saw earns its weight from DA3 confidence
  (optional trusted masks can down-weight pixels; default is all equal);
- each pixel where a shape stands in front of what the camera saw costs
  twice its weight (a shape that is not there hides what is behind it);
- each pixel of a visible person with a shape in front of it costs
  HIDE_PENALTY: the source shows that person. "In front" is measured against
  the doll as well (the solve may stand it a little deeper than DA3 sees the
  person; up to DOLL_SLACK m, beyond that the doll is misplaced and the scene
  wins: a real wall 0.4 m behind someone stays) plus CLEARANCE, never against an arbitrary zone behind the person:
  counters, chairs and walls right behind people are common;
- each shape costs a little, so few large shapes beat many small ones that
  explain the same pixels.

Walls, building fronts and the ceiling enter as tiles, so the choice opens
them where they are seen through and keeps them where they are seen; chosen
tiles merge back into a few rectangles. The other alternatives of one object
(whole block, parts, seen box…) exclude each other.

The floor is part of the fit too (v4r8): a plane z = h + sx (x - cx) +
sy (y - cy), tilted up to FLOOR_TILT degrees. It is chosen first, alone,
by the same objective (its depth is analytic, so thousands of planes are
scored at once): where it matches the seen ground it earns, where it stands
in front of what the camera saw (the real ground lower, a step down, a
slope) it costs. Feet in view on the base floor pin it: the plane must pass
within SOLE_TOLERANCE of their soles, so only its tilt is free then (feet on
a platform above the base floor leave it free). A tilted floor must beat the
best flat one by FLOOR_GAIN, or the floor stays flat; and where the ground
is barely seen (under GROUND_SHARE of the fit pixels) the floor is not fitted
at all: out of sight, any plane scores alike.

Search: greedy additions (the shape that raises the objective most, until
none does), then greedy removals (using each pixel's two nearest chosen
surfaces, removing one shape is exact), then additions again. All candidate
renders are kept on the GPU, so each step scores every candidate at once.
"""

from __future__ import annotations

import math
import os

import numpy as np

# Rays every FIT_STEP-th pixel each way, on at most FIT_VIEWS keyframes.
FIT_STEP = 4
FIT_VIEWS = 24
# Weight of a matched pixel outside an optional trusted mask (trusted / default: 1).
SINGLE_WEIGHT = 0.3
# A shape in front of what was seen costs this many times the pixel's weight.
FRONT_WEIGHT = 2.0
# Kinds the camera sees through by nature cost less for it.
POROUS_FRONT = {"tree": 0.5, "plant": 0.5, "fence": 0.5, "railing": 0.5}
# A visible person pixel with a shape in front of the person or the doll (+ CLEARANCE m).
HIDE_PENALTY = 30.0
CLEARANCE = 0.1
DOLL_SLACK = 0.25
# Cost of a shape, in weighted pixels.
COST = {"tile": 3.0, "object": 10.0, "block": 10.0, "platform": 6.0}
# Floor plane: largest tilt (degrees), how far soles in view may be off it (m),
# and the share by which a tilted floor must beat the flat one.
FLOOR_TILT = 8
SOLE_TOLERANCE = 0.06
FLOOR_GAIN = 0.02
GROUND_SHARE = 0.02
# Tile edge (m) per kind of slab.
TILE = {"wall": 0.25, "building": 0.5, "ceiling": 1.0}


def tiles(slab: dict, kind: str) -> list[dict]:
    """A slab cut into cells: along its run and up for a wall, across x and y for a ceiling."""
    from scene import wall_frame

    cell = TILE[kind]
    out = []
    if kind == "ceiling":
        center, size = np.array(slab["center"]), np.array(slab["size"])
        nx, ny = max(1, int(math.ceil(size[0] / cell))), max(1, int(math.ceil(size[1] / cell)))
        sx, sy = size[0] / nx, size[1] / ny
        for i in range(nx):
            for j in range(ny):
                out.append({"kind": "box", "category": "ceiling",
                            "center": [float(center[0] - size[0] / 2 + (i + 0.5) * sx), float(center[1] - size[1] / 2 + (j + 0.5) * sy),
                                       float(center[2])],
                            "size": [float(sx), float(sy), float(size[2])], "_cell": (i, j), "_grid": (nx, ny)})
        return out
    direction, center, length, thickness = wall_frame(slab)
    height = slab["size"][2]
    na, nz = max(1, int(math.ceil(length / cell))), max(1, int(math.ceil(height / cell)))
    sa, sz = length / na, height / nz
    start = center[:2] - direction * length / 2
    z_low = center[2] - height / 2
    along_y = direction[1] > 0.5 and not slab.get("yaw")
    for i in range(na):
        for j in range(nz):
            middle = start + direction * (i + 0.5) * sa
            size = [thickness, sa, sz] if along_y else [sa, thickness, sz]
            tile = {"kind": "box", "category": slab["category"],
                    "center": [float(middle[0]), float(middle[1]), float(z_low + (j + 0.5) * sz)],
                    "size": [float(v) for v in size], "_cell": (i, j), "_grid": (na, nz)}
            if slab.get("yaw"):
                tile["yaw"] = slab["yaw"]
            out.append(tile)
    return out


def merge(slab: dict, kind: str, chosen: list[tuple[int, int]]) -> list[dict]:
    """Chosen tiles of one slab back into few boxes (greedy rectangles)."""
    from scene_objects import rectangles
    from scene import wall_frame

    if not chosen:
        return []
    grid = tiles(slab, kind)[0]["_grid"]
    mask = np.zeros(grid, dtype=bool)
    for i, j in chosen:
        mask[i, j] = True
    out = []
    if kind == "ceiling":
        center, size = np.array(slab["center"]), np.array(slab["size"])
        sx, sy = size[0] / grid[0], size[1] / grid[1]
        for x0, y0, x1, y1 in rectangles(mask):
            out.append({"kind": "box", "category": "ceiling",
                        "center": [float(center[0] - size[0] / 2 + (x0 + x1) / 2 * sx), float(center[1] - size[1] / 2 + (y0 + y1) / 2 * sy),
                                   float(center[2])],
                        "size": [float((x1 - x0) * sx), float((y1 - y0) * sy), float(size[2])]})
        return out
    direction, center, length, thickness = wall_frame(slab)
    height = slab["size"][2]
    sa, sz = length / grid[0], height / grid[1]
    start = center[:2] - direction * length / 2
    z_low = center[2] - height / 2
    along_y = direction[1] > 0.5 and not slab.get("yaw")
    for x0, z0, x1, z1 in rectangles(mask):
        middle = start + direction * (x0 + x1) / 2 * sa
        run, up = (x1 - x0) * sa, (z1 - z0) * sz
        size = [thickness, run, up] if along_y else [run, thickness, up]
        piece = {"kind": "box", "category": slab["category"],
                 "center": [float(middle[0]), float(middle[1]), float(z_low + (z0 + z1) / 2 * sz)], "size": [float(v) for v in size]}
        if slab.get("yaw"):
            piece["yaw"] = slab["yaw"]
        out.append(piece)
    return out


class Objective:
    """The views the fit scores against, flattened into one ray list."""

    def __init__(self, depth, conf, static, people, trusted: dict, Ks, cams, floor: dict, doll_depth=None, ground=None):
        """floor: {"z": height at the pivot, "slope": [sx, sy], "pivot": [cx, cy]}."""
        import torch
        from scipy import ndimage

        from scene import Caster

        self.torch = torch
        count, height, width = depth.shape
        views = sorted(trusted) if trusted else []
        if len(views) < 4:
            views = list(range(count))
        views = [views[i] for i in np.linspace(0, len(views) - 1, min(FIT_VIEWS, len(views))).round().astype(int)]
        self.views = sorted(set(views))
        self.caster = Caster(Ks[self.views], cams[self.views], (height, width), step=FIT_STEP)
        sub = (slice(None, None, FIT_STEP), slice(None, None, FIT_STEP))
        d, match_w, front_w, person, reach, seen_ground = [], [], [], [], [], []
        for view in self.views:
            grad_y, grad_x = np.gradient(depth[view])
            clean = np.hypot(grad_x, grad_y) < 0.05 * depth[view]
            weight = np.clip(conf[view] / max(float(np.percentile(conf[view], 70)), 1e-6), 0.0, 1.0) * clean
            vouched = trusted.get(view, np.ones_like(static[view])) if trusted else np.ones_like(static[view])
            near_people = ndimage.binary_dilation(people[view], iterations=2)
            visible = ndimage.binary_erosion(people[view], iterations=1)
            match = weight * static[view] * np.where(vouched, 1.0, SINGLE_WEIGHT) * ~near_people
            # Seeing through a shape is DA3's word too: it counts as surely as DA3's depth there,
            # and only where DA3 is sure of it: static pixels, or the far background (sky, a
            # window); not jackets, hair and edges, whose depth runs between person and wall.
            far = depth[view] > 2.0 * float(np.median(depth[view][static[view]])) if static[view].any() else np.zeros_like(static[view])
            front = weight * np.where(vouched, 1.0, SINGLE_WEIGHT) * ~near_people * (static[view] | far)
            d.append(depth[view][sub].ravel())
            match_w.append(match[sub].ravel())
            front_w.append(front[sub].ravel())
            person.append(visible[sub].ravel())
            seen_ground.append((match > 0)[sub].ravel() & (ground[view][sub].ravel() if ground is not None else False))
            doll = doll_depth[view] if doll_depth is not None else depth[view]
            # The doll counts only up to DOLL_SLACK behind the person: a doll the solve put
            # far too deep (behind a facade) must not cost the scene its facade.
            reach.append(np.clip(doll, depth[view], depth[view] + DOLL_SLACK)[sub].ravel())
        as_tensor = lambda parts: torch.tensor(np.concatenate(parts), dtype=torch.float32, device="cuda")
        self.d, self.match_w, self.front_w = as_tensor(d), as_tensor(match_w), as_tensor(front_w)
        self.person = as_tensor(person) > 0.5
        matched = np.concatenate(match_w) > 0
        self.ground_share = float(np.concatenate(seen_ground).sum() / max(matched.sum(), 1))
        self.reach = as_tensor(reach) + CLEARANCE
        self.tau = torch.clamp(0.06 * self.d, min=0.12)
        self.origins = torch.cat([origin[None].expand(len(dirs), 3) for origin, dirs in zip(self.caster.origins, self.caster.dirs)])
        self.dirs = torch.cat(self.caster.dirs)
        self.floor_spec = floor
        self.floor = self.planes(torch.tensor([[*floor["slope"], *floor["pivot"], floor["z"]]], device="cuda"))[0]

    def planes(self, params):
        """(P, rays) depth of floor planes, params (P, 5): sx, sy, cx, cy, h; inf where a ray misses."""
        torch = self.torch
        out = torch.empty((len(params), self.d.shape[0]), dtype=torch.float16, device="cuda")
        for start in range(0, len(params), 64):
            p = params[start : start + 64].float()[:, None]
            sx, sy, cx, cy, h = (p[..., k] for k in range(5))
            # -sx x - sy y + z = h - sx cx - sy cy
            along = -sx * self.dirs[:, 0] - sy * self.dirs[:, 1] + self.dirs[:, 2]
            at = -sx * self.origins[:, 0] - sy * self.origins[:, 1] + self.origins[:, 2]
            t = (h - sx * cx - sy * cy - at) / torch.where(along.abs() < 1e-9, torch.full_like(along, 1e-9), along)
            out[start : start + 64] = torch.where(t > 0.05, t, torch.full_like(t, 60000.0)).clamp(max=60000.0).half()
        return out

    def fit_floor(self, base_z: float, pivot: np.ndarray, soles: np.ndarray, log: dict) -> dict:
        """The floor plane that scores best alone (see the module notes); sets self.floor."""
        torch = self.torch
        log["floor"] = {"ground_share": round(self.ground_share, 3)}
        if self.ground_share < GROUND_SHARE:
            return self.floor_spec
        if len(soles) and abs(float(np.median(soles[:, 2])) - base_z) > 0.1:
            # The people stand on a platform above the base floor: their soles say nothing about it.
            soles = soles[:0]

        def score(params):
            out = []
            for start in range(0, len(params), 64):
                m, f, h = self.parts(self.planes(params[start : start + 64]))
                out.append(m.sum(-1) - FRONT_WEIGHT * f.sum(-1) - HIDE_PENALTY * h.sum(-1))
            return torch.cat(out)

        def candidates(angles_x, angles_y, heights):
            rows = []
            for ax in angles_x:
                for ay in angles_y:
                    sx, sy = math.tan(math.radians(ax)), math.tan(math.radians(ay))
                    if len(soles):
                        offsets = soles[:, 2] - sx * (soles[:, 0] - pivot[0]) - sy * (soles[:, 1] - pivot[1])
                        h = float(np.median(offsets))
                        # Soles far apart in height (stairs, a stage) fit no plane well: the flat one stays possible.
                        if np.median(np.abs(offsets - h)) > SOLE_TOLERANCE and (ax, ay) != (0.0, 0.0):
                            continue
                        rows.append([sx, sy, pivot[0], pivot[1], h])
                    else:
                        rows += [[sx, sy, pivot[0], pivot[1], h] for h in heights]
            return torch.tensor(rows, dtype=torch.float32, device="cuda")

        coarse = np.arange(-FLOOR_TILT, FLOOR_TILT + 0.5, 1.0)
        heights = base_z + np.arange(-0.3, 0.31, 0.05)
        params = candidates(coarse, coarse, heights)
        values = score(params)
        flat = (params[:, 0] == 0) & (params[:, 1] == 0)
        best = int(torch.argmax(values))
        if flat.any():
            flat_best = int(torch.nonzero(flat).ravel()[torch.argmax(values[flat])])
            if float(values[best] - values[flat_best]) < max(50.0, FLOOR_GAIN * abs(float(values[flat_best]))):
                best = flat_best
        sx, sy, _, _, h = params[best].tolist()
        tilted = abs(sx) > 1e-9 or abs(sy) > 1e-9
        if tilted:
            ax, ay = math.degrees(math.atan(sx)), math.degrees(math.atan(sy))
            fine = np.arange(-1.0, 1.01, 0.25)
            params = candidates(ax + fine, ay + fine, h + np.arange(-0.05, 0.051, 0.01))
            values = score(params)
            sx, sy, _, _, h = params[int(torch.argmax(values))].tolist()
        elif not len(soles):
            params = candidates([0.0], [0.0], h + np.arange(-0.05, 0.051, 0.01))
            sx, sy, _, _, h = params[int(torch.argmax(score(params)))].tolist()
        floor = {"z": float(h), "slope": [float(sx), float(sy)], "pivot": [float(pivot[0]), float(pivot[1])]}
        self.floor_spec = floor
        self.floor = self.planes(torch.tensor([[sx, sy, pivot[0], pivot[1], h]], device="cuda"))[0]
        log["floor"].update({"z": round(h, 3), "tilt_deg": [round(math.degrees(math.atan(sx)), 2), round(math.degrees(math.atan(sy)), 2)],
                             "soles": int(len(soles))})
        return floor

    def render(self, shapes: list[dict]):
        """(len(shapes), rays) first-hit depth of each shape alone (inf where missed), float16."""
        torch = self.torch
        out = torch.empty((len(shapes), self.d.shape[0]), dtype=torch.float16, device="cuda")
        offset = 0
        for view in range(len(self.views)):
            rays = self.caster.dirs[view].shape[0]
            for start in range(0, len(shapes), 128):
                depth = self.caster.depth(view, shapes[start : start + 128])
                out[start : start + 128, offset : offset + rays] = depth.clamp(max=60000.0).half()
            offset += rays
        return out

    def parts(self, T):
        """Per ray (any leading shape): match reward, front cost (weight), hide count."""
        T = T.float()
        match = (T - self.d).abs() < self.tau
        front = T < self.d - self.tau
        hide = self.person & (T < self.reach)
        return match * self.match_w, front * self.front_w, hide.float()


def select(objective: Objective, shapes: list[dict], kinds: list[str], groups: list[int], front_scale: list[float],
           log: dict) -> list[int]:
    """Indices of the chosen shapes (see the module notes)."""
    torch = objective.torch
    if not shapes:
        return []
    D = objective.render(shapes)
    cost = torch.tensor([COST[kind] for kind in kinds], device="cuda")
    fscale = torch.tensor(front_scale, device="cuda")
    group = torch.tensor(groups, device="cuda")
    chosen = torch.zeros(len(shapes), dtype=torch.bool, device="cuda")
    T = objective.floor.clone()

    def score(T_):
        m, f, h = objective.parts(T_)
        return m.sum(-1) - FRONT_WEIGHT * f.sum(-1) - HIDE_PENALTY * h.sum(-1)

    def gains(T_):
        m0, f0, h0 = objective.parts(T_)
        out = torch.empty(len(shapes), device="cuda")
        for start in range(0, len(shapes), 256):
            new = torch.minimum(T_[None], D[start : start + 256])
            m, f, h = objective.parts(new)
            out[start : start + 256] = ((m - m0).sum(-1) - FRONT_WEIGHT * fscale[start : start + 256] * (f - f0).sum(-1)
                                        - HIDE_PENALTY * (h - h0).sum(-1))
        return out - cost

    def blocked():
        # Alternatives of a chosen object are out; shapes already chosen are out.
        taken = group[chosen & (group >= 0)]
        return chosen | (torch.isin(group, taken) & (group >= 0))

    def add(limit):
        nonlocal T
        added = 0
        for _ in range(limit):
            g = gains(T)
            g[blocked()] = -float("inf")
            best = int(torch.argmax(g))
            if not g[best] > 0:
                break
            chosen[best] = True
            T = torch.minimum(T, D[best])
            added += 1
        return added

    def remove(limit):
        nonlocal T
        removed = 0
        for _ in range(limit):
            index = torch.nonzero(chosen).ravel()
            if len(index) == 0:
                break
            stack = torch.cat([objective.floor[None], D[index]])
            two = torch.topk(stack.float(), k=min(2, len(stack)), dim=0, largest=False)
            T1, owner = two.values[0], two.indices[0]
            T2 = two.values[1] if len(stack) > 1 else T1
            s1, s2 = objective.parts(T1), objective.parts(T2)
            per_ray = [(b - a) for a, b in zip(s1, s2)]
            delta = torch.zeros(len(stack), device="cuda")
            for sign, part, scale in ((1.0, per_ray[0], None), (-FRONT_WEIGHT, per_ray[1], fscale), (-HIDE_PENALTY, per_ray[2], None)):
                total = torch.zeros(len(stack), device="cuda").index_add_(0, owner, part)
                if scale is not None:
                    total[1:] = total[1:] * scale[index]
                delta += sign * total
            # Removing shape k (stack row k + 1) changes the objective by delta and saves its cost.
            change = delta[1:] + cost[index]
            worst = int(torch.argmax(change))
            if not change[worst] > 0:
                break
            chosen[index[worst]] = False
            removed += 1
        T = torch.minimum(objective.floor, D[chosen].amin(dim=0)) if chosen.any() else objective.floor.clone()
        return removed

    log["added"] = add(600)
    log["removed"] = remove(200)
    log["added_again"] = add(200)
    if os.environ.get("SCENE_FIT_DEBUG"):
        # Why the unchosen objects lost: their match gain, front cost and hides against the final choice.
        m0, f0, h0 = objective.parts(T)
        for i in range(len(shapes)):
            if kinds[i] in os.environ["SCENE_FIT_DEBUG"].split(",") and not chosen[i]:
                m, f, h = objective.parts(torch.minimum(T, D[i]))
                print("unchosen", kinds[i], shapes[i].get("category"), shapes[i].get("fit"), "match", round(float((m - m0).sum()), 1),
                      "front", round(float((f - f0).sum()), 1), "hide", int((h - h0).sum()), flush=True)
    log["objective"] = round(float(score(T)), 1)
    log["floor_only"] = round(float(score(objective.floor)), 1)
    return torch.nonzero(chosen).ravel().tolist()

"""Tell parts that can be milled and drilled from parts that cannot."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from OCP.TopoDS import TopoDS_Shape

from mra.machining.limits import Limits
from mra.machining.reach import ToolView, first_hit, grid_pitch
from mra.machining.shape import Hole, InsideEdge, Part, read_part
from mra.validation.checks import validate_shape

CANNOT, COSTLY = "cannot", "costly"
_SAMPLES = 12000
_MIN_PER_FACE = 24
_WALL_RAYS = 4000
_MAX_FEATURE_AXES = 6      # slanted axes tried besides the square ones
_FACE_AREA = 1.0           # mm2 out of reach on one face before it counts,
_FACE_SHARE = 0.5          # or this share of a small face
_BESIDE = 1.5              # mm around a sharp inside corner
_MILL_SHARE = 0.05         # of a face, before it decides the mill size


@dataclass
class Finding:
    """One place that cannot be made, or costs extra."""

    level: str                # "cannot" or "costly"
    kind: str
    text: str
    advice: str
    place: list[float]
    faces: list[int] = field(default_factory=list)


@dataclass
class MachiningReview:
    findings: list[Finding]
    setups: list[list[float]]     # tool axes, pointing at the spindle
    smallest_mill: float | None   # needed diameter, mm
    left_over: float              # mm2 of surface no tool gets to
    tolerance: float              # mm; finer faults stay unseen
    size: list[float]
    limits: Limits

    @property
    def can_be_made(self) -> bool:
        return not any(f.level == CANNOT for f in self.findings)

    def as_dict(self) -> dict:
        return {"can_be_made": self.can_be_made, **asdict(self)}


@dataclass
class _Samples:
    points: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    areas: np.ndarray


def _sample(part: Part) -> _Samples:
    rng = np.random.default_rng(0)
    face_area = np.bincount(part.face_of, part.areas, part.face_count)
    picked, weight = [], []
    for f in range(part.face_count):
        mine = np.flatnonzero(part.face_of == f)
        if not len(mine):
            continue
        n = max(_MIN_PER_FACE,
                int(_SAMPLES * face_area[f] / face_area.sum()))
        picked.append(rng.choice(mine, n, p=part.areas[mine] / face_area[f]))
        weight.append(np.full(n, face_area[f] / n))
    t = np.concatenate(picked)
    a, b = np.sqrt(rng.random(len(t))), rng.random(len(t))
    tri = part.triangles[t]
    points = ((1 - a)[:, None] * tri[:, 0] + (a * (1 - b))[:, None]
              * tri[:, 1] + (a * b)[:, None] * tri[:, 2])
    return _Samples(points, part.normals[t], part.face_of[t],
                    np.concatenate(weight))


def _tool_axes(part: Part) -> list[np.ndarray]:
    """The square axes of the part first, then its slanted faces and holes."""
    axes: list[np.ndarray] = []

    def add(d: np.ndarray) -> None:
        if all(abs(d @ e) < np.cos(np.radians(0.5)) for e in axes):
            axes.append(d / np.linalg.norm(d))

    if part.directions:
        main = part.directions[0]
        add(main)
        second = next((d for d in part.directions if abs(d @ main) < 1e-3),
                      None)
        if second is None:
            second = np.cross(main, np.eye(3)[np.argmin(np.abs(main))])
        add(second)
        add(np.cross(axes[0], axes[1]))
        # Every hole needs its own axis, so those come before slanted faces.
        for d in ([h.axis for h in part.holes]
                  + part.directions)[:200]:
            if len(axes) < 3 + _MAX_FEATURE_AXES:
                add(d)
    else:
        for d in np.eye(3):
            add(d)
    return [s * d for d in axes for s in (1, -1)]


def _drill(hole: Hole, part: Part, limits: Limits):
    """(ways a drill gets in, those that start on a level face)."""
    ways, level = [], []
    x = np.cross(hole.axis, np.eye(3)[np.argmin(np.abs(hole.axis))])
    x /= np.linalg.norm(x)
    y = np.cross(hole.axis, x)
    ring = [0 * x] + [0.9 * hole.radius * (np.cos(a) * x + np.sin(a) * y)
                      for a in np.arange(8) * np.pi / 4]
    for sign, bottom in ((1, hole.start), (-1, hole.end)):
        way = sign * hole.axis
        start = hole.origin + bottom * hole.axis \
            + np.array(ring) + 0.02 * hole.length * way
        far, _ = first_hit(start, np.tile(way, (len(ring), 1)),
                           part.triangles)
        if np.isfinite(far).any():
            continue
        ways.append(way)
        top = hole.end if sign > 0 else hole.start
        slopes = [np.degrees(np.arccos(np.clip(n @ way, -1, 1)))
                  for at, n in hole.rims
                  if n @ way > 0 and abs(at - top) <= hole.radius * 3]
        if not slopes or max(slopes) <= limits.slope:
            level.append(way)
    return ways, level


def _in_hole(points: np.ndarray, hole: Hole) -> np.ndarray:
    """Points a drill removes, the cone or flat at its end included."""
    rel = points - hole.origin
    t = rel @ hole.axis
    off = np.linalg.norm(rel - t[:, None] * hole.axis, axis=1)
    return ((off < hole.radius + 1e-2) & (t > hole.start - hole.radius)
            & (t < hole.end + hole.radius))


def _corner_cut(edge: InsideEdge, view: ToolView, tol: float) -> bool:
    """Can the sharp rim of a flat end mill make this inside corner?

    Seen along the edge the tool is a right angle, one leg along its axis.
    Both legs must lie in the free space between the two faces.
    """
    d = view.direction
    for p, e, (s1, s2) in zip(edge.points, edge.along, edge.into):
        if abs(d @ e) > 0.02:
            return False
        space = np.arccos(np.clip(s1 @ s2, -1, 1)) + np.radians(1)

        def free(v):
            return (np.arccos(np.clip(v @ s1, -1, 1))
                    + np.arccos(np.clip(v @ s2, -1, 1))) <= space
        side = np.cross(e, d)
        if not free(d) or not (free(side) or free(-side)):
            return False
        mid = s1 + s2
        probe = p + 2 * tol * mid / max(np.linalg.norm(mid), 1e-9)
        if not view.sees(probe[None])[0]:
            return False
    return True


def _mm(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".") + " mm"


def review_shape(shape: TopoDS_Shape,
                 limits: Limits | None = None) -> MachiningReview:
    """Check one closed solid for 3-axis milling and drilling.

    Raises:
        ValueError: When the shape is not exactly one closed, valid solid.
    """
    limits = limits or Limits()
    health = validate_shape(shape)
    if not health.ready_for_export or health.volume <= 0:
        raise ValueError("not one closed, valid solid: "
                         + ("; ".join(health.problems) or "unknown fault"))
    part = read_part(shape)
    pitch = grid_pitch(part.triangles)
    tol = 2.5 * pitch
    s = _sample(part)
    probes = s.points + tol * s.normals
    findings: list[Finding] = []

    # Holes first: what a drill makes needs no end mill.
    drilled = np.zeros(len(probes), bool)
    drill_ways: list[list[np.ndarray]] = []
    for hole in part.holes:
        ways, level = _drill(hole, part, limits)
        ratio = hole.length / (2 * hole.radius)
        place = list(map(float, hole.origin + (hole.start + hole.end) / 2
                         * hole.axis))
        name = f"Hole {_mm(2 * hole.radius)} wide, {_mm(hole.length)} deep"
        if not ways or 2 * hole.radius < limits.min_drill \
                or ratio > limits.long_drill_depth:
            continue                # an end mill may still do it; see below
        drilled |= _in_hole(s.points, hole)
        drill_ways.append(level or ways)
        if ratio > limits.drill_depth + 0.01:
            findings.append(Finding(
                COSTLY, "deep hole", f"{name}: {ratio:.1f} x its width",
                f"up to {limits.drill_depth:g} x is ordinary drilling",
                place, hole.faces))
        if not level:
            findings.append(Finding(
                COSTLY, "hole starts on a slope",
                f"{name}: the drill meets a slanted face and wanders",
                "start it on a flat face square to the hole", place,
                hole.faces))

    # Then the end mills, from every side, largest first.
    views = [ToolView(part.triangles, d, limits, pitch)
             for d in _tool_axes(part)]
    todo = ~drilled

    # Beside a wall the pixels decide; look 1.5 of them along the face too.
    u = np.cross(s.normals, np.eye(3)[np.abs(s.normals).argmin(axis=1)])
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(s.normals, u)

    def clear(test, index):
        ok = test(probes[index])
        for a in np.arange(8) * np.pi / 4:
            rest = index[~ok]
            if len(rest):
                ok[~ok] = test(probes[rest] + 1.5 * pitch * (
                    np.cos(a) * u[rest] + np.sin(a) * v[rest]))
        return ok

    seen = np.zeros(len(probes), bool)
    cut = np.zeros((len(views), len(probes)), bool)        # any mill
    easy = np.zeros(len(probes), bool)                     # ordinary reach
    largest = np.zeros(len(probes))
    for k, view in enumerate(views):
        visible = np.zeros(len(probes), bool)
        visible[todo] = clear(view.sees, np.flatnonzero(todo))
        # A mill wider than an inside corner does not make that corner.
        room = np.full(part.face_count, np.inf)
        for f, (axis, radius) in part.hollows.items():
            if abs(axis @ view.direction) > 0.999:
                room[f] = 2 * radius + 0.01
        room = room[s.faces]
        seen |= visible
        for times in (limits.reach, limits.long_reach):
            for mill in limits.mills:
                rest = np.flatnonzero(visible & ~cut[k] & (room >= mill))
                if not len(rest):
                    continue
                got = rest[clear(
                    lambda p: view.cuts(p, mill, times * mill), rest)]
                cut[k, got] = True
                largest[got] = np.maximum(largest[got], mill)
                if times == limits.reach:
                    easy[got] = True
    made = cut.any(axis=0) | drilled

    # Inside corners without a radius. What is left right beside one has its
    # cause there, not in the faces.
    sharp = [e for e in part.inside_edges
             if not any(_in_hole(e.points, h).all() for h in part.holes)
             and not any(_corner_cut(e, v, tol) for v in views)]
    beside = np.zeros(len(probes), bool)
    for e in sharp:
        for p, q in zip(e.ends[:-1], e.ends[1:]):
            way = q - p
            t = np.clip((s.points - p) @ way / max(way @ way, 1e-12), 0, 1)
            beside |= np.linalg.norm(
                s.points - p - t[:, None] * way, axis=1) < _BESIDE

    def by_face(wrong: np.ndarray):
        """Faces with a real share of ``wrong`` samples, grouped by touch."""
        area = np.bincount(s.faces, s.areas, part.face_count)
        bad = np.bincount(s.faces, s.areas * wrong, part.face_count)
        return [f for f in np.flatnonzero(bad)
                if bad[f] >= min(_FACE_AREA, _FACE_SHARE * area[f])]

    hole_of = {f: h for h in part.holes for f in h.faces}
    reported: set[int] = set()
    for kind, wrong in (("hidden", todo & ~seen),
                        ("out of reach", todo & seen & ~made & ~beside)):
        for f in by_face(wrong):
            if f in reported:
                continue
            reported.add(f)
            mine = wrong & (s.faces == f)
            middle = s.points[mine].mean(axis=0)
            near = s.points[mine][np.argmin(np.linalg.norm(
                s.points[mine] - middle, axis=1))]
            amount = f"{s.areas[mine].sum():.1f} mm2"
            h = hole_of.get(f)
            if h and (kind == "hidden" or 2 * h.radius < limits.min_drill
                      or h.length > 2 * h.radius * limits.long_drill_depth):
                reported.update(h.faces)
                ratio = h.length / (2 * h.radius)
                text = (f"Hole {_mm(2 * h.radius)} wide, {_mm(h.length)} "
                        f"deep ({ratio:.1f} x): ")
                if 2 * h.radius < limits.min_drill:
                    text += "thinner than any drill assumed here"
                elif ratio > limits.long_drill_depth:
                    text += "too deep for a drill or end mill"
                else:
                    text += "no straight way in for a drill"
                advice = "make it wider or shorter, or open one end"
                findings.append(Finding(CANNOT, "hole", text, advice,
                                        near.tolist(), h.faces))
            elif kind == "hidden":
                findings.append(Finding(
                    CANNOT, kind,
                    f"{amount} of a face is covered from every side tried",
                    "open it up, or split the part in two",
                    near.tolist(), [int(f)]))
            else:
                findings.append(Finding(
                    CANNOT, kind,
                    f"{amount} of a face is too deep for the end mill that "
                    "fits in there",
                    "wider gap, larger corner radius or less depth",
                    near.tolist(), [int(f)]))
    slow = [f for f in by_face(todo & made & ~easy & ~beside) if f not in reported]
    if slow:
        mine = np.isin(s.faces, slow) & todo & made & ~easy & ~beside
        mill = largest[mine].min()
        findings.append(Finding(
            COSTLY, "long end mill",
            f"{len(slow)} face(s) need an end mill longer than "
            f"{limits.reach:g} x its width ({mill:g} mm wide at the "
            "tightest place)", "less depth, or larger corner radii",
            s.points[mine][np.argmin(largest[mine])].tolist(),
            [int(f) for f in slow]))

    for edge in sharp:
        if set(edge.faces) <= reported:
            continue
        easy_r = max(0.5, edge.length / 3)
        least = max(0.5, edge.length / (2 * limits.long_reach))
        findings.append(Finding(
            CANNOT, "sharp inside corner",
            f"{_mm(edge.length)} long inside corner of "
            f"{edge.air_angle:.0f} degrees without a radius",
            f"a radius of {_mm(easy_r)}"
            + (f", at the least {_mm(least)}" if least < easy_r else ""),
            edge.points[len(edge.points) // 2].tolist(), list(edge.faces)))

    findings += _thin_walls(part, s, limits)
    setups = _setups(s.areas, cut, todo & made, drill_ways, views)
    if len(setups) > limits.setups:
        findings.append(Finding(
            COSTLY, "many clampings",
            f"the part is clamped about {len(setups)} times",
            "bring features to two opposite sides", list(
                map(float, s.points.mean(axis=0))), []))
    order = {CANNOT: 0, COSTLY: 1}
    findings.sort(key=lambda f: (order[f.level], f.kind, f.text))
    needed = largest[todo & made]
    return MachiningReview(
        findings, [v.tolist() for v in setups],
        _needed_mill(s, largest, todo & made, part.face_count)
        if len(needed) else None,
        float(s.areas[todo & ~made
                      & np.isin(s.faces, list(reported))].sum()), tol,
        np.ptp(part.triangles.reshape(-1, 3), axis=0).tolist(), limits)


def _needed_mill(s: _Samples, largest, mine, count) -> float:
    """Smallest mill that a real share of some face asks for."""
    area = np.bincount(s.faces, s.areas, count)
    for mill in np.unique(largest[mine]):
        part = np.bincount(s.faces, s.areas * (mine & (largest == mill)),
                           count)
        if (part > np.maximum(_FACE_AREA, _MILL_SHARE * area)).any():
            return float(mill)
    return float(largest[mine].max())


def _thin_walls(part: Part, s: _Samples, limits: Limits) -> list[Finding]:
    pick = np.arange(len(s.points))
    if len(pick) > _WALL_RAYS:
        pick = np.random.default_rng(1).choice(pick, _WALL_RAYS, False)
    far, which = first_hit(s.points[pick], -s.normals[pick], part.triangles)
    opposite = (part.normals[which] * s.normals[pick]).sum(axis=1) < -0.95
    thin = opposite & (far < limits.wall - 0.03) & (which >= 0)
    out, done = [], set()
    weight = len(s.points) / len(pick)
    for f in np.unique(s.faces[pick][thin]):
        mine = thin & (s.faces[pick] == f)
        back = set(part.face_of[which[mine]].tolist())
        if f in done or (s.areas[pick][mine].sum() * weight) < 1.0:
            continue
        done |= back | {int(f)}
        t = float(far[mine].min())
        out.append(Finding(
            CANNOT if t < limits.min_wall else COSTLY, "thin wall",
            f"Wall only {_mm(t)} thick: it bends or tears while cutting",
            f"{limits.wall:g} mm or more in metal",
            s.points[pick][mine][far[mine].argmin()].tolist(),
            sorted(back | {int(f)})))
    return out


def _setups(areas, cut, need, drill_ways, views) -> list[np.ndarray]:
    """Few tool axes that together make everything that can be made."""
    chosen: list[int] = []
    need = need.copy()
    holes = list(drill_ways)
    axis = np.array([v.direction for v in views])
    fits = [[any(a @ w > 0.9999 for w in ways) for ways in holes]
            for a in axis]
    left = set(range(len(holes)))
    floor = 1e-3 * areas.sum()
    while True:
        gain = [areas[need & cut[k]].sum()
                + floor * 2 * sum(fits[k][i] for i in left)
                for k in range(len(views))]
        k = int(np.argmax(np.round(gain, 3)))
        if gain[k] <= floor:
            return [axis[i] for i in chosen]
        chosen.append(k)
        need &= ~cut[k]
        left -= {i for i in left if fits[k][i]}

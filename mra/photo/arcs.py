"""Outlines made of straight sides and circular arcs.

A path is a closed list of corners plus one *bulge* per side, as in DXF:
side i runs from corner i to corner i + 1, and ``bulge = tan(sweep / 4)``.
Zero is a straight side, 1 a half circle. A positive bulge lies towards
``(dy, -dx)`` of the chord ``(dx, dy)``; mirroring the y axis flips its sign.
Two corners with two equal half circles are a full circle.

Arcs are claimed carefully: two arcs side by side are not, because an ellipse
or a free curve would come out as a chain of arcs that nobody drew.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from mra.photo.contours import circle_fit, outline, refine_outline

_SIGMA = 0.25             # px; usual stray of an edge point
_LINE_PRICE = 14.0        # cost of one more piece, against stray / sigma
_ARC_PRICE = 18.0         # an arc has to explain more than a line
_CHAIN_GAIN = 30.0        # arcs side by side this much cheaper: a free curve
_GAP = 2.5                # px beside a corner that blur has rounded
_MIN_PIECE = 4.0          # px
_MIN_RADIUS = 5.0         # px; blur alone rounds a corner by 2 to 4
_MAX_RADIUS = 2000.0      # px
_MIN_SWEEP = np.radians(10)   # a flatter arc may as well be lens distortion
_TANGENT_KINK = np.radians(25)
_TANGENT_COST = 0.15      # px rms that a tangent junction may add
_MAX_RMS = 0.5            # px
_MAX_OFF = 1.5            # px
_MAX_NODES = 700          # the search grows with the square
_MAX_PIECES = 60
_FIT_POINTS = 1500

Path = tuple[np.ndarray, np.ndarray]


# ------------------------------------------------------------------ geometry

def arc_circle(a: np.ndarray, b: np.ndarray,
               bulge: float) -> tuple[np.ndarray, float]:
    """Centre and radius of a curved side."""
    chord = np.asarray(b, float) - a
    right = np.array([chord[1], -chord[0]])
    centre = (np.asarray(a, float) + b) / 2 + right * (bulge - 1 / bulge) / 4
    return centre, float(np.hypot(*chord) * (1 + bulge**2) / (4 * abs(bulge)))


def arc_middle(a: np.ndarray, b: np.ndarray, bulge: float) -> np.ndarray:
    chord = np.asarray(b, float) - a
    return (np.asarray(a, float) + b) / 2 + np.array(
        [chord[1], -chord[0]]) * bulge / 2


def path_circle(corners: np.ndarray,
                bulges: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Centre and radius when the whole path is one circle."""
    if len(corners) == 2 and np.allclose(np.abs(bulges), 1) and (
            bulges[0] * bulges[1] > 0):
        c = np.asarray(corners, float)
        return c.mean(axis=0), float(np.hypot(*(c[1] - c[0])) / 2)
    return None


def flatten(corners: np.ndarray, bulges: np.ndarray,
            chord_error: float) -> np.ndarray:
    """The path as a polygon that is nowhere further off than given.

    Without arcs these are the corners themselves.
    """
    corners = np.asarray(corners, dtype=float).reshape(-1, 2)
    out = []
    for a, b, bulge in zip(corners, np.roll(corners, -1, axis=0), bulges):
        out.append(a[None])
        if bulge:
            centre, radius = arc_circle(a, b, bulge)
            sweep = 4 * np.arctan(bulge)
            step = 2 * np.arccos(max(0.0, 1 - chord_error / radius))
            n = max(2, int(np.ceil(abs(sweep) / step)))
            turn = np.arange(1, n) / n * sweep
            x, y = a - centre
            out.append(centre + np.column_stack([
                x * np.cos(turn) - y * np.sin(turn),
                x * np.sin(turn) + y * np.cos(turn)]))
    return np.vstack(out) if out else np.empty((0, 2))


# -------------------------------------------------------------------- fitting

def trace(mask: np.ndarray, points: np.ndarray
          ) -> tuple[list[list[float]], list[float]]:
    """Corners and bulges of a region's boundary through its edge points.

    A circle, or straight sides with arcs between them, or else a polygon.
    """
    polygon = refine_outline(outline(mask), points)
    if len(polygon) < 3:
        return polygon, [0.0] * len(polygon)
    circle = circle_fit(points)
    if circle is not None:
        corners = np.asarray(polygon)
        off = _offsets(corners, np.zeros(len(corners)), points).min(axis=0)
        # A polygon with many sides is nearly round too. It fits itself
        # much better than the circle does.
        if np.sqrt(np.mean(off**2)) > 0.5 * circle["rms"]:
            return circle_path(circle)
    path = fit_path(polygon, points)
    if path is not None:
        return path[0].tolist(), path[1].tolist()
    return polygon, [0.0] * len(polygon)


def round_fit(points: np.ndarray) -> dict[str, float] | None:
    """The circle of an edge that a person called round.

    Glints and a slight tilt move parts of such an edge, so single stretches
    that stray count little. ``worst`` says how far the edge strays in px.
    None when it goes more than 15 % of the radius off, or not all round.
    """
    points = np.asarray(points, dtype=float)
    if len(points) < 12:
        return None
    mid = points.mean(axis=0)
    size = float(np.hypot(*(points - mid).T).mean())
    x, y, r = least_squares(
        lambda v: np.hypot(points[:, 0] - v[0], points[:, 1] - v[1]) - v[2],
        [*mid, size], loss="soft_l1", f_scale=0.3).x
    rel = points - [x, y]
    off = np.hypot(*rel.T) - r
    sectors = np.unique((np.arctan2(rel[:, 1], rel[:, 0]) // (np.pi / 6)))
    worst = float(np.abs(off).max())
    if r < 3 or worst > 0.15 * r or len(sectors) < 12:
        return None
    return {"x": float(x), "y": float(y), "radius": float(r),
            "rms": float(np.sqrt(np.mean(off**2))), "worst": worst}


def walk(corners: np.ndarray, bulges: np.ndarray) -> list[np.ndarray]:
    """Points about a pixel apart along every side of a path."""
    sides = []
    corners = np.asarray(corners, dtype=float)
    for a, b, bulge in zip(corners, np.roll(corners, -1, axis=0), bulges):
        # An arc is a chain of chords, closed by the way back to its start.
        chain = flatten(np.array([a, b]), np.array([bulge, 0.0]), 0.02)
        points = [chain[:1]]
        for p, q in zip(chain, chain[1:]):
            steps = max(2, int(np.hypot(*(q - p))) + 1)
            points.append(p + (q - p) * np.linspace(0, 1, steps)[1:, None])
        sides.append(np.vstack(points))
    return sides


def circle_path(circle: dict[str, float]
                ) -> tuple[list[list[float]], list[float]]:
    x, y, r = circle["x"], circle["y"], circle["radius"]
    return [[x - r, y], [x + r, y]], [1.0, 1.0]


def fit_path(polygon: list[list[float]], points: np.ndarray) -> Path | None:
    """Straight sides and arcs through the edge points, or None.

    Args:
        polygon: A rough outline; it gives the order of the points and is
            what an arc path has to beat.
        points: Edge points (n, 2), in any order.

    None means that the outline has no arcs, or is not made of straight sides
    with arcs between them: then the polygon stays.
    """
    corners = np.asarray(polygon, dtype=float)
    if len(corners) < 3 or len(points) < 24:
        return None
    points = _in_order(corners, np.asarray(points, dtype=float))
    pieces = _cut(points)
    if pieces is None:
        return None
    # The start was arbitrary. A cut that was found is a better one.
    shift = pieces[len(pieces) // 2][0]
    points = np.roll(points, -shift, axis=0)
    pieces = _cut(points)
    if pieces is None or not 2 <= len(pieces) <= min(
            _MAX_PIECES, len(corners) + 1):
        return None
    searched = {(a, b) for a, b, arc in pieces if arc}
    pieces = _find_fillets(points, pieces)
    if not any(arc for *_, arc in pieces):
        return None
    start = points[[a for a, _, _ in pieces]]
    bulges = np.zeros(len(pieces))
    for i, (a, b, arc) in enumerate(pieces):
        if arc:
            p, q = start[i], start[(i + 1) % len(start)]
            chord = q - p
            middle = points[((a + b) // 2) % len(points)] - (p + q) / 2
            bulges[i] = 2 * (middle @ [chord[1], -chord[0]]) / (chord @ chord)
            if abs(bulges[i]) < 1e-3:
                return None
    # Fillets were found as tangent arcs, so that is what they have to stay.
    fillet = np.array([arc and not any(
        (a - c) % len(points) == 0 for c, _ in searched)
        for a, _, arc in pieces])
    return _polish(start, bulges, points, fillet | np.roll(fillet, 1))


def _in_order(corners: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Sort edge points by their place along the rough outline."""
    sides = np.roll(corners, -1, axis=0) - corners
    square = np.maximum((sides**2).sum(axis=1), 1e-12)
    before = np.concatenate([[0.0], np.cumsum(np.sqrt(square))])
    place = np.zeros(len(points))
    best = np.full(len(points), np.inf)
    for i, (a, side) in enumerate(zip(corners, sides)):
        s = np.clip((points - a) @ side / square[i], 0.0, 1.0)
        off = np.hypot(*(points - a - s[:, None] * side).T)
        closer = off < best
        best[closer] = off[closer]
        place[closer] = before[i] + s[closer] * np.sqrt(square[i])
    near = best < 3.0
    return points[near][np.argsort(place[near], kind="stable")]


def _cut(points: np.ndarray) -> list[tuple[int, int, bool]] | None:
    """The cheapest chain of lines and arcs: (first, end, is arc).

    Every stretch between two nodes is tried as a line and as a circle. None
    when the outline clearly wants arcs side by side.
    """
    n = len(points)
    stride = max(1, int(np.ceil(n / _MAX_NODES)))
    nodes = np.append(np.arange(0, n, stride), n)
    step = np.hypot(*(np.roll(points, -1, axis=0) - points).T)
    spacing = float(np.median(step))
    gap = int(np.ceil(max(_GAP / max(spacing, 0.3), 0.75 * stride)))
    line, arc = _stretch_costs(points, nodes, gap, spacing)
    apart = _chain(line, arc, False)
    free = _chain(line, arc, True)
    if apart is None or free is None or free[0] + _CHAIN_GAIN < apart[0]:
        return None
    return [(int(nodes[a]), int(nodes[b]), is_arc) for a, b, is_arc in apart[1]]


def _stretch_costs(points: np.ndarray, nodes: np.ndarray, gap: int,
                   spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Cost of a line and of an arc from node i to node j, by running sums."""
    shift = points.mean(axis=0)
    x, y = (points - shift).T
    z = x * x + y * y
    sums = np.vstack([np.zeros(9), np.cumsum(np.column_stack(
        [np.ones_like(x), x, y, x * x, y * y, x * y, z * x, z * y, z * z]),
        axis=0)])
    i, j = np.triu_indices(len(nodes), 1)
    first, end = nodes[i] + gap, nodes[j] - gap
    enough = end - first >= max(3, int(_MIN_PIECE / max(spacing, 0.3)))
    i, j, first, end = (v[enough] for v in (i, j, first, end))
    k, sx, sy, xx0, yy0, xy0, zx, zy, zz = (sums[end] - sums[first]).T
    mx, my = sx / k, sy / k
    xx, yy = xx0 - k * mx * mx, yy0 - k * my * my
    xy = xy0 - k * mx * my
    size = (len(nodes), len(nodes))
    line, arc = np.full(size, np.inf), np.full(size, np.inf)
    stray = np.maximum(0, (xx + yy) / 2 - np.hypot((xx - yy) / 2, xy))
    line[i, j] = stray / _SIGMA**2 + _LINE_PRICE

    # Algebraic circle about the mean of each stretch.
    det = xx * yy - xy * xy
    with np.errstate(divide="ignore", invalid="ignore"):
        m2, zs = mx * mx + my * my, xx0 + yy0
        zu = zx - mx * zs - 2 * mx * xx - 2 * my * xy
        zv = zy - my * zs - 2 * mx * xy - 2 * my * yy
        zzc = (zz + 4 * mx * mx * xx0 + 4 * my * my * yy0 + k * m2 * m2
               - 4 * mx * zx - 4 * my * zy + 2 * m2 * zs
               + 8 * mx * my * xy0 - 4 * m2 * (mx * sx + my * sy))
        u = (zu * yy - zv * xy) / (2 * det)
        v = (zv * xx - zu * xy) / (2 * det)
        spread = (xx + yy) / k
        r2 = u * u + v * v + spread
        rest = np.maximum(0, zzc - k * spread**2 - 2 * u * zu - 2 * v * zv)
        radius = np.sqrt(r2)
        ok = ((det > 1e-9 * (xx + yy)**2) & (radius >= _MIN_RADIUS)
              & (radius <= _MAX_RADIUS)
              & ((end - first) * spacing >= _MIN_SWEEP * radius))
        cost = rest / (4 * r2) / _SIGMA**2 + _ARC_PRICE
    arc[i[ok], j[ok]] = cost[ok]
    return line, arc


def _chain(line: np.ndarray, arc: np.ndarray, arcs_may_touch: bool
           ) -> tuple[float, list[tuple[int, int, bool]]] | None:
    n = len(line)
    best = np.full((n, 2), np.inf)      # cheapest way to node, last is arc?
    best[0, 0] = 0.0
    came = np.zeros((n, 2, 2), dtype=int)
    for j in range(1, n):
        any_before = best[:j].min(axis=1)
        which = best[:j].argmin(axis=1)
        total = any_before + line[:j, j]
        i = int(np.argmin(total))
        best[j, 0], came[j, 0] = total[i], (i, which[i])
        total = (any_before if arcs_may_touch else best[:j, 0]) + arc[:j, j]
        i = int(np.argmin(total))
        best[j, 1] = total[i]
        came[j, 1] = (i, which[i] if arcs_may_touch else 0)
    last = int(np.argmin(best[-1]))
    if not np.isfinite(best[-1, last]):
        return None
    cost, pieces, j = float(best[-1, last]), [], n - 1
    while j > 0:
        i, before = came[j, last]
        pieces.append((int(i), j, bool(last)))
        j, last = int(i), int(before)
    return cost, pieces[::-1]


def _find_fillets(points: np.ndarray, pieces: list[tuple[int, int, bool]]
                  ) -> list[tuple[int, int, bool]]:
    """Small arcs that the search took for a sharp corner or a bevel.

    The search ignores the points beside a corner, because blur moves them,
    and a small arc has few others. Here those points count: between two
    fitted sides a tangent arc competes with what the search found. Ends may
    pass the last point; they wrap around.
    """
    n = len(points)
    out = list(pieces)

    def line(first: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        p = points[np.arange(first, end) % n]
        mid = p.mean(axis=0)
        way = np.linalg.svd(p - mid, full_matrices=False)[2][0]
        return mid, way if way @ (p[-1] - p[0]) > 0 else -way

    for bevel in (True, False):
        k = 0
        while k < len(out) and len(out) >= 3:
            m = len(out)
            one, two = out[k], out[(k + (2 if bevel else 1)) % m]
            between = out[(k + 1) % m]
            k += 1
            if one[2] or two[2] or (bevel and between[2]):
                continue
            a0, a1 = one[0], one[1]
            b0 = two[0] + (n if two[0] < a1 - 1e-9 else 0)
            b1 = b0 + two[1] - two[0]
            if min(a1 - a0, b1 - b0) < 8 or b0 - a1 > 0.5 * n:
                continue
            # Half of each side says where it runs, the rest what is between.
            left, right = (a0 + a1) // 2, (b0 + b1) // 2
            (p, u), (q, v) = line(a0 + 2, left + 1), line(right, b1 - 2)
            turn = float(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))
            if not np.radians(20) < abs(turn) < np.radians(160):
                continue
            w = q - p
            tip = p + u * (w[0] * v[1] - w[1] * v[0]) / (
                u[0] * v[1] - u[1] * v[0])
            index = np.arange(left, right)
            near = points[index % n]
            du = (near - tip) @ np.array([-u[1], u[0]])
            dv = (near - tip) @ np.array([-v[1], v[0]])
            now = np.minimum(np.abs(du), np.abs(dv))
            if bevel:
                mid, way = line(between[0], between[1])
                now = np.minimum(now, np.abs(
                    (near - mid) @ np.array([-way[1], way[0]])))
            su, sv = (near - tip) @ u, (near - tip) @ v
            room = min(-su[0], sv[-1])
            slope = np.tan(abs(turn) / 2)
            if room <= _MIN_RADIUS * slope:
                continue
            best = (np.inf, 0.0)
            inward = np.sign(turn) * np.array([-u[1], u[0]])
            for radius in np.geomspace(_MIN_RADIUS * 0.8, room / slope, 60):
                reach = radius * slope
                centre = tip - reach * u + radius * inward
                off = np.where(
                    (su > -reach) & (sv < reach),
                    np.abs(np.hypot(*(near - centre).T) - radius),
                    np.where(su <= -reach, np.abs(du), np.abs(dv)))
                best = min(best, (float(off @ off), float(radius)))
            cost, radius = best
            price = _ARC_PRICE - (_LINE_PRICE if bevel else 0)
            if radius < _MIN_RADIUS or (
                    cost / _SIGMA**2 + price >= now @ now / _SIGMA**2):
                continue
            inside = index[(su > -radius * slope) & (sv < radius * slope)]
            if len(inside) < 3:
                continue
            start, stop = int(inside[0]), int(inside[-1]) + 1
            i = k - 1
            j = (i + (2 if bevel else 1)) % m
            out[i] = (a0, start, False)
            # Keep every piece's numbers within one turn of its own start.
            wrapped = n if two[0] < a1 - 1e-9 else 0
            out[j] = (stop - wrapped, two[1], False)
            if bevel:
                out[(i + 1) % m] = (start, stop, True)
            else:
                out.insert(i + 1, (start, stop, True))
                k += 1
    return [(a % n, a % n + b - a, arc) for a, b, arc in out]


def _polish(corners: np.ndarray, bulges: np.ndarray, points: np.ndarray,
            tangent_at: np.ndarray) -> Path | None:
    """Fit all sides and arcs together; smooth junctions become tangent."""
    n = len(corners)
    curved = np.nonzero(bulges)[0]
    if len(curved) > 1 and (np.diff(np.append(curved, curved[0] + n)) < 2
                            ).any():
        return None      # arcs side by side across the start
    used = points[::max(1, len(points) // _FIT_POINTS)]
    free = _solve(corners, bulges, used, tangent_at)
    if free is None:
        return None
    best = free
    for limit in (_TANGENT_KINK, _TANGENT_KINK / 3):
        beside = (free[1] != 0) | (np.roll(free[1], 1) != 0)
        smooth = tangent_at | (
            beside & (np.abs(_kinks(*free[:2])) < limit))
        if (smooth == tangent_at).all():
            break
        tangent = _solve(*free[:2], used, smooth)
        if tangent and tangent[2] <= np.hypot(free[2], _TANGENT_COST):
            best = tangent
            break
    corners, bulges, rms, worst = best
    if rms > _MAX_RMS or worst > _MAX_OFF:
        return None
    for i in curved:
        _, radius = arc_circle(corners[i], corners[(i + 1) % n], bulges[i])
        if (not 0.9 * _MIN_RADIUS <= radius <= _MAX_RADIUS
                or abs(4 * np.arctan(bulges[i])) < _MIN_SWEEP):
            return None
    return corners, bulges


def _kinks(corners: np.ndarray, bulges: np.ndarray) -> np.ndarray:
    """Turn of direction at every corner, in radians."""
    chord = np.roll(corners, -1, axis=0) - corners
    angle = np.arctan2(chord[:, 1], chord[:, 0])
    half = 2 * np.arctan(bulges)
    turn = (angle - half) - np.roll(angle + half, 1)
    return (turn + np.pi) % (2 * np.pi) - np.pi


def _offsets(corners: np.ndarray, bulges: np.ndarray,
             points: np.ndarray) -> np.ndarray:
    """Distance of every point (columns) to every side (rows)."""
    real = []
    for a, b, bulge in zip(corners, np.roll(corners, -1, axis=0), bulges):
        chord = b - a
        length = max(float(np.hypot(*chord)), 1e-9)
        to_end = np.minimum(np.hypot(*(points - a).T), np.hypot(*(points - b).T))
        if bulge:
            centre, radius = arc_circle(a, b, bulge)
            off = np.hypot(*(points - centre).T) - radius
            # On the arc's side of the chord, seen from the centre.
            middle = arc_middle(a, b, bulge) - centre
            along = ((points - centre) @ middle) / (radius * np.maximum(
                off + radius, 1e-9))
            inside = along >= np.cos(2 * np.arctan(abs(bulge)))
        else:
            off = (points - a) @ np.array([-chord[1], chord[0]]) / length
            s = (points - a) @ chord / length
            inside = (s >= 0) & (s <= length)
        real.append(np.where(inside, np.abs(off), to_end))
    return np.array(real)


def _to_side(corners: np.ndarray, bulges: np.ndarray, points: np.ndarray,
             owner: np.ndarray) -> np.ndarray:
    """Signed distance of every point to the whole line or circle it is on."""
    a = corners[owner]
    chord = np.roll(corners, -1, axis=0)[owner] - a
    length = np.maximum(np.hypot(*chord.T), 1e-9)
    bulge = bulges[owner]
    rel = points - a
    off = (rel[:, 1] * chord[:, 0] - rel[:, 0] * chord[:, 1]) / length
    bent = bulge != 0
    h, c = bulge[bent], chord[bent]
    centre = c / 2 + np.column_stack([c[:, 1], -c[:, 0]]) * (
        (h - 1 / h) / 4)[:, None]
    off[bent] = np.hypot(*(rel[bent] - centre).T) - (
        length[bent] * (1 + h**2) / (4 * np.abs(h)))
    return off


def _solve(corners: np.ndarray, bulges: np.ndarray, points: np.ndarray,
           smooth: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    n = len(corners)
    curved = np.nonzero(bulges)[0]
    signs = np.sign(bulges)

    def unpack(v: np.ndarray) -> Path:
        b = np.zeros(n)
        # The logarithm keeps an arc from turning inside out on the way.
        b[curved] = signs[curved] * np.exp(np.clip(v[2 * n:], -6, 6))
        return v[:2 * n].reshape(n, 2), b

    def near_sharp(c: np.ndarray) -> np.ndarray:
        away = np.ones(len(points), dtype=bool)
        for corner in c[~smooth]:
            away &= np.hypot(*(points - corner).T) > _GAP
        return away

    v = np.concatenate([corners.ravel(), np.log(np.abs(bulges[curved]))])
    for _ in range(3):       # better sides tell better whose a point is
        c, b = unpack(v)
        use = near_sharp(c)
        if use.sum() < len(v):
            return None
        owner = np.argmin(_offsets(c, b, points), axis=0)[use]

        def misfit(v: np.ndarray) -> np.ndarray:
            c, b = unpack(v)
            return np.concatenate([
                _to_side(c, b, points[use], owner),
                # Heavy enough to be met, whatever the points say.
                1e3 * np.sin(_kinks(c, b)[smooth]),
                # Corners that nothing else holds stay where they are.
                1e-3 * (v - start)])

        start = v
        v = least_squares(misfit, v, x_scale="jac", max_nfev=30).x
    c, b = unpack(v)
    off = _offsets(c, b, points).min(axis=0)[near_sharp(c)]
    if not len(off) or not np.isfinite(v).all():
        return None
    return c, b, float(np.sqrt(np.mean(off**2))), float(off.max())

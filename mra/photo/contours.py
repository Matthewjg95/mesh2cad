"""Boundaries of pixel regions, finer than one pixel."""

from __future__ import annotations

import numpy as np

_MIN_FIT_LENGTH = 12.0    # px; shorter sides keep their rough position
_STRAIGHT = 0.6           # px; edge points this close to a line make one side
_PIXEL_STEP = 1.5         # px; how far rough corners are from the true side
_CORNER_BLUR = 2.5        # px; edge points this close to a corner are rounded
_CORNER_REACH = 2.0       # px off both sides; less reads as a sharp corner
_CIRCLE_MAX_RMS = 0.75    # px
_CIRCLE_MIN_RADIUS = 3.0  # px


def crossings(level: np.ndarray, mask: np.ndarray,
              only_near: np.ndarray | None = None) -> np.ndarray:
    """Points where the brightness passes half way along the mask's border.

    Looks at neighbouring pixels of which one is in ``mask`` and the other
    is not (and, with ``only_near``, is in that other region).
    """
    found = []
    for axis in (0, 1):
        a = (slice(None, -1), slice(None)) if axis == 0 else (
            slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if axis == 0 else (
            slice(None), slice(1, None))
        border = mask[a] != mask[b]
        if only_near is not None:
            border &= only_near[a] | only_near[b]
        ys, xs = np.nonzero(border)
        la, lb = level[a][ys, xs], level[b][ys, xs]
        span = lb - la
        ok = np.abs(span) > 1e-6
        frac = np.full(len(ys), 0.5)
        frac[ok] = np.clip((0.5 - la[ok]) / span[ok], 0.0, 1.0)
        x = xs + 0.5 + (frac if axis == 1 else 0.0)
        y = ys + 0.5 + (frac if axis == 0 else 0.0)
        found.append(np.column_stack([x, y]))
    return np.concatenate(found) if found else np.empty((0, 2))


def circle_fit(points: np.ndarray) -> dict[str, float] | None:
    """Least-squares circle, or None when the points are not round."""
    if len(points) < 12:
        return None
    mid = points.mean(axis=0)
    p = points - mid
    a = np.column_stack([2 * p, np.ones(len(p))])
    solution, _, rank, _ = np.linalg.lstsq(a, (p ** 2).sum(axis=1),
                                           rcond=None)
    if rank < 3:
        return None
    centre = solution[:2]
    square = float(solution[2] + centre @ centre)
    if square <= 0:
        return None
    radius = float(np.sqrt(square))
    off = p - centre
    rms = float(np.sqrt(np.mean((np.hypot(*off.T) - radius) ** 2)))
    if radius < _CIRCLE_MIN_RADIUS or rms > min(_CIRCLE_MAX_RMS,
                                                 0.08 * radius):
        return None
    # A short arc fits many circles: ask for evidence all the way round.
    sectors = np.unique(((np.arctan2(off[:, 1], off[:, 0]) + np.pi)
                         / (2 * np.pi) * 12).astype(int) % 12)
    if len(sectors) < 12:
        return None
    return {"x": float(mid[0] + centre[0]), "y": float(mid[1] + centre[1]),
            "radius": radius, "rms": rms}


def outline(mask: np.ndarray, tolerance: float = 1.2) -> list[list[float]]:
    """The longest boundary of a region as a simplified closed polygon."""
    padded = np.pad(mask, 1)
    # Directed pixel sides with the region on the right-hand side.
    nxt: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def side(rows: np.ndarray, cols: np.ndarray, start: tuple[int, int],
             end: tuple[int, int]) -> None:
        for r, c in zip(rows.tolist(), cols.tolist()):
            nxt.setdefault((c + start[0], r + start[1]), []).append(
                (c + end[0], r + end[1]))

    inside = padded
    side(*np.nonzero(inside & ~np.roll(inside, 1, 0)), (0, 0), (1, 0))
    side(*np.nonzero(inside & ~np.roll(inside, -1, 1)), (1, 0), (1, 1))
    side(*np.nonzero(inside & ~np.roll(inside, -1, 0)), (1, 1), (0, 1))
    side(*np.nonzero(inside & ~np.roll(inside, 1, 1)), (0, 1), (0, 0))
    best: list[tuple[int, int]] = []
    while nxt:
        start = next(iter(nxt))
        loop, here, came = [start], start, None
        while True:
            options = nxt[here]
            pick = 0
            if came is not None and len(options) > 1:
                # Two pixels touch at a corner: stay with the same pixel.
                right = (-came[1], came[0])
                for i, o in enumerate(options):
                    if (o[0] - here[0], o[1] - here[1]) == right:
                        pick = i
            there = options.pop(pick)
            if not options:
                del nxt[here]
            came = (there[0] - here[0], there[1] - here[1])
            if there == start:
                break
            loop.append(there)
            here = there
        if len(loop) > len(best):
            best = loop
    if len(best) < 4:
        return []
    points = np.asarray(best, dtype=float) - 1.0  # undo the padding
    return _simplify(points, tolerance).tolist()


def _simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker on a closed loop."""
    first = int(np.argmin(points @ np.array([1.0, 1.0])))
    points = np.roll(points, -first, axis=0)
    far = int(np.argmax(np.hypot(*(points - points[0]).T)))
    closed = np.vstack([points, points[:1]])
    keep = np.zeros(len(closed), dtype=bool)
    keep[[0, far, -1]] = True
    stack = [(0, far), (far, len(closed) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        chord = closed[b] - closed[a]
        length = float(np.hypot(*chord))
        between = closed[a + 1:b] - closed[a]
        if length < 1e-9:
            off = np.hypot(*between.T)
        else:
            off = np.abs(between[:, 0] * chord[1]
                         - between[:, 1] * chord[0]) / length
        i = int(np.argmax(off))
        if off[i] > tolerance:
            mid = a + 1 + i
            keep[mid] = True
            stack += [(a, mid), (mid, b)]
    return closed[:-1][keep[:-1]]


def refine_outline(polygon: list[list[float]],
                   points: np.ndarray) -> list[list[float]]:
    """Fit the sides to the edge points, again while that removes corners.

    Better corners tell better which points belong to which side, so a
    second pass can join what the first one could not.
    """
    while True:
        refined = _refine_once(polygon, points)
        if len(refined) >= len(polygon):
            return refined
        polygon = refined


def _refine_once(polygon: list[list[float]],
                 points: np.ndarray) -> list[list[float]]:
    """Move long sides onto the edge points beside them.

    Fitted sides meet in their intersection, so a corner is as good as its
    two sides. The tiny sides that pixels leave at a corner disappear; so
    does a real bevel with legs below about 4 px.
    """
    corners = np.asarray(polygon, dtype=float)
    if len(corners) < 3 or len(points) == 0:
        return polygon
    corners = _join_straight(corners, points)
    polygon = corners.tolist()
    n = len(corners)
    lines: list[tuple[np.ndarray, np.ndarray] | None] = []
    for i in range(n):
        a, b = corners[i], corners[(i + 1) % n]
        length = float(np.hypot(*(b - a)))
        lines.append(None)
        if length < _MIN_FIT_LENGTH:
            continue
        along = (b - a) / length
        rel = points - a
        s = rel @ along
        d = rel[:, 0] * along[1] - rel[:, 1] * along[0]
        near = points[(s > _CORNER_BLUR) & (s < length - _CORNER_BLUR)
                      & (np.abs(d) < 1.8)]
        if len(near) < 6:
            continue
        mid = near.mean(axis=0)
        _, _, axes = np.linalg.svd(near - mid, full_matrices=False)
        direction = axes[0] if axes[0] @ along > 0 else -axes[0]
        lines[i] = (mid, direction)
    fitted = [i for i in range(n) if lines[i] is not None]
    if len(fitted) < 2:
        return polygon
    out: list[np.ndarray] = []
    for here, i in enumerate(fitted):
        j = fitted[(here + 1) % len(fitted)]
        # The corners between side i and the next fitted side j.
        between = [(i + 1 + k) % n for k in range((j - i - 1) % n + 1)]
        corner = _meet(lines[i], lines[j])
        if corner is not None and _hugs(corners[between], lines[i], lines[j]):
            out.append(corner)
        else:
            out.extend(corners[between])
    return np.asarray(out).tolist()


def _join_straight(corners: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Drop corners that only the pixel steps of a slanted side made.

    Two neighbouring sides become one when every edge point beside them lies
    on one line; the straightest pair goes first.
    """
    sides = np.roll(corners, -1, axis=0) - corners
    square = np.maximum((sides ** 2).sum(axis=1), 1e-12)
    nearest = np.zeros(len(points), dtype=int)
    best = np.full(len(points), np.inf)
    for i, (a, side) in enumerate(zip(corners, sides)):
        s = np.clip((points - a) @ side / square[i], 0.0, 1.0)
        off = np.hypot(*(points - a - s[:, None] * side).T)
        closer = off < best
        nearest[closer], best[closer] = i, off[closer]
    near = best < 1.8
    beside = [points[near & (nearest == i)] for i in range(len(corners))]
    keep = list(range(len(corners)))

    def bend(k: int) -> float:
        """How far the points beside corner k are from one line."""
        both = np.vstack([beside[keep[k - 1]], beside[keep[k]]])
        ends = corners[[keep[k - 1], keep[(k + 1) % len(keep)]]]
        for end in ends:
            both = both[np.hypot(*(both - end).T) > _CORNER_BLUR]
        if len(both) < 3:
            return 0.0 if len(both) else np.inf
        mid = both.mean(axis=0)
        off = both - mid
        _, _, axes = np.linalg.svd(off, full_matrices=False)
        # A short step has no points of its own left: its corners tell.
        if np.abs((ends - mid) @ axes[1]).max() > _PIXEL_STEP:
            return np.inf
        return float(np.abs(off @ axes[1]).max())

    bends = [bend(k) for k in range(len(keep))]
    while len(keep) > 3:
        k = int(np.argmin(bends))
        if bends[k] > _STRAIGHT:
            break
        before = keep[k - 1]
        beside[before] = np.vstack([beside[before], beside[keep[k]]])
        del keep[k], bends[k]
        for j in ((k - 1) % len(keep), k % len(keep)):
            bends[j] = bend(j)
    return corners[keep]


def _hugs(path: np.ndarray, *lines: tuple[np.ndarray, np.ndarray]) -> bool:
    """The path runs along one of the lines everywhere, unlike a bevel."""
    if len(path) > 1:
        t = np.linspace(0, 1, 9)[:, None]
        path = np.vstack([a + (b - a) * t for a, b in zip(path, path[1:])])
    off = [np.abs((path - p) @ np.array([-u[1], u[0]])) for p, u in lines]
    return bool(np.min(off, axis=0).max() < _CORNER_REACH)


def _meet(one: tuple[np.ndarray, np.ndarray],
          two: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    (p, u), (q, v) = one, two
    cross = u[0] * v[1] - u[1] * v[0]
    if abs(cross) < 0.05:
        return None
    w = q - p
    return p + u * (w[0] * v[1] - w[1] * v[0]) / cross

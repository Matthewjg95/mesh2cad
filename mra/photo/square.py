"""Scale, tilt and lens from a printed square that lies beside the part.

The sides of the square are straight in reality, so the way they bow in the
photo tells how the lens bends the picture (one number). Without that bow
they give the map from the photo to the plane of the square. The photo is then
drawn again as seen from straight above, so that circles are round and one
length counts for all directions.

The lens comes first for a reason: a tilt worked out from bent sides is wrong,
and the error grows with the distance from the square to the part.

What this cannot know: whether the print is a true square of the size that
was given, and how far the seen face lies above the paper. The lens is taken
to be centred in the picture, so the photo must not be cropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from mra.photo.contours import crossings

_MIN_CONTRAST = 40.0      # grey levels between the square and the paper
_MIN_SIDE = 24.0          # px; a smaller square says too little about scale
_MAX_BEND = 0.015         # of the side: edge points this far off a line
_MAX_TURN = 15.0          # degrees between a corner and a right angle
_MAX_SQUEEZE = 0.90       # narrower than this one way is no square, or too
                          # far from straight above (26 degrees)
_MAX_SPREAD = 6.0         # noise and shading of the square, as a share of
                          # its contrast: 1 / this
_GAP = 5                  # px of paper that must surround the square
_MAX_LENS = 0.2           # shift of the picture's corner, as a share of its
                          # distance from the middle
_MAX_LENS_DOUBT = 0.03    # a square that tells less than this is no help
_MAX_GROWTH = 1.5         # of the picture's sides when it is straightened


@dataclass
class FlatPhoto:
    """The photo as seen from straight above, without the square.

    Attributes:
        grey: The straightened picture; what the photo does not show has the
            brightness of the paper.
        seen: Where the photo shows something.
        mm_per_px: Scale of ``grey`` in the plane of the square.
        square: For the map: side, corners in the photo, and what
            :func:`to_photo` needs to lead from ``grey`` back to the photo.
    """

    grey: np.ndarray
    seen: np.ndarray
    mm_per_px: float
    square: dict[str, Any]


def flatten_photo(grey: np.ndarray, side_mm: float,
                  at: tuple[float, float] | None = None) -> FlatPhoto:
    """Find the printed square and straighten the photo with it.

    Args:
        grey: (h, w) uint8 photo.
        side_mm: Side of the printed square, measured on the print.
        at: A point of the photo inside the square, when more than one thing
            in it could be a square.

    Raises:
        ValueError: There is no usable square, or more than one.
    """
    if not (np.isfinite(side_mm) and side_mm > 0):
        raise ValueError("the side of the square must be a positive number "
                         "of mm")
    found = find_square(grey, at)
    height, width = grey.shape
    photo = (width, height)
    lens, doubt = _fit_lens(found.sides, photo)
    if abs(lens) > _MAX_LENS:
        raise ValueError("the sides of the square are bent too much: lay it "
                         "flat, or use a camera with less distortion")
    lines = [_line(_unbend(side, lens, photo)) for side in found.sides]
    ideal = _corners(lines)
    bend = max(line[2] for line in lines)
    target, side_px = _true_square(ideal)
    to_flat = homography(ideal, target)
    squeeze = _squeeze(to_flat, ideal.mean(axis=0))
    if squeeze < _MAX_SQUEEZE:
        raise ValueError(
            f"the square is {100 * (1 - squeeze):.0f} % narrower one way than "
            "the other: hold the camera straight above it, or it is no square")

    t = np.linspace(0, 1, 33)[:, None]
    frame = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    frame = np.vstack([a + (b - a) * t
                       for a, b in zip(frame, np.roll(frame, -1, axis=0))])
    frame = _unbend(frame, lens, photo)
    if (_homogeneous(frame) @ to_flat[2]).min() <= 0.2:
        raise ValueError("the camera is tilted too far")
    frame = project(to_flat, frame)
    low = np.floor(frame.min(axis=0))
    size = np.ceil(frame.max(axis=0) - low).astype(int)
    if (size > _MAX_GROWTH * np.array(photo)).any():
        raise ValueError("the camera is tilted too far")
    shift = np.array([[1, 0, low[0]], [0, 1, low[1]], [0, 0, 1]], float)
    matrix = np.linalg.inv(to_flat) @ shift
    square = {
        "side_mm": float(side_mm), "corners": found.corners.tolist(),
        "bend_px": round(bend, 3), "squeeze": round(squeeze, 5),
        "lens": lens, "lens_doubt": round(doubt, 5), "photo": list(photo),
        "size": [int(size[0]), int(size[1])],
        "matrix": (matrix / matrix[2, 2]).tolist()}
    flat, seen = redraw(grey, square)
    return FlatPhoto(flat, seen, side_mm / side_px, square)


def to_photo(square: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """From the straightened picture to the photo; NaN where that is beyond
    what the lens can show."""
    return _bend(project(np.asarray(square["matrix"]), points),
                 square["lens"], square["photo"])


def from_photo(square: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """From the photo to the straightened picture."""
    return project(np.linalg.inv(np.asarray(square["matrix"])),
                   _unbend(points, square["lens"], square["photo"]))


def length_doubt(square: dict[str, Any], points: np.ndarray) -> float:
    """What the uncertainty of the lens means for lengths out to these points
    of the straightened picture, as a share of the length."""
    mid = np.asarray(square["photo"], dtype=float) / 2
    off = to_photo(square, points) - mid
    # A length away from the middle changes with d(r + k r^3) / dr.
    return 3 * square["lens_doubt"] * float(
        (off ** 2).sum(axis=1).max() / (mid @ mid))


def redraw(grey: np.ndarray,
           square: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The straightened picture for a square that was found before."""
    clean = _paint_out(grey, np.asarray(square["corners"]))
    width, height = square["size"]
    ys, xs = np.mgrid[:height, :width] + 0.5
    p = to_photo(square, np.column_stack([xs.ravel(), ys.ravel()]))
    h, w = grey.shape
    seen = ((p > 0) & (p < [w, h])).all(axis=1)
    value = np.full(len(p), _paper(grey))
    value[seen] = ndimage.map_coordinates(
        clean, [p[seen, 1] - 0.5, p[seen, 0] - 0.5], order=1, mode="nearest")
    return (np.clip(np.rint(value), 0, 255).astype(np.uint8)
            .reshape(height, width), seen.reshape(height, width))


@dataclass
class _Square:
    """``corners`` go round in the order of the picture (x right, y down) from
    the upper left one; ``sides[i]`` are the edge points from i to i + 1."""

    corners: np.ndarray
    sides: list[np.ndarray]


def find_square(grey: np.ndarray, at: tuple[float, float] | None = None
                ) -> _Square:
    """The one evenly printed square in the photo."""
    paper = _paper(grey)
    level = ndimage.median_filter(grey.astype(np.float32), size=3)
    labels, count = ndimage.label(np.abs(level - paper) > _MIN_CONTRAST)
    found = []
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        if min(s.stop - s.start for s in box) < _MIN_SIDE:
            continue
        quad = _quad(level, labels == i, paper)
        if quad is not None:
            found.append(quad)
    if at is not None:
        found = [q for q in found if _inside(q.corners, np.asarray(at, float))]
        if not found:
            raise ValueError(f"there is no printed square at {at[0]:g}, "
                             f"{at[1]:g}")
    if not found:
        raise ValueError("no printed square found: it must be evenly dark or "
                         "light, whole in the photo, with paper all round it")
    if len(found) > 1:
        places = "; ".join(f"{x:.0f} {y:.0f}" for x, y in
                           (q.corners.mean(axis=0) for q in found))
        raise ValueError(f"{len(found)} things in the photo could be the "
                         f"square, at {places}: say which one with "
                         "--square-at X Y")
    return found[0]


def _paper(grey: np.ndarray) -> float:
    return float(np.median(np.concatenate(
        [grey[0], grey[-1], grey[:, 0], grey[:, -1]])))


def _quad(level: np.ndarray, mask: np.ndarray,
          paper: float) -> _Square | None:
    """Four fitted corners when the region is an evenly filled square."""
    ink = float(np.median(level[mask]))
    t = (level - paper) / (ink - paper)
    labels, _ = ndimage.label(mask & (t > 0.5))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    body = labels == int(np.argmax(sizes))
    if (body[0].any() or body[-1].any() or body[:, 0].any()
            or body[:, -1].any()):
        return None
    if (ndimage.binary_fill_holes(body) != body).any():
        return None
    inner = ndimage.binary_erosion(body, iterations=4)
    if not inner.any() or np.std(t[inner]) > 1 / _MAX_SPREAD:
        return None
    points = crossings(t, ~body, only_near=body)
    corners = _rough_corners(points)
    if corners is None:
        return None
    for _ in range(3):
        fitted = _fit_sides(corners, points)
        if fitted is None:
            return None
        corners, beside, bend = fitted
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.hypot(*sides.T)
    if lengths.min() < _MIN_SIDE or bend > max(1.0,
                                               _MAX_BEND * lengths.mean()):
        return None
    unit = sides / lengths[:, None]
    turn = np.degrees(np.arcsin(np.clip(np.abs(
        (unit * np.roll(unit, -1, axis=0)).sum(axis=1)), 0, 1)))
    if turn.max() > _MAX_TURN:
        return None
    # The sides were fitted without the corners: those must be there too.
    if abs(body.sum() / _area(corners) - 1) > 0.02 + 4 / lengths.mean() ** 1.5:
        return None
    first = int(np.argmin(corners.sum(axis=1)))
    return _Square(np.roll(corners, -first, axis=0),
                   beside[first:] + beside[:first])


def _rough_corners(points: np.ndarray) -> np.ndarray | None:
    """The longest diagonal, and the farthest point on each side of it."""
    a = points[np.argmax(np.hypot(*(points - points.mean(axis=0)).T))]
    c = points[np.argmax(np.hypot(*(points - a).T))]
    off = ((points - a) * [-(c - a)[1], (c - a)[0]]).sum(axis=1)
    b, d = points[np.argmin(off)], points[np.argmax(off)]
    if off.min() >= 0 or off.max() <= 0:
        return None
    corners = np.array([a, b, c, d])
    return corners if _signed_area(corners) > 0 else corners[::-1]


def _fit_sides(corners: np.ndarray, points: np.ndarray
               ) -> tuple[np.ndarray, list[np.ndarray], float] | None:
    beside = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        length = float(np.hypot(*(b - a)))
        if length < 8:
            return None
        u = (b - a) / length
        s = (points - a) @ u / length
        d = (points - a) @ np.array([-u[1], u[0]])
        near = points[(s > 0.08) & (s < 0.92)
                      & (np.abs(d) < max(3.0, 0.05 * length))]
        if len(near) < 0.5 * length:
            return None
        beside.append(near)
    lines = [_line(near) for near in beside]
    if any(abs(n @ m) > 0.85 for (_, n, _), (_, m, _) in
           zip(lines, [lines[-1], *lines[:-1]])):
        return None
    return _corners(lines), beside, max(line[2] for line in lines)


def _line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Middle, normal, and how far the points stray."""
    mid = points.mean(axis=0)
    _, _, axes = np.linalg.svd(points - mid, full_matrices=False)
    # One noisy pixel is no bend.
    off = np.percentile(np.abs((points - mid) @ axes[1]), 98)
    return mid, axes[1], float(off)


def _corners(lines: list[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
    """Corner i is where side i meets the one before it."""
    return np.array([
        np.linalg.solve(np.array([n, m]), [n @ p, m @ q])
        for (p, n, _), (q, m, _) in zip([lines[-1], *lines[:-1]], lines)])


def _fit_lens(sides: list[np.ndarray],
              photo: tuple[int, int]) -> tuple[float, float]:
    """The lens that makes the four sides straight, and its uncertainty.

    One number for four sides: a side that bows for another reason, such as
    curled paper, does not fit it and stays visible in ``bend_px``.
    """
    def stray(k: np.ndarray) -> np.ndarray:
        out = []
        for side in sides:
            p = _unbend(side, float(k[0]), photo)
            mid, normal, _ = _line(p)
            # The sign of a fitted normal is arbitrary; keep it steady.
            turn = np.sign(normal[np.argmax(np.abs(normal))])
            out.append((p - mid) @ normal * turn)
        return np.concatenate(out)

    fit = least_squares(stray, [0.0], loss="soft_l1", f_scale=0.2,
                        diff_step=1e-3, x_scale=0.1)
    left = stray(fit.x)
    grip = float(np.sqrt((fit.jac ** 2).sum()))
    # Neighbouring edge points share their pixels: count every fourth.
    doubt = 2 * float(np.std(left)) / max(grip, 1e-9)
    # The best estimate counts even when it is small: leaving a mild lens in
    # costs more than its uncertainty does.
    return (float(fit.x[0]) if doubt <= _MAX_LENS_DOUBT else 0.0), doubt


def _unbend(points: np.ndarray, lens: float, photo: Any) -> np.ndarray:
    """Where a lens without distortion would have put these points."""
    mid = np.asarray(photo, dtype=float) / 2
    off = np.atleast_2d(points) - mid
    square = (off ** 2).sum(axis=1, keepdims=True) / (mid @ mid)
    return mid + off * (1 + lens * square)


def _bend(points: np.ndarray, lens: float, photo: Any) -> np.ndarray:
    """The reverse of :func:`_unbend`."""
    mid = np.asarray(photo, dtype=float) / 2
    off = np.atleast_2d(points) - mid
    want = np.sqrt((off ** 2).sum(axis=1) / (mid @ mid))
    if lens < 0:          # beyond this the lens folds back
        top = 1 / np.sqrt(-3 * lens)
        want = np.where(want < 2 / 3 * top, want, np.nan)
    have = want.copy()
    for _ in range(12):
        have = have - (have * (1 + lens * have ** 2) - want) / (
            1 + 3 * lens * have ** 2)
    ratio = np.divide(have, want, out=np.ones_like(want), where=want > 1e-12)
    ratio[np.isnan(want)] = np.nan
    return mid + off * ratio[:, None]


def _paint_out(grey: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The photo with paper in the place of the square."""
    paper = _paper(grey)
    ys, xs = np.mgrid[:grey.shape[0], :grey.shape[1]] + 0.5
    reach = np.full(grey.shape, -np.inf)     # px outside the nearest side
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        u = (b - a) / np.hypot(*(b - a))
        reach = np.maximum(reach, (xs - a[0]) * u[1] - (ys - a[1]) * u[0])
    smooth = ndimage.median_filter(grey.astype(np.float32), size=3)
    ring = (reach > _GAP - 2) & (reach <= _GAP)
    if (np.abs(smooth[ring] - paper) > _MIN_CONTRAST).any():
        raise ValueError("something lies against the printed square: leave "
                         "some paper between them")
    out = grey.astype(np.float32)
    out[reach <= _GAP - 1] = paper
    return out


def _true_square(corners: np.ndarray) -> tuple[np.ndarray, float]:
    """The square with the same place, turn and area as the four corners.

    So the straightened picture looks like the photo, pixel for pixel nearly.
    """
    side = float(np.sqrt(_area(corners)))
    unit = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * side / 2
    mid = corners.mean(axis=0)
    z = ((corners - mid) @ [1, 1j]) @ np.conj(unit @ [1, 1j])
    turn = z / abs(z)
    spun = (unit @ [1, 1j]) * turn
    return np.column_stack([spun.real, spun.imag]) + mid, side


def homography(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3 x 3 matrix that takes four points to four others."""
    # Centred and scaled, so that the equations are well conditioned.
    def norm(p: np.ndarray) -> np.ndarray:
        mid, size = p.mean(axis=0), np.ptp(p, axis=0).max()
        return np.array([[1 / size, 0, -mid[0] / size],
                         [0, 1 / size, -mid[1] / size], [0, 0, 1]])

    ns, nt = norm(source), norm(target)
    rows, right = [], []
    for (x, y), (u, v) in zip(project(ns, source), project(nt, target)):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y],
                 [0, 0, 0, x, y, 1, -v * x, -v * y]]
        right += [u, v]
    h = np.append(np.linalg.solve(np.array(rows), np.array(right)), 1.0)
    h = np.linalg.inv(nt) @ h.reshape(3, 3) @ ns
    return h / h[2, 2]


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    q = _homogeneous(np.atleast_2d(points)) @ np.asarray(matrix).T
    return q[:, :2] / q[:, 2:]


def _homogeneous(points: np.ndarray) -> np.ndarray:
    return np.column_stack([points, np.ones(len(points))])


def _squeeze(matrix: np.ndarray, point: np.ndarray) -> float:
    """Narrowest against widest scale at a point: cos(tilt) for a camera."""
    step = project(matrix, point + np.array(
        [[0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5]]))
    size = np.linalg.svd(np.array([step[0] - step[1], step[2] - step[3]]),
                         compute_uv=False)
    return float(size[1] / size[0])


def _signed_area(p: np.ndarray) -> float:
    x, y = p.T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def _area(p: np.ndarray) -> float:
    return abs(_signed_area(p))


def _inside(corners: np.ndarray, point: np.ndarray) -> bool:
    sides = np.roll(corners, -1, axis=0) - corners
    off = point - corners
    return bool((sides[:, 0] * off[:, 1] - sides[:, 1] * off[:, 0] > 0).all())

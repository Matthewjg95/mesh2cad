"""Where can an end mill get to? A height map for each way to clamp the part.

Seen along the tool axis the part is a height map. A flat end mill may go
down until any point below it is touched; its shank and the collet nut too,
further up. What is left standing after the tool went everywhere is compared
with points just outside the surface.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from mra.machining.limits import Limits

_MAX_PIXELS = 1200
_FINEST = 0.1
_NOTHING = -1e6


def frame(direction: np.ndarray) -> np.ndarray:
    """Rotation whose rows are x, y and the tool axis."""
    z = direction / np.linalg.norm(direction)
    x = np.eye(3)[np.argmin(np.abs(z))]
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def grid_pitch(triangles: np.ndarray) -> float:
    """Pixel size for this part; small parts get 0.1 mm."""
    p = triangles.reshape(-1, 3)
    return max(_FINEST, float(np.linalg.norm(np.ptp(p, axis=0))) / _MAX_PIXELS)


def height_map(tri: np.ndarray, pitch: float, origin: np.ndarray,
               shape: tuple[int, int]) -> np.ndarray:
    """Highest point of the triangles over each pixel centre."""
    out = np.full(shape, _NOTHING, np.float32)
    flat = (tri[:, :, :2] - origin) / pitch
    lo = np.ceil(flat.min(axis=1) - 1e-6).astype(int)
    hi = np.floor(flat.max(axis=1) + 1e-6).astype(int)
    e1, e2 = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    use = (np.abs(det) > 1e-9) & (hi >= lo).all(axis=1)
    for i in np.flatnonzero(use):
        xs = np.arange(lo[i, 0], hi[i, 0] + 1) - flat[i, 0, 0]
        ys = (np.arange(lo[i, 1], hi[i, 1] + 1) - flat[i, 0, 1])[:, None]
        a = (xs * e2[i, 1] - ys * e2[i, 0]) / det[i]
        b = (ys * e1[i, 0] - xs * e1[i, 1]) / det[i]
        z0, z1, z2 = tri[i, :, 2]
        z = z0 + a * (z1 - z0) + b * (z2 - z0)
        inside = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
        view = out[lo[i, 1]:hi[i, 1] + 1, lo[i, 0]:hi[i, 0] + 1]
        np.maximum(view, np.where(inside, z, _NOTHING), out=view)
    return out


def dilate(field: np.ndarray, radius: float) -> np.ndarray:
    """Highest value within ``radius`` pixels of each pixel."""
    k = int(radius)
    rows: dict[int, list[int]] = {}
    for dy in range(-k, k + 1):
        rows.setdefault(int(np.sqrt(radius**2 - dy**2)), []).append(dy)
    out = np.full_like(field, _NOTHING)
    n = len(field)
    for half, shifts in rows.items():
        wide = field if half == 0 else maximum_filter1d(
            field, 2 * half + 1, axis=1, mode="nearest")
        for dy in shifts:
            if abs(dy) < n:
                a, b = slice(max(0, -dy), n - max(0, dy)), \
                    slice(max(0, dy), n - max(0, -dy))
                np.maximum(out[a], wide[b], out=out[a])
    return out


class ToolView:
    """The part seen along one tool axis."""

    def __init__(self, triangles: np.ndarray, direction: np.ndarray,
                 limits: Limits, pitch: float) -> None:
        self.direction, self.limits, self.pitch = direction, limits, pitch
        self.turn = frame(direction)
        tri = triangles @ self.turn.T
        pad = max(limits.mills) + 4 * pitch
        low = tri.reshape(-1, 3).min(axis=0)
        high = tri.reshape(-1, 3).max(axis=0)
        self.origin = low[:2] - pad
        size = np.ceil((high[:2] - low[:2] + 2 * pad) / pitch).astype(int) + 1
        self.height = height_map(tri, pitch, self.origin,
                                 (int(size[1]), int(size[0])))
        self._wide: dict[float, np.ndarray] = {}
        self._left: tuple = (None, None)

    def _pixels(self, points: np.ndarray):
        p = points @ self.turn.T
        at = np.rint((p[:, :2] - self.origin) / self.pitch).astype(int)
        h, w = self.height.shape
        return (np.clip(at[:, 1], 0, h - 1), np.clip(at[:, 0], 0, w - 1),
                p[:, 2])

    def sees(self, points: np.ndarray) -> np.ndarray:
        """Nothing stands between these points and the spindle."""
        y, x, z = self._pixels(points)
        return self.height[y, x] <= z + 1e-4

    def _around(self, diameter: float) -> np.ndarray:
        """Tip height at which a cylinder of this diameter touches."""
        if diameter not in self._wide:
            r = diameter / 2 / self.pitch
            step = max(1, int(r // 20))
            if step == 1:
                wide = dilate(self.height, max(r - 1, 0))
            else:                           # the nut needs no fine grid
                h, w = self.height.shape
                small = np.full((-(-h // step) * step, -(-w // step) * step),
                                _NOTHING, np.float32)
                small[:h, :w] = self.height
                small = small.reshape(small.shape[0] // step, step, -1, step)
                small = dilate(small.max(axis=(1, 3)), r / step - 1)
                wide = small.repeat(step, 0).repeat(step, 1)[:h, :w]
            self._wide[diameter] = wide
        return self._wide[diameter]

    def cuts(self, points: np.ndarray, diameter: float,
             reach: float) -> np.ndarray:
        """Does this end mill, ``reach`` mm long, clear these points?"""
        if self._left[0] != (diameter, reach):      # only the last is kept
            self._left = (diameter, reach), self._surface(diameter, reach)
        y, x, z = self._pixels(points)
        return self._left[1][y, x] <= z + 1e-4

    def _surface(self, diameter: float, reach: float) -> np.ndarray:
        """Height of what is left after this mill went everywhere."""
        lim = self.limits
        tip = self._around(diameter)
        nut_at = reach
        if diameter < lim.shank:
            tip = np.maximum(tip, self._around(lim.shank) - reach)
            nut_at += lim.shank_length
        tip = np.maximum(tip, self._around(lim.nut) - nut_at)
        return -dilate(-tip, max(diameter / 2 / self.pitch - 1, 0))


def first_hit(start: np.ndarray, way: np.ndarray, tri: np.ndarray,
              beyond: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Distance and triangle number of the first hit of each ray."""
    a = tri[:, 0]
    e1, e2 = tri[:, 1] - a, tri[:, 2] - a
    far = np.full(len(start), np.inf)
    which = np.full(len(start), -1)
    chunk = max(1, 2_000_000 // max(len(tri), 1))
    for i in range(0, len(start), chunk):
        o, d = start[i:i + chunk, None], way[i:i + chunk, None]
        h = np.cross(d, e2)
        det = (e1 * h).sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1 / det
            s = o - a
            u = (s * h).sum(-1) * inv
            q = np.cross(s, e1)
            v = (d * q).sum(-1) * inv
            t = (e2 * q).sum(-1) * inv
            ok = (np.abs(det) > 1e-12) & (u >= -1e-9) & (v >= -1e-9) \
                & (u + v <= 1 + 1e-9) & (t > beyond)
        t = np.where(ok, t, np.inf)
        which[i:i + chunk] = t.argmin(axis=1)
        far[i:i + chunk] = t.min(axis=1)
    which[np.isinf(far)] = -1
    return far, which

"""Label the regions of one controlled photo with primitive hypotheses.

The photo: one flat (prismatic) part, seen square-on, against a plain
background of clearly different brightness. The result says for every region
what it could be, why, and how sure that is. It proposes; only a person
confirms (:meth:`EvidenceMap.confirm`, :meth:`EvidenceMap.relabel`).

Coordinates are source-image pixels: x to the right, y down, and the centre
of the top-left pixel is (0.5, 0.5). With a printed square in the photo
(:mod:`mra.photo.square`) they are pixels of the straightened picture instead,
and :meth:`EvidenceMap.to_photo` leads back to the photo.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy import ndimage

from mra.photo.arcs import circle_path, flatten, round_fit, trace, walk
from mra.photo.contours import circle_fit, crossings, outline
from mra.photo.square import flatten_photo, to_photo

SCHEMA_VERSION = 1

#: What a region can mean -> the primitive surface that explains it.
#: ``None`` means that no geometry is claimed.
MEANINGS: dict[str, str | None] = {
    "face": "plane",
    "hole": "cylinder",
    "window": "plane",        # opening with straight walls
    "countersink": "cone",
    "boss": "cylinder",
    "dome": "sphere",
    "blend": "torus",
    "outside": None,
    "unknown": None,
}

# Relative brightness: 0 = background, 1 = part. Between the limits a pixel
# is neither, and says so instead of being rounded to one of them.
_BACKGROUND_MAX = 0.35
_PART_RANGE = (0.65, 1.45)
_MIN_CONTRAST = 40.0      # grey levels between background and part
_MIN_REGION_PX = 30       # smaller specks are noise
# From one photo a dark round mark and a hole look the same, so an opening
# never gets past this, however well the circle fits.
_OPENING_CONFIDENCE_CAP = 0.8


@dataclass
class Region:
    """One labelled region of the photo.

    Attributes:
        region_id: Stable id; corrections refer to it.
        meaning: A key of :data:`MEANINGS`.
        confidence: 0 to 1, for the proposed meaning.
        reason: Why, in words.
        status: ``proposed`` by the program or ``confirmed`` by a person.
        source: Who set the meaning: ``auto`` or ``user``.
        alternatives: Other meanings the evidence allows.
        runs: The pixels, as rows of ``[y, x_start, x_end)``.
        outline: Corners of the closed boundary in pixels, first one not
            repeated.
        bulges: One per corner, for the side that starts there: 0 is straight,
            otherwise an arc (see :mod:`mra.photo.arcs`). Empty: all straight.
        circle: ``{"x", "y", "radius", "rms"}`` in pixels when one fits.
        round: A person said that the boundary is a circle.
        touches_frame: The region is cut off by the edge of the photo.
        proposed: The program's own meaning, kept after a correction.
    """

    region_id: int
    meaning: str
    confidence: float
    reason: str
    runs: list[list[int]]
    status: str = "proposed"
    source: str = "auto"
    alternatives: list[str] = field(default_factory=list)
    outline: list[list[float]] = field(default_factory=list)
    bulges: list[float] = field(default_factory=list)
    circle: dict[str, float] | None = None
    round: bool = False
    touches_frame: bool = False
    proposed: str = ""

    def __post_init__(self) -> None:
        self.proposed = self.proposed or self.meaning
        self.validate()

    def validate(self) -> None:
        for name in (self.meaning, self.proposed, *self.alternatives):
            if name not in MEANINGS:
                raise ValueError(f"unknown meaning {name!r}; use one of "
                                 f"{', '.join(MEANINGS)}")
        if self.status not in ("proposed", "confirmed"):
            raise ValueError(f"unknown status {self.status!r}")
        if self.source not in ("auto", "user"):
            raise ValueError(f"unknown source {self.source!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        self.bulges = self.bulges or [0.0] * len(self.outline)
        if len(self.bulges) != len(self.outline):
            raise ValueError("an outline needs one bulge per corner")
        if not all(np.isfinite(b) for b in self.bulges):
            raise ValueError("a bulge must be a number")

    @property
    def primitive(self) -> str | None:
        return MEANINGS[self.meaning]

    @property
    def area_px(self) -> int:
        return sum(end - start for _, start, end in self.runs)

    def polygon(self) -> np.ndarray:
        """The boundary with its arcs as short chords, in pixels."""
        return flatten(self.outline, self.bulges, 0.02)

    def mask(self, height: int, width: int) -> np.ndarray:
        out = np.zeros((height, width), dtype=bool)
        for y, start, end in self.runs:
            out[y, start:end] = True
        return out


@dataclass
class EvidenceMap:
    """All regions of one photo, plus what ties them to that photo.

    ``square`` is set when the photo was straightened with a printed square:
    then ``width``, ``height`` and all coordinates are those of the
    straightened picture, while ``image_sha256`` stays that of the photo.
    """

    width: int
    height: int
    image_name: str
    image_sha256: str
    regions: list[Region]
    mm_per_px: float | None = None
    schema_version: int = SCHEMA_VERSION
    square: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported photo map version {self.schema_version}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("the photo has no size")
        if self.mm_per_px is not None and not (
                np.isfinite(self.mm_per_px) and self.mm_per_px > 0):
            raise ValueError("mm_per_px must be positive")
        if self.square is not None:
            matrix = np.asarray(self.square["matrix"], dtype=float)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or list(self.square["size"]) != [self.width, self.height]
                    or self.mm_per_px is None):
                raise ValueError("the printed square of this map is damaged")
        ids = [r.region_id for r in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("region ids must be unique")
        for r in self.regions:
            for y, start, end in r.runs:
                if not (0 <= y < self.height
                        and 0 <= start < end <= self.width):
                    raise ValueError(
                        f"region {r.region_id} lies outside the photo")

    def to_photo(self, points: Any) -> np.ndarray:
        """Coordinates of this map as coordinates of the photo itself."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if self.square is None:
            return points
        return to_photo(self.square, points)

    # --------------------------------------------------------- corrections

    def region(self, region_id: int) -> Region:
        for r in self.regions:
            if r.region_id == region_id:
                return r
        raise KeyError(f"there is no region {region_id}")

    def confirm(self, region_id: int) -> Region:
        """A person agrees with the proposed meaning."""
        r = self.region(region_id)
        if r.meaning == "unknown":
            raise ValueError(
                f"region {region_id} is unknown; give it a meaning instead")
        r.status = "confirmed"
        return r

    def relabel(self, region_id: int, meaning: str) -> Region:
        """A person says what it is; ``unknown`` is a valid answer."""
        if meaning not in MEANINGS:
            raise ValueError(f"unknown meaning {meaning!r}; use one of "
                             f"{', '.join(MEANINGS)}")
        r = self.region(region_id)
        if meaning in ("hole", "countersink", "boss", "dome") and not r.circle:
            raise ValueError(
                f"region {region_id} has no circle, so it cannot be a "
                f"{meaning}; use window, face or unknown")
        r.meaning = meaning
        r.status = "confirmed"
        r.source = "user"
        return r

    def make_round(self, region_id: int) -> Region:
        """A person says that the face or opening is round.

        The program sees only how far the edge strays from a circle, which a
        glint or a slight tilt does as well as a flat or a notch.
        """
        r = self.region(region_id)
        if r.meaning not in ("face", "hole", "window"):
            raise ValueError(f"region {region_id} is {r.meaning}: only a face "
                             "or an opening can be round")
        if r.touches_frame:
            raise ValueError(f"region {region_id} is cut off by the edge of "
                             "the photo")
        sides = walk(r.outline, r.bulges) if r.outline else []
        circle = round_fit(np.vstack(sides)) if sides else None
        if circle is None:
            raise ValueError(f"region {region_id} is too far from a circle")
        r.reason = (f"called round by the user; the edge is up to "
                    f"{circle.pop('worst'):.1f} px off the circle")
        r.circle = circle
        r.outline, r.bulges = circle_path(circle)
        r.round = True
        r.meaning = "face" if r.meaning == "face" else "hole"
        r.status, r.source = "confirmed", "user"
        return r

    # -------------------------------------------------------- interchange

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": "photo_primitive_map",
            "image": {"name": self.image_name, "sha256": self.image_sha256,
                      "width": self.width, "height": self.height},
            "mm_per_px": self.mm_per_px,
            "square": self.square,
            "regions": [
                {**asdict(r), "primitive": r.primitive} for r in self.regions
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvidenceMap":
        if data.get("kind") != "photo_primitive_map":
            raise ValueError("this is not a photo primitive map")
        regions = []
        for raw in data["regions"]:
            # The primitive follows from the meaning and is never read back.
            raw = {k: v for k, v in raw.items() if k != "primitive"}
            regions.append(Region(**raw))
        image = data["image"]
        return cls(width=int(image["width"]), height=int(image["height"]),
                   image_name=str(image["name"]),
                   image_sha256=str(image["sha256"]), regions=regions,
                   mm_per_px=data.get("mm_per_px"),
                   square=data.get("square"),
                   schema_version=int(data["schema_version"]))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "EvidenceMap":
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8")))


def image_digest(grey: np.ndarray) -> str:
    """Identity of the pixels, so a map is not used with another photo."""
    return hashlib.sha256(
        str(grey.shape).encode() + np.ascontiguousarray(grey).tobytes()
    ).hexdigest()


def build_map(
    grey: np.ndarray,
    *,
    name: str = "photo",
    mm_per_px: float | None = None,
    square_mm: float | None = None,
    square_at: tuple[float, float] | None = None,
) -> EvidenceMap:
    """Propose a meaning for every region of a greyscale photo.

    Args:
        grey: (h, w) uint8 image.
        name: Shown to the user; not a path.
        mm_per_px: Scale in the plane of the part, when it is known.
        square_mm: Side of a printed square beside the part, which gives the
            scale and takes out the tilt (:mod:`mra.photo.square`).
        square_at: A point in that square, when it is not the only one.

    Raises:
        ValueError: No part can be told from the background, or the square is
            not found.
    """
    grey = np.asarray(grey)
    if grey.ndim != 2 or grey.dtype != np.uint8 or min(grey.shape) < 16:
        raise ValueError("expected a greyscale uint8 photo of at least 16 px")
    digest = image_digest(grey)
    square, unseen = None, None
    if square_mm is not None:
        if mm_per_px is not None:
            raise ValueError("give the scale or the printed square, not both")
        flat = flatten_photo(grey, square_mm, square_at)
        grey, mm_per_px, square = flat.grey, flat.mm_per_px, flat.square
        # Beyond the photo the part may go on, as it may beyond the frame.
        unseen = ndimage.binary_dilation(~flat.seen, iterations=2)
    elif square_at is not None:
        raise ValueError("the size of the printed square is missing")

    def cut_off(mask: np.ndarray) -> bool:
        return _touches_frame(mask) or (
            unseen is not None and bool((mask & unseen).any()))

    height, width = grey.shape
    level = ndimage.median_filter(grey.astype(np.float32), size=3)

    border = np.concatenate([level[0], level[-1], level[:, 0], level[:, -1]])
    background = float(np.median(border))
    off = np.abs(level - background)
    if (off > _MIN_CONTRAST).sum() < _MIN_REGION_PX:
        raise ValueError("no part found: too little contrast to the background")
    part = float(np.median(level[off > max(_MIN_CONTRAST, off.max() / 2)]))
    if abs(part - background) < _MIN_CONTRAST:
        raise ValueError("no part found: too little contrast to the background")
    t = (level - background) / (part - background)

    # 0 background-like, 1 part-like, 2 neither.
    kind = np.full(t.shape, 2, dtype=np.uint8)
    kind[t < _BACKGROUND_MAX] = 0
    kind[(t > _PART_RANGE[0]) & (t < _PART_RANGE[1])] = 1
    kind = _absorb_edges(kind, t)

    regions: list[Region] = []

    def add(mask: np.ndarray, meaning: str, confidence: float, reason: str,
            alternatives: list[str], **extra: Any) -> None:
        regions.append(Region(
            region_id=len(regions) + 1, meaning=meaning,
            confidence=round(confidence, 3), reason=reason,
            alternatives=alternatives, runs=_runs(mask),
            touches_frame=cut_off(mask), **extra))

    # The part: everything part-like that hangs together, largest first.
    labels, count = ndimage.label(kind == 1, structure=np.ones((3, 3)))
    sizes = ndimage.sum_labels(kind == 1, labels, np.arange(1, count + 1))
    order = [int(i) + 1 for i in np.argsort(-sizes)
             if sizes[i] >= _MIN_REGION_PX]
    if not order:
        raise ValueError("no part found: nothing has an even brightness")
    for rank, index in enumerate(order):
        mask = labels == index
        cut = cut_off(mask)
        body = ndimage.binary_fill_holes(mask)
        shape, bulges = trace(body, _within(t, body))
        if rank == 0:
            add(mask, "face", 0.4 if cut else 0.9,
                "largest evenly lit region"
                + ("; cut off by the edge of the photo" if cut else ""),
                ["unknown"], outline=shape, bulges=bulges)
        else:
            add(mask, "unknown", 0.0,
                "lit like the part but not connected to it", ["face"],
                outline=shape, bulges=bulges)
    face = ndimage.binary_fill_holes(labels == order[0])

    # Background-like: outside, or enclosed by the part.
    for mask in _components(kind == 0, np.array(
            [[0, 1, 0], [1, 1, 1], [0, 1, 0]])):
        if _touches_frame(mask):
            add(mask, "outside", 0.95, "background up to the edge of the photo",
                [])
            continue
        if not (mask & face).any():
            continue
        points = crossings(t, mask)
        circle = circle_fit(points)
        if circle is not None:
            shape, bulges = circle_path(circle)
            fit = 1.0 - min(1.0, circle["rms"] / 1.0)
            add(mask, "hole", _OPENING_CONFIDENCE_CAP * fit,
                f"round, {circle['rms']:.2f} px off a circle, as dark as the "
                "background; a dark mark would look the same",
                ["countersink", "face", "unknown"], outline=shape,
                bulges=bulges, circle=circle)
        else:
            shape, bulges = trace(mask, points)
            near = round_fit(points)
            add(mask, "window", 0.6,
                "not round, as dark as the background; a dark mark or a "
                "shadow would look the same"
                + (f". Up to {near['worst']:.1f} px off a circle: if it is "
                   "round in reality, use 'round'" if near else ""),
                ["face", "unknown"] + (["hole"] if near else []),
                outline=shape, bulges=bulges)

    # Neither: shadow, glare, a slope, or something in front.
    for mask in _components(kind == 2, np.ones((3, 3))):
        points = crossings(np.where(mask, 0.0, 1.0), mask)
        add(mask, "unknown", 0.0,
            "neither as bright as the part nor as the background: shadow, "
            "glare, a slope or something in front",
            ["face", "countersink", "blend", "outside"],
            outline=outline(mask), circle=circle_fit(points))

    return EvidenceMap(width=width, height=height, image_name=name,
                       image_sha256=digest, regions=regions,
                       mm_per_px=mm_per_px, square=square)


def _components(where: np.ndarray, structure: np.ndarray):
    """Masks of the connected areas that are more than a speck."""
    labels, count = ndimage.label(where, structure=structure)
    sizes = ndimage.sum_labels(where, labels, np.arange(1, count + 1))
    for index in np.nonzero(sizes >= _MIN_REGION_PX)[0]:
        yield labels == index + 1


def _absorb_edges(kind: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Blurred borders are thin and mixed; real unknown areas are wide."""
    mixed = kind == 2
    core = ndimage.binary_opening(mixed, structure=np.ones((5, 5)))
    wide = ndimage.binary_dilation(core, iterations=2) & mixed
    thin = mixed & ~wide
    out = kind.copy()
    out[thin] = (t[thin] > 0.5).astype(np.uint8)
    return out


def _within(t: np.ndarray, body: np.ndarray) -> np.ndarray:
    return crossings(t, ~body, only_near=body)


def _touches_frame(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any()
                or mask[:, 0].any() or mask[:, -1].any())


def _runs(mask: np.ndarray) -> list[list[int]]:
    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    step = np.diff(padded, axis=1)
    ys, starts = np.nonzero(step == 1)
    _, ends = np.nonzero(step == -1)
    return [[int(y), int(a), int(b)] for y, a, b in zip(ys, starts, ends)]

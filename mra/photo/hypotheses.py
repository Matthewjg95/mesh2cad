"""Confirmed regions become design intent; everything else stays a question.

Produces the same :class:`~mra.intent.IntentResult` as the mesh route. Each
feature carries ``provenance``, the attribute that the versioned intent
contract (issue #3) reads.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from mra.core import Confidence, Feature, FeatureType, Question
from mra.intent import IntentResult
from mra.photo.arcs import Path, circle_path, flatten, round_fit, trace, walk
from mra.photo.contours import crossings
from mra.photo.evidence import EvidenceMap, Region

# Meanings that one square-on photo can turn into a feature. A countersink,
# boss, dome or blend needs a depth that such a photo does not show.
_OPENINGS = {"hole": FeatureType.HOLE,
             "window": FeatureType.CONNECTOR_CUTOUT}
_CHORD_PX = 0.02          # arcs as chords, for users of plain polygons


def map_to_intent(evidence: EvidenceMap) -> IntentResult:
    """Build intent from confirmed regions only.

    Lengths are millimetres. The origin is the lower left corner of the
    box around the face, X to the right, Y up, Z towards the camera.
    Depths are never invented: ``height`` and ``depth`` are None, and a
    question asks for them. Answer those before the result goes on to
    reconstruction.

    ``path`` of the base and of a window holds corners and bulges, the exact
    shape with its arcs (:mod:`mra.photo.arcs`). ``profile`` and ``outline``
    are the same with arcs as short chords, for users that know only polygons.
    ``uncertain_sides`` of the base lists the sides of ``path`` that run along
    an unknown region (side i goes from corner i to i + 1).

    Raises:
        ValueError: The scale is unknown or no face is confirmed.
    """
    if evidence.mm_per_px is None:
        raise ValueError("the scale is unknown: set mm_per_px first")
    faces = [r for r in evidence.regions
             if r.meaning == "face" and r.status == "confirmed" and r.outline]
    base = max(faces, key=lambda r: r.area_px, default=None)
    if base is None:
        raise ValueError("confirm the face of the part first")
    if base.touches_frame:
        raise ValueError(
            "the face is cut off by the edge of the photo, so its outline is "
            "not known; take the photo again with the whole part in it")

    scale = evidence.mm_per_px
    shape = _face_outline(evidence, base)
    edge = flatten(*shape, _CHORD_PX)
    if len(edge) < 3:
        raise ValueError("the face has no usable outline")
    unsure = _uncertain_sides(evidence, shape)
    left, bottom = edge[:, 0].min(), edge[:, 1].max()

    def to_mm(points: Any) -> np.ndarray:
        p = np.atleast_2d(np.asarray(points, dtype=float))
        return np.column_stack([(p[:, 0] - left) * scale,
                                (bottom - p[:, 1]) * scale])

    def path(corners: Any, bulges: Any) -> dict[str, np.ndarray]:
        # Y turns round, and with it the side to which an arc bends.
        return {"corners": to_mm(corners),
                "bulges": 0.0 - np.asarray(bulges, dtype=float)}

    up = np.array([0.0, 0.0, 1.0])
    result = IntentResult(extrude_direction=up)

    def feature(kind: FeatureType, r: Region, params: dict[str, Any]) -> None:
        f = Feature(
            feature_id=len(result.features), feature_type=kind, params=params,
            confidence=Confidence(
                1.0 if r.source == "user" else r.confidence,
                "named by the user" if r.source == "user"
                else f"confirmed by the user; {r.reason}"),
            user_resolved=True)
        f.provenance = [{
            "kind": "photo_region",
            "image": evidence.image_name,
            "image_sha256": evidence.image_sha256,
            "region_id": r.region_id,
            "proposed": r.proposed,
            "meaning": r.meaning,
            "set_by": r.source,
            "scale_from": ("given by the user" if evidence.square is None else
                           f"printed square of "
                           f"{evidence.square['side_mm']:g} mm"),
        }]
        f.alternatives = [{"meaning": a} for a in r.alternatives
                          if a != r.meaning]
        result.features.append(f)

    def ask(text: str, options: list[str],
            feature_ids: list[int] | None = None) -> None:
        result.questions.append(Question(
            len(result.questions), text, options,
            feature_ids=feature_ids or []))

    feature(FeatureType.EXTRUSION, base, {
        "direction": up, "height": None, "profile": to_mm(edge),
        "path": path(*shape), "uncertain_sides": unsure})
    ask("How thick is the part? A photo from the front does not show it.",
        ["Measure it"], [0])
    if unsure:
        ask(f"{len(unsure)} sides of the outline run along an unknown region, "
            "so the real edge may be elsewhere. What is there?",
            ["Relabel the region", "Take the photo again"], [0])

    for r in evidence.regions:
        if r is base or r.meaning == "outside":
            continue
        where = f"Region {r.region_id}"
        if r.meaning == "unknown":
            ask(f"{where} is unknown ({r.reason}). What is it?",
                ["Leave it out", "Look at the part"])
        elif r.status != "confirmed":
            ask(f"{where} looks like a {r.meaning} but is not confirmed "
                f"({r.reason}). Is it?", ["Confirm", "Relabel"])
        elif r.meaning == "face":
            continue  # a mark or a patch on the face: no geometry of its own
        elif r.meaning in _OPENINGS:
            params: dict[str, Any] = {"depth": None, "through": None}
            if r.meaning == "hole":
                if not r.circle:
                    raise ValueError(f"region {r.region_id} has no circle")
                c = to_mm([r.circle["x"], r.circle["y"]])[0]
                params |= {"center": np.array([c[0], c[1], 0.0]), "axis": up,
                           "diameter": 2 * r.circle["radius"] * scale}
            else:
                loop = to_mm(flatten(r.outline, r.bulges, _CHORD_PX))
                size = np.ptp(loop, axis=0)
                params |= {
                    "outline": np.column_stack([loop, np.zeros(len(loop))]),
                    "path": path(r.outline, r.bulges),
                    "normal": up, "width": float(size[0]),
                    "height": float(size[1])}
            feature(_OPENINGS[r.meaning], r, params)
            ask(f"Does the {r.meaning} in region {r.region_id} go through?",
                ["Yes", "No, measure its depth"],
                [result.features[-1].feature_id])
        else:
            ask(f"{where} is a {r.meaning}. A photo from the front does not "
                "show its height or depth. What are they?", ["Measure it"])
    return result


def _face_outline(evidence: EvidenceMap, base: Region) -> Path:
    """The outline of the face, joined with areas a person added to it."""
    size = (evidence.height, evidence.width)
    body = ndimage.binary_fill_holes(base.mask(*size))
    added = np.zeros(size, dtype=bool)
    for r in evidence.regions:
        if r is not base and r.meaning == "face" and r.status == "confirmed":
            mask = r.mask(*size)
            if (mask & ~body).any():
                added |= mask
    if not added.any():
        return np.asarray(base.outline), np.asarray(base.bulges)
    joined = ndimage.binary_closing(np.pad(body | added, 4),
                                    structure=np.ones((3, 3)),
                                    iterations=2)[4:-4, 4:-4]
    labels, _ = ndimage.label(joined, structure=np.ones((3, 3)))
    y, start, _ = base.runs[0]
    joined = ndimage.binary_fill_holes(labels == labels[y, start])
    # The photo is not at hand here. Away from the added area the sides that
    # were measured in it still hold; beside it the pixel border has to do,
    # which is good to about half a pixel.
    near = ndimage.binary_dilation(added, iterations=4)
    rough = crossings(joined.astype(float), joined)
    measured = np.vstack(walk(base.outline, base.bulges))
    points = np.vstack([rough[_at(near, rough)],
                        measured[~_at(near, measured)]])
    if base.round:
        circle = round_fit(points)
        if circle is None:
            raise ValueError("with the areas added to it the face is not "
                             "round any more")
        corners, bulges = circle_path(circle)
    else:
        corners, bulges = trace(joined, points)
    return np.asarray(corners), np.asarray(bulges)


def _at(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    x = np.clip(points[:, 0].astype(int), 0, mask.shape[1] - 1)
    y = np.clip(points[:, 1].astype(int), 0, mask.shape[0] - 1)
    return mask[y, x]


def _uncertain_sides(evidence: EvidenceMap, path: Path) -> list[int]:
    size = (evidence.height, evidence.width)
    unknown = np.zeros(size, dtype=bool)
    for r in evidence.regions:
        if r.meaning == "unknown":
            unknown |= r.mask(*size)
    if not unknown.any():
        return []
    near = ndimage.binary_dilation(unknown, iterations=3)
    return [i for i, side in enumerate(walk(*path))
            if _at(near, side).any()]

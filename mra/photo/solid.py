"""A corrected photo map plus measured depths becomes an analytic solid.

The photo gives the shape seen from the front; a person gives every length
along the line of sight. Nothing is guessed in between: as long as a region
is undecided, or an opening has no depth, there is no solid.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec
from OCP.TopoDS import TopoDS_Shape, TopoDS_Wire
from shapely.geometry import Point, Polygon

from mra.core import Feature, FeatureType
from mra.intent import IntentResult
from mra.photo.arcs import arc_middle, flatten, path_circle
from mra.photo.evidence import EvidenceMap
from mra.photo.hypotheses import _face_outline, map_to_intent
from mra.reconstruction.builder import _boolean
from mra.validation.checks import ValidationReport, validate_shape

# The solid against the same shape worked out in the plane. Both are exact
# up to the chords of the comparison circles, so more than this is a fault.
_VOLUME_TOLERANCE = 1e-3
_CIRCLE_SEGMENTS = 64     # per quarter; 0.01 % of a circle's area


@dataclass
class PhotoSolid:
    """The solid, the intent with its depths filled in, and the checks."""

    shape: TopoDS_Shape
    intent: IntentResult
    report: ValidationReport


def build_photo_solid(
    evidence: EvidenceMap,
    thickness: float,
    *,
    through: Iterable[int] = (),
    depths: Mapping[int, float] | None = None,
    leave_out: Iterable[int] = (),
) -> PhotoSolid:
    """Extrude the confirmed face and cut the confirmed openings.

    The seen face lies at Z = ``thickness``, the back at Z = 0; X and Y are
    those of :func:`map_to_intent`.

    Args:
        evidence: The corrected map.
        thickness: Measured on the part, in millimetres.
        through: Region ids of the openings that go through.
        depths: Region id -> measured depth (mm) of a blind opening.
        leave_out: Region ids that shall give no geometry, although they are
            undecided or have a depth that this step cannot model.

    Raises:
        ValueError: Something is undecided or impossible; the message names
            every region concerned.
        RuntimeError: The kernel did not give the expected solid.
    """
    through, leave_out = set(through), set(leave_out)
    depths = dict(depths or {})
    if not (np.isfinite(thickness) and thickness > 0):
        raise ValueError("the thickness must be a positive number of mm")
    result = map_to_intent(evidence)
    base, *openings = result.features
    by_region = {f.provenance[0]["region_id"]: f for f in openings}
    face_id = base.provenance[0]["region_id"]

    known = {r.region_id for r in evidence.regions}
    problems = [f"there is no region {i}" for i in
                sorted((through | set(depths) | leave_out) - known)]
    for i in sorted((through | set(depths)) & known - set(by_region)):
        problems.append(f"region {i} is not a confirmed opening")
    for i in sorted((through & set(depths)) | (
            leave_out & (through | set(depths)))):
        problems.append(f"region {i} got more than one answer")
    if face_id in leave_out:
        problems.append("the face itself cannot be left out")
    for i, depth in sorted(depths.items()):
        if not (np.isfinite(depth) and 0 < depth < thickness):
            problems.append(f"the depth of region {i} must be between 0 and "
                            "the thickness; use 'through' for a full one")
    for r in evidence.regions:
        i = r.region_id
        if i in leave_out or r.meaning == "outside":
            continue
        if r.meaning == "unknown" or (r.status != "confirmed"):
            problems.append(f"region {i} ({r.meaning}) is not decided: "
                            "confirm it, relabel it or leave it out")
        elif i in by_region:
            if i not in through and i not in depths:
                problems.append(f"the {r.meaning} in region {i} needs an "
                                "answer: through, or its depth")
        elif r.meaning != "face":
            problems.append(f"region {i} is a {r.meaning}, which this step "
                            "cannot model yet: leave it out")
    # Leaving a region out says nothing about the edge that it covers.
    if base.params["uncertain_sides"]:
        problems.append("part of the outline runs along an unknown region: "
                        "relabel that region as face or outside, or take the "
                        "photo again")
    flat = _polygon(base.params["path"], "the outline of the face")
    problems += _misplaced(evidence, flat, face_id, by_region, leave_out)
    if problems:
        raise ValueError("; ".join(problems))

    base.params["height"] = thickness
    shape = _prism(base.params["path"], 0.0, thickness)
    # What must be left, worked out without the kernel: openings may overlap,
    # so material is counted per layer between two depths.
    cuts: list[tuple[float, Polygon]] = []
    kept = [base]
    for i, f in by_region.items():
        if i in leave_out:
            continue
        depth = thickness if i in through else float(depths[i])
        f.params |= {"depth": depth, "through": i in through}
        cuts.append((depth, _opening_polygon(f, i)))
        # The cutter sticks out of the faces that it opens.
        low = -thickness if i in through else thickness - depth
        _place(f, thickness)
        shape = _boolean(shape, _cutter(f, low, 2 * thickness), cut=True)
        kept.append(f)
    result.features = kept
    result.questions = []     # all of them are answered at this point
    result.wall_thickness = thickness

    report = validate_shape(shape)
    if not report.ready_for_export:
        raise RuntimeError("the solid is not sound: "
                           + "; ".join(report.problems or ["invalid"]))
    expected = _expected_volume(flat, cuts, thickness)
    if abs(report.volume - expected) > _VOLUME_TOLERANCE * expected:
        raise RuntimeError(f"the solid has {report.volume:.1f} mm3 instead of "
                           f"{expected:.1f} mm3")
    return PhotoSolid(shape, result, report)


def _misplaced(evidence: EvidenceMap, flat: Polygon, face_id: int,
               openings: Mapping[int, Feature],
               leave_out: set[int]) -> list[str]:
    """Confirmed regions that the solid would otherwise drop silently."""
    found = []
    # The outline may have moved by a pixel or so beside an added area.
    reach = flat.buffer(2 * evidence.mm_per_px)
    for i, f in openings.items():
        if i not in leave_out and not reach.covers(_opening_polygon(f, i)):
            found.append(f"the opening in region {i} is not fully on the "
                         "face: relabel it as outside, or leave it out")
    base = evidence.region(face_id)
    joined = _face_outline(evidence, base)
    body = Polygon(flatten(*joined, 0.02)).buffer(2)
    # A glint on a round rim may lie partly outside the circle. How far the
    # whole edge may stray was checked when the circle was fitted.
    belongs = body.intersects if base.round else body.covers
    for r in evidence.regions:
        if (r.meaning == "face" and r.region_id != face_id
                and r.status == "confirmed" and r.region_id not in leave_out
                and r.outline
                and not belongs(Polygon(r.polygon()).buffer(0))):
            found.append(f"region {r.region_id} is a face that does not touch "
                         "the part: only one part per photo")
    return found


def _polygon(path: Mapping[str, np.ndarray], what: str) -> Polygon:
    size = float(np.ptp(path["corners"], axis=0).max())
    polygon = Polygon(flatten(path["corners"], path["bulges"], 1e-5 * size))
    if not polygon.is_valid or polygon.area <= 0:
        raise ValueError(f"{what} crosses itself; take the photo again")
    return polygon


def _opening_polygon(f: Feature, region_id: int) -> Polygon:
    if f.feature_type == FeatureType.HOLE:
        return Point(f.params["center"][:2]).buffer(
            f.params["diameter"] / 2, quad_segs=_CIRCLE_SEGMENTS)
    return _polygon(f.params["path"], f"the outline of region {region_id}")


def _expected_volume(flat: Polygon, cuts: list[tuple[float, Polygon]],
                     thickness: float) -> float:
    volume, top = 0.0, 0.0
    for bottom in sorted({d for d, _ in cuts} | {thickness}):
        layer = flat
        for depth, opening in cuts:
            if depth >= bottom:
                layer = layer.difference(opening)
        volume += layer.area * (bottom - top)
        top = bottom
    return volume


def _place(f: Feature, z: float) -> None:
    """The opening starts on the seen face."""
    key = "center" if f.feature_type == FeatureType.HOLE else "outline"
    f.params[key] = np.array(f.params[key], dtype=float)
    f.params[key][..., 2] = z


def _cutter(f: Feature, low: float, high: float) -> TopoDS_Shape:
    if f.feature_type == FeatureType.HOLE:
        x, y, _ = (float(v) for v in f.params["center"])
        return BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(x, y, low), gp_Dir(0, 0, 1)),
            f.params["diameter"] / 2, high - low).Shape()
    return _prism(f.params["path"], low, high)


def _wire(path: Mapping[str, np.ndarray], z: float) -> TopoDS_Wire:
    # Straight sides stay straight: the mesh route's wire builder may turn a
    # regular polygon into a circle, which nobody confirmed here.
    corners, bulges = path["corners"], path["bulges"]

    def at(p: np.ndarray) -> gp_Pnt:
        return gp_Pnt(float(p[0]), float(p[1]), z)

    if not np.any(bulges):
        polygon = BRepBuilderAPI_MakePolygon()
        for p in corners:
            polygon.Add(at(p))
        polygon.Close()
        return polygon.Wire()
    wire = BRepBuilderAPI_MakeWire()
    circle = path_circle(corners, bulges)
    if circle is not None:
        axis = gp_Ax2(at(circle[0]), gp_Dir(0, 0, 1))
        wire.Add(BRepBuilderAPI_MakeEdge(gp_Circ(axis, circle[1])).Edge())
        return wire.Wire()
    for a, b, bulge in zip(corners, np.roll(corners, -1, axis=0), bulges):
        if bulge:
            arc = GC_MakeArcOfCircle(at(a), at(arc_middle(a, b, bulge)), at(b))
            wire.Add(BRepBuilderAPI_MakeEdge(arc.Value()).Edge())
        else:
            wire.Add(BRepBuilderAPI_MakeEdge(at(a), at(b)).Edge())
    if not wire.IsDone():
        raise RuntimeError("the sides of an outline do not join")
    return wire.Wire()


def _prism(path: Mapping[str, np.ndarray], low: float,
           high: float) -> TopoDS_Shape:
    face = BRepBuilderAPI_MakeFace(_wire(path, low), True)
    if not face.IsDone():
        raise RuntimeError("an outline gives no flat face")
    return BRepPrimAPI_MakePrism(face.Face(), gp_Vec(0, 0, high - low)).Shape()

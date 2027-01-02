"""What the check needs from a B-Rep solid: triangles, holes, inside edges."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane
from OCP.GeomLProp import GeomLProp_SLProps
from OCP.gp import gp_Pnt, gp_Vec
from OCP.ShapeAnalysis import ShapeAnalysis_Surface
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
)

_SMOOTH = 5.0       # degrees between normals: less is a smooth transition
_DEFLECTION = 0.03  # mm between a curved face and its triangles


@dataclass
class Hole:
    """A full round hole: all cylinder faces on one axis with one radius."""

    faces: list[int]
    origin: np.ndarray
    axis: np.ndarray
    radius: float
    start: float
    end: float
    # (place along the axis, normal) of the flat faces at its rims
    rims: list[tuple[float, np.ndarray]] = field(default_factory=list)

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class InsideEdge:
    """An edge where two faces meet at an inside corner, without a radius."""

    faces: tuple[int, int]
    points: np.ndarray    # (n, 3) along the edge
    along: np.ndarray     # (n, 3) direction of the edge
    into: np.ndarray      # (n, 2, 3) from the edge into each face
    ends: np.ndarray      # (33, 3) the whole edge as a chain of points
    length: float
    air_angle: float      # degrees of free space between the faces


@dataclass
class Part:
    triangles: np.ndarray        # (n, 3, 3)
    normals: np.ndarray          # (n, 3) outward
    areas: np.ndarray
    face_of: np.ndarray          # face number of each triangle
    face_count: int
    directions: list[np.ndarray]  # flat normals and cylinder axes, by area
    holes: list[Hole]
    inside_edges: list[InsideEdge]
    # face -> (axis, radius) of every hollow cylinder face, hole or corner
    hollows: dict[int, tuple[np.ndarray, float]]


def read_part(shape: TopoDS_Shape) -> Part:
    """Triangulate ``shape`` and collect its holes and inside edges."""
    BRepMesh_IncrementalMesh(shape, _DEFLECTION, False, 0.2, False)
    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, faces)
    tris, owner = [], []
    for i in range(1, faces.Extent() + 1):
        t = _triangles(TopoDS.Face_s(faces.FindKey(i)))
        tris.append(t)
        owner.append(np.full(len(t), i - 1))
    triangles = np.concatenate(tris)
    cross = np.cross(triangles[:, 1] - triangles[:, 0],
                     triangles[:, 2] - triangles[:, 0])
    size = np.linalg.norm(cross, axis=1)
    good = size > 1e-12
    triangles, face_of = triangles[good], np.concatenate(owner)[good]
    normals, areas = cross[good] / size[good, None], size[good] / 2

    edges = TopTools_IndexedDataMapOfShapeListOfShape()
    hollows: dict[int, tuple[np.ndarray, float]] = {}
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, edges)
    return Part(
        triangles, normals, areas, face_of, faces.Extent(),
        _directions(faces, np.bincount(face_of, areas, faces.Extent())),
        _holes(faces, edges, hollows), _inside_edges(faces, edges), hollows,
    )


def _triangles(face) -> np.ndarray:
    place = TopLoc_Location()
    mesh = BRep_Tool.Triangulation_s(face, place)
    if mesh is None:
        raise ValueError("a face could not be divided into triangles")
    move = place.Transformation()
    pts = np.array([
        (p.X(), p.Y(), p.Z())
        for p in (mesh.Node(i).Transformed(move)
                  for i in range(1, mesh.NbNodes() + 1))
    ])
    idx = np.array([mesh.Triangle(i).Get()
                    for i in range(1, mesh.NbTriangles() + 1)]) - 1
    if face.Orientation() == TopAbs_REVERSED:
        idx = idx[:, ::-1]
    return pts[idx]


def _vec(v) -> np.ndarray:
    return np.array([v.X(), v.Y(), v.Z()])


def _directions(faces, areas) -> list[np.ndarray]:
    found: list[list] = []      # [direction, area]
    for i in range(1, faces.Extent() + 1):
        s = BRepAdaptor_Surface(TopoDS.Face_s(faces.FindKey(i)))
        kind = s.GetType()
        if kind == GeomAbs_Plane:
            d = _vec(s.Plane().Axis().Direction())
        elif kind == GeomAbs_Cylinder:
            d = _vec(s.Cylinder().Axis().Direction())
        elif kind == GeomAbs_Cone:
            d = _vec(s.Cone().Axis().Direction())
        else:
            continue
        for entry in found:
            if abs(entry[0] @ d) > np.cos(np.radians(0.5)):
                entry[1] += areas[i - 1]
                break
        else:
            found.append([d, areas[i - 1]])
    found.sort(key=lambda e: -e[1])
    return [e[0] for e in found]


def _holes(faces, edges, hollows) -> list[Hole]:
    groups: list[dict] = []
    for i in range(1, faces.Extent() + 1):
        face = TopoDS.Face_s(faces.FindKey(i))
        s = BRepAdaptor_Surface(face)
        if s.GetType() != GeomAbs_Cylinder:
            continue
        cyl = s.Cylinder()
        o, a = _vec(cyl.Axis().Location()), _vec(cyl.Axis().Direction())
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        at, normal = _point_normal(s, (u0 + u1) / 2, (v0 + v1) / 2)
        if face.Orientation() == TopAbs_REVERSED:
            normal = -normal
        radial = at - o - ((at - o) @ a) * a
        if normal @ radial > 0:
            continue                       # a round boss, not a hole
        hollows[i - 1] = (a, cyl.Radius())
        rim = [_vec(s.Value(u, (v0 + v1) / 2)) - o
               for u in np.linspace(u0, u1, 73)]
        span = (v0, v1)
        for g in groups:
            shift = o - g["o"]
            if (abs(g["r"] - cyl.Radius()) < 1e-3
                    and abs(g["a"] @ a) > 1 - 1e-7
                    and np.linalg.norm(shift - (shift @ g["a"]) * g["a"])
                    < 1e-3):
                ends = [(shift + v * a) @ g["a"] for v in span]
                break
        else:
            g = {"o": o, "a": a, "r": cyl.Radius(), "faces": [],
                 "spans": [], "bins": set()}
            groups.append(g)
            ends = list(span)
        g["faces"].append(i - 1)
        g["spans"].append((min(ends), max(ends)))
        x = np.cross(g["a"], np.eye(3)[np.argmin(np.abs(g["a"]))])
        x /= np.linalg.norm(x)
        y = np.cross(g["a"], x)
        g["bins"] |= {int(np.degrees(np.arctan2(p @ y, p @ x)) // 15) % 24
                      for p in rim}
    holes = [
        Hole(g["faces"], g["o"], g["a"], g["r"],
             min(s[0] for s in g["spans"]), max(s[1] for s in g["spans"]))
        for g in groups if len(g["bins"]) == 24
    ]
    by_face = {f: h for h in holes for f in h.faces}
    for k in range(1, edges.Extent() + 1):
        near = [faces.FindIndex(f) - 1 for f in edges.FindFromIndex(k)]
        for f, other in (near, near[::-1]) if len(near) == 2 else ():
            if f not in by_face:
                continue
            other_face = TopoDS.Face_s(faces.FindKey(other + 1))
            s = BRepAdaptor_Surface(other_face)
            if s.GetType() != GeomAbs_Plane:
                continue
            n = _vec(s.Plane().Axis().Direction())
            if not s.Plane().Direct():
                n = -n
            if other_face.Orientation() == TopAbs_REVERSED:
                n = -n
            h = by_face[f]
            if abs(n @ h.axis) > 0.05:
                p = _vec(s.Plane().Location())
                h.rims.append(
                    (float((p - h.origin) @ n / (h.axis @ n)), n))
    return holes


def _point_normal(surface, u: float, v: float):
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    surface.D1(u, v, p, du, dv)
    n = np.cross(_vec(du), _vec(dv))
    size = np.linalg.norm(n)
    return _vec(p), n / size if size > 1e-12 else n


def _normal_at(face, point: gp_Pnt) -> np.ndarray | None:
    surface = BRep_Tool.Surface_s(face)
    uv = ShapeAnalysis_Surface(surface).ValueOfUV(point, 1e-4)
    props = GeomLProp_SLProps(surface, uv.X(), uv.Y(), 1, 1e-6)
    if not props.IsNormalDefined():
        return None
    n = _vec(props.Normal())
    return -n if face.Orientation() == TopAbs_REVERSED else n


def _oriented(face, edge) -> bool | None:
    """Does ``edge`` run backwards in ``face``? None: on both sides."""
    found = set()
    walk = TopExp_Explorer(face, TopAbs_EDGE)
    while walk.More():
        if walk.Current().IsSame(edge):
            found.add(walk.Current().Orientation() == TopAbs_REVERSED)
        walk.Next()
    return found.pop() if len(found) == 1 else None


def _inside_edges(faces, edges) -> list[InsideEdge]:
    out = []
    for k in range(1, edges.Extent() + 1):
        edge = TopoDS.Edge_s(edges.FindKey(k))
        near = list(edges.FindFromIndex(k))
        if BRep_Tool.Degenerated_s(edge) or len(near) != 2 \
                or near[0].IsSame(near[1]):
            continue
        pair = [TopoDS.Face_s(f) for f in near]
        curve = BRepAdaptor_Curve(edge)
        first, last = curve.FirstParameter(), curve.LastParameter()
        points, along, into, angles = [], [], [], []
        where = first + (last - first) * np.linspace(0.1, 0.9, 7)
        for t in where:
            p, v = gp_Pnt(), gp_Vec()
            curve.D1(float(t), p, v)
            tangent = _vec(v)
            size = np.linalg.norm(tangent)
            n = [_normal_at(f, p) for f in pair]
            if size < 1e-12 or n[0] is None or n[1] is None:
                continue
            tangent /= size
            sides = []
            for f, normal in zip(pair, n):
                back = _oriented(f, edge)
                if back is None:
                    break
                s = np.cross(normal, -tangent if back else tangent)
                sides.append(s / max(np.linalg.norm(s), 1e-12))
            if len(sides) != 2:
                break
            turn = np.degrees(np.arccos(np.clip(n[0] @ n[1], -1, 1)))
            if turn < _SMOOTH or sides[0] @ n[1] <= 0:
                continue                    # smooth, or an outside edge
            points.append(_vec(p))
            along.append(tangent)
            into.append(sides)
            angles.append(180.0 - turn)
        if points:
            steps = [_vec(curve.Value(float(t)))
                     for t in np.linspace(first, last, 33)]
            length = np.linalg.norm(np.diff(steps, axis=0), axis=1).sum()
            ids = tuple(faces.FindIndex(f) - 1 for f in near)
            out.append(InsideEdge(ids, np.array(points), np.array(along),
                                  np.array(into), np.array(steps),
                                  float(length),
                                  float(min(angles))))
    return out

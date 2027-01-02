"""Milling check: pairs of parts that differ in the one thing that matters."""

from __future__ import annotations

import json

import numpy as np
import pytest
from OCP.BRep import BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_Transform,
)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
)
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS

from mra.export.step import export_step
from mra.machining import review_shape
from mra.machining.__main__ import main
from mra.machining.limits import Limits
from mra.machining.reach import ToolView, dilate
from mra.reconstruction.builder import _boolean


def box(x, y, z, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def rod(x, y, z, r, h, d=(0, 0, 1)):
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(x, y, z), gp_Dir(*d)), r, h).Shape()


def round_z(shape, r):
    """Round the edges that run along Z."""
    make = BRepFilletAPI_MakeFillet(shape)
    walk, seen = TopExp_Explorer(shape, TopAbs_EDGE), []
    while walk.More():
        e = TopoDS.Edge_s(walk.Current())
        a, b = (TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e))
        p, q = BRep_Tool.Pnt_s(a), BRep_Tool.Pnt_s(b)
        if abs(p.Z() - q.Z()) > 1e-6 and not any(e.IsSame(s) for s in seen):
            seen.append(e)
            make.Add(r, e)
        walk.Next()
    return make.Shape()


def prism(points, dy):
    """Outline in XZ, pushed ``dy`` along Y."""
    wire = BRepBuilderAPI_MakePolygon()
    for x, z in points:
        wire.Add(gp_Pnt(x, 0, z))
    wire.Close()
    return BRepPrimAPI_MakePrism(
        BRepBuilderAPI_MakeFace(wire.Wire()).Face(), gp_Vec(0, dy, 0)).Shape()


def block():
    return box(0, 0, 0, 60, 40, 20)


def rounded(shape, r):
    """Round every edge."""
    make, done = BRepFilletAPI_MakeFillet(shape), []
    walk = TopExp_Explorer(shape, TopAbs_EDGE)
    while walk.More():
        e = TopoDS.Edge_s(walk.Current())
        if not any(e.IsSame(d) for d in done):
            done.append(e)
            make.Add(r, e)
        walk.Next()
    return make.Shape()


def plate(r):
    """400 x 300 x 10 with a pocket: the pixels are four times as large."""
    hole = box(100, 100, 4, 60, 40, 20)
    return minus(round_z(hole, r) if r else hole, rod(20, 20, -1, 2.1, 30),
                 of=box(0, 0, 0, 400, 300, 10))


def ring(outer, inner, depth):
    return minus(_boolean(rod(30, 30, 30 - depth, outer, 40),
                          rod(30, 30, 0, inner, 90), cut=True),
                 of=box(0, 0, 0, 60, 60, 30))


def minus(*cuts, of=None):
    out = of or block()
    for c in cuts:
        out = _boolean(out, c, cut=True)
    return out


def pocket(r, depth=12):
    p = box(20, 10, 20 - depth, 20, 20, depth)
    return minus(round_z(p, r) if r else p)


def sloped(d=6):
    """A hole square to the base, its mouth on a 30 degree slope."""
    wedge = prism([(0, 0), (40, 0), (40, 10 + 40 * np.tan(np.pi / 6)),
                   (0, 10)], 30)
    return minus(rod(20, 15, 8, d / 2, 60), of=wedge)


GOOD = {
    "pocket with 3 mm corners": lambda: pocket(3),
    "open step": lambda: minus(box(30, -1, 10, 40, 50, 20)),
    "slot 2 x 6": lambda: minus(box(20, -1, 14, 2, 42, 10)),
    "hole 5 x 20": lambda: minus(rod(30, 20, -1, 2.5, 30)),
    "two holes that meet": lambda: minus(
        rod(30, 20, 8, 3, 20), rod(-1, 20, 11, 2.5, 31, (1, 0, 0))),
    "drilled with a point": lambda: minus(
        rod(30, 20, 10, 3, 20), BRepPrimAPI_MakeCone(
            gp_Ax2(gp_Pnt(30, 20, 10), gp_Dir(0, 0, -1)), 3, 0, 1.8).Shape()),
    "counterbore": lambda: minus(
        rod(30, 20, -1, 2, 30), rod(30, 20, 15, 4, 10)),
    "wall 1 mm": lambda: minus(box(1, -1, 14, 20, 42, 10)),
    "bowl": lambda: minus(
        BRepPrimAPI_MakeSphere(gp_Pnt(30, 20, 24), 12).Shape()),
    "V block": lambda: minus(
        prism([(20, 20.0), (30, 10), (40, 20.0)], 42)),
    # From the second look, written to break the check:
    "large plate": lambda: plate(3),
    "all edges rounded": lambda: rounded(block(), 2),
    "round shaft": lambda: _boolean(
        rod(0, 0, 0, 10, 60), rod(0, 0, 60, 6, 20), cut=False),
    "ring groove 4 x 10": lambda: ring(15, 11, 10),
    "tiny part": lambda: minus(rod(3, 2, -1, 0.8, 9),
                               of=box(0, 0, 0, 6, 4, 2)),
    "boss in a pocket": lambda: _boolean(
        pocket(3), rod(30, 20, 5, 4, 12), cut=False),
}
BAD = {
    "pocket with sharp corners": (lambda: pocket(0), "sharp inside corner"),
    "1 mm corners 20 deep": (
        lambda: minus(round_z(box(20, 10, 10, 20, 20, 20), 1),
                      of=box(0, 0, 0, 60, 40, 30)), "out of reach"),
    "closed T slot": (lambda: minus(box(28, 5, 8, 4, 30, 20),
                                    box(22, 5, 6, 16, 30, 6)), "hidden"),
    "slot 2 x 30": (lambda: minus(box(29, 15, 10, 2, 90, 40),
                                  of=box(0, 0, 0, 60, 120, 40)),
                    "out of reach"),
    "closed hollow": (lambda: minus(
        BRepPrimAPI_MakeSphere(gp_Pnt(30, 20, 10), 6).Shape()), "hidden"),
    "blind hole 3 x 38": (lambda: minus(rod(30, 2, 10, 1.5, 50, (0, 1, 0))),
                    "hole"),
    "hole between two walls": (lambda: minus(
        round_z(box(10, 5, 5, 15, 30, 20), 3),
        round_z(box(33, 5, 5, 15, 30, 20), 3),
        rod(24, 20, 12, 2, 10, (1, 0, 0))), "hole"),
    "wall 0.3 mm": (lambda: minus(box(0.3, -1, 14, 20, 42, 10)),
                    "thin wall"),
    # 12 mm2 out of sight on the 2400 mm2 floor: no share of it, still wrong
    "small pocket under a lip": (lambda: minus(
        box(-1, -1, 10, 62, 42, 20), box(25, 15, 4, 12, 10, 7),
        box(23, 16, 4, 3, 6, 3)), "hidden"),
    "dovetail": (lambda: minus(
        prism([(25, 21), (20, 12), (40, 12), (35, 21)], 42)), "out of reach"),
    "large plate, sharp pocket": (lambda: plate(0), "sharp inside corner"),
    "large plate, T slot": (lambda: minus(
        box(50, 50, 3, 10, 100, 20), box(45, 50, 3, 20, 100, 3),
        of=box(0, 0, 0, 400, 300, 10)), "hidden"),
    "ring groove 1.5 x 25": (lambda: ring(15, 13.5, 25), "out of reach"),
    "sharp notch of 45 degrees": (lambda: prism(
        [(0, 0), (40, 0), (40, 20), (25, 20), (20, 8), (15, 20), (0, 20)],
        30), "sharp inside corner"),
}


@pytest.mark.parametrize("name", GOOD)
def test_good_part_passes(name):
    r = review_shape(GOOD[name]())
    assert r.can_be_made, [f.text for f in r.findings]
    assert r.left_over < 1.0


@pytest.mark.parametrize("name", BAD)
def test_bad_part_is_refused_for_the_right_reason(name):
    make, kind = BAD[name]
    r = review_shape(make())
    assert not r.can_be_made
    assert kind in {f.kind for f in r.findings if f.level == "cannot"}


def test_finding_points_at_the_fault():
    r = review_shape(minus(box(0.3, -1, 14, 20, 42, 10)))
    (f,) = [f for f in r.findings if f.kind == "thin wall"]
    assert 0 <= f.place[0] <= 0.3 and f.place[2] > 14
    assert "0.3 mm" in f.text
    sharp = [f for f in review_shape(pocket(0)).findings
             if f.kind == "sharp inside corner"]
    assert {(round(f.place[0]), round(f.place[1])) for f in sharp} \
        == {(20, 10), (20, 30), (40, 10), (40, 30)}


@pytest.mark.parametrize("make, kind", [
    (lambda: minus(rod(30, -1, 10, 2.5, 50, (0, 1, 0))), "deep hole"),
    (sloped, "hole starts on a slope"),
    (lambda: pocket(1), "long end mill"),
])
def test_costly_is_not_refused(make, kind):
    r = review_shape(make())
    assert r.can_be_made, [f.text for f in r.findings]
    assert kind in {f.kind for f in r.findings}


def test_plain_part_has_no_findings_and_two_clampings():
    r = review_shape(pocket(3))
    assert not r.findings and len(r.setups) <= 2
    assert r.smallest_mill == 6.0


@pytest.mark.parametrize("radius, good", [(3, True), (0, False)])
def test_turned_part_gets_the_same_answer(radius, good):
    turn, shift = gp_Trsf(), gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(3, 4, 5), gp_Dir(1, 2, 0.7)), 0.83)
    shift.SetTranslation(gp_Vec(400, -250, 90))
    part = BRepBuilderAPI_Transform(
        pocket(radius), shift.Multiplied(turn), True).Shape()
    r = review_shape(part)
    assert r.can_be_made == good
    assert len([f for f in r.findings
                if f.kind == "sharp inside corner"]) == (0 if good else 4)


def test_intersection_of_solids_is_rejected_when_empty():
    with pytest.raises(ValueError, match="one closed"):
        review_shape(BRepAlgoAPI_Common(block(), box(99, 99, 99, 1, 1, 1))
                     .Shape())


def test_dilate_against_every_pixel_in_the_disc():
    field = np.random.default_rng(3).random((31, 27)).astype(np.float32)
    yy, xx = np.mgrid[:31, :27]
    for r in (0, 1, 3.5, 6):
        want = np.array([[field[(yy - y)**2 + (xx - x)**2 <= r * r].max()
                          for x in range(27)] for y in range(31)])
        assert np.array_equal(dilate(field, r), want)


def test_material_left_in_a_sharp_corner_matches_geometry():
    """A mill of radius r leaves (4 - pi) r^2 in the corners of a pocket."""
    from mra.machining.shape import read_part

    pitch, mill = 0.1, 10.0
    view = ToolView(read_part(pocket(0)).triangles, np.array([0, 0, 1.0]),
                    Limits(), pitch)
    x, y = np.meshgrid(np.arange(20.05, 40, 0.1), np.arange(10.05, 30, 0.1))
    floor = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 8.3)])
    left = (~view.cuts(floor, mill, 40)).sum() * 0.01
    assert left == pytest.approx((4 - np.pi) * 25, rel=0.1)


def test_reach_stops_at_the_collet_nut():
    """6 mm mill, 24 mm long: a 30 mm wall beside it is in the nut's way."""
    from mra.machining.shape import read_part

    part = minus(box(10, -1, 5, 60, 42, 40), of=box(0, 0, 0, 60, 40, 35))
    view = ToolView(read_part(part).triangles, np.array([0, 0, 1.0]),
                    Limits(), 0.15)
    near, far = np.array([[14, 20, 5.3]]), np.array([[40, 20, 5.3]])
    assert not view.cuts(near, 6, 24)[0] and view.cuts(near, 6, 48)[0]
    assert view.cuts(far, 6, 24)[0]


def test_command_line(tmp_path, capsys):
    good, bad = tmp_path / "good.step", tmp_path / "bad.step"
    export_step(pocket(3), good)
    export_step(pocket(0), bad)
    assert main([str(good)]) == 0
    assert "CAN BE MADE" in capsys.readouterr().out
    assert main([str(bad), "--out", str(tmp_path / "r")]) == 1
    assert "CANNOT BE MADE" in capsys.readouterr().out
    report = json.loads((tmp_path / "r/bad_machining.json").read_text())
    assert report["can_be_made"] is False and len(report["findings"]) == 4
    assert (tmp_path / "r/bad_machining.png").stat().st_size > 5000
    assert main([str(tmp_path / "missing.step")]) == 2
    (tmp_path / "junk.step").write_text("not a step file")
    assert main([str(tmp_path / "junk.step")]) == 2

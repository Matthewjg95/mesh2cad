"""From a corrected photo map to a STEP file. All photos are SYNTHETIC."""

from __future__ import annotations

import numpy as np
import pytest
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from PIL import Image

from mra.export.step import export_step, import_step
from mra.photo import build_map
from mra.photo.__main__ import main
from mra.photo.solid import build_photo_solid
from mra.validation.checks import validate_shape
from tests.test_photo import (
    BACKGROUND,
    HOLES,
    PLATE,
    SCALE,
    WINDOW,
    by_meaning,
    confirm_all,
    photo,
)

T = 4.0


def cylinders(shape) -> list[tuple[float, float, float]]:
    """(x, y, diameter) of every cylindrical face, by x."""
    out, faces = [], TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        s = BRepAdaptor_Surface(TopoDS.Face_s(faces.Current()))
        if s.GetType() == GeomAbs_Cylinder:
            c = s.Cylinder()
            p = c.Axis().Location()
            out.append((p.X(), p.Y(), 2 * c.Radius()))
        faces.Next()
    return sorted(out)


def box(shape) -> list[float]:
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, b, False, False)
    return list(b.Get())


def confirmed(**kw):
    e = build_map(photo(**kw), mm_per_px=SCALE)
    confirm_all(e)
    return e


def ids(e, *meanings) -> list[int]:
    return [r.region_id for r in e.regions if r.meaning in meanings]


def true_volume(thickness: float) -> float:
    x, y = np.array(PLATE).T
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    area -= sum(np.pi * r * r for *_, r in HOLES)
    area -= (WINDOW[2] - WINDOW[0]) * (WINDOW[3] - WINDOW[1])
    return area * SCALE**2 * thickness


def test_photo_to_step(tmp_path) -> None:
    """Every size in the file, measured there, against the drawn part."""
    e = confirmed()
    solid = build_photo_solid(e, T, through=ids(e, "hole", "window"))
    export_step(solid.shape, tmp_path / "part.step")
    shape = import_step(tmp_path / "part.step")
    # L of 6 sides, top, bottom, window of 4 sides, 2 real cylinders.
    report = validate_shape(shape)
    assert report.ready_for_export and report.face_count == 14
    off = [abs(a - b) for a, b in zip(
        box(shape), [0, 0, 0, 300.5 * SCALE, 210.1 * SCALE, T])]
    for (x, y, d), (hx, hy, r) in zip(cylinders(shape), HOLES, strict=True):
        off += [abs(x - (hx - 50.3) * SCALE), abs(y - (250.7 - hy) * SCALE),
                abs(d - 2 * r * SCALE)]
    print(f"largest size error {max(off):.3f} mm at {SCALE} mm per px")
    assert max(off) < 0.05
    assert report.volume == pytest.approx(true_volume(T), rel=0.003)


def test_blind_openings_start_on_the_seen_face() -> None:
    e = confirmed()
    left = min(by_meaning(e, "hole"), key=lambda r: r.circle["x"])
    others = [i for i in ids(e, "hole", "window") if i != left.region_id]
    solid = build_photo_solid(e, T, through=others,
                              depths={left.region_id: 1.5})
    full = build_photo_solid(e, T, through=ids(e, "hole", "window"))
    more = solid.report.volume - full.report.volume
    assert more == pytest.approx(np.pi * (20.3 * SCALE)**2 * 2.5, rel=0.01)
    faces, z = TopExp_Explorer(solid.shape, TopAbs_FACE), []
    while faces.More():
        s = BRepAdaptor_Surface(TopoDS.Face_s(faces.Current()))
        if s.GetType() == GeomAbs_Cylinder:
            b = box(faces.Current())
            z.append((round(b[2], 3), round(b[5], 3)))
        faces.Next()
    assert sorted(z) == [(0.0, 4.0), (2.5, 4.0)]
    hole = next(f for f in solid.intent.features
                if f.params.get("depth") == 1.5)
    assert hole.params["through"] is False and not solid.intent.questions


def test_regular_polygon_stays_a_polygon() -> None:
    """The mesh route reads a fine polygon as a circle; here it stays."""
    turn = np.arange(12) * np.pi / 6 + 0.1
    plate = [(200 + 90 * np.cos(a), 150 + 90 * np.sin(a)) for a in turn]
    e = confirmed(plate=plate, holes=[], window=None)
    solid = build_photo_solid(e, T)
    assert not cylinders(solid.shape) and solid.report.face_count == 14


@pytest.mark.parametrize("degrees", [3, 7, 15, 30, 45, 61, 80])
def test_a_turned_plate_keeps_its_four_sides(degrees) -> None:
    a = np.radians(degrees)
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    middle = np.array([200.0, 150.0])
    corners = [(-110, -60), (110, -60), (110, 60), (-110, 60)]
    plate = [tuple(middle + np.array(c) @ turn) for c in corners]
    hole = (*(middle + np.array([-70, 0]) @ turn), 15.0)
    e = confirmed(plate=plate, holes=[hole], window=None)
    solid = build_photo_solid(e, T, through=ids(e, "hole"))
    assert solid.report.face_count == 7
    sides = np.diff(np.vstack([p := solid.intent.features[0].params["profile"],
                               p[:1]]), axis=0)
    assert sorted(np.hypot(*sides.T)) == pytest.approx(
        [120 * SCALE] * 2 + [220 * SCALE] * 2, abs=0.06)


def test_a_small_step_is_kept() -> None:
    plate = [(50, 50), (200, 50), (200, 53), (350, 53), (350, 250), (50, 250)]
    e = confirmed(plate=plate, holes=[], window=None)
    assert build_photo_solid(e, T).report.face_count == 8


class TestNothingIsGuessed:
    def test_every_opening_needs_an_answer(self) -> None:
        e = confirmed()
        with pytest.raises(ValueError) as error:
            build_photo_solid(e, T, through=ids(e, "window"))
        for i in ids(e, "hole"):
            assert f"region {i} needs an answer" in str(error.value)

    def test_undecided_regions_stop_it(self) -> None:
        marks = [("ellipse", (240, 60, 270, 90), 120)]
        e = confirmed(marks=marks)
        dot, = by_meaning(e, "unknown")
        through = ids(e, "hole", "window")
        with pytest.raises(ValueError, match="is not decided"):
            build_photo_solid(e, T, through=through)
        solid = build_photo_solid(e, T, through=through,
                                  leave_out=[dot.region_id])
        assert len(cylinders(solid.shape)) == 2
        proposed = build_map(photo(), mm_per_px=SCALE)
        proposed.confirm(ids(proposed, "face")[0])
        with pytest.raises(ValueError, match="is not decided"):
            build_photo_solid(proposed, T)

    def test_leaving_a_shadow_out_does_not_settle_the_edge(self) -> None:
        e = confirmed(marks=[("rectangle", (330, 70, 351, 130), 115)])
        shadow, = ids(e, "unknown")
        through = ids(e, "hole", "window")
        with pytest.raises(ValueError, match="runs along an unknown"):
            build_photo_solid(e, T, through=through, leave_out=[shadow])
        e.relabel(shadow, "face")
        solid = build_photo_solid(e, T, through=through)
        assert solid.report.volume == pytest.approx(true_volume(T), rel=0.005)

    def test_nothing_confirmed_is_dropped_silently(self) -> None:
        block = [(50, 40), (250, 40), (250, 250), (50, 250)]
        for mark, grey, meaning, text in (
                (("rectangle", (290, 100, 350, 160)), 200, "face",
                 "does not touch"),
                (("ellipse", (290, 100, 350, 160)), 120, "hole",
                 "not fully on the face"),
                (("ellipse", (220, 100, 280, 160)), 120, "hole",
                 "not fully on the face")):
            e = confirmed(plate=block, holes=[], window=None,
                          marks=[(*mark, grey)])
            region, = ids(e, "unknown")
            e.relabel(region, meaning)
            with pytest.raises(ValueError, match=text):
                build_photo_solid(
                    e, T, through=[region] if meaning == "hole" else [])

    def test_boss_is_not_modelled(self) -> None:
        e = confirmed()
        boss = ids(e, "hole")[0]
        e.relabel(boss, "boss")
        with pytest.raises(ValueError, match="is a boss"):
            build_photo_solid(e, T, through=ids(e, "hole", "window"))

    @pytest.mark.parametrize("thickness", [0, -1, float("nan"), float("inf")])
    def test_bad_thickness(self, thickness) -> None:
        with pytest.raises(ValueError, match="thickness"):
            build_photo_solid(confirmed(), thickness)

    def test_bad_answers(self) -> None:
        e = confirmed()
        a, b = ids(e, "hole")
        face, window = ids(e, "face")[0], ids(e, "window")[0]
        rest = {"through": [b, window]}
        for kw, text in (
                ({"through": [a, b, window, 99]}, "no region 99"),
                ({"through": [a, b, window, face]}, "not a confirmed opening"),
                ({**rest, "depths": {a: T}}, "between 0 and"),
                ({**rest, "depths": {a: float("nan")}}, "between 0 and"),
                ({"through": [a, b, window], "depths": {a: 1}}, "more than"),
                ({"through": [a, b, window], "leave_out": [a]}, "more than"),
                ({"through": [a, b, window], "leave_out": [face]}, "itself")):
            with pytest.raises(ValueError, match=text):
                build_photo_solid(e, T, **kw)


def test_command_line(tmp_path, capsys) -> None:
    shot, plan = tmp_path / "p.png", tmp_path / "m.json"
    out = tmp_path / "part.step"
    dot = [("ellipse", (240, 60, 270, 90), BACKGROUND)]
    Image.fromarray(photo(marks=dot)).save(shot)
    assert main(["map", str(shot), "-o", str(plan),
                 "--mm-per-px", str(SCALE)]) == 0
    e = build_map(photo(marks=dot), mm_per_px=SCALE)
    holes = sorted(by_meaning(e, "hole"), key=lambda r: r.circle["x"])
    left, mark, right = (str(r.region_id) for r in holes)
    face, window = str(ids(e, "face")[0]), str(ids(e, "window")[0])
    assert main(["confirm", str(plan), face, left, right, window]) == 0
    assert main(["set", str(plan), mark, "face"]) == 0
    step = ["step", str(plan), "-o", str(out), "--thickness", "4"]
    capsys.readouterr()
    assert main(step) == 2 and not list(tmp_path.glob("*.step"))
    assert "needs an answer" in capsys.readouterr().err
    assert main([*step, "--through", left, window,
                 "--depth", f"{right}=1.5"]) == 0
    text = capsys.readouterr().out
    assert "1.50 mm deep" in text and text.count("through") == 2
    assert [p.name for p in tmp_path.glob("*.step")] == ["part.step"]
    assert len(cylinders(import_step(out))) == 2

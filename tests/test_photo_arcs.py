"""Round outlines and corner radii become circles and arcs, not polygons.

All photos here are SYNTHETIC. Sizes are checked in the written STEP file.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from mra.export.step import export_step, import_step
from mra.photo import EvidenceMap, build_map, draw_overlay, map_to_intent
from mra.photo.__main__ import main
from mra.photo.arcs import arc_circle, circle_path, flatten, path_circle
from mra.photo.solid import build_photo_solid
from mra.validation.checks import validate_shape
from tests.test_photo import SCALE, by_meaning, confirm_all, photo
from tests.test_photo_solid import T, confirmed, cylinders, ids

CENTRE = np.array([200.3, 150.2])


def turned(corners, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    return CENTRE + np.asarray(corners) @ np.array(
        [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def drawn(corners, bulges) -> list[tuple[float, float]]:
    """A path as a fine polygon for the drawing."""
    return [tuple(p) for p in flatten(corners, np.array(bulges, float), 0.005)]


def slot(length: float, width: float, degrees: float):
    x, y = (length - width) / 2, width / 2
    return turned([(-x, -y), (x, -y), (x, y), (-x, y)], degrees), [0, 1, 0, 1]


def rounded(w: float, h: float, r: float, degrees: float):
    x, y = w / 2, h / 2
    return turned([(r - x, -y), (x - r, -y), (x, r - y), (x, y - r),
                   (x - r, y), (r - x, y), (-x, y - r), (-x, r - y)],
                  degrees), [0, np.tan(np.pi / 8)] * 4


def circle(r: float) -> list[tuple[float, float]]:
    return drawn([CENTRE - [r, 0], CENTRE + [r, 0]], [1, 1])


def in_step(solid, tmp_path):
    export_step(solid.shape, tmp_path / "part.step")
    shape = import_step(tmp_path / "part.step")
    return shape, validate_shape(shape)


def test_washer_has_four_faces(tmp_path) -> None:
    e = confirmed(plate=circle(95.3), holes=[(*CENTRE, 43.6)], window=None)
    solid = build_photo_solid(e, T, through=ids(e, "hole"))
    shape, report = in_step(solid, tmp_path)
    assert report.ready_for_export and report.face_count == 4
    outer, bore = sorted((d for *_, d in cylinders(shape)), reverse=True)
    assert outer == pytest.approx(2 * 95.3 * SCALE, abs=0.05)
    assert bore == pytest.approx(2 * 43.6 * SCALE, abs=0.05)
    (x1, y1, _), (x2, y2, _) = cylinders(shape)
    assert np.hypot(x1 - x2, y1 - y2) < 0.03


@pytest.mark.parametrize("r,degrees", [(7, 46), (8.8, 1), (14, 117), (31, 20)])
def test_rounded_plate_with_a_slot(tmp_path, r, degrees) -> None:
    """Ten flat faces and six cylinders, all of the drawn size."""
    plate, hole = rounded(240, 140, r, degrees), slot(110, 36, degrees)
    e = confirmed(plate=drawn(*plate), holes=[], window=None,
                  marks=[("polygon", tuple(map(tuple, drawn(*hole))), 40)])
    window, = ids(e, "window")
    solid = build_photo_solid(e, T, through=[window])
    shape, report = in_step(solid, tmp_path)
    assert report.ready_for_export and report.face_count == 14
    radii = sorted(d / 2 for *_, d in cylinders(shape))
    want = sorted([r * SCALE] * 4 + [18 * SCALE] * 2)
    assert radii == pytest.approx(want, abs=0.12)
    area = (240 * 140 - (4 - np.pi) * r * r
            - 74 * 36 - np.pi * 18**2) * SCALE**2
    assert report.volume == pytest.approx(area * T, rel=0.005)


def test_arcs_run_smoothly_into_the_sides() -> None:
    corners, bulges = rounded(240, 140, 25, 33)
    face = by_meaning(build_map(photo(
        plate=drawn(corners, bulges), holes=[], window=None)), "face")[0]
    assert np.count_nonzero(face.bulges) == 4
    c = np.array(face.outline)
    chord = np.roll(c, -1, axis=0) - c
    way, half = np.arctan2(*chord.T[::-1]), 2 * np.arctan(face.bulges)
    kink = way - half - np.roll(way + half, 1)
    assert np.abs(np.sin(kink)).max() < 1e-4


def test_a_flat_on_a_disc_is_one_arc_and_one_side() -> None:
    turn = np.linspace(0.6, 2 * np.pi - 0.6, 300)
    disc = CENTRE + 90 * np.column_stack([np.cos(turn), np.sin(turn)])
    e = confirmed(plate=[tuple(p) for p in disc], holes=[], window=None)
    solid = build_photo_solid(e, T)
    assert solid.report.face_count == 4
    (_, _, d), = cylinders(solid.shape)
    assert d == pytest.approx(180 * SCALE, abs=0.05)


class TestNoArcIsMadeUp:
    @pytest.mark.parametrize("name", ["ellipse", "egg", "20 sides", "bevels",
                                      "bowed side", "square"])
    def test_polygons_and_free_curves_stay_polygons(self, name) -> None:
        a = np.linspace(0, 2 * np.pi, 721)[:-1]
        n = np.arange(20) * np.pi / 10 + 0.1
        u = np.linspace(0, 1, 50)
        shape = {
            "ellipse": [120 * np.cos(a), 60 * np.sin(a)],
            "egg": [100 * np.cos(a) * (1 + 0.2 * np.sin(a)), 80 * np.sin(a)],
            "20 sides": [100 * np.cos(n), 100 * np.sin(n)],
            "bevels": [[-112, 112, 120, 120, 112, -112, -120, -120],
                       [-90, -90, -82, 82, 90, 90, 82, -82]],
            # Lens distortion does this to a straight side.
            "bowed side": [[*(240 * u - 120), 120, -120],
                           [*(-90 - 8 * u * (1 - u)), 90, 90]],
            "square": [[-120, 120, 120, -120], [-90, -90, 90, 90]],
        }[name]
        plate = [tuple(p) for p in CENTRE + np.column_stack(shape)]
        face = by_meaning(build_map(photo(
            plate=plate, holes=[], window=None)), "face")[0]
        assert not np.any(face.bulges)

    def test_an_opening_with_a_glint_is_round_only_when_a_person_says_so(
            self, tmp_path) -> None:
        """Glints eat into both edges of a washer."""
        x, y = CENTRE
        marks = [("ellipse", (x + 39, y - 14, x + 52, y + 14), 200),
                 ("ellipse", (x - 98, y - 20, x - 90, y + 20), 40)]
        e = build_map(photo(plate=circle(95.3), holes=[(x, y, 43.6)],
                            window=None, marks=marks), mm_per_px=SCALE)
        face, window = by_meaning(e, "face")[0], by_meaning(e, "window")[0]
        assert "round" in window.reason and "hole" in window.alternatives
        e.confirm(face.region_id)
        e.confirm(window.region_id)
        rough = build_photo_solid(e, T, through=[window.region_id])
        assert rough.report.face_count > 4
        for r in (face, window):
            e.make_round(r.region_id)
            assert "called round by the user" in r.reason
        solid = build_photo_solid(e, T, through=[window.region_id])
        shape, report = in_step(solid, tmp_path)
        assert report.face_count == 4
        bore, outer = sorted(d for *_, d in cylinders(shape))
        assert outer == pytest.approx(2 * 95.3 * SCALE, abs=0.2)
        assert bore == pytest.approx(2 * 43.6 * SCALE, abs=0.2)

    def test_what_is_not_round_cannot_be_called_round(self) -> None:
        e = build_map(photo(), mm_per_px=SCALE)
        for meaning in ("face", "window"):
            with pytest.raises(ValueError, match="too far from a circle"):
                e.make_round(ids(e, meaning)[0])
        with pytest.raises(ValueError, match="only a face or an opening"):
            e.make_round(ids(e, "outside")[0])


def test_a_shadow_on_an_arc_is_an_uncertain_side() -> None:
    corners, bulges = rounded(240, 140, 50, 0)
    x, y = CENTRE + [120 - 14.6, 14.6 - 70]     # middle of one corner arc
    e = confirmed(plate=drawn(corners, bulges), holes=[], window=None,
                  marks=[("ellipse", (x - 3, y - 9, x + 15, y + 9), 115)])
    assert map_to_intent(e).features[0].params["uncertain_sides"]


def test_a_patch_added_to_a_round_face_keeps_it_round() -> None:
    x, y = CENTRE + [95.3, 0]
    e = build_map(photo(plate=circle(95.3), holes=[], window=None,
                        marks=[("ellipse", (x - 8, y - 9, x, y + 9), 115)]),
                  mm_per_px=SCALE)
    patch, = ids(e, "unknown")
    e.relabel(patch, "face")
    e.make_round(ids(e, "face")[0])
    base = map_to_intent(e).features[0].params
    _, radius = path_circle(base["path"]["corners"], base["path"]["bulges"])
    assert radius == pytest.approx(95.3 * SCALE, abs=0.06)
    assert build_photo_solid(e, T).report.face_count == 3


def test_a_patch_partly_outside_the_circle_still_belongs_to_it() -> None:
    """Seen on a real washer: a glint bulged over its rim."""
    def washer(x: float):
        patch = [("ellipse", (x, CENTRE[1] - 9, x + 12, CENTRE[1] + 9), 115)]
        e = build_map(photo(plate=circle(95.3), holes=[], window=None,
                            marks=patch), mm_per_px=SCALE)
        for i in ids(e, "unknown"):
            e.relabel(i, "face")
        e.make_round(ids(e, "face")[0])
        return e

    on_the_rim = washer(CENTRE[0] + 95.3 - 6)
    assert build_photo_solid(on_the_rim, T).report.face_count == 3
    with pytest.raises(ValueError, match="does not touch"):
        build_photo_solid(washer(CENTRE[0] + 95.3 + 25), T)


def test_maps_with_and_without_arcs_load(tmp_path) -> None:
    grey = photo(plate=circle(95.3), holes=[], window=None)
    e = build_map(grey, mm_per_px=SCALE)
    e.save(tmp_path / "m.json")
    again = EvidenceMap.load(tmp_path / "m.json")
    assert again.to_dict() == e.to_dict()
    assert draw_overlay(grey, again).size
    # Maps from before arcs have only corners.
    old = json.loads((tmp_path / "m.json").read_text())
    for r in old["regions"]:
        r["outline"] = [[10, 10], [50, 10], [50, 40]]
        del r["bulges"], r["round"]
    assert EvidenceMap.from_dict(old).regions[0].bulges == [0, 0, 0]
    old["regions"][0]["bulges"] = [0]
    with pytest.raises(ValueError, match="one bulge per corner"):
        EvidenceMap.from_dict(old)


def test_geometry_of_a_path() -> None:
    centre, radius = arc_circle(np.array([0, 0]), np.array([2, 0]), 1.0)
    assert centre == pytest.approx([1, 0]) and radius == pytest.approx(1)
    # (dy, -dx) of the chord (2, 0) is (0, -2): a positive bulge goes there.
    fine = flatten(np.array([[0, 0], [2, 0]]), np.array([1.0, 0.0]), 1e-4)
    assert fine[:, 1].min() == pytest.approx(-1, abs=1e-3)
    corners, bulges = circle_path({"x": 5, "y": 6, "radius": 2})
    c, r = path_circle(np.array(corners), np.array(bulges))
    assert c == pytest.approx([5, 6]) and r == 2


def test_command_line_says_round(tmp_path, capsys) -> None:
    x, y = CENTRE
    shot, plan = tmp_path / "p.png", tmp_path / "m.json"
    grey = photo(plate=circle(95.3), holes=[(x, y, 43.6)], window=None,
                 marks=[("ellipse", (x + 39, y - 14, x + 52, y + 14), 200)])
    Image.fromarray(grey).save(shot)
    assert main(["map", str(shot), "-o", str(plan),
                 "--mm-per-px", str(SCALE)]) == 0
    e = EvidenceMap.load(plan)
    face, window = str(ids(e, "face")[0]), str(ids(e, "window")[0])
    assert main(["round", str(plan), face, window, "--photo", str(shot)]) == 0
    assert "px off the circle" in capsys.readouterr().out
    assert main(["step", str(plan), "-o", str(tmp_path / "w.step"),
                 "--thickness", "4", "--through", window]) == 0
    assert "round, diameter 38" in capsys.readouterr().out
    assert len(cylinders(import_step(tmp_path / "w.step"))) == 2


def test_clean_proposals_are_still_only_proposals() -> None:
    e = build_map(photo(plate=circle(95.3), holes=[], window=None))
    assert {r.status for r in e.regions} == {"proposed"}
    confirm_all(e)
    assert by_meaning(e, "face")[0].round is False

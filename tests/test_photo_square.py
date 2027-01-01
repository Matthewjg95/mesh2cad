"""Scale and tilt from a printed square. All photos are SYNTHETIC.

The scene is given in millimetres on a table. Every pixel sends rays from a
tilted pinhole camera to it, so the truth does not pass through the code
under test.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from mra.export.step import import_step
from mra.photo import EvidenceMap, build_map, map_to_intent
from mra.photo.__main__ import main
from mra.photo.square import (
    find_square,
    from_photo,
    homography,
    project,
    redraw,
    to_photo,
)
from tests.test_photo import by_meaning
from tests.test_photo_solid import cylinders

W, H = 640, 480
FOCAL, AWAY = 1100.0, 200.0        # px, mm: about 0.18 mm per px
PAPER, PART, INK = 215, 120, 15
SIDE = 20.0


def disc(x, y, r):
    return lambda p, q: (p - x) ** 2 + (q - y) ** 2 < r * r


def block(x, y, w, h, turn=0.0):
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    return lambda p, q: (
        (np.abs((p - x) * c + (q - y) * s) < w / 2)
        & (np.abs((q - y) * c - (p - x) * s) < h / 2))


WASHER = [(disc(-22, 0, 9.56), PART), (disc(-22, 0, 4.355), PAPER)]
PLATE = [(block(-22, 0, 30, 18, 20), PART), (disc(-22, 0, 3), PAPER)]


def render(things, tilt=0.0, way=0.0, *, square=(18, 2, 7), seed=1, bend=0.0,
           moved=(0.0, 0.0)) -> np.ndarray:
    """``tilt`` of the camera in degrees, towards ``way``; x right, y up.

    ``square``: x, y and turn of the printed square. ``bend``: radial lens
    distortion at the corner of the picture, as a share of the distance.
    """
    k = 4
    ys, xs = (np.mgrid[:H * k, :W * k] + 0.5) / k
    u, v = xs - W / 2, H / 2 - ys
    r2 = (u * u + v * v) / (W * W + H * H) * 4
    u, v = u * (1 + bend * r2), v * (1 + bend * r2)
    t, w = np.radians(tilt), np.radians(way)
    # Camera axes: straight down, then turned about a line in the table.
    line = np.array([-np.sin(w), np.cos(w), 0.0])
    cross = np.array([[0, -line[2], line[1]], [line[2], 0, -line[0]],
                      [-line[1], line[0], 0]])
    spin = np.eye(3) + np.sin(t) * cross + (1 - np.cos(t)) * cross @ cross
    right, up, ahead = spin[:, 0], spin[:, 1], -spin[:, 2]
    eye = -AWAY * ahead + np.array([*moved, 0.0])
    ray = [u * right[i] + v * up[i] + FOCAL * ahead[i] for i in range(3)]
    far = -eye[2] / ray[2]
    p, q = eye[0] + far * ray[0], eye[1] + far * ray[1]
    grey = np.full(p.shape, float(PAPER))
    if square:
        grey[block(*square[:2], SIDE, SIDE, square[2])(p, q)] = INK
    for inside, shade in things:
        grey[inside(p, q)] = shade
    a = grey.reshape(H, k, W, k).mean(axis=(1, 3))
    a = ndimage.gaussian_filter(a, 0.8)
    a += np.random.default_rng(seed).normal(0, 3, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def washer(photo, **kw) -> tuple[float, float, float]:
    """Outer diameter, bore, and how far the bore is off the middle."""
    e = build_map(photo, square_mm=SIDE, **kw)
    face, hole = by_meaning(e, "face")[0], by_meaning(e, "hole")[0]
    c = np.ptp(face.polygon(), axis=0).mean() * e.mm_per_px
    mid = (face.polygon().min(axis=0) + face.polygon().max(axis=0)) / 2
    off = np.hypot(*(mid - [hole.circle["x"], hole.circle["y"]]))
    return c, 2 * hole.circle["radius"] * e.mm_per_px, off * e.mm_per_px


@pytest.mark.parametrize("tilt,way,bend", [
    (0, 0, 0), (8.8, 70, 0), (15, 200, 0), (20, 305, 0),
    (0, 0, 0.11), (8.8, 70, 0.05), (8.8, 250, 0.11), (15, 200, 0.15),
    (8.8, 70, -0.1)])
def test_washer_sizes(tilt, way, bend) -> None:
    outer, bore, off = washer(render(WASHER, tilt, way, bend=bend))
    assert outer == pytest.approx(19.12, abs=0.20)
    assert bore == pytest.approx(8.71, abs=0.10)
    assert off < 0.04


def test_the_lens_must_come_out_too(monkeypatch) -> None:
    """Why it is there: without it a tilt correction makes sizes worse."""
    photo = render(WASHER, 8.8, 70, bend=0.15)
    monkeypatch.setattr("mra.photo.square._fit_lens", lambda *_: (0.0, 0.0))
    assert washer(photo)[0] < 19.12 - 0.8


def test_plate_through_the_command_line(tmp_path, capsys) -> None:
    photo, out = tmp_path / "photo.png", tmp_path / "plate.json"
    Image.fromarray(render(PLATE, 12, 130, bend=0.1)).save(photo)
    assert main(["map", str(photo), "-o", str(out),
                 "--square-mm", str(SIDE)]) == 0
    text = capsys.readouterr().out
    assert "printed square at" in text and "lens: 1" in text and "doubt" in text
    e = EvidenceMap.load(out)
    face, hole = by_meaning(e, "face")[0], by_meaning(e, "hole")[0]
    # The photo is known again although the map shows the straightened one.
    assert main(["confirm", str(out), str(face.region_id), str(hole.region_id),
                 "--photo", str(photo)]) == 0
    assert Image.open(out.with_suffix(".png")).height >= e.height
    assert main(["step", str(out), "-o", str(tmp_path / "p.step"),
                 "--thickness", "4", "--through", str(hole.region_id)]) == 0
    (_, _, bore), = cylinders(import_step(tmp_path / "p.step"))
    assert bore == pytest.approx(6, abs=0.1)
    base = map_to_intent(EvidenceMap.load(out)).features[0]
    corners = base.params["path"]["corners"]
    assert len(corners) == 4
    sides = sorted(np.hypot(*(np.roll(corners, -1, axis=0) - corners).T))
    assert sides == pytest.approx([18, 18, 30, 30], abs=0.2)
    assert base.provenance[0]["scale_from"] == "printed square of 20 mm"


def test_coordinates_lead_back_to_the_photo() -> None:
    photo = render(WASHER, 10, 40, bend=0.1)
    e = build_map(photo, square_mm=SIDE)
    hole = by_meaning(e, "hole")[0].circle
    x, y = e.to_photo([hole["x"], hole["y"]])[0].astype(int)
    assert photo[y, x] > 180 and photo[y, x - 38] < 150   # bore, then steel
    points = np.array([[5.0, 9.0], [320.0, 240.0], [600.0, 77.0]])
    again = to_photo(e.square, from_photo(e.square, points))
    assert np.abs(again - points).max() < 1e-6
    plain = build_map(redraw(photo, e.square)[0], mm_per_px=0.2)
    assert (plain.to_photo(points) == points).all()


def test_homography_by_hand() -> None:
    # x' = x / (1 + y), y' = y / (1 + y): 2 x 1 becomes a trapezium.
    a = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
    b = np.array([[0, 0], [2, 0], [1, 0.5], [0, 0.5]], float)
    h = homography(a, b)
    assert h == pytest.approx(np.array([[1, 0, 0], [0, 1, 0], [0, 1, 1]]),
                              abs=1e-9)
    assert project(h, [[1, 3]])[0] == pytest.approx([0.25, 0.75])


class TestRefusals:
    def refused(self, photo, match, **kw):
        with pytest.raises(ValueError, match=match):
            build_map(photo, square_mm=SIDE, **kw)

    def test_no_square(self) -> None:
        self.refused(render(WASHER, square=None), "no printed square")
        # A round, a pierced and a long part are no square either.
        self.refused(render([(block(-10, 0, 30, 18), PART)], square=None),
                     "narrower one way")

    def test_two_squares(self) -> None:
        photo = render([(block(-22, 0, 16, 16, 30), PART)])
        self.refused(photo, "2 things")
        e = build_map(photo, square_mm=SIDE, square_at=(419, 229))
        side = np.sqrt(by_meaning(e, "face")[0].area_px) * e.mm_per_px
        assert side == pytest.approx(16, abs=0.15)
        self.refused(photo, "no printed square at", square_at=(320, 30))

    def test_square_cut_off_covered_or_touched(self) -> None:
        self.refused(render(WASHER, square=(52, 0, 0)), "no printed square")
        self.refused(render([*WASHER, (disc(9, 10, 3), PAPER)]),
                     "no printed square")
        self.refused(render([*WASHER, (disc(18, 2, 2), PAPER)]),
                     "no printed square")
        self.refused(render([*WASHER, (block(4, 2, 6, 8), PART)]),
                     "no printed square|lies against")

    def test_too_much_tilt(self) -> None:
        self.refused(render(WASHER, 32, 200), "narrower one way")

    def test_a_part_beyond_the_photo_stays_cut_off(self) -> None:
        # Straightening leaves room round the photo; the part must not seem
        # to end there.
        photo = render([(block(-50, 0, 30, 18), PART)], 10, 90, bend=0.1)
        face = by_meaning(build_map(photo, square_mm=SIDE), "face")[0]
        assert face.touches_frame

    def test_wrong_numbers(self) -> None:
        photo = render(WASHER)
        for side in (0.0, -3.0, float("nan")):
            with pytest.raises(ValueError, match="positive"):
                build_map(photo, square_mm=side)
        with pytest.raises(ValueError, match="not both"):
            build_map(photo, square_mm=SIDE, mm_per_px=0.1)
        with pytest.raises(ValueError, match="missing"):
            build_map(photo, square_at=(1, 1))

    def test_a_damaged_map(self) -> None:
        data = build_map(render(WASHER), square_mm=SIDE).to_dict()
        data["square"]["size"][0] += 1
        with pytest.raises(ValueError, match="damaged"):
            EvidenceMap.from_dict(data)


def test_a_light_square_on_dark() -> None:
    dark = 255 - render(WASHER, 8, 100)
    assert len(find_square(dark).corners) == 4
    assert washer(dark)[0] == pytest.approx(19.12, abs=0.2)

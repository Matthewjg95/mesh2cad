"""Photo primitive map: proposals, corrections, and intent from them.

All photos here are SYNTHETIC: drawn, blurred and given noise. They show
that the logic holds, not how it does on a real photo.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage

from mra.core import FeatureType
from mra.photo import EvidenceMap, build_map, draw_overlay, map_to_intent
from mra.photo.__main__ import main

W, H, SCALE = 400, 300, 0.2   # px, px, mm per px
BACKGROUND, PART = 40, 200
PLATE = [(50.3, 40.6), (350.8, 40.6), (350.8, 180.2), (220.4, 180.2),
         (220.4, 250.7), (50.3, 250.7)]     # an L
HOLES = [(100.25, 90.5, 20.3), (300.6, 110.2, 14.8)]
WINDOW = (90.4, 170.3, 170.6, 215.7)


def photo(*, plate=PLATE, holes=HOLES, window=WINDOW, marks=(),
          part=PART, background=BACKGROUND, seed=1) -> np.ndarray:
    """``marks``: (kind, box or points, grey), painted last with ImageDraw."""
    k = 8
    image = Image.new("L", (W * k, H * k), background)
    d = ImageDraw.Draw(image)
    d.polygon([(x * k, y * k) for x, y in plate], fill=part)
    for x, y, r in holes:
        d.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k],
                  fill=background)
    if window:
        d.rectangle([v * k for v in window], fill=background)
    for kind, box, grey in marks:
        getattr(d, kind)((np.asarray(box) * k).ravel().tolist(), fill=grey)
    a = np.asarray(image, dtype=float).reshape(H, k, W, k).mean(axis=(1, 3))
    a = ndimage.gaussian_filter(a, 0.8)
    a += np.random.default_rng(seed).normal(0, 3, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def by_meaning(evidence, meaning):
    return [r for r in evidence.regions if r.meaning == meaning]


def confirm_all(evidence) -> None:
    for r in evidence.regions:
        if r.meaning not in ("unknown", "outside"):
            evidence.confirm(r.region_id)


def features(result, kind):
    return [f for f in result.features if f.feature_type == kind]


def material(result) -> np.ndarray:
    """Where the intent claims material, for comparing with the truth."""
    k = 4
    image = Image.new("1", (W * k, H * k), 0)
    d = ImageDraw.Draw(image)

    def px(points):
        return [((p[0] / SCALE + 50.3) * k, (250.7 - p[1] / SCALE) * k)
                for p in points]

    for f in result.features:
        p = f.params
        if f.feature_type == FeatureType.EXTRUSION:
            d.polygon(px(p["profile"]), fill=1)
    for f in result.features:
        p = f.params
        if f.feature_type == FeatureType.HOLE:
            (x, y), r = px([p["center"]])[0], p["diameter"] / 2 / SCALE * k
            d.ellipse([x - r, y - r, x + r, y + r], fill=0)
        elif f.feature_type == FeatureType.CONNECTOR_CUTOUT:
            d.polygon(px(p["outline"]), fill=0)
    return np.asarray(image)


def truth(plate=PLATE, holes=HOLES, window=WINDOW) -> np.ndarray:
    k = 4
    image = Image.new("1", (W * k, H * k), 0)
    d = ImageDraw.Draw(image)
    d.polygon([(x * k, y * k) for x, y in plate], fill=1)
    for x, y, r in holes:
        d.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], fill=0)
    if window:
        d.rectangle([v * k for v in window], fill=0)
    return np.asarray(image)


def iou(a, b) -> float:
    return float((a & b).sum() / (a | b).sum())


class TestProposals:
    @pytest.mark.parametrize("part,background", [(200, 40), (60, 230)])
    def test_clean_photo(self, part, background) -> None:
        e = build_map(photo(part=part, background=background))
        assert sorted(r.meaning for r in e.regions) == [
            "face", "hole", "hole", "outside", "window"]
        assert {r.status for r in e.regions} == {"proposed"}
        for (x, y, radius), r in zip(
                HOLES, sorted(by_meaning(e, "hole"),
                              key=lambda r: r.circle["x"])):
            assert r.circle["x"] == pytest.approx(x, abs=0.15)
            assert r.circle["y"] == pytest.approx(y, abs=0.15)
            assert r.circle["radius"] == pytest.approx(radius, abs=0.15)
            assert r.confidence <= 0.8 and "face" in r.alternatives

    def test_no_part(self) -> None:
        with pytest.raises(ValueError, match="no part found"):
            build_map(np.full((60, 60), 90, dtype=np.uint8))

    def test_noise_makes_no_regions(self) -> None:
        for seed in range(5):
            assert len(build_map(photo(seed=seed)).regions) == 5

    def test_every_pixel_belongs_to_one_region_at_most(self) -> None:
        e = build_map(photo(marks=[("ellipse", (240, 60, 270, 90), 120)]))
        total = sum(r.mask(H, W).astype(int) for r in e.regions)
        assert total.max() == 1 and total.mean() > 0.99
        for r in e.regions:
            assert r.area_px == r.mask(H, W).sum()


class TestNothingIsInvented:
    def test_without_a_person_there_is_no_geometry(self) -> None:
        e = build_map(photo(), mm_per_px=SCALE)
        with pytest.raises(ValueError, match="confirm the face"):
            map_to_intent(e)
        e.confirm(by_meaning(e, "face")[0].region_id)
        result = map_to_intent(e)
        assert [f.feature_type for f in result.features] == [
            FeatureType.EXTRUSION]
        assert sum("not confirmed" in q.text for q in result.questions) == 3

    def test_scale_is_needed(self) -> None:
        e = build_map(photo())
        confirm_all(e)
        with pytest.raises(ValueError, match="scale is unknown"):
            map_to_intent(e)

    def test_depth_stays_open(self) -> None:
        e = build_map(photo(), mm_per_px=SCALE)
        confirm_all(e)
        result = map_to_intent(e)
        assert result.features[0].params["height"] is None
        for f in result.features[1:]:
            assert f.params["depth"] is None and f.params["through"] is None
        assert sum("go through" in q.text for q in result.questions) == 3

    def test_part_cut_off_by_the_frame(self) -> None:
        plate = [(-5, 40), (300, 40), (300, 250), (-5, 250)]
        e = build_map(photo(plate=plate, holes=[], window=None),
                      mm_per_px=SCALE)
        face = by_meaning(e, "face")[0]
        assert face.touches_frame and face.confidence < 0.5
        e.confirm(face.region_id)
        with pytest.raises(ValueError, match="cut off"):
            map_to_intent(e)

    def test_shadow_over_the_edge_is_flagged_then_repaired(self) -> None:
        # Half dark, on the right end of the plate and across its edge.
        e = build_map(photo(marks=[("rectangle", (330, 70, 351, 130), 115)]),
                      mm_per_px=SCALE)
        shadow = by_meaning(e, "unknown")
        assert len(shadow) == 1
        confirm_all(e)
        flagged = map_to_intent(e)
        assert flagged.features[0].params["uncertain_sides"]
        assert any("outline run along" in q.text for q in flagged.questions)
        before = iou(material(flagged), truth())

        e.relabel(shadow[0].region_id, "face")
        fixed = map_to_intent(e)
        assert fixed.features[0].params["uncertain_sides"] == []
        after = iou(material(fixed), truth())
        assert before < 0.98 < 0.99 < after

    def test_boss_asks_for_its_height(self) -> None:
        e = build_map(photo(), mm_per_px=SCALE)
        confirm_all(e)
        e.relabel(by_meaning(e, "hole")[0].region_id, "boss")
        result = map_to_intent(e)
        assert len(features(result, FeatureType.HOLE)) == 1
        assert not features(result, FeatureType.BOSS)
        assert any("is a boss" in q.text for q in result.questions)


class TestCorrections:
    def test_measured_sizes(self) -> None:
        e = build_map(photo(), mm_per_px=SCALE)
        confirm_all(e)
        result = map_to_intent(e)
        profile = result.features[0].params["profile"]
        assert len(profile) == 6
        assert np.ptp(profile, axis=0) == pytest.approx(
            [300.5 * SCALE, 210.1 * SCALE], abs=0.05)
        hole = min(features(result, FeatureType.HOLE),
                   key=lambda f: f.params["center"][0])
        assert hole.params["diameter"] == pytest.approx(40.6 * SCALE, abs=0.05)
        assert hole.params["center"][:2] == pytest.approx(
            [49.95 * SCALE, 160.2 * SCALE], abs=0.05)
        window = features(result, FeatureType.CONNECTOR_CUTOUT)[0]
        assert window.params["width"] == pytest.approx(80.2 * SCALE, abs=0.06)
        assert window.params["height"] == pytest.approx(45.4 * SCALE, abs=0.06)
        source = hole.provenance[0]
        assert source["kind"] == "photo_region"
        assert source["image_sha256"] == e.image_sha256
        assert source["set_by"] == "auto" and hole.user_resolved

    def test_corners(self) -> None:
        """A sharp corner stays one point, a real bevel stays a bevel."""
        for legs, corners in ((0, 4), (12, 5), (30, 5)):
            plate = [(60.3, 50.4), (300.7 - legs, 50.4), (300.7, 50.4 + legs),
                     (300.7, 220.6), (60.3, 220.6)]
            e = build_map(photo(plate=plate, holes=[], window=None))
            shape = np.asarray(by_meaning(e, "face")[0].outline)
            assert len(shape) == corners, legs
            for p in dict.fromkeys(plate):
                off = np.hypot(*(shape - p).T).min()
                # Beside a short bevel only one of the two sides is fitted.
                assert off < (0.3 if legs != 12 else 2.0), (legs, p, off)

    def test_corrected_maps_reconstruct_better(self) -> None:
        """Three labelled cases in which taking every proposal is wrong."""
        dot = (240.0, 60.0, 270.0, 90.0)
        grey_hole = (285.8, 95.4, 315.4, 125.0)
        cases = {
            "black dot on the face": (
                [("ellipse", dot, BACKGROUND)], HOLES, (255, 75), "face"),
            "hole with something grey behind it": (
                [("ellipse", grey_hole, 120)], HOLES, (300, 110), "hole"),
            "black label on the face": (
                [("rectangle", (240, 140, 300, 165), BACKGROUND)], HOLES,
                (270, 152), "face"),
        }
        for name, (marks, holes, (x, y), meaning) in cases.items():
            e = build_map(photo(marks=marks), mm_per_px=SCALE)
            confirm_all(e)
            before = iou(material(map_to_intent(e)), truth(holes=holes))
            hit = [r for r in e.regions if r.mask(H, W)[y, x]]
            assert len(hit) == 1, name
            e.relabel(hit[0].region_id, meaning)
            after = iou(material(map_to_intent(e)), truth(holes=holes))
            print(f"{name}: {before:.4f} -> {after:.4f}")
            assert after > before + 0.005 and after > 0.99, name

    def test_impossible_corrections(self) -> None:
        e = build_map(photo())
        window = by_meaning(e, "window")[0].region_id
        with pytest.raises(ValueError, match="no circle"):
            e.relabel(window, "hole")
        with pytest.raises(ValueError, match="unknown meaning"):
            e.relabel(window, "slot")
        with pytest.raises(KeyError, match="no region 99"):
            e.relabel(99, "face")
        e.relabel(window, "unknown")
        with pytest.raises(ValueError, match="is unknown"):
            e.confirm(window)


class TestFiles:
    def test_json_round_trip(self, tmp_path) -> None:
        e = build_map(photo(), name="plate.png", mm_per_px=SCALE)
        confirm_all(e)
        e.relabel(by_meaning(e, "window")[0].region_id, "unknown")
        e.save(tmp_path / "m.json")
        again = EvidenceMap.load(tmp_path / "m.json")
        assert again.to_dict() == e.to_dict()
        assert by_meaning(again, "unknown")[0].proposed == "window"
        raw = json.loads((tmp_path / "m.json").read_text())
        assert {r["primitive"] for r in raw["regions"]} == {
            "plane", "cylinder", None}

    @pytest.mark.parametrize("change", [
        lambda d: d.update(schema_version=2),
        lambda d: d.update(kind="other"),
        lambda d: d.update(mm_per_px=-1),
        lambda d: d["regions"][0].update(meaning="gear"),
        lambda d: d["regions"][0].update(confidence=2),
        lambda d: d["regions"][0].update(status="sure"),
        lambda d: d["regions"][0].update(runs=[[5, 0, W + 1]]),
        lambda d: d["regions"][1].update(region_id=1),
    ])
    def test_bad_files_are_refused(self, change) -> None:
        data = json.loads(json.dumps(build_map(photo()).to_dict()))
        change(data)
        with pytest.raises(ValueError):
            EvidenceMap.from_dict(data)

    def test_overlay_tells_states_apart(self) -> None:
        grey = photo()
        e = build_map(grey)
        proposed = np.asarray(draw_overlay(grey, e))
        confirm_all(e)
        assert (np.asarray(draw_overlay(grey, e)) != proposed).any()
        assert proposed.shape[0] >= H and proposed.shape[1] > W
        with pytest.raises(ValueError, match="size"):
            draw_overlay(grey[:-1], e)

    def test_command_line(self, tmp_path, capsys) -> None:
        shot, out = tmp_path / "p.png", tmp_path / "m.json"
        dot = [("ellipse", (240, 60, 270, 90), BACKGROUND)]
        Image.fromarray(photo(marks=dot)).save(shot)
        assert main(["map", str(shot), "-o", str(out),
                     "--mm-per-px", "0.2"]) == 0
        first = out.with_suffix(".png").read_bytes()
        e = EvidenceMap.load(out)
        wrong = [r for r in e.regions if r.mask(H, W)[75, 255]][0].region_id
        ids = [str(r.region_id) for r in e.regions
               if r.meaning != "outside" and r.region_id != wrong]
        assert main(["confirm", str(out), *ids]) == 0
        assert main(["set", str(out), str(wrong), "face",
                     "--photo", str(shot)]) == 0
        assert out.with_suffix(".png").read_bytes() != first
        capsys.readouterr()
        assert main(["intent", str(out)]) == 0
        text = capsys.readouterr().out
        assert text.count("hole: diameter") == 2
        assert "60.1" in text and "How thick" in text
        # Another photo, or a region that is not there: refused, unchanged.
        saved = out.read_bytes()
        Image.fromarray(photo(seed=9)).save(shot)
        assert main(["confirm", str(out), "1", "--photo", str(shot)]) == 2
        assert main(["confirm", str(out), "77"]) == 2
        assert out.read_bytes() == saved

    def test_the_photo_is_never_overwritten(self, tmp_path, capsys) -> None:
        shot = tmp_path / "part.png"
        Image.fromarray(photo()).save(shot)
        before = shot.read_bytes()
        assert main(["map", str(shot), "-o", str(tmp_path / "part.json")]) == 2
        assert "another name" in capsys.readouterr().err
        assert shot.read_bytes() == before
        assert not (tmp_path / "part.json").exists()

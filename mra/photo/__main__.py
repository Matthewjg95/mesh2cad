"""Command line: ``python -m mra.photo``.

    map PHOTO -o MAP.json [--mm-per-px S]   propose, writes MAP.png too
        or --square-mm SIDE [--square-at X Y]   scale and tilt from a printed
                                            square beside the part
    show MAP.json                           list the regions
    confirm MAP.json ID [ID ...]            agree with a proposal
    set MAP.json ID MEANING                 correct one, 'unknown' included
    round MAP.json ID [ID ...]              it is a circle, glints or not
    intent MAP.json                         what the confirmed regions give
    step MAP.json -o PART.step --thickness MM [--through ID ...]
         [--depth ID=MM ...] [--leave-out ID ...]   the editable solid
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from mra.photo.arcs import arc_circle, path_circle
from mra.photo.evidence import MEANINGS, EvidenceMap, build_map, image_digest
from mra.photo.hypotheses import map_to_intent
from mra.photo.overlay import draw_overlay
from mra.photo.square import length_doubt, redraw


def read_grey(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        # Phones store the turn of the camera beside the pixels.
        return np.asarray(ImageOps.exif_transpose(image).convert("L"))


def _picture(map_path: Path, photo: Path) -> Path:
    """Where the picture of a map goes: never onto the photo itself."""
    picture = map_path.with_suffix(".png")
    if picture.resolve() == photo.resolve():
        raise ValueError(f"the picture of this map would replace the photo "
                         f"{photo.name}; give the map another name")
    return picture


def _as_mapped(grey: np.ndarray, evidence: EvidenceMap) -> np.ndarray:
    """The picture that the coordinates of the map belong to."""
    return redraw(grey, evidence.square)[0] if evidence.square else grey


def _show(evidence: EvidenceMap) -> None:
    for r in evidence.regions:
        size = f"{r.area_px} px"
        if r.circle:
            size += f", diameter {2 * r.circle['radius']:.1f} px"
            if evidence.mm_per_px:
                size += f" = {2 * r.circle['radius'] * evidence.mm_per_px:.2f} mm"
        print(f"{r.region_id:3}  {r.meaning:12} {r.status:10} "
              f"{r.confidence:.2f}  {size}  ({r.reason})")


def _sides(path: dict[str, np.ndarray]) -> str:
    """What an outline is made of, with the radii a person can check."""
    corners, bulges = path["corners"], path["bulges"]
    circle = path_circle(corners, bulges)
    if circle is not None:
        return f"round, diameter {2 * circle[1]:.2f} mm"
    text = f"{len(corners)} sides"
    radii = [f"{arc_circle(a, b, h)[1]:.2f}" for a, b, h in zip(
        corners, np.roll(corners, -1, axis=0), bulges) if h]
    if radii:
        text += f", {len(radii)} of them arcs of radius {', '.join(radii)} mm"
    return text


def _depth(text: str) -> tuple[int, float]:
    region, _, depth = text.partition("=")
    try:
        return int(region), float(depth)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not ID=MM, such as 4=2.5") from None


def _step(evidence: EvidenceMap, a: argparse.Namespace) -> int:
    # The CAD kernel is large; the other commands do without it.
    from mra.export.step import export_step, import_step
    from mra.photo.solid import build_photo_solid
    from mra.validation.checks import validate_shape

    if a.out.suffix.lower() not in (".step", ".stp"):
        raise ValueError("the solid is a .step file")
    depths = dict(a.depth)
    if len(depths) != len(a.depth):
        raise ValueError("a region has two depths")
    solid = build_photo_solid(evidence, a.thickness, through=a.through,
                              depths=depths, leave_out=a.leave_out)
    # Written beside the target and read back, so that a file under the
    # wanted name is always a sound one.
    draft = a.out.with_name(a.out.stem + ".draft.step")
    try:
        export_step(solid.shape, draft)
        again = validate_shape(import_step(draft))
        if not again.ready_for_export or abs(
                again.volume - solid.report.volume) > 1e-4 * again.volume:
            raise RuntimeError("the STEP file does not hold the solid")
        draft.replace(a.out)
    finally:
        draft.unlink(missing_ok=True)
    base, *openings = solid.intent.features
    w, h = np.ptp(base.params["profile"], axis=0)
    print(f"plate {w:.2f} x {h:.2f} x {a.thickness:.2f} mm, "
          f"{_sides(base.params['path'])}")
    for f in openings:
        p = f.params
        size = (f"hole diameter {p['diameter']:.2f} mm" if "diameter" in p
                else f"window {p['width']:.2f} x {p['height']:.2f} mm, "
                     f"{_sides(p['path'])}")
        depth = "through" if p["through"] else f"{p['depth']:.2f} mm deep"
        print(f"{size}, {depth} (region {f.provenance[0]['region_id']})")
    for i in sorted(set(a.leave_out)):
        print(f"left out: region {i} ({evidence.region(i).meaning})")
    print(f"one pixel is {evidence.mm_per_px:.3f} mm; {a.out} holds "
          f"{again.volume:.0f} mm3")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mra.photo", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("map")
    p.add_argument("photo", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--mm-per-px", type=float)
    p.add_argument("--square-mm", type=float, metavar="SIDE",
                   help="side of a printed square beside the part, measured "
                        "on the print")
    p.add_argument("--square-at", type=float, nargs=2, metavar=("X", "Y"),
                   help="a point of the photo inside that square, when "
                        "something else could be it")
    for name in ("show", "confirm", "round", "set", "intent"):
        p = sub.add_parser(name)
        p.add_argument("map", type=Path)
        if name in ("confirm", "round"):
            p.add_argument("id", type=int, nargs="+")
        if name == "set":
            p.add_argument("id", type=int)
            p.add_argument("meaning", choices=list(MEANINGS))
        if name in ("confirm", "round", "set"):
            p.add_argument("--photo", type=Path,
                           help="the photo, to draw the picture again")
    p = sub.add_parser("step")
    p.add_argument("map", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--thickness", type=float, required=True, metavar="MM",
                   help="measured on the part")
    p.add_argument("--through", type=int, nargs="+", default=[], metavar="ID",
                   help="openings that go through")
    p.add_argument("--depth", type=_depth, nargs="+", default=[],
                   metavar="ID=MM", help="measured depth of a blind opening")
    p.add_argument("--leave-out", type=int, nargs="+", default=[],
                   metavar="ID", help="regions that give no geometry")
    a = parser.parse_args(argv)
    try:
        if a.command == "map":
            if a.out.suffix.lower() != ".json":
                raise ValueError("the map is a .json file")
            picture = _picture(a.out, a.photo)
            grey = read_grey(a.photo)
            evidence = build_map(grey, name=a.photo.name,
                                 mm_per_px=a.mm_per_px, square_mm=a.square_mm,
                                 square_at=a.square_at)
            evidence.save(a.out)
            draw_overlay(_as_mapped(grey, evidence), evidence).save(picture)
            if evidence.square:
                q = evidence.square
                x, y = np.mean(q["corners"], axis=0)
                print(f"printed square at {x:.0f} {y:.0f}: one pixel is "
                      f"{evidence.mm_per_px:.4f} mm; it was seen "
                      f"{100 * (1 - q['squeeze']):.1f} % narrower one way")
                face = next(r for r in evidence.regions if r.meaning == "face")
                doubt = 100 * length_doubt(q, face.polygon())
                print(f"lens: {100 * q['lens']:.1f} % at the corner of the "
                      f"photo, taken out; that leaves {doubt:.1f} % of doubt "
                      "about lengths at the part" if q["lens"] else
                      "lens: the square is too small to tell its bend; "
                      "nothing taken out")
                print(f"its sides are straight to {q['bend_px']:.1f} px")
            _show(evidence)
            return 0
        evidence = EvidenceMap.load(a.map)
        if a.command in ("confirm", "round", "set"):
            grey = None
            if a.photo:
                picture = _picture(a.map, a.photo)
                grey = read_grey(a.photo)
                if image_digest(grey) != evidence.image_sha256:
                    raise ValueError("this is not the photo of this map")
            if a.command == "confirm":
                for i in a.id:
                    evidence.confirm(i)
            elif a.command == "round":
                for i in a.id:
                    r = evidence.make_round(i)
                    print(f"region {i}: {r.reason}")
            else:
                evidence.relabel(a.id, a.meaning)
            evidence.save(a.map)
            if grey is not None:
                draw_overlay(_as_mapped(grey, evidence),
                             evidence).save(picture)
        if a.command == "step":
            return _step(evidence, a)
        if a.command == "intent":
            result = map_to_intent(evidence)
            for f in result.features:
                p = f.params
                if "diameter" in p:
                    text = (f"diameter {p['diameter']:.2f} mm at "
                            f"{p['center'][0]:.2f}, {p['center'][1]:.2f}")
                else:
                    w, h = np.ptp(p.get("profile", p.get("outline")),
                                  axis=0)[:2]
                    text = f"{w:.2f} x {h:.2f} mm, {_sides(p['path'])}"
                print(f"{f.feature_type.value}: {text} "
                      f"(region {f.provenance[0]['region_id']})")
            for q in result.questions:
                print(f"? {q.text}")
        else:
            _show(evidence)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        print(f"error: {error.args[0] if error.args else error}",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

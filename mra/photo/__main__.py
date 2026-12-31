"""Command line: ``python -m mra.photo``.

    map PHOTO -o MAP.json [--mm-per-px S]   propose, writes MAP.png too
    show MAP.json                           list the regions
    confirm MAP.json ID [ID ...]            agree with a proposal
    set MAP.json ID MEANING                 correct one, 'unknown' included
    intent MAP.json                         what the confirmed regions give
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from mra.photo.evidence import MEANINGS, EvidenceMap, build_map, image_digest
from mra.photo.hypotheses import map_to_intent
from mra.photo.overlay import draw_overlay


def read_grey(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        # Phones store the turn of the camera beside the pixels.
        return np.asarray(ImageOps.exif_transpose(image).convert("L"))


def _show(evidence: EvidenceMap) -> None:
    for r in evidence.regions:
        size = f"{r.area_px} px"
        if r.circle:
            size += f", diameter {2 * r.circle['radius']:.1f} px"
            if evidence.mm_per_px:
                size += f" = {2 * r.circle['radius'] * evidence.mm_per_px:.2f} mm"
        print(f"{r.region_id:3}  {r.meaning:12} {r.status:10} "
              f"{r.confidence:.2f}  {size}  ({r.reason})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mra.photo", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("map")
    p.add_argument("photo", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)
    p.add_argument("--mm-per-px", type=float)
    for name in ("show", "confirm", "set", "intent"):
        p = sub.add_parser(name)
        p.add_argument("map", type=Path)
        if name == "confirm":
            p.add_argument("id", type=int, nargs="+")
        if name == "set":
            p.add_argument("id", type=int)
            p.add_argument("meaning", choices=list(MEANINGS))
        if name in ("confirm", "set"):
            p.add_argument("--photo", type=Path,
                           help="the photo, to draw the picture again")
    a = parser.parse_args(argv)
    try:
        if a.command == "map":
            if a.out.suffix.lower() != ".json":
                raise ValueError("the map is a .json file")
            grey = read_grey(a.photo)
            evidence = build_map(grey, name=a.photo.name,
                                 mm_per_px=a.mm_per_px)
            evidence.save(a.out)
            draw_overlay(grey, evidence).save(a.out.with_suffix(".png"))
            _show(evidence)
            return 0
        evidence = EvidenceMap.load(a.map)
        if a.command in ("confirm", "set"):
            grey = None
            if a.photo:
                grey = read_grey(a.photo)
                if image_digest(grey) != evidence.image_sha256:
                    raise ValueError("this is not the photo of this map")
            if a.command == "confirm":
                for i in a.id:
                    evidence.confirm(i)
            else:
                evidence.relabel(a.id, a.meaning)
            evidence.save(a.map)
            if grey is not None:
                draw_overlay(grey, evidence).save(a.map.with_suffix(".png"))
        if a.command == "intent":
            result = map_to_intent(evidence)
            for f in result.features:
                p = f.params
                if "diameter" in p:
                    text = (f"diameter {p['diameter']:.2f} mm at "
                            f"{p['center'][0]:.2f}, {p['center'][1]:.2f}")
                else:
                    shape = p.get("profile", p.get("outline"))
                    w, h = np.ptp(shape, axis=0)[:2]
                    text = f"{w:.2f} x {h:.2f} mm, {len(shape)} corners"
                print(f"{f.feature_type.value}: {text} "
                      f"(region {f.provenance[0]['region_id']})")
            for q in result.questions:
                print(f"? {q.text}")
        else:
            _show(evidence)
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error.args[0] if error.args else error}",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

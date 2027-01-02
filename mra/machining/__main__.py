"""python -m mra.machining PART.step [--out DIR]

Exit code 0: can be milled and drilled. 1: cannot. 2: no usable solid.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import groupby
from pathlib import Path

from mra.export.step import import_step
from mra.machining.review import MachiningReview, review_shape


def _axis(v: list[float]) -> str:
    for i, name in enumerate("XYZ"):
        if abs(v[i]) > 0.9999:
            return ("+" if v[i] > 0 else "-") + name
    return "(" + ", ".join(f"{x:.2f}" for x in v) + ")"


def describe(review: MachiningReview) -> str:
    size = " x ".join(f"{x:.1f}" for x in review.size)
    lines = [("CAN BE MADE" if review.can_be_made else "CANNOT BE MADE")
             + f" by 3-axis milling and drilling ({size} mm)"]
    if review.setups:
        lines.append(f"Clamped {len(review.setups)} time(s), tool from "
                     + ", ".join(_axis(v) for v in review.setups))
    if review.smallest_mill:
        lines.append(f"Smallest end mill needed: {review.smallest_mill:g} mm")
    first = 1
    for (_, text), same in groupby(review.findings,
                                   lambda f: (f.level, f.text)):
        group = list(same)
        last = first + len(group) - 1
        at = ", ".join(f"{x:.1f}" for x in group[0].place)
        number = f"{first}" if last == first else f"{first} to {last}"
        lines.append(f"{number}. [{group[0].level}] {text}, at ({at})"
                     + (" and the like" if last > first else "")
                     + f". Better: {group[0].advice}.")
        first = last + 1
    lines.append(f"Faults under {review.tolerance:.2f} mm stay unseen. Tool "
                 "and wall limits are assumed, not from your shop. Only flat end "
                 "mills and drills are tried, no T-slot or dovetail cutters. "
                 "Clamping, threads and tolerances are not checked.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m mra.machining",
        description="Can this STEP part be milled and drilled?")
    p.add_argument("step", type=Path)
    p.add_argument("--out", type=Path,
                   help="folder for the report (JSON) and a picture (PNG)")
    args = p.parse_args(argv)
    try:
        shape = import_step(args.step)
        review = review_shape(shape)
    except (OSError, RuntimeError, ValueError) as err:
        print(f"{args.step.name}: {err}", file=sys.stderr)
        return 2
    print(describe(review))
    if args.out:
        from mra.machining.picture import draw
        from mra.machining.shape import read_part

        args.out.mkdir(parents=True, exist_ok=True)
        name = args.step.stem
        (args.out / f"{name}_machining.json").write_text(
            json.dumps(review.as_dict(), indent=1), encoding="utf-8")
        draw(read_part(shape), review, args.out / f"{name}_machining.png")
        print(f"Report and picture in {args.out}")
    return 0 if review.can_be_made else 1


if __name__ == "__main__":
    sys.exit(main())

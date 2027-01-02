# Can this part be milled and drilled?

```bash
python -m mra.machining PART.step [--out DIR]
```

Exit code 0: yes (it may still list costly places). 1: no. 2: not one closed
solid. With `--out`: a JSON report and a picture, red for "cannot", orange
for "costs extra", with the numbers of the printed list.

## How it decides

1. **Holes.** A full round hole with a straight way in goes to a drill.
   Deeper than 10 x its width is refused, over 4 x is costly, and so is a
   start on a slope of more than 10 degrees.
2. **End mills.** The part is seen as a height map from both sides of its
   three main axes and of up to six slanted ones. Flat mills of 10 to 1 mm go
   as deep as mill, shank and collet nut allow (4 x the diameter, 8 x is
   costly). Surface that stays covered or uncut is reported. A mill wider
   than an inside corner is never counted for that corner.
3. **Inside corners without a radius** are read from the exact edges. They
   are fine when the flat end of a mill can make them, as on an open step.
4. **Walls** under 0.8 mm are costly, under 0.5 mm refused.
5. It picks few clampings that reach everything; more than two are costly.

All limits are in `mra/machining/limits.py`. They are assumed from public
design guides ([Hubs](https://www.hubs.com/knowledge-base/how-design-parts-cnc-machining/),
[Protolabs](https://www.protolabs.com/media/3bjotobs/pl_cnc_cost_reduction_tips_en.pdf)),
not from one shop.

## What was tried

- 30 drawn parts, most in pairs that differ in one thing: 16 good ones pass,
  14 bad ones are refused for the expected reason.
- A 10 mm mill in a square pocket leaves (4 - pi) r^2 in the corners, within
  10 % on a 0.1 mm grid.
- The sensor mounts of the PlatypusOne repository: A2, drawn for milling,
  passes. The print version of A0 and cassette C are refused for hex and
  square pockets without radii. A0 for milling is refused for a 0.3 mm wall
  beside a window; A1 no longer has it.

No part was machined and no shop was asked because of these answers.

## What it does not know

- Faults smaller than the printed tolerance: 0.25 mm for parts up to about
  120 mm across, growing with size (1 mm at 500 mm).
- T-slot, dovetail and ball cutters, threads, 5 axes, turning, wire cutting.
- How to hold the part, vibration, tolerances, material.
- The drill chuck hitting a tall wall beside a hole, and the depth of a
  counterbore above it.

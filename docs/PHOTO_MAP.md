# Photo primitive map (experiment, issue #1)

Before any CAD is made from a photo, every region of it gets a label that a person can correct. Only confirmed regions
become geometry. So far: the map, the correction, the way into design intent, and a STEP file from it.

## Use

```bash
python -m mra.photo map part.jpg -o part.json --square-mm 20     # proposes; also draws part.png
python -m mra.photo confirm part.json 1 4 5                      # these are right
python -m mra.photo set part.json 3 face --photo part.jpg        # 3 is a black dot, not a hole
python -m mra.photo set part.json 7 unknown                      # cannot be told from this photo
python -m mra.photo round part.json 1 4                          # these are circles, in spite of a glint
python -m mra.photo intent part.json                             # features, and what is still open
python -m mra.photo step part.json -o part.step --thickness 4 --through 4 --depth 5=1.5   # the editable solid
```

`step` needs the thickness and, for every opening, either `--through ID` or `--depth ID=MM`, all measured on the part.
It writes nothing while a region is undecided; `--leave-out ID` drops one on purpose. The seen face is at Z = thickness.
Holes, round parts, slot ends and rounded corners are real cylinders, all other walls flat faces. Before the file gets its name it is read back and its volume is
compared with the same shape worked out in the plane.

With `--photo` the picture is drawn again; a different photo is refused.

**The photo:** one flat part, seen square-on, all of it in the frame, on a plain background that is clearly lighter or
darker. Scale, in one of two ways:

- `--square-mm SIDE`: a printed square lies flat beside the part, with paper all round it. Measure its side on the print;
  a printer may scale. The photo must be whole, not cropped. The program takes out the bend of the lens and the tilt, and
  the map then shows the straightened photo. If something else could be the square, it asks for `--square-at X Y`.
- `--mm-per-px S`: the scale by hand, for a photo taken square-on with a lens that does not bend.

## Labels

| Meaning | Primitive | Proposed by the program |
|---|---|---|
| `face` | plane | the largest evenly lit region |
| `hole` | cylinder | round and as dark as the background, at most 0.80 sure |
| `window` | plane | the same, but not round |
| `countersink`, `boss`, `dome`, `blend` | cone, cylinder, sphere, torus | never, only by a person |
| `unknown` | none | shadow, glare, a slope, something in front |
| `outside` | none | background up to the frame |

`outline` holds the corners and `bulges` one number for the side that starts at each: 0 is straight, otherwise an arc
with `tan(sweep / 4)`, as in DXF. Two corners with two bulges of 1 are a full circle.

The JSON holds for each region the pixels, outline and circle in source-image coordinates, the confidence and its
reason, other possible meanings, who set the label, and what was first proposed. The outlines are the silhouette edge
(`face`) and the feature edges (openings).

## What it does not make up

- One photo cannot tell a hole from a black dot. The program says so, and nothing counts until a person confirms it.
- Thickness, depth and "goes through" stay empty and come back as questions. `countersink`, `boss`, `dome` and `blend`
  give only a question, no feature.
- Outline sides beside an unknown region are listed in `uncertain_sides`. Relabel the region as `face` or `outside`,
  or take the photo again.
- A part cut off by the frame gives no intent.
- Arcs are only claimed between straight sides, or as a full circle. An ellipse, a free curve or arcs side by side stay a
  polygon, and so does a side that bends by less than 10 degrees: a lens does that too.
- An edge with glints is not called round by the program. It says how far the edge strays, and a person decides with
  `round`. More than 15 % of the radius off is refused. A flat or a notch looks the same as a glint here, so look first.
- `step` refuses an outline beside an unknown region, an opening that is not fully on the face, and a second part.

## State on 2026-12-31

Shown on **synthetic** photos only (`tests/test_photo.py`: drawn, blurred, with noise). Overlap of the reconstructed
outline with the truth, taking every proposal as it is and after one correction:

| Case | Before | After |
|---|---|---|
| Black dot on the face | 0.982 | 0.997 |
| Hole with something grey behind it | 0.983 | 0.996 |
| Black label on the face | 0.966 | 0.997 |

Hole sizes and positions came back within 0.15 px in the clean case.

**Photo to STEP** (`tests/test_photo_solid.py`, synthetic): an L-shaped plate with two holes and a window, measured in the
written file, is at most 0.042 mm off at 0.2 mm per pixel. A plate turned by 0 to 89
degrees (180 photos, one run; seven angles stay in the tests) always came back with four sides, at most 0.16 px off.
Before pieces of one side were joined, the plate turned by 30 degrees had 38 faces instead of 7.

**Arcs** (`tests/test_photo_arcs.py`, synthetic, 0.2 mm per px, sizes from the written file or the solid):

| Random drawn parts, any angle | Recognised | Radius off by at most |
|---|---|---|
| 30 slots, 14 to 90 px wide | 30 | 0.09 px (0.02 mm) |
| 96 plates with four rounded corners, radius 6 to 65 px | 95; one radius of 6.5 px came back sharp | 0.48 px (0.10 mm) |
| 30 plates with sharp corners | 30, no arc made up | |

A washer comes back with 4 faces. Ellipses, an egg, 12 and 20 sided plates, bevels of 8 px and bowed sides get no arc.

**One real photo**, tried by hand on 2026-12-31: the washer `scan-0053` in PlatypusOne, 640 x 480 px, camera 8.8 degrees
off square, cropped to the washer, scale from the printed 20 mm square beside it.

| | Calipers | From the photo | Off |
|---|---|---|---|
| Outer diameter | 19.12 mm | 18.72 mm | -0.40 mm |
| Bore | 8.71 mm | 8.42 mm | -0.29 mm |

Four thin glints had to be relabelled as `face`, and both edges called `round`: they stray up to 6 px from a circle,
because of the glints and the tilt. The STEP file then has 4 faces; as polygons it had 50. The sizes did not get better by
that. Without `--square-mm` the larger printed square is taken for the part. The thickness was not measured. This says that the chain runs on a real
photo, not that it is accurate.

## Scale, tilt and lens from a printed square (2027-01-01)

`mra/photo/square.py`. The sides of the square are straight, so their bow in the photo gives the lens (one number); then
four fitted sides give scale and tilt. The result says how much doubt the lens leaves about lengths at the part.

**Synthetic** (`tests/test_photo_square.py`, rays from a tilted camera, washer of 19.12 and 8.71 mm, 0.18 mm per px):

| Scenes | Outer diameter off |
|---|---|
| 60 random: tilt to 18 degrees, lens -10 to +15 % at the corner, square anywhere beside the part (one run, not in the tests) | rms 0.35 %, worst 1.55 % (0.30 mm) |
| One with a lens of 15 %, tilt taken out but not the lens | -5 % (-1.0 mm) |

The stated doubt covered the error in 56 of the 60, twice the doubt in all.

**The same real washer**, now uncropped and without a scale typed in. The three glints were relabelled as `face` and both
edges called `round`, as before:

| | Calipers | Scale by hand | Square, tilt only | Square, tilt and lens |
|---|---|---|---|---|
| Outer diameter | 19.12 mm | 18.72 | 17.58 | 18.73 (-0.39) |
| Bore | 8.71 mm | 8.42 | 8.19 | 8.66 (-0.05) |

Tilt alone made it worse, as PlatypusOne saw with the same photo. The lens (11 % at the corner) was found from the four
sides of the square, which are then straight to 0.2 px instead of 0.5; the washer had no part in it. What is left of the
outer error is more than the lens doubt (0.7 %): the glint on the upper right rim is still cut off. It is one
photo. It is what led to the lens correction, so it is no independent proof; no constant was fitted to it.

**Not corrected:** the seen face lies above the paper and so looks larger by thickness / camera distance, 1 % for 2 mm at
200 mm; a print that is not square or not flat; a lens that needs more than one number or is not centred.
A lone rectangle less than 10 % off square would be taken for the square, so look at the picture.

**Open:** more real photos; the height of the seen face; glints on a rim; ellipses and
free curves (they become polygons); a photographed rounded plate or slot; correcting by touch instead of by command.
The decision gate of issue #1, faster than sketching by hand, needs a person with a stopwatch and real photos and is **not** answered.

**Assumed limits** (constants in `mra/photo/`): 40 grey levels of contrast; edge points within 0.6 px of one line are one
straight side, so a gentler bend is lost; corner radii below 5 px become sharp or a bevel, and up to 7 px they may; a bevel with legs of about 5 px can
come back as a radius of 8; the walls are square to the face, and the scale holds at the seen face;
bevels with legs under about 4 px read as sharp corners; edges blurred over more than about 5 px show up as `unknown`, so scale a soft, very large photo down.

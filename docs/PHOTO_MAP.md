# Photo primitive map (experiment, issue #1)

Before any CAD is made from a photo, every region of it gets a label that a person can correct. Only confirmed regions
become geometry. So far: the map, the correction, the way into design intent, and a STEP file from it.

## Use

```bash
python -m mra.photo map part.jpg -o part.json --mm-per-px 0.08   # proposes; also draws part.png
python -m mra.photo confirm part.json 1 4 5                      # these are right
python -m mra.photo set part.json 3 face --photo part.jpg        # 3 is a black dot, not a hole
python -m mra.photo set part.json 7 unknown                      # cannot be told from this photo
python -m mra.photo intent part.json                             # features, and what is still open
python -m mra.photo step part.json -o part.step --thickness 4 --through 4 --depth 5=1.5   # the editable solid
```

`step` needs the thickness and, for every opening, either `--through ID` or `--depth ID=MM`, all measured on the part.
It writes nothing while a region is undecided; `--leave-out ID` drops one on purpose. The seen face is at Z = thickness.
Holes are real cylinders and walls are flat faces. Before the file gets its name it is read back and its volume is
compared with the same shape worked out in the plane.

With `--photo` the picture is drawn again; a different photo is refused.

**The photo:** one flat part, seen square-on, all of it in the frame, on a plain background that is clearly lighter or
darker. The scale is given by hand for now.

## Labels

| Meaning | Primitive | Proposed by the program |
|---|---|---|
| `face` | plane | the largest evenly lit region |
| `hole` | cylinder | round and as dark as the background, at most 0.80 sure |
| `window` | plane | the same, but not round |
| `countersink`, `boss`, `dome`, `blend` | cone, cylinder, sphere, torus | never, only by a person |
| `unknown` | none | shadow, glare, a slope, something in front |
| `outside` | none | background up to the frame |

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

**One real photo**, tried by hand on 2026-12-31: the washer `scan-0053` in PlatypusOne, 640 x 480 px, camera 8.8 degrees
off square, cropped to the washer, scale from the printed 20 mm square beside it.

| | Calipers | From the photo | Off |
|---|---|---|---|
| Outer diameter (from the area) | 19.12 mm | 18.67 mm | -0.45 mm |
| Bore (from the area) | 8.71 mm | 8.44 mm | -0.27 mm |

Three thin glints on its edge had to be relabelled first. The bore was proposed as `window`, not `hole`, and both circles
became polygons: 50 faces instead of 4. Uncropped, the larger printed square is taken for the part. The square itself
came back with five sides, because one of its edges bends by 1.5 px in the photo. The thickness was not measured. This says that the chain runs on a real
photo, not that it is accurate.

**Open:** more real photos; lens distortion and tilt (not corrected); finding the scale in the photo; curved outlines
(they become polygons, and corner radii below about 6 px become sharp); correcting by touch instead of by command.
The decision gate of issue #1, faster than sketching by hand, needs a person with a stopwatch and real photos and is **not** answered.

**Assumed limits** (constants in `mra/photo/`): 40 grey levels of contrast; edge points within 0.6 px of one line are one
straight side, so a gentler bend is lost; the walls are square to the face, and the scale holds at the seen face;
bevels with legs under about 4 px read as sharp corners; edges blurred over more than about 5 px show up as `unknown`, so scale a soft, very large photo down.

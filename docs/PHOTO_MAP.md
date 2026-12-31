# Photo primitive map (experiment, issue #1)

Before any CAD is made from a photo, every region of it gets a label that a person can correct. Only confirmed regions
become geometry. This is the first part of the experiment: the map, the correction, and the way into design intent.

## Use

```bash
python -m mra.photo map part.jpg -o part.json --mm-per-px 0.08   # proposes; also draws part.png
python -m mra.photo confirm part.json 1 4 5                      # these are right
python -m mra.photo set part.json 3 face --photo part.jpg        # 3 is a black dot, not a hole
python -m mra.photo set part.json 7 unknown                      # cannot be told from this photo
python -m mra.photo intent part.json                             # features, and what is still open
```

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

## State on 2026-12-31

Shown on **synthetic** photos only (`tests/test_photo.py`: drawn, blurred, with noise). Overlap of the reconstructed
outline with the truth, taking every proposal as it is and after one correction:

| Case | Before | After |
|---|---|---|
| Black dot on the face | 0.982 | 0.997 |
| Hole with something grey behind it | 0.983 | 0.996 |
| Black label on the face | 0.966 | 0.997 |

Hole sizes and positions came back within 0.15 px in the clean case.

**Open:** real photos; lens distortion and tilt (not corrected); finding the scale in the photo; curved outlines (they
become polygons); correcting by touch instead of by command; STEP output from the result. The decision gate of issue #1,
faster than sketching by hand, needs a person with a stopwatch and real photos and is **not** answered.

**Assumed limits** (constants in `mra/photo/`): 40 grey levels of contrast; bevels with legs under about 4 px read as
sharp corners; edges blurred over more than about 5 px show up as `unknown`, so scale a soft, very large photo down.

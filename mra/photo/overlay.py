"""The evidence map as a picture: photo, colours, numbers, legend."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mra.photo.evidence import EvidenceMap
from mra.photo.square import from_photo

COLOURS: dict[str, tuple[int, int, int]] = {
    "face": (70, 130, 220),
    "hole": (240, 150, 30),
    "window": (40, 175, 130),
    "countersink": (200, 90, 190),
    "boss": (150, 110, 60),
    "dome": (120, 200, 230),
    "blend": (170, 200, 60),
    "unknown": (225, 50, 50),
}


def draw_overlay(grey: np.ndarray, evidence: EvidenceMap) -> Image.Image:
    """Colour every region; proposed ones are pale and marked with '?'.

    Unknown regions are hatched, so they stand out without colour too.
    """
    if grey.shape != (evidence.height, evidence.width):
        raise ValueError("the photo does not have the size of the map")
    rgb = np.repeat(grey[:, :, None], 3, axis=2).astype(np.float32)
    ys, xs = np.mgrid[:evidence.height, :evidence.width]
    for r in evidence.regions:
        if r.meaning == "outside":
            continue
        mask = r.mask(evidence.height, evidence.width)
        strength = 0.6 if r.status == "confirmed" else 0.35
        if r.meaning == "unknown":
            mask &= (xs + ys) % 8 < 5
            strength = 0.75
        colour = np.asarray(COLOURS[r.meaning], dtype=np.float32)
        rgb[mask] = rgb[mask] * (1 - strength) + colour * strength
    photo = Image.fromarray(rgb.astype(np.uint8))

    shown = [r for r in evidence.regions if r.meaning != "outside"]
    font = ImageFont.load_default(size=13)
    line = 20
    legend_w = 330
    out = Image.new(
        "RGB", (photo.width + legend_w,
                max(photo.height, 40 + line * len(shown))), "white")
    out.paste(photo, (0, 0))
    draw = ImageDraw.Draw(out)
    for r in shown:
        colour = COLOURS[r.meaning]
        if len(r.outline) >= 2:
            loop = [tuple(p) for p in r.polygon()]
            draw.line(loop + loop[:1], fill=colour, width=2)
    if evidence.square:
        corners = from_photo(evidence.square,
                             np.asarray(evidence.square["corners"]))
        loop = [tuple(p) for p in corners]
        draw.line(loop + loop[:1], fill="black", width=2)
        draw.text(tuple(corners.mean(axis=0)),
                  f"printed square\n{evidence.square['side_mm']:g} mm",
                  fill="black", font=font, anchor="mm", align="center")
    for r in shown:
        x, y = _label_place(r.mask(evidence.height, evidence.width))
        text = str(r.region_id) + ("" if r.status == "confirmed" else "?")
        box = draw.textbbox((x, y), text, font=font, anchor="mm")
        draw.rectangle((box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2),
                       fill="white", outline="black")
        draw.text((x, y), text, fill="black", font=font, anchor="mm")
    x = photo.width + 10
    draw.text((x, 8), "? = proposed, not confirmed", fill="black", font=font)
    for i, r in enumerate(shown):
        y = 34 + i * line
        draw.rectangle((x, y, x + 12, y + 12), fill=COLOURS[r.meaning],
                       outline="black")
        state = ("confirmed" if r.status == "confirmed"
                 else f"proposed, {r.confidence:.2f}")
        draw.text((x + 18, y - 2), f"{r.region_id}  {r.meaning} ({state})",
                  fill="black", font=font)
    return out


def _label_place(mask: np.ndarray) -> tuple[float, float]:
    """Inside the region, away from its border."""
    from scipy import ndimage

    distance = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(distance)), mask.shape)
    return float(x), float(y)

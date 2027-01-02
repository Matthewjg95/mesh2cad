"""Every number the machining check relies on, in one place (mm).

These are ASSUMPTIONS taken from public design guides, not the limits of one
shop: cavities about 4 x the tool diameter deep, holes 4 x their diameter
with 10 x as the costly end, metal walls from 0.8 mm. Change them here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    """Tools and depths of an ordinary 3-axis shop."""

    mills: tuple[float, ...] = (10.0, 6.0, 4.0, 3.0, 2.0, 1.0)
    reach: float = 4.0          # x diameter, ordinary end mill
    long_reach: float = 8.0     # x diameter, long end mill: slow, costly
    shank: float = 6.0          # shank of every mill thinner than this
    shank_length: float = 20.0  # shank outside the collet nut
    nut: float = 34.0           # diameter of the collet nut
    drill_depth: float = 4.0    # x diameter, ordinary
    long_drill_depth: float = 10.0
    min_drill: float = 0.5
    wall: float = 0.8           # thinner metal walls cost extra
    min_wall: float = 0.5       # thinner ones are not promised
    slope: float = 10.0         # degrees; steeper, and a drill wanders
    setups: int = 2             # more clampings than this are reported

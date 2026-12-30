"""Mounting tolerances by kind of mount (#259): how far off a lens may be in Thorlabs' parts, or in
custom machined bores and holders.

A ``MountPreset`` holds the three mounting tolerances of a ``tolerance_set.ToleranceSet``
(decentre, tilt and gap, ± each) and what each one rests on: **stated** in a source, **derived**
from stated sizes, or **judged**. No vendor was found that states the centring, tilt or spacing
of a lens in its tubes, plates or fixed mounts, so nothing here is a vendor's figure.

A design keeps the values only, not the preset's name: ``matching_mount`` finds the preset with
those values. The default is Thorlabs' parts. ``tolerances.set_tolerances`` applies a preset.

Where the numbers come from (sources and links are on #259):

- **Custom machined bores and holders**: Burge's lecture notes (University of Arizona) give
  0.050 mm as the usual accuracy of a machined barrel, across the axis and along it. Along the axis
  0.1 mm is taken (judged, #621), as the lens's seat adds to it.
- **Thorlabs parts**, an SM lens tube: the minor diameters Thorlabs states for the SM1 and SM2
  internal threads, with a lens of diameter +0/-0.1 mm, leave 0.10 to 0.23 mm of radial play. A
  lens anywhere within the middle of that, 0.165 mm, spreads as much as ±0.14 mm drawn in x and
  in y.
- **Tilt**: a lens that moves across a seat on its curved side rolls by atan(play / radius)
  (Lamontagne et al., SPIE 9582). For an N-BK7 plano-convex lens of f = 100 mm (R = 51.7 mm)
  that is 3.3' for 0.05 mm and 10' for 0.15 mm. A lens seated on a flat does not roll.
- **Along the axis** ±0.5 mm (judged, #621): how well spacings in lens tubes come out in practice, and
  half of the 1 mm between the marks on a cage's rods.
- **A cage** has the same SM threads. What a plate itself is off by on its rods is not published, so it is not included.

It has no Qt code and imports only ``tolerance_set``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from raycrafter.core.tolerance_set import (
    DEFAULT_DECENTRE_MM,
    DEFAULT_GAP_MM,
    DEFAULT_TILT_DEG,
    MOUNTING_TOLERANCE_NAMES,
)

# Among the values of a search's form: the kind of mount, and that for numbers of the user's own
MOUNT, OWN_MOUNT = "build_mount", "own"
# What a number rests on.
STATED, DERIVED, JUDGED = "stated", "derived", "judged"
SUPPORT_KINDS = (STATED, DERIVED, JUDGED)
# The kinds in ``MountPreset.support_summary``, which has no room to say who states a number.
SUMMARY_WORDS = {
    STATED: "Stated (not by a vendor)",
    DERIVED: "Worked out from stated sizes",
    JUDGED: "Our estimate",
}
# The mounting tolerances in a few words, in ``MountPreset.support_summary``.
SHORT_NAMES = {"decentre_mm": "decentre", "tilt_deg": "tilt", "gap_mm": "gap"}


@dataclass(frozen=True)
class MountPreset:
    """The mounting tolerances of one kind of mount (± each) and what each rests on.

    Attributes
    ----------
    key : str
        Its name in scripts, e.g. "thorlabs_parts".
    name : str
        Its name in the window.
    decentre_mm, tilt_deg, gap_mm : float
        As ``tolerance_set.ToleranceSet``.
    support : dict
        By tolerance (``MOUNTING_TOLERANCE_NAMES``), its kind (``SUPPORT_KINDS``) and why.
    """

    key: str
    name: str
    decentre_mm: float
    tilt_deg: float
    gap_mm: float
    support: dict[str, tuple[str, str]]

    def basis(self, tolerance_name: str) -> str:
        """What one tolerance rests on, e.g. "judged: about a sixth of a turn ..."."""
        kind, reason = self.support[tolerance_name]
        return f"{kind}: {reason}"

    @property
    def support_summary(self) -> str:
        """Which numbers are stated, derived or judged, in one line, e.g. "Worked out from
        stated sizes: decentre, tilt. Our estimate: gap."."""
        parts = []
        for kind in SUPPORT_KINDS:
            names = [SHORT_NAMES[n] for n in MOUNTING_TOLERANCE_NAMES if self.support[n][0] == kind]
            if names:
                parts.append(f"{SUMMARY_WORDS[kind]}: {', '.join(names)}.")
        return " ".join(parts)

    def to_dict(self) -> dict:
        """The preset in plain values, for scripts and agents."""
        return {
            "name": self.name,
            **{name: getattr(self, name) for name in MOUNTING_TOLERANCE_NAMES},
            "basis": {name: self.basis(name) for name in MOUNTING_TOLERANCE_NAMES},
        }


THORLABS_PARTS = MountPreset(
    key="thorlabs_parts",
    name="Thorlabs parts",
    decentre_mm=DEFAULT_DECENTRE_MM,
    tilt_deg=DEFAULT_TILT_DEG,
    gap_mm=DEFAULT_GAP_MM,
    support={
        "decentre_mm": (
            DERIVED,
            "Thorlabs' SM1 and SM2 thread sizes leave a lens 0.10 to 0.23 mm of play",
        ),
        "tilt_deg": (
            DERIVED,
            "the roll of an f = 100 mm plano-convex lens on its seat with 0.15 mm of play",
        ),
        "gap_mm": (JUDGED, "how well spacings along a lens tube or a cage come out in practice"),
    },
)
CUSTOM_MACHINED = MountPreset(
    key="custom_machined",
    name="Custom machined bores and holders",
    decentre_mm=0.05,
    tilt_deg=3.0 / 60.0,
    gap_mm=0.1,
    support={
        "decentre_mm": (
            STATED,
            "a lens in a machined bore of its nominal size, ±50 µm (Burge's notes, not a vendor)",
        ),
        "tilt_deg": (
            DERIVED,
            "the roll of an f = 100 mm plano-convex lens on its seat with 50 µm of play",
        ),
        "gap_mm": (JUDGED, "a machined enclosure's spacings, with the lens's own seat"),
    },
)
DEFAULT_MOUNT = THORLABS_PARTS
MOUNT_PRESETS = {preset.key: preset for preset in (THORLABS_PARTS, CUSTOM_MACHINED)}


def mount_preset(key: str) -> MountPreset:
    """The preset of this key; ValueError, naming those there are, for an unknown one."""
    if key not in MOUNT_PRESETS:
        raise ValueError(f"Unknown mount {key!r}: choose from {', '.join(MOUNT_PRESETS)}")
    return MOUNT_PRESETS[key]


def matching_mount(decentre_mm: float, tilt_deg: float, gap_mm: float) -> MountPreset | None:
    """The preset with these three values; None if they are nobody's but the user's."""
    values = (decentre_mm, tilt_deg, gap_mm)
    for preset in MOUNT_PRESETS.values():
        theirs = (preset.decentre_mm, preset.tilt_deg, preset.gap_mm)
        if all(math.isclose(a, b) for a, b in zip(values, theirs, strict=True)):
            return preset
    return None


def lens_limits(
    values: Mapping[str, Any], across_mm: float, along_mm: float, tilt_arcmin: float
) -> tuple[float, float, float]:
    """How far lenses may be off across and along the axis, and tilted: those of the kind of mount that a
    form asks for, else the three given, as in a search saved before it asked."""
    mount = MOUNT_PRESETS.get(values.get(MOUNT, OWN_MOUNT))
    if mount is None:
        return across_mm, along_mm, tilt_arcmin
    return mount.decentre_mm, mount.gap_mm, round(mount.tilt_deg * 60.0, 6)

"""Mounting tolerances by kind of mount (#259): how far off a lens may be in a machined bore, an
SM lens tube or a cage.

A ``MountPreset`` holds the three mounting tolerances of a ``tolerance_set.ToleranceSet``
(decentre, tilt and gap, ± each) and what each one rests on: **stated** in a source, **derived**
from stated sizes, or **judged**. No vendor was found that states the centring, tilt or spacing
of a lens in its tubes, plates or fixed mounts, so nothing here is a vendor's figure.

A design keeps the values only, not the preset's name: ``matching_mount`` finds the preset with
those values. The default is the machined bore. ``tolerances.set_tolerances`` applies a preset.

Where the numbers come from (sources and links are on #259):

- **Machined bore**: Burge's lecture notes (University of Arizona) give 0.050 mm as the usual
  accuracy of a machined barrel, across the axis and along it.
- **SM lens tube**: the minor diameters Thorlabs states for the SM1 and SM2 internal threads,
  with a lens of diameter +0/-0.1 mm, leave 0.10 to 0.23 mm of radial play. A lens anywhere
  within the middle of that, 0.165 mm, spreads as much as ±0.14 mm drawn in x and in y.
- **Tilt**: a lens that moves across a seat on its curved side rolls by atan(play / radius)
  (Lamontagne et al., SPIE 9582). For an N-BK7 plano-convex lens of f = 100 mm (R = 51.7 mm)
  that is 3.3' for 0.05 mm and 10' for 0.15 mm. A lens seated on a flat does not roll.
- **Cage plates** have the same SM thread. What the plate itself is off by on its rods is not
  published, so it is not included.

It has no Qt code and imports only ``tolerance_set``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from raycrafter.core.tolerance_set import (
    DEFAULT_DECENTRE_MM,
    DEFAULT_GAP_MM,
    DEFAULT_TILT_DEG,
    MOUNTING_TOLERANCE_NAMES,
)

# What a number rests on.
STATED, DERIVED, JUDGED = "stated", "derived", "judged"
SUPPORT_KINDS = (STATED, DERIVED, JUDGED)
# The kinds in ``MountPreset.support_summary``, which has no room to say who states a number.
SUMMARY_WORDS = {
    STATED: "Stated (not by a vendor)",
    DERIVED: "Derived",
    JUDGED: "Judged",
}
# The mounting tolerances in a few words, in ``MountPreset.support_summary``.
SHORT_NAMES = {"decentre_mm": "decentre", "tilt_deg": "tilt", "gap_mm": "gap"}


@dataclass(frozen=True)
class MountPreset:
    """The mounting tolerances of one kind of mount (± each) and what each rests on.

    Attributes
    ----------
    key : str
        Its name in scripts, e.g. "sm_lens_tube".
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
        """Which numbers are stated, derived or judged, in one line, e.g. "Derived: decentre,
        tilt. Judged: gap."."""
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


_ROLL_IN_A_THREAD = "the roll of an f = 100 mm plano-convex lens on its seat with 0.15 mm of play"
_GAP_ALONG_RODS = (JUDGED, "half of the 1 mm between the marks on a cage rod")

MACHINED_BORE = MountPreset(
    key="machined_bore",
    name="Machined bore",
    decentre_mm=DEFAULT_DECENTRE_MM,
    tilt_deg=DEFAULT_TILT_DEG,
    gap_mm=DEFAULT_GAP_MM,
    support={
        "decentre_mm": (
            STATED,
            "a lens in a machined bore of its nominal size, ±50 µm (Burge's notes, not a vendor)",
        ),
        "tilt_deg": (
            DERIVED,
            "the roll of an f = 100 mm plano-convex lens on its seat with 50 µm of play",
        ),
        "gap_mm": (STATED, "a machined spacing, ±50 µm (Burge's notes, not a vendor)"),
    },
)
SM_LENS_TUBE = MountPreset(
    key="sm_lens_tube",
    name="SM lens tube",
    decentre_mm=0.15,
    tilt_deg=10.0 / 60.0,
    gap_mm=0.10,
    support={
        "decentre_mm": (
            DERIVED,
            "Thorlabs' SM1 and SM2 thread sizes leave a lens 0.10 to 0.23 mm of play",
        ),
        "tilt_deg": (DERIVED, _ROLL_IN_A_THREAD),
        "gap_mm": (JUDGED, "about a sixth of a turn of a retaining ring"),
    },
)
CAGE_PLATES = MountPreset(
    key="cage_plates",
    name="Cage plates",
    decentre_mm=0.15,
    tilt_deg=10.0 / 60.0,
    gap_mm=0.5,
    support={
        "decentre_mm": (
            DERIVED,
            "the play of a lens in the plate's SM thread (the plate's own error on its rods is "
            "not published, so not included)",
        ),
        "tilt_deg": (DERIVED, _ROLL_IN_A_THREAD),
        "gap_mm": _GAP_ALONG_RODS,
    },
)
CAGE_XY_MOUNT = MountPreset(
    key="cage_xy_mount",
    name="Cage, XY mount adjusted",
    decentre_mm=0.05,
    tilt_deg=10.0 / 60.0,
    gap_mm=0.5,
    support={
        "decentre_mm": (JUDGED, "a fifth of a turn of a 100 threads/inch adjuster"),
        "tilt_deg": (DERIVED, f"{_ROLL_IN_A_THREAD}, which centring it does not correct"),
        "gap_mm": _GAP_ALONG_RODS,
    },
)
DEFAULT_MOUNT = MACHINED_BORE
MOUNT_PRESETS = {
    preset.key: preset for preset in (MACHINED_BORE, SM_LENS_TUBE, CAGE_PLATES, CAGE_XY_MOUNT)
}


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

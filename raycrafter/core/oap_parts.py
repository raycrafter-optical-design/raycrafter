"""Catalogue off-axis parabolas on the bench (#481).

A catalogue entry (``lenscatalog.off_axis_parabolas``) becomes the same ``PlacedMirror`` the
Mirror tool makes from those numbers (``fold_mirrors.off_axis_settings``: the reflected focal
length, the off-axis angle and a round face of the part's diameter), tagged with the part
(``PlacedMirror.oap_part``) so that it is named after it, listed by ``get_design`` and kept in
project files. Its geometry cannot be edited (``fold_mirrors.set_mirror`` refuses): an
off-axis parabola on the bench is a catalogue part, or one read from a file (Rob, 261221).

The vendors' files give no thickness, and a ``PlacedMirror`` has none. The coating is a name
only: mirrors reflect perfectly.
"""

from __future__ import annotations

from typing import Any

from raycrafter.core import fold_mirrors
from raycrafter.core.state import OapPart, PlacedMirror
from raycrafter.lenscatalog.catalog import CatalogEntry

# What a placed catalogue part may still be given: where it turns, its name, and which end of
# it faces the light. Anything else would make it another mirror.
USER_SETTINGS = ("turn_deg", "label", "collimates")


def part_of(entry: CatalogEntry) -> OapPart:
    """The ``OapPart`` tag of a catalogue off-axis parabola."""
    return OapPart(entry.vendor, entry.part_number)


def make_catalogue_mirror(entry: CatalogEntry, z: float, **settings: Any) -> PlacedMirror:
    """The catalogue off-axis parabola ``entry`` as a mirror at ``z`` (mm), not yet on the bench.

    ``settings`` may give ``turn_deg``, ``label`` and ``collimates`` (``USER_SETTINGS``).

    Raises
    ------
    ValueError
        If ``entry`` is a lens, or a setting would change the part (its size, focal length,
        angle or shape): make the mirror by hand for that.
    """
    if entry.off_axis is None:
        raise ValueError(f"{entry.part_number} is a lens, not an off-axis parabola")
    refused = sorted(set(settings) - set(USER_SETTINGS))
    if refused:
        raise ValueError(
            f"{entry.vendor} {entry.part_number} is a catalogue part: its {', '.join(refused)} "
            f"cannot be given (only {', '.join(USER_SETTINGS)}); make a mirror by hand for that"
        )
    return fold_mirrors.make_mirror(
        z,
        **fold_mirrors.off_axis_settings(
            entry.focal_length, entry.off_axis.off_axis_deg, bool(settings.get("collimates"))
        ),
        diameter_mm=entry.clear_diameter_mm,
        oap_part=part_of(entry),
        **{name: value for name, value in settings.items() if name != "collimates"},
    )

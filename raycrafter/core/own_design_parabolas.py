"""A relay of off-axis parabolas (OAPs) as a design of the user's own, in the search for a relay from
one scan mirror onto the next (#631), e.g. that of the parabolic scan engine.

The searches judge light that is tilted in y, one way only: enough for lenses, which are the same all
round and on both sides. An OAP relay is not. That of the parabolic scan engine is close to perfect for
a scan across the plane in which its parabolas turn the light, and off by several waves for one in that
plane. So the parabolas are turned about the axis together, until the scan of their own bench is along
y (``turned_to_scan``). That changes nothing in how they work: only the axes are others.

Flat mirrors between them may be left out as for lenses, as the path's axes go on unchanged through a
flat mirror (``PlacedMirror``). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from raycrafter.core.state import AnyElement, BeamField, OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog import off_axis_parabolas
from raycrafter.lenscatalog.catalog import CatalogEntry

JUDGED_SCAN_DEG = 90.0  # the direction, from x, in which the light of a search is tilted: y
SAME_DIRECTION_DEG = 0.5
PARABOLAS_AND_LENSES = "It has both parabolas and lenses: a relay is judged with one or the other"
ALONG_THE_SCAN = "Its builds are judged along the scan only, those of lenses all round the axis"


def is_parabola(element: AnyElement) -> bool:
    """True for an off-axis parabola."""
    return isinstance(element, PlacedMirror) and element.is_off_axis


def relay_parabolas(bench: OpticalState) -> list[int]:
    """The places of the parabolas that relay the light from one scan mirror to the next; empty if it is
    lenses that do, or if there are none.

    A parabola in front of the first scan mirror only makes the light, and one behind the next scan
    mirror is no part of the relay. A bench may lack the first mirror: then its parabolas are the relay
    if it has no lenses.

    Raises
    ------
    ValueError
        If lenses of glass stand in the relay too.
    """
    elements = bench.elements
    scanners = [place for place, each in enumerate(elements) if _scans(each)]
    parabolas = [place for place, each in enumerate(elements) if is_parabola(each)]
    lenses = [
        place
        for place, each in enumerate(elements)
        if isinstance(each, PlacedLens) and not each.is_paraxial and not is_window(each)
    ]
    scanned = [place for place in parabolas if scanners and place > scanners[0]]
    if not scanned and not lenses:
        scanned = parabolas
    if not scanned:
        return []
    start = max((place for place in scanners if place < scanned[0]), default=-1)
    end = min((place for place in scanners if place > scanned[0]), default=len(elements))
    if any(start < place < end for place in lenses):
        raise ValueError(PARABOLAS_AND_LENSES)
    return [place for place in scanned if place < end]


def _scans(element: AnyElement) -> bool:
    return isinstance(element, PlacedMirror) and element.scan is not None


def catalogue_entry(mirror: PlacedMirror) -> CatalogEntry | None:
    """The catalogue part that it is; None for one made by hand, or that is no longer sold."""
    if mirror.oap_part is None:
        return None
    try:
        return off_axis_parabolas.find(mirror.oap_part.part_number, mirror.oap_part.vendor)
    except ValueError:
        return None


def turned_to_scan(
    parabolas: Sequence[PlacedMirror], bench: OpticalState, first_index: int
) -> tuple[list[PlacedMirror], list[str]]:
    """The parabolas turned about the axis so that they are scanned along y, and what to say of it.

    Parameters
    ----------
    parabolas : sequence of PlacedMirror
        The relay's; they are not changed.
    bench : OpticalState
        Where they are from, with its scanner and light.
    first_index : int
        The place of the first of them there.
    """
    plane_deg = parabolas[0].turn_deg
    scan_deg = _scan_direction_deg(bench, first_index)
    if scan_deg is None:
        scan_deg = plane_deg + 90.0
        said = (
            "Its bench does not say which way the light is scanned: it is judged for a scan across the "
            "plane in which its parabolas turn the light"
        )
    else:
        said = "Its parabolas are judged for a scan in the direction of the one on its bench"
        off_deg = abs(math.remainder(scan_deg - plane_deg - 90.0, 180.0))
        if off_deg > SAME_DIRECTION_DEG:
            said += ", and to one side of the axis only: the other side may differ"
    turned = [
        replace(each, turn_deg=(each.turn_deg + JUDGED_SCAN_DEG - scan_deg) % 360.0)
        for each in parabolas
    ]
    return turned, [said + ". In other directions they may do far worse", ALONG_THE_SCAN]


def _scan_direction_deg(bench: OpticalState, first_index: int) -> float | None:
    """The direction, from x, in which the light on the parabolas is scanned: that of the last scan
    mirror in front of them, which sweeps it in the plane in which it turns it, or else of the beam
    furthest from the axis; None if there is neither."""
    for element in reversed(bench.elements[:first_index]):
        if isinstance(element, PlacedMirror) and _scans(element):
            return element.turn_deg
    beams = [light for light in bench.fields if isinstance(light, BeamField)]
    if not beams:
        return None
    furthest = max(beams, key=lambda light: math.hypot(light.angle_x_deg, light.angle_deg))
    if math.hypot(furthest.angle_x_deg, furthest.angle_deg) == 0.0:
        return None
    return math.degrees(math.atan2(furthest.angle_deg, furthest.angle_x_deg))

"""A scanner whose scan runs in the plane the off-axis parabolas behind it fold in (#495).

Two off-axis parabolas (OAPs) relay a scanner onto the next one: the parabolic scan engine
(PSE, a U) or a Z. The relay images well only when the scanner turns the beam across the plane
the OAPs fold in. In the U that is a turn about the OAPs' shared parent axis, which the
paraboloids are symmetric about. A scan in their plane moves the beam where both OAPs' focal
lengths change the same way, so the errors add: about 7 waves rms of defocus at 5 degrees
for a 5 mm beam on a pair of RFL 50.8 mm OAPs, against 0.02 across (0.7 waves, mostly coma,
in a Z). The OAP scanner relay instrument warns the same way
(``oap_scanner_relay.scan_in_fold_plane_warning``); this is the warning for a relay built by hand.

On the bench a mirror's ``turn_deg`` is the direction, unfolded, that it turns the light to,
and a scanner scans along its own turn direction (``scanners.scan_direction``). A scan is
taken to run in the OAPs' plane when it is closer to their turn direction (either way) than
across it, for each of the next two OAPs behind the scanner.

It has no Qt code.
"""

from __future__ import annotations

import math

from raycrafter.core import scanners
from raycrafter.core.state import OpticalState, PlacedMirror

OAPS_IN_A_RELAY = 2


def fold_plane_warnings(state: OpticalState) -> list[str]:
    """A sentence for each scanning mirror that scans in the plane the next two OAPs behind it
    fold in; empty if none does."""
    off_axis_mirrors = sorted(
        (
            element
            for element in state.elements
            if isinstance(element, PlacedMirror) and element.is_off_axis
        ),
        key=lambda mirror: mirror.z,
    )
    warnings = []
    for scanner in scanners.scanning_mirrors(state):
        behind = [mirror for mirror in off_axis_mirrors if mirror.z > scanner.z]
        relay = behind[:OAPS_IN_A_RELAY]
        if len(relay) < OAPS_IN_A_RELAY:
            continue
        if all(scans_in_plane(scanner.turn_deg, mirror.turn_deg) for mirror in relay):
            warnings.append(
                f"{scanner.name} scans in the plane the off-axis parabolas fold in: the relay "
                "corrects only a scan across it"
            )
    return warnings


def scans_in_plane(scan_turn_deg: float, fold_turn_deg: float) -> bool:
    """Whether a scan along ``scan_turn_deg`` runs closer to the plane a mirror turning the
    light to ``fold_turn_deg`` folds in than across it (degrees, unfolded)."""
    difference = math.radians(scan_turn_deg - fold_turn_deg)
    return abs(math.cos(difference)) > abs(math.sin(difference))

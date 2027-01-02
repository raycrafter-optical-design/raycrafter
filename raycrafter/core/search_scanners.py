"""The scanners that the forms of the searches offer, and what they say of the one chosen.

Every single scanner of the catalogue can be chosen, as on the bench; a pair cannot, as these searches
look for lenses behind one mirror. For a scanner that is not listed the form asks how wide the light is that
its mirror passes, the same number as it gives for a listed one (``face_width_mm``: it cuts the edge of a
Gaussian beam). With the beam and the scan angle, which have rows of their own, a search needs no more.
It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from raycrafter.core.relay_request import RelayRequest
from raycrafter.core.scan_lens_request import (
    DEFAULT_SCANNER,
    ScanLensRequest,
    face_width_mm,
    mirror_reach_mm,
    widest_beam_mm,
)
from raycrafter.core.scanners import GAUSSIAN_CUTOFF_RADII
from raycrafter.core.search_form import CHOICE, NUMBER, Box, Row, Values
from raycrafter.core.search_pupil import LARGEST_FILL
from raycrafter.lenscatalog.scanners import ScannerEntry, find_scanner, load_scanners

NOT_LISTED = "not in this list"
SCANNER, MIRROR_WIDTH = "scanner", "mirror_mm"  # the keys of the two boxes


def scanner_choices() -> tuple[tuple[str, str], ...]:
    """Every single scanner: the resonant ones, slowest first, then the galvos by the beam they are for."""

    def order(entry: ScannerEntry) -> tuple[bool, float, str]:
        is_galvo = entry.resonant_frequency_hz is None
        size = entry.max_beam_diameter_mm if is_galvo else entry.resonant_frequency_hz
        return is_galvo, size or 0.0, entry.part_number

    singles = [entry for entry in load_scanners().values() if not entry.is_pair]
    return tuple((each.part_number, each.part_number) for each in sorted(singles, key=order))


def furthest_deg(part_number: str) -> float:
    """The most a scanner turns the light, each way."""
    return max(mirror.max_optical_angle_deg for mirror in find_scanner(part_number).mirrors)


def uncut_mm(values: Values) -> float:
    """The width of a mirror that cuts nothing off the beam: what a scanner that is not listed was taken
    to have before its width was asked for."""
    return math.ceil(10.0 * GAUSSIAN_CUTOFF_RADII * float(values["beam_mm"]) - 1e-6) / 10.0


def scanner_row(beam_mm: float) -> Row:
    """The scanning mirror; ``beam_mm`` is the beam that the form starts with."""
    return Row(
        SCANNER,
        "Scanner",
        (
            Box(
                SCANNER,
                CHOICE,
                DEFAULT_SCANNER,
                choices=(*scanner_choices(), ("", NOT_LISTED)),
                tip="The scanning mirror",
            ),
            Box(
                MIRROR_WIDTH,
                NUMBER,
                uncut_mm({"beam_mm": beam_mm}),
                " mm",
                (0.2, 100.0),
                1,
                text="mirror passes",
                tip="Width of light its mirror passes",
                follows=uncut_mm,
                shown=lambda values: not values[SCANNER],
                before=uncut_mm,
            ),
        ),
        words_below=True,
    )


def angle_within_reach(usual_deg: float) -> Callable[[Values], float]:
    """For ``Box.follows`` of a scan angle: the usual one, or the most that the scanner does if less."""

    def follows(values: Values) -> float:
        name = values.get(SCANNER)
        return min(usual_deg, furthest_deg(name)) if name else usual_deg

    return follows


def scanner_hints(values: Values, angle_deg: float, fill: str) -> dict[str, str]:
    """The words beside the scanner and the beam. ``fill``: how the beam fills a listed one."""
    name = values[SCANNER]
    if name:
        entry = find_scanner(name)
        widest_mm = widest_beam_mm(entry, angle_deg)
        said = (
            f"Its mirror passes {face_width_mm(entry):.1f} mm of light, a whole beam of {widest_mm:.1f} mm at "
            f"this angle. It turns light up to \u00b1{furthest_deg(name):g}\u00b0."
        )
    else:
        widest_mm = mirror_width_of(values) or 0.0
        said = "Type the width of its mirror as the beam sees it, at 45\u00b0. Set your beam and scan angle below."
    too_wide = "too wide" if values["beam_mm"] > widest_mm else ""
    beam = "; ".join(filter(None, [too_wide, fill]))
    return {SCANNER: said, **({"beam": beam} if beam else {})}


def mirror_width_of(values: Values) -> float | None:
    """For the request: the width of the mirror of a scanner that is not listed, else None."""
    return None if values[SCANNER] else float(values.get(MIRROR_WIDTH, uncut_mm(values)))


def scanner_problem(values: Values, request: ScanLensRequest | RelayRequest) -> tuple[str, str]:
    """What is wrong with the scanner for this beam and room: the row and why, or two empty texts."""
    passes_mm = mirror_width_of(values)
    if values[SCANNER]:
        passes_mm = face_width_mm(find_scanner(values[SCANNER]))
        needed_mm = mirror_reach_mm(request)
        if needed_mm > request.least_mirror_room_mm:
            return (
                "to_lens",
                f"This mirror and the beam coming in need {needed_mm:.0f} mm by themselves",
            )
    if passes_mm is not None and values["beam_mm"] > LARGEST_FILL * passes_mm:
        return SCANNER, "Hardly any of this beam gets past its mirror"
    return "", ""

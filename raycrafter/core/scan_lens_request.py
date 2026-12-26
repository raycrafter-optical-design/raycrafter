"""What is asked of a search for a scan lens made of catalogue lenses (#593, recipe C).

``ScanLensRequest`` is the form: only the focal length must be given. The rest starts at what an
8 kHz resonant scanner (Novanta's CRS 8 kHz, 26 degrees peak to peak) with a 4 mm beam needs for
two-photon imaging. ``checked_scan`` refuses what makes no sense and fills in the rest. What a
scan lens is asked beyond a tube lens (``tube_lens_request``) is the room for the scanner, and
limits on how the light reaches the image. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from raycrafter.core.scan_lens_task import F_TAN_THETA, F_THETA
from raycrafter.core.search_limits import BEFORE, checked_place
from raycrafter.core.tube_lens_request import (
    MOST_LENSES,
    TubeLensRequest,
    checked,
)
from raycrafter.lenscatalog.scanners import ScannerEntry, find_scanner, load_scanners

DEFAULT_SCANNER = "CRS 8 kHz"
FEWEST_LENSES = 2  # one lens is shown beside the result instead: the achromat to beat
SCAN_LAWS = (F_THETA, F_TAN_THETA)

# The starting values that follow from the focal length
MOST_MIRROR_DISTANCE_SHARE = 1.5
LONGEST_SHARE = 2.5
ROOM_BEHIND_SHARE = 0.25
LEAST_ROOM_BEHIND_MM = 15.0
WIDEST_LENS_MM = 52.0  # two-inch lenses, the widest that common mounts take
MIRROR_AT_REST_DEG = 45.0  # between the scan mirror and the beam, which turns by 90 degrees


@dataclass(frozen=True)
class ScanLensRequest(TubeLensRequest):
    """A scan lens to be found among catalogue lenses. What is not listed here is as in
    ``TubeLensRequest``.

    Attributes
    ----------
    beam_diameter_mm : float
        Of the collimated beam at the scan mirror.
    field_deg : float or None
        The largest angle of the beam to the axis: half the OPTICAL scan angle peak to peak,
        which is as much as the mirror itself turns from end to end. None: ``scanner``'s
        largest.
    colours_together : bool
        False to start with: a laser is tuned to one wavelength at a time, so each may land at
        its own height. One flat image plane serves all of them either way.
    pupil_distance_mm : None
        Not used: the search puts the mirror where each design wants it.
    longest_mm : float or None
        The greatest length from the first glass to the image. None: 2.5 x focal length.
    least_room_behind_mm : float or None
        None: a quarter of the focal length, and at least 15 mm.
    fewest_lenses, most_lenses : int
        2 or 3. Why not four: see ``scan_lens_search``.
    largest_diameter_mm : float or None
        None: 52 mm (two-inch lenses), or more where the light needs it.
    scanner : str or None
        The part number of a scanner of the catalogue (``lenscatalog.scanners``), for its scan
        angle and to say how much of its mirror the beam covers. None: no scanner is meant,
        and ``field_deg`` must be given.
    least_mirror_room_mm : float
        The least distance along the axis from the middle of the scan mirror to the nearest
        glass of the first lens: the room for the mirror, its housing and the beam coming in.
    most_mirror_distance_mm : float or None
        The greatest distance from the mirror to the first lens. None: 1.5 x focal length.
    telecentric_limit_deg : float
        The largest angle to the axis at which the middle of the beam may reach the image.
    scan_law : str
        What the spot's height should follow: "f-theta" (in step with the mirror) or
        "f-tan-theta" (an image without distortion).
    scan_error_limit_percent : float
        How far the spot may be from that, in per cent of its height.
    """

    beam_diameter_mm: float = 4.0
    field_deg: float | None = None  # type: ignore[assignment]  # filled in by ``checked_scan``
    wavelengths_nm: tuple[float, ...] = (920.0, 980.0, 1040.0)
    colours_together: bool = False
    fewest_lenses: int = FEWEST_LENSES
    most_lenses: int = MOST_LENSES
    scanner: str | None = DEFAULT_SCANNER
    least_mirror_room_mm: float = 18.0
    most_mirror_distance_mm: float | None = None
    telecentric_limit_deg: float = 1.0
    scan_law: str = F_THETA
    scan_error_limit_percent: float = 3.0


def _scanner(part_number: str) -> ScannerEntry:
    try:
        return find_scanner(part_number)
    except (KeyError, ValueError) as unknown:
        raise ValueError(
            f"No scanner {part_number!r} in the catalogue. It has: {', '.join(load_scanners())}"
        ) from unknown


def checked_scan(request: ScanLensRequest) -> ScanLensRequest:
    """The request with every value filled in and the wavelengths in order.

    Raises
    ------
    ValueError
        With the reason, if a value makes no sense.
    """
    if (
        checked_place(request.free_space_at) == BEFORE
    ):  # the scanner and what else stands there share the room
        request = replace(request, free_space_at=BEFORE)
        room_mm = request.free_before_mm(request.least_mirror_room_mm)
        if request.pupil_distance_mm == request.least_mirror_room_mm:
            request = replace(request, pupil_distance_mm=None)
        request = replace(request, least_mirror_room_mm=room_mm)
    if request.pupil_distance_mm not in (None, request.least_mirror_room_mm):
        raise ValueError(
            "The search chooses the distance from the mirror to the lens: give the least and the "
            "greatest (least_mirror_room_mm, most_mirror_distance_mm)"
        )
    field_deg = request.field_deg
    if field_deg is None:
        if request.scanner is None:
            raise ValueError("Give the largest scan angle (field_deg), or a scanner")
        field_deg = max(each.max_optical_angle_deg for each in _scanner(request.scanner).mirrors)
    elif request.scanner is not None:
        _scanner(request.scanner)
    if not field_deg > 0.0:
        raise ValueError("The scan angle must be more than 0")
    for name, value in (
        ("room for the scanner", request.least_mirror_room_mm),
        ("limit on the angle at the image", request.telecentric_limit_deg),
        ("limit on the error of the scan", request.scan_error_limit_percent),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"The {name} must be more than 0")
    if request.scan_law not in SCAN_LAWS:
        raise ValueError(f"The scan law must be {' or '.join(SCAN_LAWS)}")
    if not FEWEST_LENSES <= request.fewest_lenses <= request.most_lenses <= MOST_LENSES:
        raise ValueError(
            f"The numbers of lenses must be from {FEWEST_LENSES} to {MOST_LENSES}, the fewest "
            "no more than the most. The best single achromat is always shown beside the designs"
        )
    focal = request.focal_length_mm
    furthest = request.most_mirror_distance_mm
    if furthest is None:
        furthest = max(MOST_MIRROR_DISTANCE_SHARE * focal, request.least_mirror_room_mm)
    if furthest < request.least_mirror_room_mm:
        raise ValueError("The greatest distance to the mirror is less than the scanner's room")
    behind = request.least_room_behind_mm
    filled = replace(
        request,
        field_deg=float(field_deg),
        pupil_distance_mm=request.least_mirror_room_mm,  # for the width of the light
        most_mirror_distance_mm=float(furthest),
        longest_mm=LONGEST_SHARE * focal if request.longest_mm is None else request.longest_mm,
        least_room_behind_mm=(
            max(LEAST_ROOM_BEHIND_MM, ROOM_BEHIND_SHARE * focal) if behind is None else behind
        ),
    )
    if filled.largest_diameter_mm is None:
        # Wider than the light at the first lens in any case: further back it is wider
        widest = max(WIDEST_LENS_MM, 1.5 * filled.clear_diameter_needed_mm)
        filled = replace(filled, largest_diameter_mm=widest)
    result = checked(filled)
    assert isinstance(result, ScanLensRequest)
    return result


def mirror_sentence(request: ScanLensRequest) -> str:
    """How much of the scanner's mirror the beam covers, at the largest angle; "" without a
    scanner. The mirror is taken to stand at 45 degrees to the beam at rest."""
    if request.scanner is None:
        return ""
    assert request.field_deg is not None  # filled in by ``checked_scan``
    entry = _scanner(request.scanner)
    outline = entry.mirrors[0].outline
    width_mm, length_mm = outline.width_mm, outline.length_mm
    if not width_mm or not length_mm:  # a polygon: its extent
        x, y = zip(*outline.vertices_mm, strict=True)
        width_mm, length_mm = sorted((max(x) - min(x), max(y) - min(y)))
    steepest = math.radians(MIRROR_AT_REST_DEG + request.field_deg / 2.0)
    covered_mm = request.beam_diameter_mm / math.cos(steepest)
    largest = max(each.max_optical_angle_deg for each in entry.mirrors)
    text = (
        f"The scanner is the {entry.part_number} (up to {largest:g} deg of the beam each way; "
        f"asked for: {request.field_deg:g}). At 45 deg the {request.beam_diameter_mm:g} mm beam "
        f"covers up to {covered_mm:.1f} x {request.beam_diameter_mm:g} mm of its "
        f"{length_mm:.1f} x {width_mm:.1f} mm mirror."
    )
    if covered_mm > length_mm or request.beam_diameter_mm > width_mm:
        text += " THE BEAM IS WIDER THAN THE MIRROR: light is lost there, which is not counted."
    if request.field_deg > largest:
        text += " THE SCANNER DOES NOT TURN THE BEAM THAT FAR."
    return text

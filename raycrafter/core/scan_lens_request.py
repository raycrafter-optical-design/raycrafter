"""What is asked of a search for a scan lens made of catalogue lenses (#593, recipe C).

``ScanLensRequest`` is the form: only the focal length must be given. The rest starts at what an
8 kHz resonant scanner (Novanta's CRS 8 kHz, 26 degrees peak to peak) with a 4 mm beam needs for
two-photon imaging. ``checked_scan`` refuses what makes no sense and fills in the rest. What a
scan lens is asked beyond a tube lens (``tube_lens_request``) is the room for the scanner, and
limits on how the light reaches the image. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from raycrafter.core.build_limits import SCANNER_LIMITS, BuildLimits
from raycrafter.core.scan_lens_task import F_TAN_THETA, F_THETA
from raycrafter.core.scanner_parts import passing_beam_mm
from raycrafter.core.search_limits import BEFORE, checked_place
from raycrafter.core.search_pupil import GAUSSIAN, lit_width_mm
from raycrafter.core.tube_lens_request import (
    TubeLensRequest,
    checked,
)
from raycrafter.lenscatalog.scanners import (
    ScannerEntry,
    find_scanner,
    load_scanners,
)

if TYPE_CHECKING:
    from raycrafter.core.relay_request import RelayRequest

DEFAULT_SCANNER = "CRS 8 kHz"
MOST_LENSES = 5
MOST_LENSES_AT_FIRST = 3  # four and five take longer, and help with wide angles or many colours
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
        False to start with: a laser is tuned to one wavelength at a time. The focus is then set
        for each, and each may land at its own height; what a design does with two or all of them
        at once, on one flat image plane, is reported beside (``AsBuilt.in_one_focus``, #636).
    pupil_distance_mm : None
        Not used: the search puts the mirror where each design wants it.
    longest_mm : float or None
        The greatest length from the first glass to the image. None: 2.5 x focal length.
    least_room_behind_mm : float or None
        None: a quarter of the focal length, and at least 15 mm.
    fewest_lenses, most_lenses : int
        2 to 5. More than three: see ``scan_lens_growth``.
    largest_diameter_mm : float or None
        None: 52 mm (two-inch lenses), or more where the light needs it.
    scanner : str or None
        The part number of a scanner of the catalogue (``lenscatalog.scanners``), for its scan
        angle and to say how much of its mirror the beam covers. None: no scanner is meant,
        and ``field_deg`` must be given.
    mirror_width_mm : float or None
        For a scanner that the catalogue does not have (``scanner`` None): the width of its mirror as
        the beam sees it, at 45 degrees, which cuts a Gaussian beam. None: not known, and nothing is cut.
    least_mirror_room_mm : float
        The least distance along the axis from the middle of the scan mirror to the nearest
        glass of the first lens: the room for the mirror, the beam coming in and the mounts
        (``room_sentence``). 18 mm is an assumption. The mirror and the beam of the CRS 8 kHz
        need 3 mm. The body of Thorlabs' GRS8-AG, whose mirror and frequency are the same, is
        15.9 mm wide and starts 33 mm from the mirror's middle along the shaft (its drawing),
        beside the first lens, not in front of it.
    most_mirror_distance_mm : float or None
        The greatest distance from the mirror to the first lens. None: 1.5 x focal length.
    telecentric_limit_deg : float
        The largest angle to the axis at which the middle of the beam may reach the image.
    scan_law : str
        What the spot's height should follow: "f-theta" (in step with the mirror) or
        "f-tan-theta" (an image without distortion). A resonant scanner's angle goes as the sine
        of the time; the usual correction for that, in the clock or afterwards, gives lines of
        even steps of ANGLE, so an f-theta lens leaves nothing more to correct.
    scan_error_limit_percent : float
        How far the spot may be from that, in per cent of its height, by the chief ray. The error
        is the same in every image: 3 % at the edge of 512 pixels is 8 pixels, which the
        correction can take out.
    flat_field : bool
        As in ``TubeLensRequest``, but False to start with.
    largest_bow_um : float or None
        The most that the focal plane may be curved, in the sample behind an objective
        (``core.focal_bow`` says which is assumed), whether or not that counts as blur. None: no
        limit; the bow is said in any case.
    """

    beam_diameter_mm: float = 4.0
    beam_profile: str = GAUSSIAN
    field_deg: float | None = None  # type: ignore[assignment]  # filled in by ``checked_scan``
    wavelengths_nm: tuple[float, ...] = (920.0, 980.0, 1040.0)
    colours_together: bool = False
    fewest_lenses: int = FEWEST_LENSES
    most_lenses: int = MOST_LENSES_AT_FIRST
    build_limits: BuildLimits = field(default=SCANNER_LIMITS, kw_only=True)
    scanner: str | None = DEFAULT_SCANNER
    mirror_width_mm: float | None = None
    least_mirror_room_mm: float = 18.0
    most_mirror_distance_mm: float | None = None
    telecentric_limit_deg: float = 1.0
    scan_law: str = F_THETA
    scan_error_limit_percent: float = 3.0
    flat_field: bool = field(default=False, kw_only=True)
    largest_bow_um: float | None = field(default=None, kw_only=True)

    @property
    def one_at_a_time(self) -> bool:
        """True if the focus is set again for each wavelength."""
        return not self.colours_together and len(self.wavelengths_nm) > 1

    @property
    def lit_diameter_mm(self) -> float:
        """As ``TubeLensRequest``'s; the scanner's face cuts a Gaussian beam."""
        return lit_width_mm(
            self.beam_diameter_mm,
            self.beam_profile,
            [cut_by_scanner_mm(self.scanner, self.mirror_width_mm)],
        )


def check_largest_bow(largest_bow_um: float | None) -> None:
    """Raise ValueError unless the limit on the bow of the focal plane, if given, is a number above 0."""
    if largest_bow_um is not None and not 0.0 < largest_bow_um < math.inf:
        raise ValueError("The largest bow of the focal plane (largest_bow_um) must be more than 0")


def check_mirror_width(mirror_width_mm: float | None) -> None:
    """Raise ValueError unless the width of a mirror, if given, is a number above 0."""
    if mirror_width_mm is not None and not 0.0 < mirror_width_mm < math.inf:
        raise ValueError("The width of the scanner's mirror (mirror_width_mm) must be more than 0")


def cut_by_scanner_mm(scanner: str | None, mirror_width_mm: float | None) -> float | None:
    """How wide the light is that a scanner's mirror lets on; None if nothing is known of it."""
    return mirror_width_mm if scanner is None else face_width_mm(_scanner(scanner))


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
    if checked_place(request.free_space_at) == BEFORE:
        # The scanner and what else stands there share the room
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
    check_mirror_width(request.mirror_width_mm)
    check_largest_bow(request.largest_bow_um)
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
    if not request.least_mirror_room_mm <= furthest < math.inf:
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
    result = checked(filled, MOST_LENSES)
    assert isinstance(result, ScanLensRequest)
    return result


def face_width_mm(entry: ScannerEntry) -> float:
    """The width of the round beam that a scanner's mirror nearest the lenses takes at rest, on its
    whole face: beyond a stated clear aperture a mirror still sends light on."""
    last = len(entry.mirrors) - 1 if entry.is_pair else None
    return passing_beam_mm(entry.part_number, last, (0.0,))


def widest_beam_mm(entry: ScannerEntry, field_deg: float) -> float:
    """The widest round beam, along the axis, that stays on a scanner's mirrors at every angle up
    to ``field_deg``, or to the most it turns. A stated clear aperture is an ellipse on the
    face, the beam's footprint another, longest across the shaft; without one, the whole face
    counts, by trace (``scanner_parts.passing_beam_mm``)."""
    angles = [min(field_deg, mirror.max_optical_angle_deg) for mirror in entry.mirrors]
    clear_mm = entry.mirrors[0].clear_aperture_mm
    if clear_mm is None or entry.is_pair:
        return passing_beam_mm(entry.part_number, None, tuple(angles))
    along_mm, across_mm = clear_mm
    at_rest = math.radians(MIRROR_AT_REST_DEG)
    steepest = math.radians(MIRROR_AT_REST_DEG + angles[0] / 2.0)  # the mirror turns by half
    # The face is in front of the shaft it turns about, so the beam's middle moves on it
    moved_mm = (
        entry.mirrors[0].pivot_depth_mm
        * (math.sin(steepest) - math.sin(at_rest))
        / math.cos(steepest)
    )
    return min(along_mm, (across_mm - 2.0 * moved_mm) * math.cos(steepest))


def mirror_sentence(request: ScanLensRequest) -> str:
    """Whether the beam stays on the scanner's mirror at every angle; "" if nothing is known of it.
    A beam that does stays round, as the mirror is flat."""
    if request.scanner is None:
        if request.mirror_width_mm is None:
            return ""
        text = f"The scanner is not in the catalogue. Its mirror passes {request.mirror_width_mm:g} mm of light"
        if request.beam_diameter_mm > request.mirror_width_mm:
            return (
                f"{text}. THE BEAM IS WIDER THAN THAT ({request.beam_diameter_mm:g} mm): light is lost there, "
                "which is not counted."
            )
        return f"{text}, as given; whether it turns as far as asked is yours to check."
    assert request.field_deg is not None  # filled in by ``checked_scan``
    entry = _scanner(request.scanner)
    largest = max(each.max_optical_angle_deg for each in entry.mirrors)
    widest_mm = widest_beam_mm(entry, request.field_deg)
    clear = "'s clear aperture" if entry.mirrors[0].clear_aperture_mm else ""
    text = (
        f"The scanner is the {entry.part_number}, which turns the beam up to {largest:g} deg each "
        "way. At 45 deg to the beam, "
        + ("its mirrors take" if entry.is_pair else f"its mirror{clear} takes")
        + f" a beam up to {widest_mm:.1f} mm wide at every scan angle"
    )
    if request.beam_diameter_mm > widest_mm:
        text += (
            f". THE BEAM IS WIDER THAN THAT ({request.beam_diameter_mm:g} mm): light is "
            "lost there, which is not counted."
        )
    else:
        text += f", so the {request.beam_diameter_mm:g} mm beam stays whole and round."
    if request.field_deg > largest:
        text += f" THE SCANNER DOES NOT TURN THE BEAM AS FAR AS THE {request.field_deg:g} DEG ASKED FOR."
    return text


def room_sentence(request: ScanLensRequest) -> str:
    """What the room for the scanner is, and that it is the user's to check."""
    room_mm = request.least_mirror_room_mm
    text = (
        f"CHECK THE ROOM FOR THE SCANNER: {room_mm:g} mm were left from the middle of the mirror to "
        "the first glass (least_mirror_room_mm). "
    )
    if request.scanner is not None:
        assert request.field_deg is not None
        needed_mm = mirror_reach_mm(request)
        text += (
            f"The turning mirror and the beam coming in at 90 deg take up {needed_mm:.1f} mm of it. "
            "The rest is for the lens's mount and whatever holds the scanner, which RayCrafter "
            "does not know. "
        )
    return text + (
        "It matters: with less room better designs can be found, and with more, worse ones."
    )


def less_mirror_room(mirror_mm: float, room_mm: float) -> list[str]:
    """What to say of a lens to buy whose mirror stands nearer than the room asked for."""
    if mirror_mm >= room_mm:
        return []
    return [
        f"Its mirror stands {mirror_mm:.1f} mm in front of it, nearer than the {room_mm:g} mm of room "
        "asked for"
    ]


def mirror_reach_mm(request: ScanLensRequest | RelayRequest) -> float:
    """How far the scanner's mirror, at its largest turn towards the lens, or the edge of the
    beam coming in at 90 degrees, reaches from the middle of the mirror towards the lens."""
    assert request.scanner is not None and request.field_deg is not None
    assert request.beam_diameter_mm is not None
    outline = _scanner(request.scanner).mirrors[-1].outline  # the last, next to the lens
    half_mm = outline.length_mm / 2.0 or max(abs(v) for _, v in outline.vertices_mm)
    flattest = math.radians(MIRROR_AT_REST_DEG - request.field_deg / 2.0)
    return max(half_mm * math.cos(flattest), request.beam_diameter_mm / 2.0)

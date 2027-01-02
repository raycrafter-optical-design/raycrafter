"""What is asked of a search for a scan lens and a tube lens together (#593).

``RelayRequest`` is the form: only what the light goes to must be given: an objective, by its back
aperture or by its focal length and NA, or the next scanning mirror (``next_mirror``), by the width
of the beam on it. The rest starts at what an 8 kHz resonant scanner with a 4 mm beam needs for
two-photon imaging. ``checked_relay`` refuses what makes no sense and fills in the rest. It has no
Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from raycrafter.core.build_limits import SCANNER_LIMITS, BuildLimits
from raycrafter.core.fast_trace import Light
from raycrafter.core.scan_lens_request import (
    DEFAULT_SCANNER,
    WIDEST_LENS_MM,
    _scanner,
    check_mirror_width,
    cut_by_scanner_mm,
    face_width_mm,
    mirror_reach_mm,
    mirror_sentence,
    widest_beam_mm,
)
from raycrafter.core.search_limits import BEHIND, SearchLimits, check_numbers, checked_limits
from raycrafter.core.search_pupil import GAUSSIAN, checked_profile, fill_factor, lit_width_mm
from raycrafter.core.tube_lens_request import (
    LARGEST_FIELD_DEG,
    MOST_DESIGNS,
    SUPPLIERS,
    _positive,
    as_list,
    checked_suppliers,
    checked_wavelengths,
)

DEFAULT_BEAM_MM = 4.0
SCAN_FOCAL_MM = (40.0, 60.0)  # with no range given; no more than gives the tube lens:
LONGEST_TUBE_FOCAL_MM = 250.0
# Onto a next mirror, where the tube lens is about as long as the scan lens: longer is sharper there
SCAN_FOCAL_ONTO_MIRROR_MM = (60.0, 100.0)
FREE_SPACE_MM = 50.0  # between the tube lens and the objective: a dichroic at 45 deg and its cube
NEXT_MIRROR_SPACE_MM = 18.0  # the same in front of a next mirror: as much as for the first
PLAIN = "plain"  # a next mirror that is no scanner of the catalogue
LONGEST_SHARE = 1.25  # of the length of the relay of two thin lenses, 2 (f scan + f tube)
MOST_MIRROR_DISTANCE_SHARE = 1.6
FEWEST_OF_SCAN_LENS, MOST_OF_EACH = 2, 3
FEWEST_LENSES = FEWEST_OF_SCAN_LENS + 1
MOST_LENSES = 2 * MOST_OF_EACH


@dataclass(frozen=True)
class RelayRequest(SearchLimits):
    """A scan lens and a tube lens to be found together. The limits on pulse stretching are
    ``SearchLimits``'s; its ``free_space_mm`` is the room between the last glass and the
    objective's back aperture (None: 50 mm), or the middle of the next mirror (None: 18 mm).

    Attributes
    ----------
    back_aperture_mm : float or None
        The diameter of the objective's back aperture. None: 2 x focal length x NA. With a
        ``next_mirror``, the width of the beam wanted on it.
    next_mirror : str or None
        The light goes onto another scanning mirror and not into an objective: a scanner's part
        number, or ``PLAIN`` for any other. The light is judged as before: parallel, sharp and
        still where the mirror stands. None: into an objective.
    objective_focal_mm, objective_na : float or None
        Used where the back aperture is not given.
    objective_angle_deg : float or None
        The largest angle to the axis at which the objective takes light (half its field number
        over the focal length of its maker's tube lens, as an angle). A scan that goes further is
        refused. None: not known, and the result says at what angle the light arrives.
    scanner : str or None
        As ``ScanLensRequest.scanner``. None: ``field_deg`` must be given.
    mirror_width_mm : float or None
        As ``ScanLensRequest.mirror_width_mm``.
    field_deg : float or None
        The largest angle of the beam to the axis at the mirror (half the optical angle peak to
        peak). None: the scanner's largest.
    beam_diameter_mm : float or None
        At the mirror. None: the back aperture over ``magnification``, or 4 mm without that.
    beam_profile : str
        "gaussian" (a laser beam; ``beam_diameter_mm`` is then its diameter at 1/e^2) or "uniform", evenly
        lit up to an edge. A Gaussian beam is judged out to where something cuts it
        (``lit_diameter_mm``): the scanner's face, and the
        back aperture or the face of the next scanner.
    magnification : float or None
        The beam at the back aperture over that at the mirror: the tube lens's focal length over
        the scan lens's. None: what makes the beam fill the back aperture.
    scan_focal_mm, tube_focal_mm : (float, float) or None
        The ranges of the two focal lengths; where both are given, both are kept. None: a scan lens of
        40 to 60 mm, less where the tube lens would be longer than 250 mm; onto a next mirror 60 to
        100 mm, less where ``longest_mm`` is too short for that.
    colours_together : bool
        True if all are used at the same time, so that one focus serves them all. False: one at a
        time, its focus set for it; what a design does with two or all of them at once is then
        reported beside (``AsBuilt.in_one_focus``, #636).
    least_mirror_room_mm : float
        As in ``ScanLensRequest``.
    most_mirror_distance_mm : float or None
        None: 1.6 x the scan lens's focal length.
    longest_mm : float or None
        From the mirror to the back aperture. None: a quarter more than two thin lenses need.
    wander_limit_percent : float
        How far the middle of the beam may move on the back aperture over the scan, in per cent of
        the aperture's diameter.
    fewest_lenses, most_lenses : int
        Of scan lens and tube lens together, 3 to 6: the scan lens has 2 or 3, the tube lens 1 to 3.
    designs, as_built, as_built_builds, adjustments, suppliers, preferred_supplier,
    preference_margin_percent, smallest_diameter_mm, largest_diameter_mm, any_coating, leave_out
        As in ``ScanLensRequest``.
    flat_field : bool
        As in ``ScanLensRequest``: at the sample behind the objective.
    largest_bow_um : float or None
        As in ``ScanLensRequest``.
    """

    back_aperture_mm: float | None = None
    objective_focal_mm: float | None = None
    objective_na: float | None = None
    objective_angle_deg: float | None = None
    next_mirror: str | None = None
    build_limits: BuildLimits = field(default=SCANNER_LIMITS, kw_only=True)
    flat_field: bool = field(default=False, kw_only=True)
    largest_bow_um: float | None = field(default=None, kw_only=True)
    scanner: str | None = DEFAULT_SCANNER
    mirror_width_mm: float | None = None
    field_deg: float | None = None
    beam_diameter_mm: float | None = None
    beam_profile: str = GAUSSIAN
    magnification: float | None = None
    wavelengths_nm: tuple[float, ...] = (920.0, 980.0, 1040.0)
    colours_together: bool = False
    scan_focal_mm: tuple[float, float] | None = None
    tube_focal_mm: tuple[float, float] | None = None
    least_mirror_room_mm: float = 18.0
    most_mirror_distance_mm: float | None = None
    longest_mm: float | None = None
    wander_limit_percent: float = 3.0
    fewest_lenses: int = 4
    most_lenses: int = MOST_LENSES
    suppliers: tuple[str, ...] = SUPPLIERS
    preferred_supplier: str | None = None
    preference_margin_percent: float = 5.0
    smallest_diameter_mm: float | None = None
    largest_diameter_mm: float | None = None
    any_coating: bool = False
    leave_out: tuple[str, ...] = ()
    designs: int = 5
    as_built: bool = True
    as_built_builds: int = 30
    adjustments: bool = True

    @property
    def one_at_a_time(self) -> bool:
        """True if the focus is set again for each wavelength."""
        return not self.colours_together and len(self.wavelengths_nm) > 1

    @property
    def goes_to(self) -> str:
        """What the light goes to, in words."""
        return "the objective" if self.next_mirror is None else "the next mirror"

    @property
    def arrives_at(self) -> str:
        """The plane where it is judged, in words."""
        return "the back aperture" if self.next_mirror is None else "the next mirror"

    @property
    def takes_beam_mm(self) -> float | None:
        """The widest beam that what the light goes to takes in; None for a next mirror that is not named."""
        from raycrafter.core.scan_lens_request import widest_beam_mm
        from raycrafter.lenscatalog.scanners import find_scanner

        if self.next_mirror is None:
            return self.back_aperture_mm
        if self.next_mirror == PLAIN:
            return None
        return float(widest_beam_mm(find_scanner(self.next_mirror), 0.0))

    @property
    def lit_diameter_mm(self) -> float:
        """How wide the light at the mirror is that the designs are judged with
        (``search_pupil.lit_width_mm``). What the back aperture or the next scanner cuts off
        reaches no focus, so it does not count either."""
        assert self.beam_diameter_mm is not None and self.magnification is not None
        cuts = [cut_by_scanner_mm(self.scanner, self.mirror_width_mm)]
        if self.next_mirror is None:
            assert self.back_aperture_mm is not None
            cuts.append(self.back_aperture_mm / self.magnification)
        elif self.next_mirror != PLAIN:
            cuts.append(face_width_mm(_scanner(self.next_mirror)) / self.magnification)
        return lit_width_mm(self.beam_diameter_mm, self.beam_profile, cuts)

    @property
    def clear_diameter_needed_mm(self) -> float:
        """The width of the light at the first lens, with the mirror as near as it may be."""
        assert self.field_deg is not None
        shift_mm = self.least_mirror_room_mm * math.tan(math.radians(self.field_deg))
        return self.lit_diameter_mm + 2.0 * shift_mm

    @property
    def angle_at_objective_deg(self) -> float:
        """The largest angle at which the light enters the objective."""
        assert self.field_deg is not None and self.magnification is not None
        tangent = math.tan(math.radians(self.field_deg)) / self.magnification
        return math.degrees(math.atan(tangent))


def _checked_range(name: str, given: object) -> tuple[float, float]:
    """A range of focal lengths; one number is a range of nothing but itself."""
    values = [float(each) for each in as_list(given)]  # type: ignore[arg-type]
    if len(values) == 1:
        values *= 2
    if len(values) != 2 or not all(math.isfinite(each) and each > 0.0 for each in values):
        raise ValueError(f"Give the {name} as the least and the greatest, in mm")
    if values[0] > values[1]:
        raise ValueError(f"The least {name} is more than the greatest")
    return values[0], values[1]


def _aperture(request: RelayRequest) -> float:
    """The back aperture's diameter, given or 2 f NA."""
    focal, na = request.objective_focal_mm, request.objective_na
    for name, value in (
        ("back aperture", request.back_aperture_mm),
        ("objective's focal length", focal),
        ("objective's NA", na),
    ):
        _positive(name, value)
    if request.next_mirror is not None:
        if any(each is not None for each in (focal, na, request.objective_angle_deg)):
            raise ValueError("Give an objective or the next mirror (next_mirror), not both")
        if request.back_aperture_mm is None:
            raise ValueError("Give the width of the beam on the next mirror (back_aperture_mm)")
    if request.back_aperture_mm is not None:
        return float(request.back_aperture_mm)
    if focal is None or na is None:
        raise ValueError(
            "Give the objective's back aperture (back_aperture_mm), or its focal length and NA "
            "(objective_focal_mm, objective_na)"
        )
    return 2.0 * focal * na


def _usual_scan_range(request: RelayRequest, magnification: float) -> tuple[float, float]:
    """The scan lens's focal lengths if no range is given: longer ones onto a next mirror, as far as
    the greatest length allows."""
    if request.next_mirror is None:
        return SCAN_FOCAL_MM
    low, high = SCAN_FOCAL_ONTO_MIRROR_MM
    if request.longest_mm is not None:
        by_length = 1.1 * request.longest_mm / (2.0 * (1.0 + magnification))
        high = min(high, by_length)
    return min(low, 0.6 * high), high


def _scan_range(request: RelayRequest, magnification: float) -> tuple[float, float]:
    """The scan lens's focal lengths that both ranges allow."""
    low, high = _usual_scan_range(request, magnification)
    if request.scan_focal_mm is not None:
        low, high = _checked_range("focal length of the scan lens", request.scan_focal_mm)
    if request.tube_focal_mm is not None:
        shortest, longest = _checked_range("focal length of the tube lens", request.tube_focal_mm)
        by_tube = (shortest / magnification, longest / magnification)
        if request.scan_focal_mm is None:
            return by_tube
        low, high = max(low, by_tube[0]), min(high, by_tube[1])
        if low > high * (1.0 + 1e-9):
            raise ValueError(
                f"A tube lens of {shortest:g} to {longest:g} mm needs a scan lens of "
                f"{by_tube[0]:.1f} to {by_tube[1]:.1f} mm for a magnification of "
                f"{magnification:.3g}, which is outside the range given for it"
            )
        return low, max(low, high)
    if request.scan_focal_mm is None:
        high = max(low, min(high, LONGEST_TUBE_FOCAL_MM / magnification))
    return low, high


def checked_relay(request: RelayRequest) -> RelayRequest:
    """The request with every value filled in and the wavelengths in order.

    Raises
    ------
    ValueError
        With the reason, if a value makes no sense.
    """
    aperture_mm = _aperture(request)
    if request.next_mirror not in (None, PLAIN):
        _scanner(str(request.next_mirror))  # refuses one that the catalogue does not have
    field_deg = request.field_deg
    if request.scanner is not None:
        largest = max(each.max_optical_angle_deg for each in _scanner(request.scanner).mirrors)
        field_deg = largest if field_deg is None else field_deg
    if field_deg is None:
        raise ValueError("Give the largest scan angle (field_deg), or a scanner")
    for name, value in (
        ("scan angle", field_deg),
        ("beam diameter", request.beam_diameter_mm),
        ("magnification", request.magnification),
        ("room for the scanner", request.least_mirror_room_mm),
        ("greatest distance to the mirror", request.most_mirror_distance_mm),
        ("greatest length", request.longest_mm),
        ("limit on how far the beam wanders", request.wander_limit_percent),
        ("angle the objective takes", request.objective_angle_deg),
        ("smallest lens diameter", request.smallest_diameter_mm),
        ("largest lens diameter", request.largest_diameter_mm),
    ):
        _positive(name, value)
    check_mirror_width(request.mirror_width_mm)
    _positive("margin for the preferred supplier", request.preference_margin_percent, True)
    if field_deg > LARGEST_FIELD_DEG:
        raise ValueError(f"The scan angle must be at most {LARGEST_FIELD_DEG:g} degrees")
    beam_mm, magnification = request.beam_diameter_mm, request.magnification
    if beam_mm is None:
        beam_mm = DEFAULT_BEAM_MM if magnification is None else aperture_mm / magnification
    if magnification is None:
        magnification = aperture_mm / beam_mm
    if magnification < 1.0:
        raise ValueError(
            f"The beam would get narrower ({beam_mm:g} mm at the mirror, "
            f"{magnification * beam_mm:g} mm at {request.goes_to.removeprefix('the ')}): this search is for "
            "relays that widen it or keep its width"
        )
    wavelengths = checked_wavelengths(request.wavelengths_nm)
    suppliers, preferred = checked_suppliers(request.suppliers, request.preferred_supplier)
    check_numbers(request, MOST_DESIGNS)
    if not FEWEST_LENSES <= request.fewest_lenses <= request.most_lenses <= MOST_LENSES:
        raise ValueError(
            f"The numbers of lenses, scan lens and tube lens together, must be from {FEWEST_LENSES} "
            f"to {MOST_LENSES}, the fewest no more than the most"
        )
    low, high = _scan_range(request, magnification)
    usual_free_mm = FREE_SPACE_MM if request.next_mirror is None else NEXT_MIRROR_SPACE_MM
    free_mm = usual_free_mm if request.free_space_mm is None else request.free_space_mm
    furthest = request.most_mirror_distance_mm
    if furthest is None:
        furthest = max(MOST_MIRROR_DISTANCE_SHARE * high, request.least_mirror_room_mm)
    if furthest < request.least_mirror_room_mm:
        raise ValueError("The greatest distance to the mirror is less than the scanner's room")
    longest = request.longest_mm
    if longest is None:
        longest = LONGEST_SHARE * 2.0 * (1.0 + magnification) * high
    filled = replace(
        request,
        back_aperture_mm=aperture_mm,
        field_deg=float(field_deg),
        beam_diameter_mm=float(beam_mm),
        beam_profile=checked_profile(request.beam_profile),
        magnification=float(magnification),
        wavelengths_nm=wavelengths,
        suppliers=suppliers,
        preferred_supplier=preferred,
        leave_out=tuple(str(part).strip() for part in as_list(request.leave_out)),
        scan_focal_mm=(low, high),
        tube_focal_mm=(low * magnification, high * magnification),
        most_mirror_distance_mm=float(furthest),
        longest_mm=float(longest),
        free_space_mm=float(free_mm),
        free_space_at=BEHIND,
    )
    filled = checked_limits(filled, wavelengths)
    accepted = request.objective_angle_deg
    if accepted is not None and filled.angle_at_objective_deg > accepted * (1.0 + 1e-6):
        most = math.degrees(math.atan(magnification * math.tan(math.radians(accepted))))
        raise ValueError(
            f"The light would enter the objective at up to {filled.angle_at_objective_deg:.2f} deg, "
            f"and it takes {accepted:g} deg: scan by at most {most:.1f} deg each way (field_deg), or "
            "magnify more, with a narrower beam at the mirror"
        )
    widest = request.largest_diameter_mm
    if widest is None:
        widest = max(WIDEST_LENS_MM, 1.5 * filled.clear_diameter_needed_mm, 1.5 * aperture_mm)
    if request.smallest_diameter_mm is not None and request.smallest_diameter_mm > widest:
        raise ValueError("The smallest lens diameter is above the largest")
    return replace(filled, largest_diameter_mm=float(widest))


def _next_mirror_sentences(request: RelayRequest) -> list[str]:
    """What the light at the next mirror is, and what of it is the user's to check."""
    assert request.beam_diameter_mm is not None and request.magnification is not None
    beam_mm = request.magnification * request.beam_diameter_mm
    said = [
        f"The {request.beam_diameter_mm:g} mm beam arrives {beam_mm:.3g} mm wide on the next mirror, "
        f"at up to {request.angle_at_objective_deg:.2f} deg to the axis.",
        f"CHECK THE ROOM FOR THE NEXT MIRROR: at least {request.free_space_mm:g} mm were left from "
        "the last glass to its middle (free_space_mm), and its housing must fit in there too.",
    ]
    if request.next_mirror != PLAIN:
        assert request.next_mirror is not None
        widest_mm = widest_beam_mm(_scanner(request.next_mirror), 0.0)
        said[0] += (
            f" The {request.next_mirror}, at 45 deg to the beam and at rest, takes {widest_mm:.1f} mm"
            + (": THE BEAM IS WIDER, and light is lost there." if beam_mm > widest_mm else ".")
        )
    return said


def objective_sentences(request: RelayRequest) -> list[str]:
    """What the light at the objective or the next mirror is, and what of it is the user's to
    check."""
    if request.next_mirror is not None:
        return _next_mirror_sentences(request)
    assert request.back_aperture_mm is not None and request.magnification is not None
    assert request.beam_diameter_mm is not None
    beam_mm = request.magnification * request.beam_diameter_mm
    share = beam_mm / request.back_aperture_mm
    said = [
        f"The {request.beam_diameter_mm:g} mm beam arrives {beam_mm:.3g} mm wide at the back aperture "
        f"of {request.back_aperture_mm:.3g} mm ({100.0 * share:.0f} % of it), at up to "
        f"{request.angle_at_objective_deg:.2f} deg to the axis."
    ]
    if request.objective_angle_deg is None:
        said[0] += (
            " CHECK THAT THE OBJECTIVE TAKES THIS ANGLE (objective_angle_deg): it is half its field "
            "number over the focal length of its maker's tube lens."
        )
    focal = request.objective_focal_mm
    if focal is not None:
        side_mm = 2.0 * focal * math.tan(math.radians(request.angle_at_objective_deg))
        said[0] += f" With f = {focal:g} mm the scan line is {side_mm:.2f} mm long in the sample."
    return said


def scanner_sentences(request: RelayRequest) -> list[str]:
    """The room for the scanner, which is the user's to check, and whether the beam stays on it."""
    room_mm = request.least_mirror_room_mm
    text = (
        f"CHECK THE ROOM FOR THE SCANNER: at least {room_mm:g} mm were left from the middle of the "
        "mirror to the first glass (least_mirror_room_mm)."
    )
    if request.scanner is not None:
        text += (
            f" The turning mirror and the beam coming in at 90 deg take up "
            f"{mirror_reach_mm(request):.1f} mm of it."  # type: ignore[arg-type]
        )
    mirror = mirror_sentence(request)  # type: ignore[arg-type]
    return [text, *([mirror] if mirror else [])]


def light_of(request: RelayRequest) -> Light:
    """The light at the scan mirror that a request (``checked_relay``) asks about."""
    assert request.beam_diameter_mm is not None and request.field_deg is not None
    return Light(
        request.lit_diameter_mm / 2.0,
        request.field_deg,
        request.wavelengths_nm,
        request.colours_together,
        own_focus=request.one_at_a_time,
        flat_field=request.flat_field,
        fill_factor=fill_factor(
            request.beam_diameter_mm, request.beam_profile, request.lit_diameter_mm
        ),
    )

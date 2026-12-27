"""What is asked of a search for a scan lens and a tube lens together (#593).

``RelayRequest`` is the form: only the objective must be given, by its back aperture or by its focal
length and NA. The rest starts at what an 8 kHz resonant scanner with a 4 mm beam needs for
two-photon imaging. ``checked_relay`` refuses what makes no sense and fills in the rest. It has no
Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from raycrafter.core.scan_lens_request import (
    DEFAULT_SCANNER,
    WIDEST_LENS_MM,
    _scanner,
    mirror_reach_mm,
    mirror_sentence,
)
from raycrafter.core.search_limits import BEHIND, SearchLimits, checked_limits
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
FREE_SPACE_MM = 50.0  # between the tube lens and the objective: a dichroic at 45 deg and its cube
LONGEST_SHARE = 1.25  # of the length of the relay of two thin lenses, 2 (f scan + f tube)
MOST_MIRROR_DISTANCE_SHARE = 1.6
FEWEST_OF_SCAN_LENS, MOST_OF_EACH = 2, 3
FEWEST_LENSES = FEWEST_OF_SCAN_LENS + 1
MOST_LENSES = 2 * MOST_OF_EACH


@dataclass(frozen=True)
class RelayRequest(SearchLimits):
    """A scan lens and a tube lens to be found together. The limits on pulse stretching are
    ``SearchLimits``'s; its ``free_space_mm`` is the room between the last glass and the
    objective's back aperture (None: 50 mm).

    Attributes
    ----------
    back_aperture_mm : float or None
        The diameter of the objective's back aperture. None: 2 x focal length x NA.
    objective_focal_mm, objective_na : float or None
        Used where the back aperture is not given.
    objective_angle_deg : float or None
        The largest angle to the axis at which the objective takes light (half its field number
        over the focal length of its maker's tube lens, as an angle). A scan that goes further is
        refused. None: not known, and the result says at what angle the light arrives.
    scanner : str or None
        As ``ScanLensRequest.scanner``. None: ``field_deg`` must be given.
    field_deg : float or None
        The largest angle of the beam to the axis at the mirror (half the optical angle peak to
        peak). None: the scanner's largest.
    beam_diameter_mm : float or None
        At the mirror. None: the back aperture over ``magnification``, or 4 mm without that.
    magnification : float or None
        The beam at the back aperture over that at the mirror: the tube lens's focal length over
        the scan lens's. None: what makes the beam fill the back aperture.
    scan_focal_mm, tube_focal_mm : (float, float) or None
        The ranges of the two focal lengths; where both are given, both are kept. None: a scan lens of
        40 to 60 mm, less where the tube lens would be longer than 250 mm.
    colours_together : bool
        As in ``ScanLensRequest``. One focus serves all wavelengths either way.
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
    """

    back_aperture_mm: float | None = None
    objective_focal_mm: float | None = None
    objective_na: float | None = None
    objective_angle_deg: float | None = None
    scanner: str | None = DEFAULT_SCANNER
    field_deg: float | None = None
    beam_diameter_mm: float | None = None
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
    def clear_diameter_needed_mm(self) -> float:
        """The width of the light at the first lens, with the mirror as near as it may be."""
        assert self.field_deg is not None and self.beam_diameter_mm is not None
        shift_mm = self.least_mirror_room_mm * math.tan(math.radians(self.field_deg))
        return self.beam_diameter_mm + 2.0 * shift_mm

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
    if request.back_aperture_mm is not None:
        return float(request.back_aperture_mm)
    if focal is None or na is None:
        raise ValueError(
            "Give the objective's back aperture (back_aperture_mm), or its focal length and NA "
            "(objective_focal_mm, objective_na)"
        )
    return 2.0 * focal * na


def _scan_range(request: RelayRequest, magnification: float) -> tuple[float, float]:
    """The scan lens's focal lengths that both ranges allow."""
    low, high = SCAN_FOCAL_MM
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
            f"{magnification * beam_mm:g} mm at the objective): this search is for relays that "
            "widen it or keep its width"
        )
    wavelengths = checked_wavelengths(request.wavelengths_nm)
    suppliers, preferred = checked_suppliers(request.suppliers, request.preferred_supplier)
    if not FEWEST_LENSES <= request.fewest_lenses <= request.most_lenses <= MOST_LENSES:
        raise ValueError(
            f"The numbers of lenses, scan lens and tube lens together, must be from {FEWEST_LENSES} "
            f"to {MOST_LENSES}, the fewest no more than the most"
        )
    if not 1 <= request.designs <= MOST_DESIGNS:
        raise ValueError(f"The number of designs must be from 1 to {MOST_DESIGNS}")
    if request.as_built_builds < 10:
        raise ValueError("At least 10 builds are needed to say how a design is as built")
    low, high = _scan_range(request, magnification)
    free_mm = FREE_SPACE_MM if request.free_space_mm is None else request.free_space_mm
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


def objective_sentences(request: RelayRequest) -> list[str]:
    """What the light at the objective is, and what of it is the user's to check."""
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

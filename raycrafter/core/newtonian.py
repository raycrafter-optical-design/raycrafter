"""The Newtonian telescope instrument (#369), at prime focus: a paraboloid and its diagonal.

The user gives the primary mirror's diameter D and focal ratio N, the fully illuminated field d
wanted at the focal plane (at most the field stop of the largest eyepiece), and the distance
L from the diagonal to the focal plane. The builder works out the rest:

- **The primary**: a paraboloid (conic -1) of focal length f = N D, the aperture stop.
- **The diagonal**: an elliptical flat at 45 degrees, f - L in front of the focus, which turns
  the light to the focuser (up in the side view). Its major axis is minor x sqrt(2), as for
  any diagonal cut at 45 degrees, so seen along the axis it is a circle of the minor axis.
  The cone of light that fully lights a field of diameter d is, at the diagonal,

      w = d + (D - d) L / F

  wide (the rays from the rim of the primary to the far edge of the field, by similar
  triangles; F is f less the paraboloid's sag at the rim, ``rim_to_focus_mm``), the textbook
  minor axis with F = f. But the 45 degree face cuts the cone obliquely, in an ellipse that
  seen along the axis is larger than w; the minor axis is the smallest circle that holds it
  (``minor_axis_mm``): w / (1 - b^2) with the offset, w / (1 - b) without,
  b = (D - d) / (2 F). The diagonal is exactly that size (#444).
- **Its offset** (optional, on by default): the cone of light meets the 45 degree face further
  out on the side towards the primary than on the side towards the focuser, so a diagonal
  centred on the axis must be larger. Offset, its centre moves towards the primary and away
  from the focuser so that the cone's section is centred on it (``offset_mm``).
- **The obstruction**: the diagonal's shadow on the light coming in, a disc of the minor axis
  (the round outline the diagonal has seen along the axis), off the axis by the diagonal's
  offset across it, and the spider that holds it: always four
  vanes, ``DEFAULT_VANE_WIDTH_MM`` wide (#444).
- **A coma corrector** (optional, #411): one of the catalogue's coma correctors
  (``raycrafter.lenscatalog.other.coma_correctors``), offered whatever the mirror (Rob,
  2026-12-16: correctors of this kind are used on a range of mirrors, and only the focal ratio
  matters). It goes at its fixed design spacing s in front of the mirror's focus, as such
  correctors are used: the spacing is not scaled with the focal ratio. It is designed for one
  focal ratio; the results show that beside the mirror's (``corrector_result``), with a note
  when they are more than a stop apart. The focus moves behind the corrector to its paraxial
  image of the mirror's focus (``corrector_trace``).

RayCrafter traces one straight path (``fold_mirrors``): z is the distance along the light. The
light first passes the diagonal on its way in, f - L in front of the primary, then reflects off
the primary and meets the diagonal again f - L behind it, then goes L on to the focus. Unfolded,
the elements are therefore, from the front of the instrument:

    obstruction (z = 0), primary (z = f - L), diagonal (z = 2 (f - L)), focus (z = 2 f - L),

and a coma corrector, if there is one, from z = 2 f - L - s on.

The primary at normal incidence mirrors the path through its vertex plane but keeps x and y
(``mirror_optiland``), so the shadow and the diagonal are both at the same x and y; for a beam
at an angle the shadow is where the real diagonal's is, (f - L) tan(angle) off the axis. The
tube itself is not modelled.

Its kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from raycrafter.core import fold_mirrors, obstructions, placement
from raycrafter.core.eyepieces import BARREL_FIELD_STOPS_MM, with_eyepiece
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.instrument_kinds import (
    InputSpec,
    InstrumentKind,
    InstrumentResult,
    TelescopeOptics,
)
from raycrafter.core.prescription import prescription_from_zmx_text
from raycrafter.core.state import (
    DEFAULT_VANE_COUNT,
    DEFAULT_VANE_WIDTH_MM,
    AnyElement,
    InstrumentInput,
    MirrorShape,
    ObstructionShape,
)
from raycrafter.lenscatalog.other import ComaCorrector, coma_correctors

# The default L, from the diagonal to the focal plane, is the tube's inner radius plus the
# focuser's height: the radius is D / 2 and TUBE_CLEARANCE_MM, and the focal plane is
# FOCUSER_HEIGHT_MM beyond the tube wall (a low-profile focuser racked part way in). For a
# 200 mm mirror this gives L = 150 mm.
TUBE_CLEARANCE_MM = 15.0
FOCUSER_HEIGHT_MM = 35.0
AUTOMATIC = 0.0  # an L of 0 means "work it out from D"

ON, OFF = "on", "off"
ARCMIN_PER_RADIAN = 60.0 * 180.0 / math.pi
ARCSEC_PER_RADIAN = 60.0 * ARCMIN_PER_RADIAN

# For the summary: Dawes' limit on the closest double star resolved is 116 / D arcsec (D in mm),
# and eyepieces are useful from an exit pupil of 7 mm (a dark-adapted eye) down to 0.5 mm.
DAWES_ARCSEC_MM = 116.0
LARGEST_EXIT_PUPIL_MM = 7.0
SMALLEST_EXIT_PUPIL_MM = 0.5

# The coma corrector input: none, or a coma corrector of the catalogue by part number.
NO_CORRECTOR = "none"
# The corrector's focus and focal length are worked out at the d line, the primary wavelength
# of the corrector designs.
D_LINE_NM = 587.5618
# A corrector is said to suit a mirror whose focal ratio is within a stop of its design's: two
# focal ratios N1 and N2 are 2 log2(N2 / N1) stops apart.
STOPS_APART_FOR_NOTE = 1.0

SMALLEST_DIAMETER_MM = 25.0
LARGEST_DIAMETER_MM = 1500.0
FOCAL_RATIO_RANGE = (2.0, 20.0)


def focal_length_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The primary's focal length f = N D (mm)."""
    return float(inputs["focal_ratio"]) * float(inputs["primary_diameter_mm"])


def diagonal_to_focus_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """L, from the diagonal to the focal plane (mm): the input, or if it is 0 the tube's
    radius plus the focuser's height (``TUBE_CLEARANCE_MM``, ``FOCUSER_HEIGHT_MM``)."""
    given_mm = float(inputs["diagonal_to_focus_mm"])
    if given_mm != AUTOMATIC:
        return given_mm
    return 0.5 * float(inputs["primary_diameter_mm"]) + TUBE_CLEARANCE_MM + FOCUSER_HEIGHT_MM


def cone_width_mm(
    primary_diameter_mm: float, rim_to_focus: float, field_mm: float, to_focus_mm: float
) -> float:
    """The width of the cone of light fully lighting a field of diameter ``field_mm``,
    ``to_focus_mm`` (L) in front of the focus, across the axis: d + (D - d) L / F (mm), with F
    ``rim_to_focus`` (``rim_to_focus_mm``; the textbook formula takes F = f).

    The cone's edge is the ray from the rim of the primary (D / 2 off the axis, F from the
    focus) to the far edge of the field (d / 2 on the same side); at L from the focus it is
    d / 2 + (D - d) L / (2 F) off the axis.
    """
    return field_mm + (primary_diameter_mm - field_mm) * to_focus_mm / rim_to_focus


def rim_to_focus_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """F, how far the primary's rim is from the focus along the axis (mm): f less the
    paraboloid's sag at the rim, D^2 / (16 f). The rim is that much nearer the focus than the
    vertex, so the cone is a little wider than with f (0.7 % at f/3, enough to vignette)."""
    focal = focal_length_mm(inputs)
    diameter_mm = float(inputs["primary_diameter_mm"])
    return focal - diameter_mm**2 / (16.0 * focal)


def cone_slope(inputs: Mapping[str, InstrumentInput]) -> float:
    """b = (D - d) / (2 F): how fast the cone's edge moves off the axis per mm along it
    (F from ``rim_to_focus_mm``)."""
    diameter_mm = float(inputs["primary_diameter_mm"])
    field_mm = float(inputs["illuminated_field_mm"])
    return (diameter_mm - field_mm) / (2.0 * rim_to_focus_mm(inputs))


def _half_cone_width_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """h, half of ``cone_width_mm`` at the diagonal (mm)."""
    return 0.5 * cone_width_mm(
        float(inputs["primary_diameter_mm"]),
        rim_to_focus_mm(inputs),
        float(inputs["illuminated_field_mm"]),
        diagonal_to_focus_mm(inputs),
    )


def minor_axis_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The diagonal's minor axis: the smallest minor axis whose diagonal holds the whole cone of light fully lighting
    the field d (mm): w / (1 - b^2) with the offset on, w / (1 - b) with it off, w the cone's
    width (``cone_width_mm``) and b its slope (``cone_slope``).

    In the plane of the tilt, put the focus at the origin with x towards the primary and y
    away from the focuser; z runs across the tilt. The cone has radius h + b (x - L) about
    the axis, h = w / 2, and the 45 degree face is x = L + y, so on the face

        y^2 + z^2 = (h + b y)^2,   that is   (1 - b^2) (y - y0)^2 + z^2 = h^2 / (1 - b^2)

    with y0 = h b / (1 - b^2): an ellipse centred y0 away from the axis, of half-widths
    h / (1 - b^2) in y and h / sqrt(1 - b^2) in z. The diagonal (minor m, major m sqrt(2) along
    the tilt) seen along the axis is a circle of radius m / 2 in y and z. Centred on the
    ellipse (the offset), it holds it if m / 2 >= h / (1 - b^2). Centred on the axis, the
    furthest point of the ellipse from the axis is h + b y at the largest y, h / (1 - b), so
    m / 2 >= h / (1 - b).
    """
    half_mm = _half_cone_width_mm(inputs)
    slope = cone_slope(inputs)
    if inputs["offset"] == OFF:
        return 2.0 * half_mm / (1.0 - slope)
    return 2.0 * half_mm / (1.0 - slope**2)


def offset_across_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """How far the diagonal's centre is moved, across the tube's axis, away from the focuser
    (and as far along it, towards the primary), to centre the cone of light on it (mm); 0 if
    the offset is off.

    In the plane of the tilt, put the focus at the origin with x towards the primary and y
    away from the focuser. The cone that fully lights the field has edges
    y = +-(d / 2 + b x), with b = (D - d) / (2 F) (``cone_slope``), and the 45 degree face through the axis at
    x = L is x = L + y. They meet at y = h / (1 - b) and y = -h / (1 + b), with
    h = d / 2 + b L (half the cone's width, ``cone_width_mm``), so the section's centre is at

        y = h b / (1 - b^2)

    and as far towards the primary. For a point field (d = 0, b about 1 / (2 N)) this is the
    familiar rule of thumb offset = w / (4 N), to within the 1 / (1 - b^2).
    """
    if inputs["offset"] == OFF:
        return 0.0
    slope = cone_slope(inputs)
    return _half_cone_width_mm(inputs) * slope / (1.0 - slope**2)


def offset_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The diagonal's offset along its face (``PlacedMirror.offset_mm``): ``offset_across_mm``
    times the square root of 2, the face being at 45 degrees (mm)."""
    return math.sqrt(2.0) * offset_across_mm(inputs)


def _check(inputs: Mapping[str, InstrumentInput]) -> None:
    """Raise ValueError, with a reason for the user, unless the inputs make a telescope."""
    diameter_mm = float(inputs["primary_diameter_mm"])
    field_mm = float(inputs["illuminated_field_mm"])
    to_focus_mm = diagonal_to_focus_mm(inputs)
    barrel = str(inputs["barrel"])
    field_stop_mm = BARREL_FIELD_STOPS_MM[barrel]
    if field_mm > field_stop_mm:
        raise ValueError(
            f"{barrel} eyepieces have field stops up to {field_stop_mm:g} mm: the "
            f"illuminated field can be no wider, not {field_mm:g} mm"
        )
    if to_focus_mm <= 0.5 * diameter_mm:
        raise ValueError(
            "Secondary to focus must be more than half the primary diameter, "
            f"{0.5 * diameter_mm:g} mm, or the focal plane would be inside the light coming in"
        )
    if to_focus_mm >= focal_length_mm(inputs):
        raise ValueError(
            "Secondary to focus must be less than the focal length, "
            f"{focal_length_mm(inputs):g} mm: the diagonal goes between the primary and its focus"
        )
    if minor_axis_mm(inputs) >= diameter_mm:
        raise ValueError(
            "The diagonal would be as wide as the primary: make secondary to focus or the "
            "illuminated field smaller"
        )
    corrector = chosen_corrector(inputs)
    if corrector is not None:
        # The diagonal, minor axis m at 45 degrees, reaches m / 2 along the axis either side
        # of its centre: the corrector's front must be clear of it.
        room_needed_mm = corrector.to_mirror_focus_mm + 0.5 * minor_axis_mm(inputs)
        if to_focus_mm < room_needed_mm:
            raise ValueError(
                f"The coma corrector goes {corrector.to_mirror_focus_mm:g} mm in front of the "
                f"focus, so it does not fit behind the diagonal: make secondary to focus at least "
                f"{room_needed_mm:.1f} mm"
            )


def chosen_corrector(inputs: Mapping[str, InstrumentInput]) -> ComaCorrector | None:
    """The coma corrector chosen, or None."""
    part_number = str(inputs["coma_corrector"])
    return None if part_number == NO_CORRECTOR else coma_correctors()[part_number]


def corrector_trace(corrector: ComaCorrector) -> tuple[float, float]:
    """Where the corrector images the mirror's focus, and by how much it scales the focal
    length: (the image's distance behind its last surface in mm, the factor), paraxial, at
    ``D_LINE_NM``.

    A paraxial ray of the cone converging on the mirror's focus, s (``to_mirror_focus_mm``)
    behind the corrector's first surface, meets it at height y with slope u = -y / s and is
    refracted surface by surface (n' u' = n u - y (n' - n) / R, then y changes by u' t). It
    crosses the axis -y / u' behind the last surface. The system's focal length is the
    mirror's times u / u' (the mirror's marginal ray meets the corrector at the same slope u),
    so the factor does not depend on the mirror: with the corrector at a fixed spacing,
    neither does its focus.
    """
    surfaces = prescription_from_zmx_text(corrector.entry.zmx_text)
    height, slope, index = 1.0, -1.0 / corrector.to_mirror_focus_mm, 1.0
    slope_in = slope
    for number, surface in enumerate(surfaces):
        index_after = float(refractive_index(surface.material_after, D_LINE_NM)[0])
        power = (index_after - index) / surface.radius  # 0 for a flat surface
        slope = (index * slope - height * power) / index_after
        index = index_after
        if number < len(surfaces) - 1:
            height += slope * surface.thickness_after
    return -height / slope, slope_in / slope


def system_focal_length_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """The telescope's focal length (mm): f, times the corrector's factor if there is one
    (``corrector_trace``)."""
    corrector = chosen_corrector(inputs)
    if corrector is None:
        return focal_length_mm(inputs)
    return focal_length_mm(inputs) * corrector_trace(corrector)[1]


def stops_apart(design_f_ratio: float, focal_ratio: float) -> float:
    """How many stops apart two focal ratios are: 2 |log2(N / N_design)|."""
    return 2.0 * abs(math.log2(focal_ratio / design_f_ratio))


def corrector_result(inputs: Mapping[str, InstrumentInput]) -> InstrumentResult | None:
    """The corrector's design focal ratio, shown beside the mirror's, e.g. "corrector designed
    for f/4; mirror f/5", with a note if they are more than ``STOPS_APART_FOR_NOTE`` apart;
    None with no corrector."""
    corrector = chosen_corrector(inputs)
    if corrector is None:
        return None
    focal_ratio = float(inputs["focal_ratio"])
    text = f"corrector designed for f/{corrector.design_f_ratio:g}; mirror f/{focal_ratio:g}"
    apart = stops_apart(corrector.design_f_ratio, focal_ratio)
    if apart > STOPS_APART_FOR_NOTE:
        text += f" ({apart:.1f} stops from its design)"
    return InstrumentResult(
        "corrector_design_f_ratio", "corrector f-ratio", corrector.design_f_ratio, display=text
    )


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The obstruction (z = 0), the primary (f - L behind it), the diagonal (f - L behind
    the primary) and the coma corrector if there is one (its first surface s in front of the
    focus, ``_check`` sees that it fits); the focus is L behind the diagonal, or behind the
    corrector (``focus_behind_mm``)."""
    _check(inputs)
    diameter_mm = float(inputs["primary_diameter_mm"])
    focal = focal_length_mm(inputs)
    to_diagonal_mm = focal - diagonal_to_focus_mm(inputs)
    minor_mm = minor_axis_mm(inputs)
    shadow = obstructions.make_obstruction(
        0.0,
        shape=ObstructionShape.ROUND,
        diameter_mm=minor_mm,
        vane_count=DEFAULT_VANE_COUNT,
        vane_width_mm=DEFAULT_VANE_WIDTH_MM,
        # The diagonal turns the light up (+y), so its centre is moved down.
        centre_y_mm=-offset_across_mm(inputs),
        label="Diagonal's shadow",
    )
    primary = fold_mirrors.make_mirror(
        to_diagonal_mm,
        radius_mm=2.0 * focal,
        conic=-1.0,
        diameter_mm=diameter_mm,
        label="Primary",
    )
    diagonal = fold_mirrors.make_mirror(
        2.0 * to_diagonal_mm,
        incidence_deg=45.0,
        turn_deg=90.0,
        shape=MirrorShape.ELLIPSE,
        diameter_mm=minor_mm,
        offset_mm=offset_mm(inputs),
        label="Diagonal",
    )
    elements: list[AnyElement] = [shadow, primary, diagonal]
    corrector = chosen_corrector(inputs)
    if corrector is not None:
        mirror_focus_z = diagonal.z + diagonal_to_focus_mm(inputs)
        elements.append(
            placement.make_lens(corrector.entry, mirror_focus_z - corrector.to_mirror_focus_mm)
        )
    return elements


def focus_behind_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """How far the focal plane is behind the last element (mm): L behind the diagonal, or
    the corrector's image of the mirror's focus behind its last surface (``corrector_trace``)."""
    corrector = chosen_corrector(inputs)
    if corrector is None:
        return diagonal_to_focus_mm(inputs)
    return corrector_trace(corrector)[0]


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """With a coma corrector, first its design focal ratio beside the mirror's
    (``corrector_result``) and the system's focal length; then the diagonal's minor axis, the
    obstruction ratio (by diameter), its offset (across the axis, and as much towards the
    primary), the fully illuminated field in mm and arcmin, f, the focal ratio and L."""
    diameter_mm = float(inputs["primary_diameter_mm"])
    focal = focal_length_mm(inputs)
    field_mm = float(inputs["illuminated_field_mm"])
    minor_mm = minor_axis_mm(inputs)
    corrector = corrector_result(inputs)
    corrected = []
    if corrector is not None:
        corrected = [
            corrector,
            InstrumentResult("system_focal_length_mm", "EFL", system_focal_length_mm(inputs), "mm"),
        ]
    return corrected + [
        InstrumentResult("minor_axis_mm", "diagonal", minor_mm, "mm"),
        InstrumentResult("obstruction_percent", "obstruction", 100.0 * minor_mm / diameter_mm, "%"),
        InstrumentResult("offset_across_mm", "offset", offset_across_mm(inputs), "mm"),
        InstrumentResult("illuminated_field_mm", "field ⌀", field_mm, "mm"),
        InstrumentResult(
            "illuminated_field_arcmin",
            "field angle",
            ARCMIN_PER_RADIAN * field_mm / focal,
            "arcmin",
        ),
        InstrumentResult("focal_length_mm", "focal length", focal, "mm"),
        InstrumentResult("focal_ratio", "f-ratio", float(inputs["focal_ratio"])),
        InstrumentResult(
            "diagonal_to_focus_mm", "secondary to focus", diagonal_to_focus_mm(inputs), "mm"
        ),
    ]


@dataclass(frozen=True)
class TelescopeSummary:
    """Validated dimensions and observing figures for the dialog and its text equivalent."""

    diameter_mm: float
    focal_mm: float
    mirror_focal_mm: float
    minor_mm: float
    offset_mm: float
    to_focus_mm: float
    field_mm: float
    corrector: ComaCorrector | None

    @property
    def heading(self) -> str:
        """The effective focal length and focal ratio."""
        return f"Focal length {self.focal_mm:.0f} mm, f/{self.focal_mm / self.diameter_mm:.3g}"

    @property
    def obstruction_percent(self) -> float:
        """Central obstruction by diameter."""
        return 100 * self.minor_mm / self.diameter_mm

    @property
    def field_arcmin(self) -> float:
        """Fully illuminated angle on the sky."""
        return ARCMIN_PER_RADIAN * self.field_mm / self.focal_mm

    @property
    def plate_scale(self) -> float:
        """Plate scale in arcseconds per millimetre."""
        return ARCSEC_PER_RADIAN / self.focal_mm

    @property
    def resolution_arcsec(self) -> float:
        """Dawes' limit for double stars."""
        return DAWES_ARCSEC_MM / self.diameter_mm

    @property
    def magnification(self) -> str:
        """Useful magnification range for the assumed exit pupils."""
        low = self.diameter_mm / LARGEST_EXIT_PUPIL_MM
        high = self.diameter_mm / SMALLEST_EXIT_PUPIL_MM
        return f"{low:.0f}× to {high:.0f}×"


def telescope_summary(inputs: Mapping[str, InstrumentInput]) -> TelescopeSummary:
    """Return the telescope's dimensions, or raise ValueError for incompatible inputs."""
    _check(inputs)
    return TelescopeSummary(
        diameter_mm=float(inputs["primary_diameter_mm"]),
        focal_mm=system_focal_length_mm(inputs),
        mirror_focal_mm=focal_length_mm(inputs),
        minor_mm=minor_axis_mm(inputs),
        offset_mm=offset_across_mm(inputs),
        to_focus_mm=diagonal_to_focus_mm(inputs),
        field_mm=float(inputs["illuminated_field_mm"]),
        corrector=chosen_corrector(inputs),
    )


def summary(inputs: Mapping[str, InstrumentInput]) -> str:
    """The telescope these inputs make, a line per fact."""
    scope = telescope_summary(inputs)
    corrected = "" if scope.corrector is None else " with the coma corrector"
    offset = f", offset {scope.offset_mm:.1f} mm" if inputs["offset"] == ON else ""
    lines = [
        scope.heading + corrected,
        f"Secondary {scope.minor_mm:.1f} mm minor axis ({scope.obstruction_percent:.0f} % of D){offset}",
        f"Secondary to focus {scope.to_focus_mm:g} mm",
        f"Lit field {scope.field_mm:g} mm, {scope.field_arcmin:.0f} arcmin of sky",
        f"Plate scale {scope.plate_scale:.0f} arcsec/mm; resolves {scope.resolution_arcsec:.2f} arcsec",
        f"Useful magnification {scope.magnification}",
    ]
    result = corrector_result(inputs)
    if result is not None:
        lines.append(result.text().capitalize())
    return "\n".join(lines)


def telescope_optics(inputs: Mapping[str, InstrumentInput]) -> TelescopeOptics:
    """The focal length (with any corrector), the primary's diameter and the fully illuminated
    field, for an eyepiece."""
    return TelescopeOptics(
        system_focal_length_mm(inputs),
        float(inputs["primary_diameter_mm"]),
        float(inputs["illuminated_field_mm"]),
    )


KIND = with_eyepiece(
    InstrumentKind(
        name="newtonian",
        title="Newtonian telescope",
        description=(
            "A paraboloid primary of focal length f = N D and an elliptical flat diagonal that "
            "turns the light to the focuser, sized to fully light a field d at the focal plane, "
            "with its shadow and four spider vanes in front of the primary. Prime focus, or through "
            "a coma corrector from the catalogue at its design spacing."
        ),
        inputs=(
            InputSpec(
                "primary_diameter_mm",
                "Primary diameter",
                200.0,
                "mm",
                SMALLEST_DIAMETER_MM,
                LARGEST_DIAMETER_MM,
                description="Primary mirror's diameter",
            ),
            InputSpec(
                "focal_ratio",
                "Focal ratio",
                5.0,
                "",
                *FOCAL_RATIO_RANGE,
                decimals=2,
                description="Primary's focal ratio f/D",
            ),
            InputSpec(
                "barrel",
                "Eyepiece size",
                "1.25 inch",
                choices=tuple(BARREL_FIELD_STOPS_MM),
                description="Largest eyepiece",
            ),
            InputSpec(
                "illuminated_field_mm",
                "Illuminated field",
                12.7,
                "mm",
                0.0,
                max(BARREL_FIELD_STOPS_MM.values()),
                description="Fully illuminated field at the focal plane",
            ),
            InputSpec(
                "diagonal_to_focus_mm",
                "Secondary to focus",
                AUTOMATIC,
                "mm",
                0.0,
                10000.0,
                minimum_text="auto",
                description="Diagonal to focal plane; 0 = auto",
            ),
            InputSpec(
                "offset",
                "Offset secondary",
                ON,
                choices=(ON, OFF),
                description="Diagonal offset from the axis",
            ),
            InputSpec(
                "coma_corrector",
                "Coma corrector",
                NO_CORRECTOR,
                choices=(NO_CORRECTOR, *coma_correctors()),
                choice_labels=(
                    NO_CORRECTOR,
                    *(
                        f"{part_number}, designed for f/{corrector.design_f_ratio:g}"
                        for part_number, corrector in coma_correctors().items()
                    ),
                ),
                description="Coma corrector in front of the focus",
                may_be_absent=True,  # added after release (#411): older files open with none
            ),
        ),
        build=build,
        results=results,
        stop_index=1,
        focus_behind_mm=focus_behind_mm,
        is_telescope=True,
        opens_folded=True,  # the straight view of its mirrors confuses (#498)
        retired_inputs=("diagonal", "vane_count", "vane_width_mm"),
        summary=summary,
        telescope_optics=telescope_optics,
    )
)

"""The two kinds of field, switching a design between them, and how many rays are drawn.

A design's fields are either beams (``BeamField``: an object at infinity, each field an angle
and a width) or the points of a finite object at the source plane (``ObjectPoint``: each
field a height and an NA). All the fields of a design are of one kind, as in Zemax, so the
switch (``set_finite_object``) converts every field at once.
"""

from __future__ import annotations

import copy
import math
import numbers
from dataclasses import replace

import numpy as np

from raycrafter.core import light_guide, media, scanners
from raycrafter.core.black_box import check_black_box_wavelengths
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.state import (
    AXIS_START_Z,
    MAX_RAYS_PER_FIELD,
    MIN_RAYS_PER_FIELD,
    AnyField,
    BeamField,
    ColourRule,
    ObjectPoint,
    OpticalState,
    PlacedLens,
    SetAsideSource,
    VignettingFactors,
)

# Where a finite object goes, in front of the first lens, when that lens has no front focal
# point to put it at (a diverging lens, or a flat plate).
DEFAULT_OBJECT_DISTANCE_MM = 50.0

# A beam's tilt must be less than this either way (#209). Beams are launched with a slope
# tan(angle), which beyond 90 degrees wraps round to a beam going forward at angle - 180.
MAX_FIELD_ANGLE_DEG = 90.0

SAME_ANGLE_DEG = 1e-6  # beams closer in angle than this come in at one angle

# The wavelengths (nm) a field may be given by scripts and agents: from the deep ultraviolet to
# the long-wave infrared, where some glass has data (fused silica from about 0.2 um, germanium
# and zinc selenide to 14 um and beyond). A bound on nonsense (5 nm, 100 um), not on a glass's own
# data range. The window's box has a narrower range of its own (``gui.field_controls``).
WAVELENGTH_RANGE_NM = (150.0, 25_000.0)


def check_wavelength(wavelength_nm: float) -> None:
    """Refuse a field wavelength (nm) outside ``WAVELENGTH_RANGE_NM``.

    Raises
    ------
    ValueError
        If it is outside the range, or is not a number.
    """
    low, high = WAVELENGTH_RANGE_NM
    if not low <= wavelength_nm <= high:
        raise ValueError(
            f"A wavelength of {wavelength_nm:g} nm is outside the range RayCrafter traces, "
            f"{low:g} to {high:g} nm"
        )


def check_field_angle(angle_deg: float) -> None:
    """Refuse a beam angle (degrees) of 90 or more either way: such a beam would travel away
    from the optics, which RayCrafter cannot launch (#209).

    Raises
    ------
    ValueError
        If ``abs(angle_deg)`` is not less than ``MAX_FIELD_ANGLE_DEG``, or is not a number.
    """
    if not abs(angle_deg) < MAX_FIELD_ANGLE_DEG:
        raise ValueError(
            f"A beam angle of {angle_deg:g} degrees is not possible: a beam must be tilted "
            f"less than {MAX_FIELD_ANGLE_DEG:g} degrees from the axis."
        )


def check_rays_per_field(ray_count: int) -> None:
    """Raise ValueError unless this is an allowed number of drawn rays per field.

    It must be a whole, odd number (so that one ray is the field's central ray) from
    MIN_RAYS_PER_FIELD to MAX_RAYS_PER_FIELD.
    """
    if (
        not isinstance(ray_count, int)
        or isinstance(ray_count, bool)
        or not MIN_RAYS_PER_FIELD <= ray_count <= MAX_RAYS_PER_FIELD
        or ray_count % 2 == 0
    ):
        raise ValueError(
            f"The number of rays per field must be an odd number from {MIN_RAYS_PER_FIELD} "
            f"to {MAX_RAYS_PER_FIELD}, not {ray_count!r}"
        )


def set_rays_per_field(state: OpticalState, ray_count: int) -> None:
    """Draw this many rays across every field (side view and the report's ray diagram).

    Raises
    ------
    ValueError
        As ``check_rays_per_field``; nothing is changed then.
    """
    check_rays_per_field(ray_count)
    state.rays_per_field = ray_count


def source_to_lens_mm(state: OpticalState) -> float:
    """Distance (mm) from the source plane (a finite object's plane) to the first lens. From the
    emitter of a tissue phantom, whose points are below that plane, it is to the first lens that
    is not a window: the coverslip on the tissue is not what they are aimed at."""
    light = state.fields[0] if state.has_points_in_tissue else None
    if isinstance(light, ObjectPoint) and light.in_tissue is not None:
        lens = state.first_lens_behind_windows()
        if lens is not None:
            return lens.z - state.source_z + light.in_tissue.depth_mm
    return state.first_lens_z() - state.source_z


def field_height_mm(light: AnyField) -> float:
    """How far from the axis (mm) an object point is; 0 for a beam, which has no height."""
    if isinstance(light, BeamField):
        return 0.0
    return float(np.hypot(light.height_x_mm, light.height_y_mm))


def chief_ray_angle_deg(state: OpticalState, light: AnyField) -> float:
    """The angle (degrees) of a field's chief ray to the axis, in front of the first lens.

    For a beam this is its angle: ``angle_deg``, or with a tilt in x too the angle between its
    direction and the axis (``BeamField.angle_to_axis_deg``), signed by its tilt in y (by its
    tilt in x if that is 0). For an object point it is the angle of the line from the
    point to the centre of the first lens (its chief ray, see ``ray_launch``). Its size comes
    from the point's distance from the axis, and its sign from the height in y: positive
    (rising) for a point below the axis. It is 0 for a point on the lens's vertex plane.

    A scan position of scanning mirrors part way along the path (#375) has the angle of the
    fast scanner instead (``scanners.swept_angle_deg``): its field angle is the scan angle.
    """
    if scanners.is_scanned(state, light):
        return scanners.swept_angle_deg(state, light)
    if isinstance(light, BeamField):
        if light.angle_x_deg == 0.0:
            return light.angle_deg
        sign = -1.0 if (light.angle_deg or light.angle_x_deg) < 0.0 else 1.0
        return sign * light.angle_to_axis_deg
    distance_mm = source_to_lens_mm(state)
    if distance_mm <= 0.0:
        return 0.0
    height_mm = field_height_mm(light)
    angle_deg = float(np.degrees(np.arctan2(height_mm, distance_mm)))
    return -angle_deg if light.height_y_mm > 0.0 else angle_deg


def largest_field_angle_deg(state: OpticalState) -> float:
    """The angle (degrees) of the design's most oblique chief ray to the axis
    (``chief_ray_angle_deg``); 0 if every field is on the axis. The field curvature and the
    distortion curve both run from 0 to it."""
    return max(abs(chief_ray_angle_deg(state, light)) for light in state.fields)


def largest_angle_field_index(state: OpticalState) -> int:
    """The number of the field whose chief ray is furthest from the axis (the first if two tie).

    This is the worst case that a comparison of designs shows. A beam that a scanning mirror
    turns counts by its scan angle: its own angle is that before the mirror. If every field is
    on the axis, it is the selected field. The bench must have a field.
    """
    angles = [
        max(abs(chief_ray_angle_deg(state, light)), math.hypot(*light.scan_angles_deg))
        for light in state.fields
    ]
    largest = max(angles)
    if largest <= 0.0:
        return state.selected_field_index
    return angles.index(largest)


def _mirrored(factors: VignettingFactors, beam: BeamField) -> VignettingFactors:
    """The factors of the beam's mirror image: the beam leaning the opposite way along the
    axis it leans in most (y unless its tilt in x is larger). The window's decentre along that
    axis and its tilt are reversed; the compressions are the same."""
    if abs(beam.angle_x_deg) > abs(beam.angle_deg):
        return replace(factors, decenter_x=-factors.decenter_x, angle_deg=-factors.angle_deg)
    return replace(factors, decenter_y=-factors.decenter_y, angle_deg=-factors.angle_deg)


def _factors_by_angle(state: OpticalState, negative: bool) -> dict[float, VignettingFactors]:
    """The factors of the design's beams, by angle to the axis (``BeamField.angle_to_axis_deg``),
    as they are for the beams on one side of the axis and mirrored for the beams on the other.
    A beam on the axis counts for both sides. A beam of the side asked for wins over the mirror
    image of one at the same angle on the other."""
    own: dict[float, VignettingFactors] = {}
    other: dict[float, VignettingFactors] = {}
    for light in state.fields:
        if not isinstance(light, BeamField):
            continue
        angle = round(light.angle_to_axis_deg, 9)
        leans_negative = chief_ray_angle_deg(state, light) < 0.0
        if angle == 0.0 or leans_negative == negative:
            own.setdefault(angle, light.vignetting)
        else:
            other.setdefault(angle, _mirrored(light.vignetting, light))
    return {**other, **own}


def vignetting_at_angle(state: OpticalState, angle_deg: float) -> VignettingFactors:
    """The vignetting factors a beam at this angle (degrees, signed) would have, from the
    design's own beams (#222).

    As Zemax does for a field it was not given, they are interpolated between the beams'
    (a beam's angle to the axis, ``BeamField.angle_to_axis_deg``) and held at the first or
    last beam's beyond them. The interpolation is linear in the square of the angle: that
    reproduces Zemax's RMS spot against field on US08964096-2 (fields at 0, 16 and 23 degrees)
    to 0.1 % between 0 and 9 degrees, where linear in the angle is out by 24 % (the evaluation
    repository's measurement; where the window is wide enough to meet a lens rim the two
    programs part for other reasons, #226).

    Beams on the same side of the axis as the angle (``chief_ray_angle_deg``'s sign) give their
    own factors, as they are, so a design's beams get their own at their own angles whichever
    way they lean (#234). Those on the other side count as mirror images where the angle has no
    beam of its own (``_mirrored``: the decentre along the way the beam leans and the tilt are
    reversed, the compressions are the same). A design without any gives the default (the whole
    pupil).
    """
    table = _factors_by_angle(state, negative=angle_deg < 0.0)
    if all(factors.is_default for factors in table.values()):
        return VignettingFactors()
    angles = np.array(sorted(table))
    factors = [table[angle] for angle in angles]

    def at(name: str) -> float:
        values = [getattr(one, name) for one in factors]
        return float(np.interp(angle_deg**2, angles**2, values))

    return VignettingFactors(
        decenter_x=at("decenter_x"),
        decenter_y=at("decenter_y"),
        compress_x=at("compress_x"),
        compress_y=at("compress_y"),
        angle_deg=at("angle_deg"),
    )


def swung_to_angle(state: OpticalState, light: AnyField, angle_deg: float) -> AnyField:
    """A copy of a field with its chief ray at ``angle_deg`` in front of the first lens.

    A beam is given that angle and keeps its offset, so beams swung through a range of
    angles pivot where they cross the source plane (the place for a scanner), or at the
    aperture stop while the fields fill it; a beam with a pivot (``BeamField.pivot_z_mm``, set
    by a ZMX import whose beams are aimed through the entrance pupil) pivots there instead (#224).
    A design's vignetting factors follow the angle (``vignetting_at_angle``, #222). A beam that
    leans in x too is swung along the
    direction it leans (its tilts in x and y are scaled together; a beam on the axis is swung
    in y), so ``angle`` is then its angle to the axis. An object point is moved in y, to
    -d tan(angle) at a distance d in front of the first lens, so that its chief ray rises at
    that angle (see ``chief_ray_angle_deg``); with the object on the first lens (d = 0) every
    angle gives the point on the axis.

    A scan position (#375) is swept by its fast scanner instead: the light before the
    scanners is kept, and that scanner is turned to the (optical) angle
    (``scanners.with_swept_angle``).
    """
    if scanners.is_scanned(state, light):
        return scanners.with_swept_angle(state, light, angle_deg)
    if isinstance(light, BeamField):
        if light.angle_x_deg == 0.0:
            swung = replace(light, angle_deg=float(angle_deg))
        else:
            slope = float(np.tan(np.radians(angle_deg)))
            along = np.array(
                [np.tan(np.radians(light.angle_x_deg)), np.tan(np.radians(light.angle_deg))]
            )
            along /= np.hypot(*along)
            swung = replace(
                light,
                angle_x_deg=float(np.degrees(np.arctan(slope * along[0]))),
                angle_deg=float(np.degrees(np.arctan(slope * along[1]))),
            )
        return _pivoted_and_vignetted(state, swung, angle_deg)
    height_mm = -source_to_lens_mm(state) * float(np.tan(np.radians(angle_deg)))
    return replace(light, height_x_mm=0.0, height_y_mm=height_mm)


def pivoted(state: OpticalState, beam: BeamField) -> BeamField:
    """A beam with the offset that keeps its pivot at its angle (``BeamField.pivot_z_mm``); one
    with no pivot is returned as it is."""
    if beam.pivot_z_mm is None:
        return beam
    # The beam's centre crosses the axis at the pivot, so at the source plane it is that
    # far (pivot - source z) back along its slope.
    reach_mm = beam.pivot_z_mm - state.source_z
    return replace(
        beam,
        offset_mm=round(-reach_mm * float(np.tan(np.radians(beam.angle_deg))), 9) + 0.0,
        offset_x_mm=round(-reach_mm * float(np.tan(np.radians(beam.angle_x_deg))), 9) + 0.0,
    )


def _pivoted_and_vignetted(state: OpticalState, swung: BeamField, angle_deg: float) -> BeamField:
    """A swung beam with the offset that keeps its pivot (if it has one) and the vignetting
    factors of its angle (``swung_vignetting``)."""
    swung = pivoted(state, swung)
    factors = swung_vignetting(state, swung, angle_deg)
    if factors != swung.vignetting:
        swung = replace(swung, vignetting=factors)
    return swung


def swung_vignetting(state: OpticalState, beam: BeamField, angle_deg: float) -> VignettingFactors:
    """The vignetting factors of a beam swung to ``angle_deg`` to the axis, leaning the way
    ``beam`` leans.

    A design's factors are for beams leaning along one axis (y, or x where its beams with
    factors all lean mostly in x, as a galvo's may). A beam leaning along that axis gets
    ``vignetting_at_angle`` on its own side. One leaning any other way (the tolerance grid's
    points in x and on the diagonals) gets the factors of its angle on the positive side, with
    the window turned about the pupil's centre from that side to the way it leans
    (``_turned``): a round lens vignettes a beam alike whichever way it leans."""
    lean_x = float(np.tan(np.radians(beam.angle_x_deg)))
    lean_y = float(np.tan(np.radians(beam.angle_deg)))
    design_in_x = _factors_lean_in_x(state)
    along, across = (lean_x, lean_y) if design_in_x else (lean_y, lean_x)
    if across == 0.0:
        return vignetting_at_angle(state, float(np.copysign(abs(angle_deg), along)))
    reference_deg = 0.0 if design_in_x else 90.0  # the way the positive side leans
    turn_deg = float(np.degrees(np.arctan2(lean_y, lean_x))) - reference_deg
    return _turned(vignetting_at_angle(state, abs(angle_deg)), turn_deg)


def _factors_lean_in_x(state: OpticalState) -> bool:
    """True if every beam of the design with vignetting factors, off the axis, leans more in x
    than in y; False if any leans mostly in y, or none has factors."""
    leaning = [
        light
        for light in state.fields
        if isinstance(light, BeamField)
        and not light.vignetting.is_default
        and light.angle_to_axis_deg > 0.0
    ]
    return bool(leaning) and all(abs(b.angle_x_deg) > abs(b.angle_deg) for b in leaning)


def _turned(factors: VignettingFactors, turn_deg: float) -> VignettingFactors:
    """The window of ``factors`` turned by ``turn_deg`` about the pupil's centre, the way
    ``field_launch.vignetted_pupil`` turns it by the tilt (VAN): its decentre turned and the
    tilt added, so every point of the window is turned. The compressions are kept."""
    if turn_deg == 0.0 or factors.is_default:
        return factors
    turn = np.radians(turn_deg)
    cosine, sine = float(np.cos(turn)), float(np.sin(turn))
    return replace(
        factors,
        decenter_x=cosine * factors.decenter_x - sine * factors.decenter_y,
        decenter_y=sine * factors.decenter_x + cosine * factors.decenter_y,
        angle_deg=factors.angle_deg + turn_deg,
    )


def tilted_across(
    beam: BeamField, step_deg: float, leaning_as: BeamField | None = None
) -> BeamField:
    """A copy of a beam with a further slope, tan(``step_deg``), at right angles to the way it
    leans (or the way ``leaning_as`` leans, if given): in x for a beam that leans in y alone (or
    not at all), as an analysis's "turned to the side". Give ``leaning_as`` for a beam swung
    through 0 along another's lean (``swung_to_angle``): at 0 it leans no way, and x would be
    along the swing for a beam leaning in x (#473)."""
    slope_x, slope_y = (
        float(np.tan(np.radians(beam.angle_x_deg))),
        float(np.tan(np.radians(beam.angle_deg))),
    )
    step = float(np.tan(np.radians(step_deg)))
    leaning = beam if leaning_as is None else leaning_as
    lean_x, lean_y = (
        float(np.tan(np.radians(leaning.angle_x_deg))),
        float(np.tan(np.radians(leaning.angle_deg))),
    )
    lean = float(np.hypot(lean_x, lean_y))
    if leaning.angle_x_deg == 0.0 or lean == 0.0:
        across_x, across_y = 1.0, 0.0
    else:
        across_x, across_y = lean_y / lean, -lean_x / lean
    return replace(
        beam,
        angle_x_deg=float(np.degrees(np.arctan(slope_x + step * across_x))),
        angle_deg=float(np.degrees(np.arctan(slope_y + step * across_y))),
    )


# Attributes of a field that are on or off, not numbers.
FLAG_ATTRIBUTES = ("round_across_beam",)
# Editing a beam's offset by hand ends its pivot (``BeamField.pivot_z_mm``).
OFFSET_ATTRIBUTES = ("offset_mm", "offset_x_mm")


def select_field(state: OpticalState, field_index: int) -> None:
    """Make this field the one that autofocus and the single-field analyses use.

    Raises
    ------
    ValueError
        If ``field_index`` is not a whole number (1.5, or True).
    IndexError
        If there is no such field.
    """
    if isinstance(field_index, bool) or not isinstance(field_index, numbers.Integral):
        raise ValueError(f"A field is chosen by its index, a whole number, not {field_index!r}")
    if not 0 <= field_index < len(state.fields):
        raise IndexError(f"There is no field {field_index}")
    state.selected_field_index = int(field_index)


def set_field_value(
    state: OpticalState, field_index: int, attribute: str, value: float | bool
) -> None:
    """Set one value of a field, e.g. its ``angle_deg`` (or ``round_across_beam``, a flag).

    With scanning mirrors part way along the path a value changes at every scan point
    (``scanners.fields_sharing``); under a light guide a wavelength at each of its points
    (``light_guide.fields_sharing``).

    Raises
    ------
    ValueError
        If the light guide or the scanners set that value (``scanners.check_may_set``), a
        beam angle is 90 degrees or more (``check_field_angle``), a wavelength is out of range
        (``check_wavelength``), or an object point's NA would not be less than the index of
        the medium it is in (``media.check_numerical_apertures``).
    """
    check_no_phantom(state)
    light_guide.check_may_set(state, [attribute])
    scanners.check_may_set(state, attribute, value)
    if attribute in ("angle_deg", "angle_x_deg"):
        check_field_angle(float(value))
    if attribute == "wavelength_nm":
        check_wavelength(float(value))
    sharing = light_guide.fields_sharing(state, field_index, attribute)
    if sharing is None:
        sharing = scanners.fields_sharing(state, field_index, attribute)
    if sharing is None:
        sharing = [state.fields[field_index]]  # a field is changed on its own
    old_values = [getattr(light, attribute) for light in sharing]
    old_pivots = [getattr(light, "pivot_z_mm", None) for light in sharing]
    for light in sharing:
        setattr(light, attribute, bool(value) if attribute in FLAG_ATTRIBUTES else float(value))
        if attribute in OFFSET_ATTRIBUTES and isinstance(light, BeamField):
            light.pivot_z_mm = None
    try:
        # An NA (or the wavelength the medium's index is taken at) may no longer fit the medium.
        media.check_numerical_apertures(state)
        # A black box may have no data at a new wavelength.
        check_black_box_wavelengths(state.lenses, [light.wavelength_nm for light in state.fields])
    except ValueError:
        for light, old_value, old_pivot in zip(sharing, old_values, old_pivots, strict=True):
            setattr(light, attribute, old_value)
            if isinstance(light, BeamField):
                light.pivot_z_mm = old_pivot
        raise


def set_fields_value(
    state: OpticalState, field_indices: list[int], attribute: str, value: float
) -> None:
    """Give several fields the same value, e.g. the same ``angle_deg`` (#454): all of them or,
    if any refuses it (``set_field_value``), none.

    Raises
    ------
    ValueError
        If a field refuses the value; no field is changed then.
    """
    before = copy.deepcopy(state.fields)
    try:
        for index in field_indices:
            set_field_value(state, index, attribute, value)
    except ValueError:
        state.fields[:] = before
        raise


def set_field_values(
    state: OpticalState, field_index: int, values: dict[str, float | bool]
) -> None:
    """Set several values of one field (``set_field_value`` each, in order): all of them or,
    if any is refused, none.

    Raises
    ------
    ValueError
        If a value is refused; the fields are left as they were then.
    """
    before = copy.deepcopy(state.fields)
    try:
        for attribute, value in values.items():
            set_field_value(state, field_index, attribute, value)
    except ValueError:
        state.fields[:] = before
        raise


def rearrange_set_aside(state: OpticalState, sources: list[int]) -> None:
    """Keep the set-aside values (``OpticalState.set_aside_fields``) with their own fields.

    Call it before the fields change: ``sources[i]`` is the present field that the new field
    ``i`` comes from.
    """
    if len(state.set_aside_fields) == len(state.fields):
        state.set_aside_fields = tuple(state.set_aside_fields[index] for index in sources)
    else:
        state.set_aside_fields = ()


def set_wavelengths(state: OpticalState, wavelengths_nm: list[float]) -> None:
    """Give every angle (or object point) every one of these wavelengths (#137).

    The design's fields are grouped by position: those that differ only in wavelength and
    colour are one position, and the positions keep the order they first appear in. Each
    becomes one field per wavelength, ordered by position and then by the wavelengths given
    (as the scanners' fields are). A new field is a copy of its position's first field at
    the new wavelength; a field of a wavelength that stays keeps its own values and colour. The
    selected field stays at its position and, if its wavelength is kept, at it, else at the
    first wavelength.

    Raises
    ------
    ValueError
        If no wavelength is given, one is outside ``WAVELENGTH_RANGE_NM`` or is repeated, or a
        medium or black box has no data at one (``media.check_numerical_apertures``,
        ``check_black_box_wavelengths``). Nothing is changed then.
    """
    wavelengths = [float(wavelength) for wavelength in wavelengths_nm]
    if not wavelengths:
        raise ValueError("Give at least one wavelength")
    for wavelength in wavelengths:
        check_wavelength(wavelength)
    if len(set(wavelengths)) != len(wavelengths):
        raise ValueError("A wavelength is given more than once")
    if scanners.has_scanners(state):
        scanners.check_one_wavelength(wavelengths)
    check_black_box_wavelengths(state.lenses, wavelengths)
    old_fields, old_selected = state.fields, state.selected_field_index
    old_set_aside = state.set_aside_fields
    try:
        _cross_with_wavelengths(state, wavelengths)
        scanners.check_field_count(state)
        media.check_numerical_apertures(state)
    except ValueError:
        state.fields, state.selected_field_index = old_fields, old_selected
        state.set_aside_fields = old_set_aside
        raise


def _cross_with_wavelengths(state: OpticalState, wavelengths: list[float]) -> None:
    """Replace the fields by every position at every wavelength (see ``set_wavelengths``)."""
    selected = state.selected_field

    def position(light: AnyField) -> AnyField:
        return replace(light, wavelength_nm=0.0, colour=None)

    numbers: list[AnyField] = []  # each position, as a field with no wavelength or colour
    firsts: list[AnyField] = []  # the first field at each position
    for light in state.fields:
        shape = position(light)
        if shape not in numbers:
            numbers.append(shape)
            firsts.append(light)
    existing = {
        (numbers.index(position(light)), light.wavelength_nm): light for light in state.fields
    }
    crossed: list[AnyField] = []
    for number in range(len(numbers)):
        for wavelength in wavelengths:
            kept = existing.get((number, wavelength))
            crossed.append(
                kept
                if kept is not None
                else replace(firsts[number], wavelength_nm=wavelength, colour=None)
            )
    selected_number = numbers.index(position(selected))
    if selected.wavelength_nm in wavelengths:
        within = wavelengths.index(selected.wavelength_nm)
    else:
        within = 0
    old_index = {id(light): index for index, light in enumerate(state.fields)}
    rearrange_set_aside(
        state,
        [
            old_index[id(existing.get((number, wavelength), firsts[number]))]
            for number in range(len(numbers))
            for wavelength in wavelengths
        ],
    )
    state.fields = crossed
    state.selected_field_index = selected_number * len(wavelengths) + within


def check_no_phantom(state: OpticalState) -> None:
    """ValueError if the fields may not be edited, as a tissue phantom's emitter makes them."""
    if state.tissue_phantom is not None:
        raise ValueError(
            "With a tissue phantom its emitter sets the unscattered rays: change the emitter, "
            "or take the phantom off"
        )


def set_finite_object(state: OpticalState, finite: bool) -> None:
    """Make every field an object point (``finite``) or a beam, keeping its chief ray.

    Each field keeps its wavelength and colour, and its chief ray keeps its angle (see
    ``chief_ray_angle_deg``): a beam at angle a becomes a point at height -d tan(a), d in
    front of the first lens (and -d tan of its angle in x, in x), with the default NA; a point
    becomes a beam of the default width. What the other kind cannot hold (a beam's width,
    offset and vergence, a point's NA) is set aside (``OpticalState.set_aside_fields``) and
    comes back on switching back, though not from a saved file. Nothing changes if the fields
    are already of the asked kind. Beams have no light guide (``light_guide``): it goes.

    An object on the first lens would make no image, so when switching to object points with
    the source plane there (the default, a locked gap of 0 mm), the source gap is first
    unlocked and the source plane moved forward (see ``place_object_in_front``).
    """
    if not finite:
        light_guide.clear_light_guide(state)  # the user's own fields come back first
    if finite == state.has_finite_object:
        return
    if finite:
        scanners.check_light_may_change(state)  # scanners need beams (#487)
    source_before = (state.source_z, state.source_gap_locked, source_to_lens_mm(state))
    if finite and state.lenses and source_to_lens_mm(state) <= 0.0:
        place_object_in_front(state)
    if finite and state.elements:
        # Nothing may stand in front of an object plane, as an aperture may with beams.
        state.source_z = min(state.source_z, state.elements[0].z)
    distance_mm = source_to_lens_mm(state)
    converted: list[AnyField] = []
    earlier = state.set_aside_fields
    state.set_aside_fields = tuple(copy.deepcopy(state.fields))
    for number, light in enumerate(state.fields):
        before = earlier[number] if number < len(earlier) else None
        if finite:
            # A beam tilted in x too becomes a point off the axis in x too.
            if isinstance(light, BeamField):
                angle_deg, angle_x_deg = light.angle_deg, light.angle_x_deg
            else:
                angle_deg, angle_x_deg = chief_ray_angle_deg(state, light), 0.0
            point = before if isinstance(before, ObjectPoint) else ObjectPoint()
            # An NA kept from before may no longer fit the medium the object is in.
            if point.numerical_aperture >= media.medium_index(
                state.medium_at_source(), light.wavelength_nm
            ):
                point = ObjectPoint()
            converted.append(
                replace(
                    point,
                    height_x_mm=-distance_mm * float(np.tan(np.radians(angle_x_deg))) + 0.0,
                    height_y_mm=-distance_mm * float(np.tan(np.radians(angle_deg))) + 0.0,
                    wavelength_nm=light.wavelength_nm,
                    colour=light.colour,
                    scan_angles_deg=(),
                )
            )
        else:
            angle_deg = chief_ray_angle_deg(state, light)
            beam = BeamField()
            if isinstance(before, BeamField):
                x_height_mm = light.height_x_mm if isinstance(light, ObjectPoint) else 0.0
                angle_x_deg = float(np.degrees(np.arctan2(-x_height_mm, distance_mm)))
                beam = replace(before, angle_x_deg=angle_x_deg + 0.0, scan_angles_deg=())
            converted.append(
                replace(
                    beam,
                    angle_deg=angle_deg,
                    wavelength_nm=light.wavelength_nm,
                    colour=light.colour,
                )
            )
    state.fields = converted
    if finite:
        source_after = (state.source_z, state.source_gap_locked)
        moved = source_after != source_before[:2]
        state.set_aside_source = SetAsideSource(*source_before, *source_after) if moved else None
    else:
        put_source_back(state)
    if finite and state.colour_rule == ColourRule.OFFSET:
        state.colour_rule = ColourRule.WAVELENGTH  # object points have no offset


def put_source_back(state: OpticalState) -> None:
    """Undo the source plane's move to object points (``OpticalState.set_aside_source``), on
    switching back to beams, unless it has been moved again since.

    A locked gap comes back as that gap in front of the first lens, wherever the lens is now.
    A beam that pivots (``BeamField.pivot_z_mm``) is aimed at its pivot again from there.
    """
    before, state.set_aside_source = state.set_aside_source, None
    if before is None or (state.source_z, state.source_gap_locked) != (
        before.moved_z,
        before.moved_locked,
    ):
        return
    source_z = before.z
    if before.locked and state.elements:
        source_z = max(state.first_lens_z() - before.gap_mm, AXIS_START_Z)
    if state.elements and source_z > state.elements[0].z:
        return  # something stands in front of where it was
    state.source_z, state.source_gap_locked = source_z, before.locked
    state.fields = [
        pivoted(state, light) if isinstance(light, BeamField) else light for light in state.fields
    ]


def place_object_in_front(state: OpticalState) -> None:
    """Unlock the source gap and move the source plane to the first lens's front focal plane.

    Light from an object there leaves the first lens collimated, as from an infinity-corrected
    microscope objective. A first lens with no front focal point in front of it (a diverging
    lens or a flat plate) gets the object DEFAULT_OBJECT_DISTANCE_MM in front instead. Either
    way the source plane stops at the start of the axis if there is not room.
    """
    first_lens = state.focusing_elements[0]
    if (
        isinstance(first_lens, PlacedLens)
        and first_lens.objective is not None
        and not first_lens.flipped
    ):  # focus n f in front
        state.source_gap_locked = False
        state.source_z = max(
            first_lens.z - first_lens.objective.object_sphere_radius_mm, AXIS_START_Z
        )
        return
    # The design's own wavelengths, as a black box refuses the default 555 nm if it has no
    # data there (#273); the focal point is the selected field's, as everywhere.
    alone = OpticalState(
        elements=[first_lens],
        fields=[BeamField(wavelength_nm=light.wavelength_nm) for light in state.fields],
        selected_field_index=state.selected_field_index,
        image_z=first_lens.back_z + 10.0,
    )
    # Optiland gives the front focal point relative to the lens's front vertex.
    with np.errstate(divide="ignore", invalid="ignore"):
        front_focal_distance_mm = -float(build_optic(alone).paraxial.F1())
    if not (np.isfinite(front_focal_distance_mm) and front_focal_distance_mm > 0.0):
        front_focal_distance_mm = DEFAULT_OBJECT_DISTANCE_MM
    state.source_gap_locked = False
    state.source_z = max(first_lens.z - front_focal_distance_mm, AXIS_START_Z)


def has_angled_beams(state: OpticalState) -> bool:
    """True if the fields are beams at two or more different angles: they come from one point
    of the source plane, which is then a plane to build on (#286)."""
    return not state.has_finite_object and not has_one_beam_angle(state)


def source_plane_is_placeless(state: OpticalState) -> bool:
    """True if where the source plane stands means nothing optically (#300).

    That is so only for collimated beams that all come in at one angle:
    such a beam is the same at every z, so "the beam is defined at the first lens" is as good
    as anywhere, and a lock may tie the plane to a lens not yet placed. Everything else has a
    place of its own: the pivot of beams at several angles, an object plane, a
    beam with vergence (its point is a set distance from the plane) or with a pivot z. A new
    kind of source is placed by default, and has to say it is placeless to be anything else.
    """
    if state.has_finite_object or not has_one_beam_angle(state):
        return False
    return all(
        light.vergence_dioptres == 0.0 and light.pivot_z_mm is None
        for light in state.fields
        if isinstance(light, BeamField)
    )


def diverging_point_distance_mm(state: OpticalState) -> float | None:
    """How far in front of the source plane the beams' common point source is (mm); None if
    they do not all diverge by the same vergence from a point (beams, not object points).

    A beam of vergence V (dioptres, negative diverges) at the source plane comes from a point
    1000 / |V| mm in front of it (``optic_builder.object_distance_mm``).
    """
    if state.has_finite_object or not all(isinstance(light, BeamField) for light in state.fields):
        return None
    vergences = [light.vergence_dioptres for light in state.fields if isinstance(light, BeamField)]
    if max(vergences) - min(vergences) > 1e-9 or max(vergences) >= 0.0:
        return None
    return -1000.0 / vergences[0]


def has_one_beam_angle(state: OpticalState) -> bool:
    """True if the fields are beams that all come in at the same angle."""
    if state.has_finite_object:
        return False
    beams = [light for light in state.fields if isinstance(light, BeamField)]
    angles = [light.angle_deg for light in beams]
    angles_x = [light.angle_x_deg for light in beams]
    return (
        max(angles) - min(angles) <= SAME_ANGLE_DEG
        and max(angles_x) - min(angles_x) <= SAME_ANGLE_DEG
    )

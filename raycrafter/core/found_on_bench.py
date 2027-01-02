"""A scan lens or a relay that a search found, as it goes on the bench (#593).

A search judges its designs with fixed beams at angles, for every colour at once. Someone who opens
one wants the microscope: a scan mirror that turns the beam and an objective of a real one's size.
``put_on_bench`` gives a design both, as kept designs (``NamedDesign``), the first of which goes on
the bench:

1. **the scan mirror** (``with_scanner``), scanning as far as was asked, at the middle colour, as
   light on a scanner has one wavelength at a time. The scanner that was named, or else a plain
   mirror wide enough for the beam.
2. **the fixed beams**, every angle and colour as judged.

**The objective of a relay.** The search has a slow ideal lens at the back aperture
(``relay_measures``), ten times as long as the aperture is wide: nobody's objective.
``with_real_objective`` puts one of the user's focal length there, or of ``USUAL_OBJECTIVE_MM``, or
of the shortest that takes the light in air if that is longer. It obeys the sine condition
(``sine_lens``), without which a lens this fast flatters the design. The image plane is then focused
again for the worst angle and colour. Checked on three relays: every Strehl ratio stays within 0.004
of the search's.

**Onto a next scanning mirror** instead (``put_between_mirrors``): that mirror stands where the
objective would, at rest, set to scan as far as the first and at right angles to it (#652), and the
light leaves it parallel. The search's focus for the whole scan is
then set with the space between scan lens and tube lens (``parallel_on_the_whole``), which moves by
about 1 mm. An ideal lens one focal length behind the mirror (``with_lens_behind``, #610) makes an
image of that light, so that the bench has a spot and a field curvature to show. The user takes it
away for the light as it is on the table.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

from raycrafter.core.beam_profile import DEFAULT_FILL_FACTOR
from raycrafter.core.fast_trace import Light
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.model import OpticalModel
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.placement import make_ideal_objective
from raycrafter.core.scan_lens_measures import refocus_evenly
from raycrafter.core.scanners import GAUSSIAN_CUTOFF_RADII, part_limit_deg
from raycrafter.core.state import BeamProfile, OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.tube_lens_result import FoundDesign
from raycrafter.lenscatalog.scanners import find_scanner
from raycrafter.lenscatalog.vendors import load_catalog

SOURCE_BEFORE_SCANNER_MM = 50.0
# Of a ``ToleranceSet``: how far off parts and source may be (``build_limits.BuildLimits.put_on``)
HOW_HELD = ("decentre_mm", "tilt_deg", "gap_mm", "source_decentre_mm", "source_gap_mm")
SCAN_ANGLES = 5  # of a scanner on the bench: full, half and none
PLAIN_MIRROR = "Scan mirror"
PLAIN_NEXT_MIRROR = "Next scan mirror"
AT_REST = 1  # how many angles a scanner that does not turn has
# A single scanner turns the light up and scans in y (``scanner_parts``): the next one at right angles to it
ACROSS_THE_FIRST_DEG = 0.0
SAME_SCAN_SHARE = 0.05
# The space between scan lens and tube lens that makes the light parallel: the first try, when it is
# found, and what is too far to be it
TRIED_APART_MM, SPACE_TOLERANCE_MM, MOST_APART_MM, MOST_SPACE_STEPS = 0.5, 0.01, 10.0, 6
WORTH_SAYING_MM = 0.1
LENS_BEHIND_MIRROR_MM = 50.0  # the focal length of the ideal lens behind a next mirror
LENS_BEHIND_MIRROR = "Ideal lens, to see the image"
ROOM_AT_THE_RIM = 1.2  # of that lens, over what the beams cover at full scan
WIDER_THAN_BEAM = 1.15  # a plain scan mirror, over what the beam covers at full scan

USUAL_OBJECTIVE_MM = 15.0  # of an objective nobody described; those for this have 10 to 20 mm
LARGEST_NA = 0.95  # in air
GIVEN, ASSUMED, SHORTEST = "given", "assumed", "shortest"


@dataclass(frozen=True)
class BenchObjective:
    """The objective that a relay gets on the bench.

    Attributes
    ----------
    focal_length_mm : float
    chosen : str
        ``GIVEN`` by the user, ``ASSUMED``, or the ``SHORTEST`` that takes the light in air, where
        the one given or assumed is too short for that.
    field_mm : float
        The width of the scan at the sample: 2 x focal length x sine of the angle.
    given_mm : float or None
        The focal length the user gave, also where the one on the bench is longer.
    """

    focal_length_mm: float
    chosen: str
    field_mm: float
    given_mm: float | None = None

    @property
    def words(self) -> str:
        """Why this focal length."""
        if self.chosen == GIVEN:
            return "as you gave it"
        if self.chosen == ASSUMED:
            return "assumed, as none was given"
        return f"the shortest that takes this light in air (NA {LARGEST_NA:g})"


def objective_for(
    light_width_mm: float, given_mm: float | None, angle_deg: float
) -> BenchObjective:
    """The objective for light this wide at its back aperture, arriving at up to ``angle_deg``."""
    wanted = USUAL_OBJECTIVE_MM if given_mm is None else float(given_mm)
    chosen = ASSUMED if given_mm is None else GIVEN
    shortest = 0.5 * light_width_mm / LARGEST_NA
    if wanted < shortest * (1.0 - 1e-9):
        wanted, chosen = math.ceil(10.0 * shortest) / 10.0, SHORTEST
    return BenchObjective(
        wanted, chosen, 2.0 * wanted * math.sin(math.radians(angle_deg)), given_mm
    )


def with_real_objective(state: OpticalState, light: Light, focal_mm: float) -> OpticalState:
    """A relay from ``relay_measures.build_relay`` with an objective of this focal length in the
    place of its slow ideal lens, focused again (module docstring)."""
    found = copy.deepcopy(state)
    slow = found.elements[-1]
    assert isinstance(slow, PlacedLens) and slow.paraxial_focal_length_mm is not None
    slow_mm = slow.paraxial_focal_length_mm
    objective = make_ideal_objective(
        focal_mm, slow.z, 2.0 * min(slow.semi_aperture, 0.999 * focal_mm)
    )
    # Its place, its role and its tolerances (none) stay, which go by its id
    found.elements[-1] = replace(objective, element_id=slow.element_id, is_back_aperture=True)
    # The same curvature of the light moves the focus by the square of the focal length
    moved_mm = (found.image_z - slow.z - slow_mm) * (focal_mm / slow_mm) ** 2
    found.image_z = slow.z + focal_mm + moved_mm
    refocus_evenly(found, light)
    return found


def plain_mirror_mm(beam_mm: float, field_deg: float) -> float:
    """The size of a plain scan mirror: the width of the beam, along the axis, that its ellipse
    takes at 45 degrees, so that this beam stays on it at every scan angle."""
    at_rest, steepest = math.radians(45.0), math.radians(45.0 + field_deg / 2.0)
    covered = beam_mm * math.cos(at_rest) / math.cos(steepest)
    return math.ceil(2.0 * WIDER_THAN_BEAM * covered) / 2.0


def _at_its_own_width(model: OpticalModel, light: Light) -> None:
    """Make the beam in front of a scanner as wide as it is itself: there the mirror's face cuts a
    Gaussian one, not an edge of its own."""
    model.set_gaussian_fill_factor(DEFAULT_FILL_FACTOR)
    model.set_field_values(0, {"diameter_mm": light.beam_mm})


def with_scanner(
    state: OpticalState, light: Light, scanner: str | None, mirror_width_mm: float | None = None
) -> OpticalState:
    """A found design with a scan mirror where its source plane was, scanning as far as the light's
    field: the same design as a user has it on the bench. The light has one wavelength, the middle
    one. Of a pair of mirrors, the one nearest the lenses stands there.

    Parameters
    ----------
    state : OpticalState
        The design with its fixed beams.
    light : Light
        At the mirror.
    scanner : str or None
        Its part number. None: a plain mirror, wide enough for the beam.
    mirror_width_mm : float or None
        Of a scanner that the catalogue does not have: how wide the light is that its mirror passes.

    Raises
    ------
    ValueError
        If the scanner cannot stand there or turn that far.
    """
    model = OpticalModel(load_catalog(), empty=True)
    model.state = copy.deepcopy(state)
    profile = model.state.beam_profile
    mirror_z = model.state.source_z
    model.remove_fields(list(range(1, len(model.state.fields))))
    model.set_field_values(
        0, {"wavelength_nm": float(light.wavelengths_nm[light.reference]), "angle_deg": 0.0}
    )
    model.set_source_z(mirror_z - SOURCE_BEFORE_SCANNER_MM)
    if scanner is None:
        size_mm = plain_mirror_mm(2.0 * light.semi_diameter_mm, light.field_deg)
        if mirror_width_mm is not None and mirror_width_mm < GAUSSIAN_CUTOFF_RADII * light.beam_mm:
            size_mm = mirror_width_mm  # it cuts the beam, as the search took it to
        model.insert_element(make_mirror(mirror_z, diameter_mm=size_mm, label=PLAIN_MIRROR))
        number = 0
    else:
        entry = find_scanner(scanner)
        (number,) = model.insert_scanner(
            scanner, mirror_z, mirror_index=len(entry.mirrors) - 1 if entry.is_pair else None
        )
    # How far off the search took the scanner to be is the mirror's now, not the beam's in front (#611)
    asked, usual = model.state.tolerances, OpticalState().tolerances
    model.set_element_tolerances(
        number, decentre_mm=asked.source_decentre_mm, gap_mm=asked.source_gap_mm
    )
    model.state.tolerances = replace(
        model.state.tolerances,
        source_decentre_mm=usual.source_decentre_mm,
        source_gap_mm=usual.source_gap_mm,
    )
    model.set_mirror_scan(number, max_angle_deg=light.field_deg, angle_count=SCAN_ANGLES)
    # A new scanner gets the Gaussian beam that fills it; the design was judged with this one
    model.state.beam_profile = BeamProfile(profile)
    _at_its_own_width(model, light)
    model.select_field(len(model.state.fields) // 2)  # straight on
    return model.state


def one_colour_words(light: Light) -> str:
    """That the bench has one of the colours, and how to see the others; "" if there is only one."""
    if len(light.wavelengths_nm) < 2:
        return ""
    middle = light.wavelengths_nm[light.reference]
    return f"One colour at a time, now {middle:g} nm: type another as \u03bb."


def put_on_bench(
    design: FoundDesign,
    light: Light,
    scanner: str | None,
    objective: BenchObjective | None = None,
    scan_count: int = 0,
    mirror_width_mm: float | None = None,
) -> None:
    """Give a found design its versions for the bench (``FoundDesign.on_bench``; module docstring).
    Where the scanner cannot be shown, the design says why and has its fixed beams alone.

    Parameters
    ----------
    design : FoundDesign
    light : Light
        At the mirror.
    scanner : str or None
        Its part number; None for a plain mirror.
    objective : BenchObjective or None
        Of a relay.
    scan_count : int
        Of a relay: how many of its lenses are the scan lens. The gap behind them is what is set
        anew in each build, in the bench's tolerance analysis as in the report: behind a slow
        lens moving the image plane does the same, but not behind a fast one.
    mirror_width_mm : float or None
        As ``with_scanner``.
    """
    assert design.state is not None
    fixed = design.state
    if objective is not None:
        fixed = with_real_objective(fixed, light, objective.focal_length_mm)
        adjusted = [fixed.elements[scan_count - 1].element_id]
        fixed.tolerances = replace(fixed.tolerances, compensator_gaps=adjusted)
    # The middle colour, straight on: the bench then says the focal length that the report does
    colours = len(light.wavelengths_nm)
    fixed = replace(fixed, selected_field_index=light.reference)
    if colours > 1:  # the tolerance analysis judges every colour, also where the bench has one
        every = [float(each) for each in light.wavelengths_nm]
        fixed.tolerances = replace(fixed.tolerances, wavelengths_nm=every)
    _add_versions(design, light, scanner, fixed, mirror_width_mm)


def in_one_colour(judged: OpticalState, light: Light) -> tuple[OpticalState, float]:
    """A judged design with the fields of the middle wavelength alone, and that wavelength (nm)."""
    count, middle = len(light.wavelengths_nm), light.reference
    fields = list(judged.fields[middle::count])
    return replace(judged, fields=fields, selected_field_index=0), light.wavelengths_nm[middle]


def with_own_focus(first: NamedDesign, middle_nm: float) -> NamedDesign:
    """The bench that opens where the focus is set for each wavelength, saying so."""
    note = (
        f"Set up and focused for {middle_nm:g} nm: for another colour type it as \u03bb and set the "
        "focus again."
    )
    return replace(first, note=f"{first.note} {note}".strip())


def parallel_on_the_whole(
    state: OpticalState, light: Light, scan_count: int
) -> tuple[OpticalState, float]:
    """A relay from ``relay_measures.build_relay`` with the space behind its scan lens changed until
    the light is parallel for the whole scan, and by how much (mm).

    The relay is judged in the one focus behind its ideal lens that is best for every angle and
    colour. With no lens behind it nothing can be focused, and the light is only parallel straight on:
    the Strehl ratio at full scan was then 0.35 where the search said 0.71. That focus is brought to
    the ideal lens's focal plane here, so that the bench shows what was judged. As the light's
    curvature goes with the space, a few steps of the secant do.

    Where the focal plane may be curved (not ``Light.flat_field``) every angle was judged in its own
    focus, so the light need only be parallel straight on, as the design has it (#646).
    """
    fields, selected = state.fields, state.selected_field_index
    looked_at = fields if light.flat_field else fields[: len(light.wavelengths_nm)]

    def moved(apart_mm: float) -> tuple[OpticalState, float]:
        made = copy.deepcopy(state)
        for element in made.elements[scan_count:]:
            element.z += apart_mm
        made.image_z += apart_mm
        made.fields, made.selected_field_index = list(looked_at), 0
        refocus_evenly(made, light)
        made.fields, made.selected_field_index = list(fields), selected
        ideal = made.elements[-1]
        assert isinstance(ideal, PlacedLens) and ideal.paraxial_focal_length_mm is not None
        return made, made.image_z - ideal.z - ideal.paraxial_focal_length_mm

    last_mm, apart_mm = 0.0, TRIED_APART_MM
    found, last_off_mm = moved(last_mm)
    for _ in range(MOST_SPACE_STEPS):
        made, off_mm = moved(apart_mm)
        if not math.isfinite(off_mm) or off_mm == last_off_mm:
            return state, 0.0
        found = made
        step_mm = -off_mm * (apart_mm - last_mm) / (off_mm - last_off_mm)
        if abs(step_mm) < SPACE_TOLERANCE_MM:
            break
        last_mm, last_off_mm, apart_mm = apart_mm, off_mm, apart_mm + step_mm
        if abs(apart_mm) > MOST_APART_MM:
            return state, 0.0
    return found, apart_mm


def with_lens_behind(
    model: OpticalModel, mirror_z: float, beam_mm: float, angle_deg: float
) -> None:
    """Put an ideal lens one focal length behind the last mirror of a relay, and the image plane in
    its focus: the beams cross on the mirror, so they come to a flat image square to it, and what
    curves the image is the relay.

    Parameters
    ----------
    model : OpticalModel
        The relay with its next mirror; it is changed.
    mirror_z : float
        Where that mirror is.
    beam_mm : float
        How wide the beam is there.
    angle_deg : float
        The largest angle to the axis at which it leaves, either way: the lens takes the corner of a scan
        both ways too.
    """
    reach_mm = math.sqrt(2.0) * LENS_BEHIND_MIRROR_MM * math.tan(math.radians(angle_deg))
    lens = model.make_paraxial_lens(
        LENS_BEHIND_MIRROR_MM,
        mirror_z + LENS_BEHIND_MIRROR_MM,
        ROOM_AT_THE_RIM * (beam_mm + 2.0 * reach_mm),
    )
    model.insert_element(lens)
    number = model.state.elements.index(lens)
    model.set_label(number, LENS_BEHIND_MIRROR)
    model.set_image_z(lens.z + LENS_BEHIND_MIRROR_MM)
    # It is only there to look with: no error of a build is its own
    model.set_element_tolerances(
        number, decentre_mm=0.0, tilt_deg=0.0, gap_mm=0.0, focal_length_percent=0.0
    )


def put_between_mirrors(
    design: FoundDesign,
    light: Light,
    scanner: str | None,
    next_scanner: str | None,
    beam_mm: float,
    scan_count: int = 0,
    mirror_width_mm: float | None = None,
) -> None:
    """``put_on_bench`` for a relay onto a next scanning mirror, which stands on the bench, at rest,
    in the place of the objective, with an ideal lens behind it (``with_lens_behind``).

    Parameters
    ----------
    design : FoundDesign
    light : Light
        At the first mirror.
    scanner, next_scanner : str or None
        Their part numbers; None for a plain mirror. Of a pair, the mirror that the light meets
        first stands there.
    beam_mm : float
        How wide the beam is on the next mirror.
    scan_count : int
        How many of the lenses are the scan lens: the space behind them is set for parallel light
        (``parallel_on_the_whole``). 0: it stays as it is.
    mirror_width_mm : float or None
        As ``with_scanner``.
    """
    assert design.state is not None
    model = OpticalModel(load_catalog(), empty=True)
    model.state = copy.deepcopy(design.state)
    if scan_count:
        model.state, apart_mm = parallel_on_the_whole(model.state, light, scan_count)
        if abs(apart_mm) >= WORTH_SAYING_MM:
            design.notes.append(
                f"On the bench scan lens and tube lens stand {abs(apart_mm):.1f} mm "
                f"{'further apart' if apart_mm > 0.0 else 'closer together'} than in the list of gaps: "
                + (
                    "the light is then as parallel as it can be over the whole scan, not just straight on"
                    if light.flat_field
                    else "the light is then parallel straight on"
                )
            )
    mirror_z = model.state.elements[-1].z  # of the ideal lens that the relay was judged with
    model.delete_element(len(model.state.elements) - 1)
    # The ideal lens's own go with it; how the parts are held stays as it was asked for
    held = model.state.tolerances
    model.state.tolerances = replace(
        OpticalState().tolerances,
        **{name: getattr(held, name) for name in HOW_HELD},
    )
    size_mm = plain_mirror_mm(beam_mm, light.field_deg)
    model.insert_element(
        make_mirror(mirror_z, diameter_mm=size_mm, label=next_scanner or PLAIN_NEXT_MIRROR)
    )
    mirror = len(model.state.elements) - 1
    leaves_deg = math.degrees(
        math.atan(math.tan(math.radians(light.field_deg)) * 2.0 * light.semi_diameter_mm / beam_mm)
    )
    with_lens_behind(model, mirror_z, beam_mm, leaves_deg)
    fixed = replace(model.state, selected_field_index=light.reference)
    _add_versions(design, light, scanner, fixed, mirror_width_mm)
    if next_scanner is None or len(design.on_bench) < 2:
        return
    # A scanner makes the fields from its scan, so beams at fixed angles have a plain mirror there
    model.state = copy.deepcopy(design.on_bench[0].state)
    try:
        image_z = model.state.image_z
        # The mirror, behind the scanner that ``_add_versions`` put in front
        model.delete_element(mirror + len(model.state.elements) - len(fixed.elements))
        first_of_pair = 0 if find_scanner(next_scanner).is_pair else None
        (number,) = model.insert_scanner(
            next_scanner, mirror_z, ACROSS_THE_FIRST_DEG, mirror_index=first_of_pair
        )
        turned = model.state.elements[number]
        assert isinstance(turned, PlacedMirror) and turned.scan is not None
        asked_deg = light.field_deg if _is_same(leaves_deg, light.field_deg) else leaves_deg
        limit_deg = math.inf if turned.scan.part is None else part_limit_deg(turned.scan.part)
        next_deg = min(round(asked_deg, 2), limit_deg)
        model.set_mirror_scan(number, max_angle_deg=next_deg, angle_count=AT_REST)
        model.set_image_z(image_z)
        # A new scanner gets the Gaussian beam that fills it: back to the beam asked for
        model.state.beam_profile = BeamProfile(fixed.beam_profile)
        _at_its_own_width(model, light)
        model.select_field(len(model.state.fields) // 2)  # straight on
    except ValueError as reason:
        design.notes.append(f"The {next_scanner} is a plain mirror on the bench: {reason}")
        return
    opened = design.on_bench[0]
    note = " ".join(
        each
        for each in (opened.note, _next_scan_words(next_scanner, next_deg, asked_deg, light))
        if each
    )
    design.on_bench[0] = replace(opened, note=note, state=model.state)


def _is_same(one_deg: float, other_deg: float) -> bool:
    """Whether two scans are the same but for what a real relay's magnification is off by."""
    return abs(one_deg / other_deg - 1.0) <= SAME_SCAN_SHARE


def _next_scan_words(name: str, next_deg: float, asked_deg: float, light: Light) -> str:
    """How far the next scanner scans, at right angles to the first (#652), and why that far."""
    angle = f"\N{PLUS-MINUS SIGN}{next_deg:g}\N{DEGREE SIGN}"
    if next_deg < round(asked_deg, 2):
        why = (
            f"the most it can, where the first one's scan arrives as {asked_deg:.3g}\N{DEGREE SIGN}"
        )
    elif asked_deg == light.field_deg:
        why = "as the first does"
    else:
        why = "as far as the first one's scan is when it arrives there"
    return (
        f"The {name} scans {angle} at right angles to the first scanner, {why}. It opens at rest."
    )


def _add_versions(
    design: FoundDesign,
    light: Light,
    scanner: str | None,
    fixed: OpticalState,
    mirror_width_mm: float | None,
) -> None:
    """The design with its fixed beams and with the scanner in front, on ``design.on_bench``."""
    colours = len(light.wavelengths_nm)
    note = "Beams at fixed angles from the middle of the scan mirror, as the search judged them"
    design.on_bench = [
        NamedDesign("Fixed beams" + (", every colour" if colours > 1 else ""), note, fixed)
    ]
    try:
        scanning = with_scanner(fixed, light, scanner, mirror_width_mm)
    except ValueError as reason:
        design.notes.append(f"The {scanner or 'scan mirror'} is not shown on the bench: {reason}")
        return
    # A scan is judged without its field curvature by itself: say so where the search counted it
    scanning.ignore_field_curvature = not light.flat_field
    named = scanner or PLAIN_MIRROR
    if colours > 1:
        named += f", {light.wavelengths_nm[light.reference]:g} nm"
    design.on_bench.insert(0, NamedDesign(named, one_colour_words(light), scanning))

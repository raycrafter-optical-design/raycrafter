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

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

from raycrafter.core.fast_trace import Light
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.model import OpticalModel
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.placement import make_ideal_objective
from raycrafter.core.scan_lens_measures import refocus_evenly
from raycrafter.core.state import BeamProfile, OpticalState, PlacedLens
from raycrafter.core.tube_lens_result import FoundDesign
from raycrafter.lenscatalog.scanners import find_scanner
from raycrafter.lenscatalog.vendors import load_catalog

SOURCE_BEFORE_SCANNER_MM = 50.0
SCAN_ANGLES = 5  # of a scanner on the bench: full, half and none
PLAIN_MIRROR = "Scan mirror"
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
    """

    focal_length_mm: float
    chosen: str
    field_mm: float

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
    return BenchObjective(wanted, chosen, 2.0 * wanted * math.sin(math.radians(angle_deg)))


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


def with_scanner(state: OpticalState, light: Light, scanner: str | None) -> OpticalState:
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
        model.insert_element(make_mirror(mirror_z, diameter_mm=size_mm, label=PLAIN_MIRROR))
        number = 0
    else:
        entry = find_scanner(scanner)
        (number,) = model.insert_scanner(
            scanner, mirror_z, mirror_index=len(entry.mirrors) - 1 if entry.is_pair else None
        )
    model.set_mirror_scan(number, max_angle_deg=light.field_deg, angle_count=SCAN_ANGLES)
    # A new scanner gets the Gaussian beam that fills it; the design was judged with this one
    model.state.beam_profile = BeamProfile(profile)
    model.set_field_values(0, {"diameter_mm": 2.0 * light.semi_diameter_mm})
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
    note = "Beams at fixed angles from the middle of the scan mirror, as the search judged them"
    design.on_bench = [
        NamedDesign("Fixed beams" + (", every colour" if colours > 1 else ""), note, fixed)
    ]
    try:
        scanning = with_scanner(fixed, light, scanner)
    except ValueError as reason:
        design.notes.append(f"The {scanner or 'scan mirror'} is not shown on the bench: {reason}")
        return
    named = scanner or PLAIN_MIRROR
    if colours > 1:
        named += f", {light.wavelengths_nm[light.reference]:g} nm"
    design.on_bench.insert(0, NamedDesign(named, one_colour_words(light), scanning))

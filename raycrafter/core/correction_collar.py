"""A microscope objective's correction collar: the one gap inside it that can be turned.

A thick cover glass, or water, between an objective and its focus adds spherical aberration. The
collar takes it away by changing one gap between the objective's lenses. The Cousa from its published
lenses (``lenscatalog.cousa``) has one. A vendor's black box has none: it is a fit to the objective
with its collar at one setting (``whitebox.collar_setting_mm``).

**The setting is the gap**, which the lens's own surfaces hold, so it is saved, undone and exported
with them. The collar is engraved with thicknesses of cover glass, 0 to 1 mm. They stand for the gap
that is best with that glass and 0.35 mm of water behind it at 920 nm (``set_cover_glass``). With
another depth of water, or at another wavelength, another gap is best: ``set_gap`` sets it, and
``set_for_bench`` finds it for the light on the bench.

**What moves.** The paper says only that the gap changes, and that its two halves meet there. The
back half is screwed into the microscope, so here it stays, and the front half moves towards the
sample as the gap grows (at most 0.6 mm). The objective grows by as much, and the sample stays where
it is: the working distance shrinks, unless the gap to the sample is locked, when all that is
behind the objective moves with it.

**The best gap** (``best_setting``) is the one with the least RMS wavefront error over the fields of
the selected wavelength together, each gap at its own best focus, one for all the fields, as in the paper. The
light is the bench's own, so the scan and tube lenses count. ``set_for_bench`` then focuses again as
one does at the microscope, by the distance from the objective to the sample, so the depth in the water
stays. With the paper's glass and water it gives the paper's gaps to 0.011 mm, which is 0.025 mm of
cover glass and changes the RMS wavefront error by less than 0.01 waves.

The best gap is the best for that light, and need not be the mark of the glass that is there (#599).
It depends on which scan points there are (the corners of a square scan count too), on where each
scan mirror stands, as a beam that turns away from the scan lens's focus crosses the objective off
centre, and on where the beam is cut. Behind 0.5 mm of glass the two-photon example, with a 3 x 3
scan of a galvo pair, is best at 5.750 mm, the mark for 0.45 mm, with 0.096 waves left; three beams
in a row that all turn at the focus are best at 5.769 mm (0.50 mm) with 0.066 waves. A collar already within
0.002 waves of the best stays as it is.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

from scipy.optimize import minimize_scalar

from raycrafter.core import gaps
from raycrafter.core.media import medium_index
from raycrafter.core.state import AnyElement, BeamField, OpticalState, PlacedLens
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.lenscatalog import cousa

GAP_TOLERANCE_MM = 1e-9  # a gap at its limit may be a rounding error beyond it
SEARCH_SAMPLES = 17  # rays across the pupil while a gap is looked for
SEARCH_TOLERANCE_MM = 2e-4  # how closely the best gap is found: 0.0005 mm of cover glass
# A setting this near the best (waves RMS) is kept: no spot shows the difference.
WORTH_TURNING_WAVES = 0.002
REFOCUS_LOOKS = 3  # each looks for the focus from the last one
REFOCUS_TOLERANCE_MM = 1e-5

NO_COLLAR_REASON = "{name} has no correction collar"
NOT_FOCUSED_REASON = "No light of the selected wavelength comes to a focus behind the objective"
TURNED_ROUND_REASON = (
    "The best setting is found for light that the objective focuses: this one is turned round"
)
OBJECT_POINTS_REASON = "The best setting is found for beams of light, not for points of an object"
RETURN_PASS_REASON = (
    "The best setting is not found for light that is sent back through the objective"
)


@dataclass(frozen=True)
class CollarSetting:
    """The best setting of a collar for the light, glass and water on the bench.

    Attributes
    ----------
    gap_mm : float
        The gap.
    refocus_mm : float
        How much farther from the objective the sample then has to be (negative: nearer).
    rms_waves : float
        The RMS wavefront error there, over all the fields of the wavelength.
    rms_before_waves : float
        The same with the collar as it was, at its own best focus.
    wavelength_nm : float
    is_at_end : bool
        True if the gap is at an end of the collar's range, and a better one may lie beyond.
    is_as_it_was : bool
        True if the collar was already so near its best that it stays
        (``WORTH_TURNING_WAVES``).
    """

    gap_mm: float
    refocus_mm: float
    rms_waves: float
    rms_before_waves: float
    wavelength_nm: float
    is_at_end: bool = False
    is_as_it_was: bool = False

    @property
    def cover_glass_mm(self) -> float:
        """The thickness of cover glass at the collar's mark for this gap."""
        return cousa.cover_glass_for_gap_mm(self.gap_mm)

    @property
    def text(self) -> str:
        """The setting in a sentence, short enough for the status bar."""
        if self.is_as_it_was:
            return (
                f"Collar already at its best: wavefront error {self.rms_waves:.3f} waves RMS over "
                "the fields"
            )
        end = " (end of range)" if self.is_at_end else ""
        return (
            f"Collar gap {self.gap_mm:.3f} mm{end}: wavefront error {self.rms_before_waves:.3f} "
            f"\u2192 {self.rms_waves:.3f} waves RMS over the fields"
        )


# --------------------------------------------------------------------- reading it


def has_collar(element: AnyElement) -> bool:
    """True for a lens with a correction collar: the Cousa from its published lenses."""
    return (
        isinstance(element, PlacedLens)
        and cousa.is_cousa(element.part_number)
        and len(element.surfaces) == len(cousa.PRESCRIPTION)
    )


def collar_gap_mm(lens: PlacedLens) -> float:
    """The gap (mm) a lens's collar is at."""
    _check_has_collar(lens)
    return lens.surfaces[cousa.COLLAR_SURFACE].thickness_after


def cover_glass_mm(lens: PlacedLens) -> float:
    """The thickness of cover glass (mm) at the mark of a lens's collar, to 0.01 mm: below 0 or above 1
    if it is turned past its engraved thicknesses."""
    return round(cousa.cover_glass_for_gap_mm(collar_gap_mm(lens)), 2) + 0.0


def setting_text(lens: PlacedLens) -> str:
    """A collar's setting in words, e.g. "collar at 0.17 mm of cover glass (gap 5.622 mm)"."""
    glass_mm, gap_mm = cover_glass_mm(lens), collar_gap_mm(lens)
    low, high = cousa.COVER_GLASS_RANGE_MM
    if glass_mm < low:
        mark = "past its mark for no cover glass"
    elif glass_mm > high:
        mark = f"past its mark for {high:g} mm of cover glass"
    else:
        mark = f"at {glass_mm:.2f} mm of cover glass"
    return f"collar {mark} (gap {gap_mm:.3f} mm)"


def _check_has_collar(element: AnyElement) -> None:
    if not has_collar(element):
        raise ValueError(NO_COLLAR_REASON.format(name=element.name))


# --------------------------------------------------------------------- turning it


def set_cover_glass(state: OpticalState, element_index: int, glass_mm: float) -> None:
    """Turn an objective's collar to its mark for this thickness of cover glass (mm, 0 to 1).

    Raises
    ------
    ValueError
        If the thickness is out of range, or as ``set_gap``. Nothing is changed then.
    """
    low, high = cousa.COVER_GLASS_RANGE_MM
    if not low <= glass_mm <= high:
        raise ValueError(f"The collar is marked for {low:g} to {high:g} mm of cover glass")
    set_gap(state, element_index, cousa.gap_for_cover_glass_mm(glass_mm))


def set_cover_glass_of(lens: PlacedLens, glass_mm: float) -> None:
    """Turn the collar of an objective that is not on a bench yet to a mark (mm): its front end
    stays where it is."""
    _check_has_collar(lens)
    _give_gap(lens, cousa.gap_for_cover_glass_mm(glass_mm))


def _give_gap(lens: PlacedLens, gap_mm: float) -> None:
    """Change the gap in an objective, whose front vertex stays put, and nothing else."""
    surfaces = list(lens.surfaces)
    surfaces[cousa.COLLAR_SURFACE] = replace(
        surfaces[cousa.COLLAR_SURFACE], thickness_after=float(gap_mm)
    )
    lens.surfaces = surfaces


def set_gap(state: OpticalState, element_index: int, gap_mm: float) -> None:
    """Turn an objective's collar to this gap (mm, 5.4 to 6.0), as the module docstring describes.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element has no collar, the gap is out of range, or the objective would then touch what
        is behind it. Nothing is changed then.
    """
    if not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    lens = state.elements[element_index]
    _check_has_collar(lens)
    assert isinstance(lens, PlacedLens)
    low, high = cousa.COLLAR_RANGE_MM
    if not low - GAP_TOLERANCE_MM <= gap_mm <= high + GAP_TOLERANCE_MM:
        raise ValueError(f"The collar's gap goes from {low:.1f} to {high:.1f} mm")
    growth_mm = gap_mm - collar_gap_mm(lens)
    if growth_mm == 0.0:
        return
    trial = copy.deepcopy(replace(state, imported_from=None))  # the import record is large
    _turn(trial, element_index, gap_mm, growth_mm)
    for changed, moved in zip(state.elements, trial.elements):
        changed.z = moved.z
    turned = trial.elements[element_index]
    assert isinstance(turned, PlacedLens)
    lens.surfaces = turned.surfaces
    state.image_z = trial.image_z


def _turn(state: OpticalState, element_index: int, gap_mm: float, growth_mm: float) -> None:
    """``set_gap`` on a copy of the bench, which may be left half changed by a refusal."""
    lens = state.elements[element_index]
    assert isinstance(lens, PlacedLens)
    is_last = element_index == len(state.elements) - 1
    behind_locked = state.image_gap_locked if is_last else lens.locked_to_next
    in_front_locked = _gap_in_front_is_locked(state, element_index)
    room_before_mm = _room_to_sample_mm(state, element_index)

    _give_gap(lens, gap_mm)
    if not lens.flipped:
        moves_what_is_behind = behind_locked
    elif in_front_locked:  # nothing in front can move, so the back half goes instead
        moves_what_is_behind = True
    else:  # its back half is behind, and stays: the front half goes towards the sample in front
        moves_what_is_behind = False
        lens.z -= growth_mm
    if moves_what_is_behind:
        for element in state.elements[element_index + 1 :]:
            element.z += growth_mm
        state.image_z += growth_mm
    elif growth_mm > 0.0 and growth_mm > room_before_mm + GAP_TOLERANCE_MM:
        raise ValueError(
            f"The objective would touch what is {'in front of' if lens.flipped else 'behind'} it: "
            f"make more room first (it grows by {growth_mm:.3f} mm)"
        )


def _gap_in_front_is_locked(state: OpticalState, element_index: int) -> bool:
    if element_index == 0:
        return state.source_gap_locked
    return state.elements[element_index - 1].locked_to_next


def _room_to_sample_mm(state: OpticalState, element_index: int) -> float:
    """How far (mm) the front half of an objective can go towards the sample."""
    lens = state.elements[element_index]
    assert isinstance(lens, PlacedLens)
    if not lens.flipped:
        gap = gaps.air_gaps(state)[element_index]
        return gap.width_mm - gaps.minimum_gap_mm(state, element_index)
    if element_index > 0:
        gap = gaps.air_gaps(state)[element_index - 1]
        return gap.width_mm - gaps.minimum_gap_mm(state, element_index - 1)
    front_mm = state.source_z if state.has_finite_object else 0.0
    return lens.z - front_mm


# ----------------------------------------------------------------- the best setting


def best_setting_problem(state: OpticalState, element_index: int) -> str:
    """Why ``best_setting`` cannot be found, in words for the user; "" if it can."""
    lens = state.elements[element_index]
    if not has_collar(lens):
        return NO_COLLAR_REASON.format(name=lens.name)
    assert isinstance(lens, PlacedLens)
    if state.has_finite_object:
        return OBJECT_POINTS_REASON
    if lens.flipped:
        return TURNED_ROUND_REASON
    if state.return_passes:
        return RETURN_PASS_REASON
    return ""


def best_setting(state: OpticalState, element_index: int) -> CollarSetting:
    """The collar's best gap for the light, glass and water on the bench (see the module
    docstring). It changes nothing. About 25 traces: 0.3 s for a scan engine and three fields.

    Raises
    ------
    ValueError
        If there is none to find (``best_setting_problem``), or the light does not come to a focus.
    """
    problem = best_setting_problem(state, element_index)
    if problem:
        raise ValueError(problem)
    # The focus on a flat plane, whatever the image's own shape
    flat = copy.deepcopy(
        replace(
            state,
            imported_from=None,
            image_tangential_radius_mm=math.inf,
            image_sagittal_radius_mm=math.inf,
            image_conic=0.0,
            image_aspheric_coefficients=(),
        )
    )
    wavelength_nm = state.selected_field.wavelength_nm
    lights = [
        light
        for light in state.fields
        if isinstance(light, BeamField) and light.wavelength_nm == wavelength_nm
    ]
    lens = flat.elements[element_index]
    assert isinstance(lens, PlacedLens)
    start_mm = collar_gap_mm(lens)

    def variance_at(gap_mm: float) -> tuple[float, float]:
        """The mean square wavefront error (waves^2) at the best focus, and how far that is from
        where the bench has it (mm)."""
        trial = copy.deepcopy(flat)
        _open_gap(trial, element_index, gap_mm)
        moved_mm = 0.0
        variance = math.inf
        for _look in range(REFOCUS_LOOKS):
            waves = trace_wavefronts(trial, list(lights), SEARCH_SAMPLES)
            parabolas = [wave.focus_parabola() for wave in waves if not wave.unavailable_reason]
            if len(parabolas) < len(lights):
                raise ValueError(NOT_FOCUSED_REASON)
            a, b, c = (sum(each) / len(parabolas) for each in zip(*parabolas))
            if not c > 0.0:
                raise ValueError(NOT_FOCUSED_REASON)
            variance, step_mm = max(a - b * b / c, 0.0), _step_in_front_mm(trial, -b / c)
            _move_sample(trial, element_index, step_mm)
            moved_mm += step_mm
            if abs(step_mm) < REFOCUS_TOLERANCE_MM:
                break
        return variance, moved_mm

    low, high = cousa.COLLAR_RANGE_MM
    before, refocus_before_mm = variance_at(start_mm)
    found = minimize_scalar(
        lambda gap_mm: variance_at(gap_mm)[0],
        bounds=(low, high),
        method="bounded",
        options={"xatol": SEARCH_TOLERANCE_MM},
    )
    gap_mm = round(float(found.x), 4)
    at_end = min(gap_mm - low, high - gap_mm) < 5.0 * SEARCH_TOLERANCE_MM
    if at_end:
        gap_mm = low if gap_mm - low < high - gap_mm else high
    after, refocus_mm = variance_at(gap_mm)
    if math.sqrt(before) - math.sqrt(after) < WORTH_TURNING_WAVES:
        rms_waves = math.sqrt(before)
        return CollarSetting(
            start_mm, refocus_before_mm, rms_waves, rms_waves, wavelength_nm, is_as_it_was=True
        )
    return CollarSetting(
        gap_mm, refocus_mm, math.sqrt(after), math.sqrt(before), wavelength_nm, at_end
    )


def set_for_bench(state: OpticalState, element_index: int) -> CollarSetting:
    """Turn the collar to its best setting for the light, glass and water on the bench, and focus
    again by moving everything behind the objective as one, so that the light comes to its focus
    on the image plane, as deep in the water as before.

    Raises
    ------
    ValueError
        As ``best_setting``, or if the gap to the sample is locked or the sample would touch the
        objective. Nothing is changed then.
    """
    setting = best_setting(state, element_index)
    lens = state.elements[element_index]
    is_last = element_index == len(state.elements) - 1
    assert isinstance(lens, PlacedLens)
    if state.image_gap_locked if is_last else lens.locked_to_next:
        raise ValueError("Unlock the gap behind the objective first: it has to focus again")
    trial = copy.deepcopy(replace(state, imported_from=None))
    _open_gap(trial, element_index, setting.gap_mm)
    _move_sample(trial, element_index, setting.refocus_mm)
    width_mm = gaps.air_gaps(trial)[element_index].width_mm
    if width_mm < gaps.minimum_gap_mm(trial, element_index) - GAP_TOLERANCE_MM:
        raise ValueError("The sample would touch the objective at the focus")
    turned = trial.elements[element_index]
    assert isinstance(turned, PlacedLens)
    lens.surfaces = turned.surfaces
    for changed, moved in zip(state.elements, trial.elements):
        changed.z = moved.z
    state.image_z = trial.image_z
    return setting


def _open_gap(state: OpticalState, element_index: int, gap_mm: float) -> None:
    """Change the gap of an objective that light goes forwards through, and nothing else."""
    lens = state.elements[element_index]
    assert isinstance(lens, PlacedLens)
    _give_gap(lens, gap_mm)


def _move_sample(state: OpticalState, element_index: int, step_mm: float) -> None:
    """Move everything behind the objective, and the image plane, ``step_mm`` away from it."""
    for element in state.elements[element_index + 1 :]:
        element.z += step_mm
    state.image_z += step_mm


def _step_in_front_mm(state: OpticalState, focus_offset_mm: float) -> float:
    """How far to move the sample (mm) for the focus to come this much nearer to the image plane:
    in a medium of index n the focus moves about n times as far as the sample does."""
    wavelength_nm = state.selected_field.wavelength_nm
    return focus_offset_mm / medium_index(state.image_medium(), wavelength_nm)

"""How large the bow or the tilt of a focal plane is at the sample of a scanning microscope (#646).

Where field curvature does not count as blur (``own_focus``), a design may still image a strongly
curved sheet: its edge then lies in another layer of the tissue than its middle. So the bow is then
always said, and however the design is judged it is pointed out over ``LARGE_BOW_UM``.

A lens of focal length f and an objective of focal length F behind it bring a shift of the focus d at
the lens to the sample as n d (F / f)^2, n being the index there. For the image of a scan lens, f is
the tube lens's; for light judged behind an ideal lens, that lens's. What is not on the bench or in the
form is assumed: ``OBJECTIVE_MM``, ``TUBE_LENS_MM``, ``SCAN_LENS_MM`` and water. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.media import image_index
from raycrafter.core.pupil_wave import PERFECT_LENS_FOCAL_LENGTH_MM
from raycrafter.core.scanners import has_scanners
from raycrafter.core.state import (
    AnyElement,
    BeamField,
    EvaluatedState,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    is_focusing,
)
from raycrafter.core.transmission import objective_elements
from raycrafter.core.windows import is_window

OBJECTIVE_MM = 15.0
TUBE_LENS_MM = 200.0
SCAN_LENS_MM = 50.0  # behind a relay from one scan mirror to the next
WATER_INDEX = 1.33
LARGE_BOW_UM = 10.0
LONGEST_OBJECTIVE_MM = 60.0  # a 4x objective's is 50
NEARLY_AFOCAL_TIMES = 10.0  # the objective's focal length: a scan and a tube lens a little off 4f
IN_AIR_BELOW = 1.05  # a lower index at the image is a gas's
TOO_CURVED = "the focal plane is more curved than allowed"
# The search goes by fewer rays than the check
BOW_SLACK = 1.03


def at_sample_um(
    shift_mm: float, focal_mm: float = TUBE_LENS_MM, objective_mm: float = OBJECTIVE_MM
) -> float:
    """How far the focus moves in the sample (um) for a shift of it in the focus of a lens of
    ``focal_mm``, the objective's partner."""
    return 1000.0 * WATER_INDEX * abs(shift_mm) * (objective_mm / focal_mm) ** 2


def parallel_at_sample_um(
    curving_per_mm: float, objective_mm: float | None = None, to_mirror: bool = False
) -> float:
    """The bow in the sample (um) of light that leaves nearly parallel, from how much the curvature
    of its wavefronts differs over the scan (1/mm). ``objective_mm``: of the objective it goes into,
    None for the assumed one. ``to_mirror``: it goes to a next scan mirror, and from there through an
    assumed scan lens and tube lens."""
    if to_mirror:
        return at_sample_um(curving_per_mm * SCAN_LENS_MM**2)
    focal_mm = OBJECTIVE_MM if objective_mm is None else objective_mm
    return 1000.0 * WATER_INDEX * abs(curving_per_mm) * focal_mm**2


def is_large(bow_um: float) -> bool:
    """Whether a bow should be pointed out even to those who do not mind a curved focal plane."""
    return bow_um > LARGE_BOW_UM


def is_over(bow_um: float | None, largest_um: float | None) -> bool:
    """Whether a bow breaks the limit asked for, if there is one; one that is not known does."""
    if largest_um is None:
        return False
    return bow_um is None or not bow_um <= BOW_SLACK * largest_um


def over_the_bow_limit(bow_um: float | None, largest_um: float | None) -> list[str]:
    """A note on a design that is shown though its bow breaks the limit asked for, as one of the user's
    own or a bought lens is; none where it does not."""
    if largest_um is None or not is_over(bow_um, largest_um):
        return []
    found = "is not known" if bow_um is None else f"is {bow_um:.1f} um at the sample"
    return [f"The bow of its focal plane {found}; the designs found keep to {largest_um:g} um"]


def bow_words(bow_um: float, objective_mm: float = OBJECTIVE_MM, assumed: bool = True) -> str:
    """The bow in words, with the objective it goes by."""
    lens = f"an {'assumed ' if assumed else ''}objective of {objective_mm:g} mm"
    if not assumed:
        lens = f"your objective of {objective_mm:g} mm"
    large = "LARGE: " if is_large(bow_um) else ""
    return f"{large}about {bow_um:.1f} \u00b5m at the sample in water, with {lens}"


@dataclass(frozen=True)
class FocalSheet:
    """The curved or tilted sheet that a design's best foci lie on.

    Attributes
    ----------
    bow_mm : float
        From the nearest focus to the farthest, along the axis at the image; NaN for light that
        leaves parallel, which has none.
    at_sample_um : float
        The same at the sample; NaN where no mirror scans, as the image may be anything's.
    text : str
        Both in a sentence, with what was assumed.
    is_counted : bool
        True if the design was judged on one flat plane, where the bow counts as blur; False if each
        point was judged at its own focus.
    """

    bow_mm: float
    at_sample_um: float
    text: str
    is_counted: bool = False

    @property
    def is_large(self) -> bool:
        """Whether to point it out even to those who do not mind a curved focal plane."""
        return is_large(self.at_sample_um)

    @property
    def note(self) -> str:
        """``text`` where it has to be said: always where the bow does not count as blur, else where
        it is large; else empty."""
        return self.text if self.is_large or not self.is_counted else ""


@dataclass(frozen=True)
class SampleScale:
    """What a shift of the focus at the plane a design is judged at comes to in the sample: so many
    um for each mm, and in words what was assumed for it (empty with the objective on the bench)."""

    um_per_mm: float
    assumed: str = ""


def sample_scale(state: OpticalState, collimated: bool = False) -> SampleScale | None:
    """How a shift of the focus comes to the sample of a scanning microscope; None where no mirror
    scans the light by there, as the image may then be anything's.

    Parameters
    ----------
    state : OpticalState
        The bench, or it cut off at its evaluation plane: what is behind that on the bench then
        brings the shift to the end of it (``_to_the_end``). What is not on the bench is assumed.
    collimated : bool
        True if the light is parallel there and is judged behind a perfect lens: the shifts are
        that lens's.
    """
    whole = (state.whole_design if isinstance(state, EvaluatedState) else None) or state
    if not has_scanners(state):  # one behind the evaluation plane has moved no light there
        return None
    share, at_end = 1.0, state
    if whole is not state:
        carried_on = _to_the_end(state, whole, collimated)
        if carried_on is not None:
            (share, collimated), at_end = carried_on, whole
    lens = f"an assumed objective of {OBJECTIVE_MM:g} mm"
    after_mirror = (
        f"assumed lenses behind the next mirror (scan lens {SCAN_LENS_MM:g} mm, tube lens "
        f"{TUBE_LENS_MM:g} mm, objective {OBJECTIVE_MM:g} mm)"
    )
    stand_in_mm, to_mirror = _stand_in(at_end)
    if stand_in_mm is not None or collimated:
        focal_mm = PERFECT_LENS_FOCAL_LENGTH_MM if stand_in_mm is None else stand_in_mm
        to_mirror = to_mirror or (stand_in_mm is None and _goes_to_mirror(whole))
        um = parallel_at_sample_um(1.0 / focal_mm**2, to_mirror=to_mirror)
        return SampleScale(share * um, after_mirror if to_mirror else lens)
    objective = _objective(at_end)
    if objective:
        index = image_index(at_end, at_end.selected_field.wavelength_nm)
        in_sample = 1.0
        if (datasheet := objective[-1].objective) is not None:
            in_sample = datasheet.object_index / index  # whatever its gap is filled with
        elif objective[-1].is_ideal_thin_lens and index < IN_AIR_BELOW:
            # An ideal objective drawn with its focus in air stands for one used in water
            in_sample = WATER_INDEX / index
        return SampleScale(share * 1000.0 * in_sample)
    return SampleScale(share * at_sample_um(1.0), f"{lens} and a tube lens of {TUBE_LENS_MM:g} mm")


def _objective(state: OpticalState) -> list[PlacedLens]:
    """The lenses of the objective at the sample; none without one. It is behind the last mirror that
    scans: one in front of it only brings the light. A scan lens may be marked as the
    back aperture too, and then is none: its focal length is over ``LONGEST_OBJECTIVE_MM``."""
    last_mirror = max(_scan_mirrors(state), default=-1)
    lenses = [
        element
        for number in sorted(objective_elements(state))
        if number > last_mirror and isinstance(element := state.elements[number], PlacedLens)
    ] or [
        # One from its datasheet is known without the mark
        element
        for element in state.elements[last_mirror + 1 :]
        if isinstance(element, PlacedLens) and element.is_objective
    ]
    lenses = lenses or _unmarked_objective(state, last_mirror)
    if not lenses:
        return []
    if image_index(state, state.selected_field.wavelength_nm) >= IN_AIR_BELOW:
        return lenses  # the light comes to its focus in the sample, whatever focuses it
    return lenses if _focal_length_mm(state, lenses) <= LONGEST_OBJECTIVE_MM else []


def _unmarked_objective(state: OpticalState, last_mirror: int) -> list[PlacedLens]:
    """The lenses that stand in an objective's place without being marked (#648): the last on the
    bench, where the lenses between the last mirror that scans and them send them parallel light, as a
    scan lens and a tube lens do; or those that focus into a liquid or tissue, as only an objective
    does. A scan lens has none in front of it. None: an empty list."""
    behind = [
        element
        for element in state.elements[last_mirror + 1 :]
        if is_focusing(element) and not is_window(element)
    ]
    if last_mirror < 0 or not behind:
        return []
    # The fewest lenses at the end that parallel light reaches: a longer end has the tube lens too
    for first in range(len(behind) - 1, 0, -1):
        end = behind[first:]
        if not all(isinstance(element, PlacedLens) for element in end):
            break
        own_mm = _focal_length_mm(state, end)
        if own_mm > LONGEST_OBJECTIVE_MM:
            continue
        if _focal_length_mm(state, behind[:first]) > NEARLY_AFOCAL_TIMES * own_mm:
            return [element for element in end if isinstance(element, PlacedLens)]
    last = behind[-1]
    index = image_index(state, state.selected_field.wavelength_nm)
    if index >= IN_AIR_BELOW and isinstance(last, PlacedLens) and not last.is_ideal_thin_lens:
        return [last]
    return []


def _focal_length_mm(state: OpticalState, elements: Sequence[AnyElement]) -> float:
    """The size of the focal length (mm) of some elements of the bench taken alone."""
    from raycrafter.core.optic_builder import build_optic  # it is above this

    alone = replace(
        state,
        elements=[*elements],
        fields=[BeamField(wavelength_nm=state.selected_field.wavelength_nm)],
        selected_field_index=0,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        focal_mm = abs(float(np.squeeze(build_optic(alone).paraxial.f2())))
    return focal_mm if np.isfinite(focal_mm) else np.inf


def _stand_in(state: OpticalState) -> tuple[float | None, bool]:
    """The focal length (mm) of the slow ideal lens that a relay from a search is judged with, None
    for another bench; and whether it stands for the next mirror, not for the objective."""
    from raycrafter.core.relay_measures import (  # it is above this
        NEXT_MIRROR_LABEL,
        OBJECTIVE_LABEL,
    )

    last = state.elements[-1] if state.elements else None
    if not isinstance(last, PlacedLens) or last.label not in (NEXT_MIRROR_LABEL, OBJECTIVE_LABEL):
        return None, False
    return last.paraxial_focal_length_mm, last.label == NEXT_MIRROR_LABEL


def _scan_mirrors(state: OpticalState) -> list[int]:
    """The numbers of the elements that are mirrors which scan, in the order of the light."""
    return [
        number
        for number, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror) and element.scan is not None
    ]


def _goes_to_mirror(state: OpticalState) -> bool:
    """True if the light meets a further scan mirror behind the last lens that an earlier one scans it
    through, as in a relay between two mirrors."""
    mirrors = _scan_mirrors(state)
    lenses = [
        number
        for number, element in enumerate(state.elements)
        if any(element is lens for lens in state.focusing_elements)
    ]
    return bool(lenses and mirrors) and mirrors[0] < lenses[-1] < mirrors[-1]


def _to_the_end(
    state: OpticalState, whole: OpticalState, collimated: bool
) -> tuple[float, bool] | None:
    """What a shift of the focus at the evaluation plane is multiplied by at the end of the bench, and
    whether the light is parallel there (the shift is then a perfect lens's); None if it cannot be
    told. A wavefront that is curved by so many waves is so at both, so the shifts go as n / NA^2."""
    from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts  # it imports this

    (here,) = trace_wavefronts(state, [whole.selected_field], SWEEP_PUPIL_SAMPLES)
    (end,) = trace_wavefronts(whole, [whole.selected_field], SWEEP_PUPIL_SAMPLES)
    if here.unavailable_reason or end.unavailable_reason:
        return None
    parallel_end = not end.has_image and end.is_collimated
    if not (end.has_image or parallel_end or _objective(whole)):
        # A tube lens a little out of place: the light is nearly parallel, and its tiny NA says
        # nothing. Behind an objective it goes to the sample, in focus or not.
        return None
    here = here.against_plane_wave() if collimated else here
    end = end.against_plane_wave() if parallel_end else end
    if not (here.numerical_aperture > 0.0 and end.numerical_aperture > 0.0):
        return None
    share = (here.numerical_aperture / end.numerical_aperture) ** 2
    return share * end.image_index / here.image_index, parallel_end


def focal_sheet(
    state: OpticalState, shifts_mm: np.ndarray, collimated: bool = False, is_counted: bool = False
) -> FocalSheet | None:
    """The sheet through the best foci of several fields, None with fewer than two.

    Parameters
    ----------
    state : OpticalState
        The bench.
    shifts_mm : numpy.ndarray
        Each field's own focus from the image plane (``FocusedPoint.shift_mm``); NaN for none.
    collimated : bool
        True if the light leaves parallel and was judged behind a perfect lens.
    is_counted : bool
        ``FocalSheet.is_counted``.
    """
    found = np.asarray(shifts_mm, dtype=float)
    found = found[np.isfinite(found)]
    if found.size < 2:
        return None
    bow_mm = float(np.ptp(found))
    start = (
        "Field curvature and tilt are counted: all points are judged on one flat plane"
        if is_counted
        else "Field curvature and tilt not counted: each point is judged at its own best focus"
    )
    who = "Their own best foci" if is_counted else "These"
    scale = sample_scale(state, collimated)
    at_sample = float("nan") if scale is None else bow_mm * scale.um_per_mm
    at_image_mm = float("nan") if collimated else bow_mm
    if scale is None:
        spans = "" if collimated else f". {who} span {bow_mm:.3g} mm along the axis"
    else:
        large = "LARGE: " if is_large(at_sample) else ""
        at_image = "" if collimated or not scale.assumed else f"{bow_mm:.3g} mm at the image, "
        assumed = f" in water, with {scale.assumed}" if scale.assumed else ""
        about = "about " if scale.assumed else ""
        spans = (
            f". {who} span {at_image}{large}{about}{at_sample:.1f} \u00b5m at the sample{assumed}"
        )
    return FocalSheet(at_image_mm, at_sample, start + spans, is_counted)

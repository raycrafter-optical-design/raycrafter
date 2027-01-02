"""What RayCrafter's own analyses say of a beam expander (#593): built as a bench, its spacing set
for parallel light, measured, and judged as built.

**What counts** is the wavefront of the light that leaves, against a plane wave: the Strehl ratio
of parallel light, as the PSF of such light and the field sweep define it
(``PupilWave.against_plane_wave``, #596), for an evenly lit beam on the axis. A Gaussian beam of the
same 1/e^2 width has less light at its edge, where the errors are largest, and does better.

**The spacing** is set as a user does it, by moving the last lens (or, where that hardly changes
the light, the other gap: ``adjusted_gap``) until the light is parallel: at one setting for all
the wavelengths, or for each. Moving a lens changes the divergence V (in 1/mm) of the light, and
V adds V r^2 / 2 to the wavefront. The perfect lens of ``against_plane_wave`` shows it as a focus
at -V f^2, so ``PupilWave.focus_parabola`` gives, without another trace, the V that has to go; the
lens is then really moved, and the rays traced again.

**As built** (``expander_as_built``): random builds with the design's default tolerances
(``tolerance_terms.error_terms``, the same as for every other design), in each the spacing set
again, and the worst Strehl ratio of the wavelengths. The tolerance analysis itself refocuses an
image plane, and there is none here. It has no Qt code.
"""

from __future__ import annotations

import copy
import gc
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from raycrafter.core import focusing, sealed_parts
from raycrafter.core.assembly_errors import body_index
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.fast_trace import Light
from raycrafter.core.gaps import air_gaps, closest_sag_difference_mm
from raycrafter.core.model import OpticalModel
from raycrafter.core.perturbation import (
    SOURCE_INDEX,
    ElementErrors,
    moved_light,
    perturbed,
)
from raycrafter.core.pupil_wave import PERFECT_LENS_FOCAL_LENGTH_MM, PupilWave
from raycrafter.core.searched_design import (
    FEWEST_BUILDS,
    GOOD_STREHL,
    TRIALS_BETWEEN_COLLECTIONS,
    AsBuilt,
    AsBuiltAt,
    DesignMeasures,
    PlacedPart,
    Stopped,
    _plain,
    build_design,
    median_error,
    shares_through,
)
from raycrafter.core.state import AnyField, OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.wavefront import SWEEP_PUPIL_SAMPLES, trace_wavefronts, with_quadrature
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.core.windows import is_window
from raycrafter.core.work_sharing import in_order
from raycrafter.lenscatalog.catalog import LensCatalog

GAP_STEP_MM = 0.05  # the move that shows how much a gap changes the divergence
SETTINGS = 3  # how many times the spacing is set, each time from rays traced anew
SET_WELL_WAVES = 1e-3  # RMS error that a setting may leave
# An error this large (waves RMS) by itself costs a perfect beam a fifth of its Strehl ratio
NOTICEABLE_WAVES = 1.0 / 14.0
TRIAL_DECENTRE_MM = 0.05
LARGEST_DECENTRE_MM = 1.0  # more than any mount's: what is allowed beyond it is not worked out
PLANE_BEHIND_MM = 50.0  # where the light is looked at; parallel light is the same everywhere


@dataclass
class InnerFocus:
    """The focus between the lenses.

    Attributes
    ----------
    behind_lens : int
        The number of the lens it is behind, from 1.
    distance_mm : float
        From that lens's last vertex.
    airy_radius_um : float
        The Airy radius there; the equivalent one of a Gaussian beam.
    rms_radius_um : float
        Of the rays there.
    """

    behind_lens: int
    distance_mm: float
    airy_radius_um: float
    rms_radius_um: float

    def sentence(self) -> str:
        return (
            f"The light comes to a focus {self.distance_mm:.0f} mm behind lens {self.behind_lens}, "
            f"about {max(self.airy_radius_um, self.rms_radius_um):.1f} um in radius (diffraction "
            f"{self.airy_radius_um:.1f} um, rays {self.rms_radius_um:.1f} um RMS): a strong pulse "
            "can ionise the air there"
        )


@dataclass
class ExpanderMeasures:
    """What there is to know of a beam expander beyond ``DesignMeasures``. The lists are one
    value for each wavelength.

    Attributes
    ----------
    ratio : float
        The width of the light behind over that in front, from real rays at the middle
        wavelength.
    beam_out_mm : float
    wavelengths_nm, strehl, rms_wavefront_waves : list of float
        The Strehl ratio of the light that leaves and its RMS wavefront error, at the one setting
        of the spacing, or each at its own.
    one_spacing : bool
        Which of the two.
    adjusted_gap : int
        The gap that is set, from 1: that behind the part of this number.
    focused_part : str
        The part whose own focus ring sets the light parallel, where it is no gap between parts: its
        name. ``adjusted_gap`` is then its number.
    spacing_change_mm : list of float
        How far that gap is from the design's, for each wavelength at its best (longer: more).
    strehl_each_refocused : list of float
        The Strehl ratios with the spacing set for each wavelength.
    spacing_error_mm : float
        An error of the spacing that by itself costs a fifth of the Strehl ratio.
    decentre_error_mm : list of float
        For each lens, how far it may be off the axis for the same loss, the spacing set again;
        ``LARGEST_DECENTRE_MM`` stands for that or more.
    inner_focus : InnerFocus or None
    gaussian_through : float
        The share of a Gaussian beam (of the width given, at 1/e^2) that the narrowest lens,
        for the width of the light on it, lets through.
    spacing_travel_mm : float or None
        How far the spacing had to be moved from the design's in nine builds of ten.
    """

    ratio: float
    beam_out_mm: float
    wavelengths_nm: list[float]
    strehl: list[float]
    rms_wavefront_waves: list[float]
    one_spacing: bool
    adjusted_gap: int
    spacing_change_mm: list[float]
    strehl_each_refocused: list[float]
    spacing_error_mm: float
    decentre_error_mm: list[float]
    inner_focus: InnerFocus | None
    gaussian_through: float
    spacing_travel_mm: float | None = None
    focused_part: str = ""

    @property
    def kind(self) -> str:
        """In words: with or without a focus between the lenses."""
        return "with a focus" if self.inner_focus else "no focus"

    def to_plain(self) -> dict:
        """As plain data, for JSON (NaN becomes None)."""
        return {"kind": self.kind, **_plain(asdict(self))}


@dataclass
class Setting:
    """The light behind an expander at one setting of its spacing.

    Attributes
    ----------
    waves : list of PupilWave
        Of each wavelength, against a plane wave.
    divergence_per_mm : ndarray
        For each, V: what a change of spacing would have to take out (NaN if no light is through).
    """

    waves: list[PupilWave]
    divergence_per_mm: np.ndarray = field(init=False)
    _depth: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        parabolas = np.array([wave.focus_parabola() for wave in self.waves])
        with np.errstate(all="ignore"):
            best_mm = -parabolas[:, 1] / parabolas[:, 2]
        self.divergence_per_mm = -best_mm / PERFECT_LENS_FOCAL_LENGTH_MM**2
        self._depth = parabolas[:, 2] * PERFECT_LENS_FOCAL_LENGTH_MM**4

    @property
    def common_divergence(self) -> float:
        """The V that leaves the least mean square error over the wavelengths, once taken out."""
        return float(np.sum(self._depth * self.divergence_per_mm) / np.sum(self._depth))

    def error_of(self, divergence_per_mm: float) -> float:
        """The RMS wavefront error (waves, the worst wavelength) of a divergence alone."""
        return float(np.sqrt(np.max(self._depth)) * abs(divergence_per_mm))

    @property
    def strehl(self) -> list[float]:
        return [
            float(wave.strehl(over_quadrature=True)[0])
            if not wave.unavailable_reason and wave.is_resolved
            else 0.0
            for wave in self.waves
        ]

    @property
    def rms_waves(self) -> list[float]:
        return [float(wave.rms_waves) for wave in self.waves]


def light_behind(state: OpticalState, lights: Sequence[AnyField]) -> Setting:
    """The light that leaves a design, for each of ``lights``."""
    waves = [
        wave if wave.unavailable_reason else wave.against_plane_wave()
        for wave in trace_wavefronts(state, list(lights), SWEEP_PUPIL_SAMPLES)
    ]
    return Setting(with_quadrature(state, list(lights), waves))


def with_gap_longer(state: OpticalState, gap: int, change_mm: float) -> OpticalState:
    """A copy of a design, or of a build of it, with the gap behind lens ``gap`` (from 0) longer
    by ``change_mm``: all that is behind it moves."""
    elements = [
        element if index <= gap else replace(element, z=element.z + change_mm)
        for index, element in enumerate(state.elements)
    ]
    return replace(state, elements=elements, image_z=state.image_z + change_mm)


LEAST_SLOPE = 1e-10  # (1/mm per mm) that of lenses of 100 m: less is rounding


@dataclass
class Spacing:
    """The gap that is set, and how much the divergence changes with it (1/mm per mm)."""

    gap: int
    slope: float


def _powered(state: OpticalState) -> list[int]:
    """The places of the lenses, and of the curved mirrors: not of the windows, irises and fold mirrors that
    a design of the user's own may have too."""
    return [
        place
        for place, each in enumerate(state.elements)
        if (isinstance(each, PlacedLens) and not is_window(each))
        or (isinstance(each, PlacedMirror) and each.radius_mm is not None)
    ]


def adjusted_gap(state: OpticalState, lights: Sequence[AnyField]) -> Spacing:
    """The last gap between two lenses, unless another changes the divergence more than twice as
    much. A gap that only has windows on one side changes nothing. One inside a part in its own
    housing is not among them, unless it is what the part's focus ring sets (``sealed_parts``).

    Raises
    ------
    ValueError
        If there are no two lenses, or no gap between them changes how parallel the light leaves."""
    lenses = _powered(state)
    if len(lenses) < 2:
        raise ValueError("it takes two lenses to set the light parallel by the gap between them")
    gaps = [
        gap for gap in range(lenses[0], lenses[-1]) if not sealed_parts.is_gap_fixed(state, gap)
    ]
    if not gaps:
        raise ValueError("its lenses are in one part, in which no distance can be set")
    here = light_behind(state, lights).common_divergence
    slopes = [
        (light_behind(with_gap_longer(state, gap, GAP_STEP_MM), lights).common_divergence - here)
        / GAP_STEP_MM
        for gap in gaps
    ]
    chosen = len(slopes) - 1
    steepest = int(np.nanargmax(np.abs(slopes)))
    if abs(slopes[steepest]) > 2.0 * abs(slopes[chosen]):
        chosen = steepest
    if not abs(slopes[chosen]) > LEAST_SLOPE:
        raise ValueError("no gap between the lenses changes how parallel the light leaves")
    return Spacing(gaps[chosen], float(slopes[chosen]))


def set_spacing(
    state: OpticalState,
    lights: Sequence[AnyField],
    spacing: Spacing,
    wavelength: int | None = None,
) -> tuple[OpticalState, Setting, float]:
    """The design with its spacing set for parallel light.

    Parameters
    ----------
    state : OpticalState
        The design or a build of it; it is not changed.
    lights : sequence of fields
        One for each wavelength.
    spacing : Spacing
        What is moved.
    wavelength : int, optional
        The number of the one it is set for; None for the best over all of them.

    Returns
    -------
    state : OpticalState
    setting : Setting
        The light behind it.
    change_mm : float
        How much longer the gap became.
    """
    change_mm = 0.0
    slope = spacing.slope
    setting = light_behind(state, lights)
    for _time in range(SETTINGS):
        divergence = (
            setting.common_divergence
            if wavelength is None
            else float(setting.divergence_per_mm[wavelength])
        )
        if not math.isfinite(divergence) or setting.error_of(divergence) < SET_WELL_WAVES:
            break
        change_mm -= divergence / slope
        setting = light_behind(with_gap_longer(state, spacing.gap, change_mm), lights)
    return with_gap_longer(state, spacing.gap, change_mm), setting, change_mm


# ------------------------------------------------------------------ the design


def build_expander(
    catalog: LensCatalog,
    parts: Sequence[PlacedPart],
    gaps_mm: Sequence[float],
    light: Light,
) -> OpticalState:
    """The expander as a bench: the parts on the axis, the light defined at the first lens (one
    field for each wavelength), the image plane where the light is looked at.

    Raises
    ------
    ValueError
        If a part is not in the catalogue, or the lenses cannot be placed like this.
    """
    return build_design(catalog, parts, gaps_mm, 0.0, light, PLANE_BEHIND_MM)


def _inner_focus(state: OpticalState, catalog: LensCatalog) -> InnerFocus | None:
    """The focus between the lenses, from the lenses in front of it alone and RayCrafter's own
    analyses of their focus; None if the light has none."""
    reference = state.fields[len(state.fields) // 2]
    lenses = _powered(state)
    for count in range(lenses[0] + 1, lenses[-1] + 1):
        model = OpticalModel(catalog, empty=True)
        # Before the lenses: a black box refuses the new design's own wavelength if out of its range
        model.state.fields = [copy.deepcopy(reference)]
        model.state.elements = copy.deepcopy(state.elements[:count])
        model.state.source_z = state.elements[0].z  # the beams start at the first lens
        model.state.beam_profile = state.beam_profile
        model.state.gaussian_fill_factor = state.gaussian_fill_factor
        model.set_field_values(
            0,
            {
                "diameter_mm": reference.diameter_mm,  # type: ignore[union-attr]
                "angle_deg": 0.0,
                "wavelength_nm": reference.wavelength_nm,
                "vergence_dioptres": 0.0,
                "offset_mm": 0.0,
            },
        )
        try:
            model.autofocus(move_source=False, criterion=focusing.FOCUS_ON_WAVEFRONT)
        except ValueError:
            continue  # the light behind these lenses spreads
        if not focusing.comes_to_a_focus(model.state):
            continue  # it is parallel
        distance_mm = model.state.image_z - model.state.elements[-1].back_z
        room_mm = state.elements[count].z - state.elements[count - 1].back_z
        if 0.0 < distance_mm < room_mm:
            summary = compute_design_summary(model.state)
            return InnerFocus(
                sum(place < count for place in lenses),
                float(distance_mm),
                float(compute_psf(model.state).airy_radius_um),
                float(summary.rms_spot_radius_um[0]),
            )
    return None


def _decentre_errors(state: OpticalState, light: AnyField, spacing: Spacing) -> list[float]:
    """How far each lens may be off the axis before that alone adds ``NOTICEABLE_WAVES``, the spacing set
    again, up to ``LARGEST_DECENTRE_MM``. A window does not count, and the lenses in one housing go
    together. A small decentre adds aberration in proportion to it, much the same at every wavelength: the
    middle one's ``light`` is looked at."""
    _, centred, _ = set_spacing(state, [light], spacing)
    allowed_mm = []
    for index in _powered(state):
        members = sealed_parts.sealed_indices(state, index)
        if members is not None and index != members[0]:
            continue  # it moved with the first of them
        part = index if members is None else body_index(index)
        moved = perturbed(state, {part: ElementErrors(decentre_y_mm=TRIAL_DECENTRE_MM)})
        _, reset, _ = set_spacing(moved, [light], spacing)
        added = math.sqrt(max(reset.rms_waves[0] ** 2 - centred.rms_waves[0] ** 2, 1e-12))
        allowed_mm.append(min(TRIAL_DECENTRE_MM * NOTICEABLE_WAVES / added, LARGEST_DECENTRE_MM))
    return allowed_mm


def measure_expander(
    state: OpticalState,
    catalog: LensCatalog,
    one_spacing: bool,
    gaussian_through: float,
) -> tuple[OpticalState, DesignMeasures, ExpanderMeasures, Spacing]:
    """Set the spacing of an expander built by ``build_expander`` and say what RayCrafter's
    analyses say of it. Returns the design as set too (for the middle wavelength if each has
    its own setting), and its ``Spacing``.

    Raises
    ------
    ValueError
        If no light gets through.
    """
    lights = list(state.fields)
    middle = len(lights) // 2
    spacing = adjusted_gap(state, lights)
    if not math.isfinite(spacing.slope) or spacing.slope == 0.0:
        raise ValueError("no spacing makes the light parallel")
    state, setting, _ = set_spacing(state, lights, spacing, None if one_spacing else middle)
    each = [set_spacing(state, lights, spacing, number) for number in range(len(lights))]
    strehl_each = [reset.strehl[number] for number, (_, reset, _) in enumerate(each)]
    rms_each = [reset.rms_waves[number] for number, (_, reset, _) in enumerate(each)]
    strehl = setting.strehl if one_spacing else strehl_each
    rms = setting.rms_waves if one_spacing else rms_each

    collimation = compute_collimation(replace(state, selected_field_index=middle))
    summary = compute_design_summary(replace(state, selected_field_index=middle))
    transmissions, notes = [], []
    for number in range(len(lights)):
        passed = compute_transmission(state, number, catalog)
        known = not passed.unavailable_reason and math.isfinite(passed.total)
        transmissions.append(float(passed.total) if known else None)
        for note in [passed.unavailable_reason, *passed.notes]:
            if note and note not in notes:
                notes.append(note)
    lenses = [element for element in state.elements if isinstance(element, PlacedLens)]
    air = [
        gap.width_mm + closest_sag_difference_mm(front, back)
        for gap, front, back in zip(air_gaps(state), lenses, lenses[1:], strict=False)
    ]
    through = shares_through(state, summary, [wave.fraction_through for wave in setting.waves])
    measures = DesignMeasures(
        focal_length_mm=float("nan"),
        rms_spot_um=[],
        strehl=[min(strehl)],
        rms_wavefront_waves=[max(rms)],
        airy_radius_um=float("nan"),
        tangential_focus_mm=None,
        sagittal_focus_mm=None,
        lateral_colour_um=0.0,
        length_mm=float(lenses[-1].back_z - lenses[0].z),
        room_behind_mm=float("nan"),
        transmission=transmissions,
        transmission_notes=notes,
        light_through=float(min(through)),
        smallest_air_mm=float(min(air)),
        warnings=list(summary.warnings),
    )
    per_mm = setting.error_of(spacing.slope)
    expander = ExpanderMeasures(
        ratio=float(collimation.output_diameter_mm / collimation.input_diameter_mm),
        beam_out_mm=float(collimation.output_diameter_mm),
        wavelengths_nm=[float(light.wavelength_nm) for light in lights],
        strehl=strehl,
        rms_wavefront_waves=rms,
        one_spacing=one_spacing,
        adjusted_gap=sealed_parts.part_number(state, spacing.gap),
        focused_part=sealed_parts.part_name(state, spacing.gap)
        if sealed_parts.is_gap_inside(state, spacing.gap)
        else "",
        spacing_change_mm=[float(change_mm) for _, _, change_mm in each],
        strehl_each_refocused=strehl_each,
        spacing_error_mm=NOTICEABLE_WAVES / per_mm,
        decentre_error_mm=_decentre_errors(state, lights[middle], spacing),
        inner_focus=_inner_focus(state, catalog),
        gaussian_through=gaussian_through,
    )
    return state, measures, expander, spacing


# -------------------------------------------------------------------- as built


def strehl_of_build(
    state: OpticalState,
    errors: dict[int, ElementErrors],
    lights: Sequence[AnyField],
    spacing: Spacing,
    one_spacing: bool,
) -> tuple[list[float], float]:
    """The Strehl ratio of a build at each wavelength once its spacing is set, and how far that
    was moved; zeros and NaN if no light gets through or it cannot be built."""
    try:
        build = perturbed(state, errors)
        source = errors.get(SOURCE_INDEX, ElementErrors())
        moved = [moved_light(light, source) for light in lights]
        if one_spacing:
            _, setting, change_mm = set_spacing(build, moved, spacing)
            return list(setting.strehl), change_mm
        strehls, changes = [], []
        for light in moved:
            _, setting, change_mm = set_spacing(build, [light], spacing)
            strehls += setting.strehl
            changes.append(change_mm)
        return strehls, changes[len(changes) // 2]
    except ValueError:
        return [0.0] * len(lights), float("nan")


def _strehl_of_build(shared: tuple, errors: dict[int, ElementErrors]) -> tuple[list[float], float]:
    state, lights, spacing, one_spacing = shared
    return strehl_of_build(state, errors, lights, spacing, one_spacing)


def expander_as_built(
    state: OpticalState,
    lights: Sequence[AnyField],
    spacing: Spacing,
    one_spacing: bool,
    builds: int,
    progress: Callable[[float, str], None] | None = None,
    stop: Callable[[], bool] | None = None,
    is_behind: Callable[[AsBuilt], bool] | None = None,
) -> tuple[AsBuilt, float]:
    """An expander's quality as built (module docstring), and how far its spacing had to be moved
    in nine builds of ten (mm). The arguments are as those of ``searched_design.as_built``.

    Raises
    ------
    Stopped
        If ``stop`` returned True.
    """
    terms = error_terms(state, [spacing.gap])
    generator = np.random.default_rng(state.tolerances.seed)
    strehls: list[list[float]] = []
    changes: list[float] = []

    def so_far() -> AsBuilt:
        by_colour = np.array(strehls)
        values = by_colour.min(axis=1)
        return AsBuilt(
            median_strehl=float(np.median(values)),
            median_error=median_error(values),
            low_strehl=float(np.percentile(values, 10)),
            high_strehl=float(np.percentile(values, 90)),
            share_good=float(np.mean(values >= GOOD_STREHL)),
            design_strehl=design_strehl,
            builds=len(values),
            wavelengths_nm=[float(light.wavelength_nm) for light in lights],
            shimmed_gap=True,
            adjusted_gap=sealed_parts.part_number(state, spacing.gap),
            by_place=[
                AsBuiltAt.of(light.wavelength_nm, by_colour[:, number])
                for number, light in enumerate(lights)
            ],
            each=[float(value) for value in values],
        )

    gc.freeze()  # as ``searched_design.as_built``: the optics of the builds are freed often
    try:
        design_strehl = min(strehl_of_build(state, {}, lights, spacing, one_spacing)[0])
        drawn = []
        for _ in range(builds):
            values: dict[int, dict[str, float]] = {}
            for term, draw in zip(terms, generator.uniform(-1.0, 1.0, len(terms)), strict=True):
                values.setdefault(term.element_index, {})[term.error] = draw * term.tolerance
            drawn.append({index: ElementErrors(**each) for index, each in values.items()})
        results = in_order(_strehl_of_build, (state, lights, spacing, one_spacing), drawn)
        for number in range(builds):
            if stop is not None and stop():
                raise Stopped
            if progress is not None:
                progress(number / builds, f"build {number + 1} of {builds}")
            strehl, change_mm = next(results)
            strehls.append(strehl)
            changes.append(abs(change_mm))
            if (number + 1) % TRIALS_BETWEEN_COLLECTIONS == 0:
                gc.collect()
            if (number + 1) % FEWEST_BUILDS == 0 and is_behind is not None and is_behind(so_far()):
                break
    finally:
        gc.unfreeze()
        gc.collect()
    return so_far(), float(np.nanpercentile(changes, 90))

"""A design that a search over catalogue lenses found, as an ordinary RayCrafter design, and what
RayCrafter's own analyses say of it (#593).

The fast code (``fast_trace``) only ranks. Whatever a recipe returns is built here as a bench
(``build_design``: the catalogue parts on the axis, the pupil as the source plane, a beam at the
axis, at half and at full field for every wavelength, the image plane) and measured with the
analyses a user would open (``measure``): spot and Strehl ratio, field curvature, lateral colour,
lengths, what the glass and coatings pass, and the quality as built from the tolerance analysis
with the design's default tolerances (``as_built``). The same is done for a lens that is bought
whole (``build_bought_lens``), so that the two stand side by side.

It has no Qt code.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from raycrafter.core import focusing
from raycrafter.core.beam_profile import is_gaussian
from raycrafter.core.build_model import MANY_RAYS, imaging_model
from raycrafter.core.design_summary import DesignSummary, compute_design_summary
from raycrafter.core.fast_trace import Light
from raycrafter.core.focus_curves import compute_field_curvature
from raycrafter.core.gaps import air_gaps, closest_sag_difference_mm
from raycrafter.core.model import OpticalModel
from raycrafter.core.quick_builds import Builds, Setter, simulated_builds
from raycrafter.core.scanner_figures import ScannerFigures
from raycrafter.core.sealed_parts import part_number
from raycrafter.core.state import BeamProfile, OpticalState, PlacedLens
from raycrafter.core.tolerancing import SEARCH_PUPIL_SAMPLES, FieldGrid, judged_waves
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.core.wavelength_uses import Use
from raycrafter.lenscatalog.catalog import LensCatalog

REPORTED_FIELDS = (0.0, 0.5, 1.0)  # the axis, half field and full field
AS_BUILT_BUILDS = 60  # of the Monte Carlo behind ``AsBuilt``
GOOD_STREHL = 0.8  # a build at or above this counts as good
TRIALS_BETWEEN_COLLECTIONS = 8  # of the tolerance analysis, between two ``gc.collect()``
FEWEST_BUILDS = 20  # before a design may be given up as clearly behind (``as_built``)
LIKELY_ERRORS = 1.96  # standard errors either side that hold the true value 19 times in 20
# How far ``refocus`` may move the image plane: depths of focus (wavelength x f-number squared)
FARTHEST_REFOCUS_DEPTHS_OF_FOCUS = 6.0


@dataclass(frozen=True)
class PlacedPart:
    """One catalogue part of a design: which, and which way round."""

    vendor: str
    part_number: str
    reversed: bool = False


@dataclass
class AsBuiltAt:
    """The builds' Strehl ratio at one place of the image, or at one wavelength.

    Attributes
    ----------
    at : float
        The field angle as a share of the largest; of an expander, the wavelength (nm).
    median_strehl, low_strehl, high_strehl : float
        As those of ``AsBuilt``, of each build's lowest there.
    """

    at: float
    median_strehl: float
    low_strehl: float
    high_strehl: float

    @classmethod
    def of(cls, at: float, strehls: np.ndarray) -> AsBuiltAt:
        """From one value for each build."""
        low, median, high = np.percentile(strehls, (10, 50, 90))
        return cls(float(at), float(median), float(low), float(high))


@dataclass
class InOneFocus:
    """A design where some wavelengths share one focus, or one of them has its own (#636).

    Attributes
    ----------
    wavelengths_nm : list of float
        One: used by itself. Two or more: used at the same time.
    design : list of (float, float)
        The place in the image, as a share of the largest angle, and the design's own Strehl ratio
        there, the lowest of these wavelengths.
    by_place : list of AsBuiltAt
        The builds at the same places.
    each : list of float
        The worst Strehl ratio of every build.
    focus_mm : float
        How far from the design's image plane its focus is for these wavelengths.
    """

    wavelengths_nm: list[float]
    design: list[tuple[float, float]]
    by_place: list[AsBuiltAt]
    each: list[float]
    focus_mm: float

    @property
    def design_strehl(self) -> float:
        return min(strehl for _at, strehl in self.design)

    @property
    def median_strehl(self) -> float:
        return float(np.median(self.each))


@dataclass
class AsBuilt:
    """A design's quality when it is built with its default tolerances (``tolerance_analyses``:
    the Monte Carlo's worst Strehl ratio over the field of each build, refocused).

    Attributes
    ----------
    median_strehl, low_strehl, high_strehl : float
        The median, the value that nine builds in ten reach, and the one that one in ten reaches.
    median_error : float
        The standard error of the median: how far that of so few builds is likely to be from
        that of very many. Designs closer than this allows are a tie (``tube_lens_result``).
    share_good : float
        The share of builds whose worst Strehl ratio is at least ``GOOD_STREHL``.
    design_strehl : float
        The same measure of the design without errors.
    builds : int
        Fewer than asked for if the design was given up as clearly behind the best.
    wavelengths_nm : list of float
        The wavelengths the builds were judged at.
    shimmed_gap : bool
        True if a gap was set at assembly too, for the best image of each build: the tolerance
        analysis chooses one where that helps. (An expander's spacing is always set.)
    adjusted_gap : int or None
        Which, from 1; None if only the image plane was moved.
    by_place : list of AsBuiltAt
        The same builds at each place of the image, or of an expander at each wavelength.
    each : list of float
        The worst Strehl ratio of every build.
    each_unset : list of float
        The same builds with the scanner left where it was put; empty for a search without one, or if it
        cannot be moved.
    scanner : ScannerFigures or None
        What setting the scanner does (``scanner_setting``).
    in_one_focus : list of InOneFocus
        The same builds with each wavelength alone, each two together and all together. All the
        others above are then with one wavelength at a time, its focus set for it. Empty in a search
        that judges all wavelengths in one focus: the others above are then that.
    fine : AsBuilt or None
        Of a design with mirrors (a relay of parabolas, #642): the same builds after fine alignment of
        them. All the others above are then after coarse alignment only.
    """

    median_strehl: float
    median_error: float
    low_strehl: float
    high_strehl: float
    share_good: float
    design_strehl: float
    builds: int
    wavelengths_nm: list[float]
    shimmed_gap: bool
    adjusted_gap: int | None = None
    by_place: list[AsBuiltAt] = field(default_factory=list)
    each: list[float] = field(default_factory=list)
    each_unset: list[float] = field(default_factory=list)
    scanner: ScannerFigures | None = None
    in_one_focus: list[InOneFocus] = field(default_factory=list)
    fine: AsBuilt | None = None


@dataclass
class DesignMeasures:
    """What RayCrafter's analyses say of a design, at the axis, half field and full field
    (``reported_fields``: the axis alone if no field was asked for), each the worst of the
    wavelengths.

    Attributes
    ----------
    focal_length_mm : float
        At the middle wavelength.
    rms_spot_um, strehl, rms_wavefront_waves : list of float
        By field. A Strehl ratio too low to work out is given as its upper bound.
    airy_radius_um : float
        At the middle wavelength.
    tangential_focus_mm, sagittal_focus_mm : float or None
        Field curvature: the thin-pencil focus at full field less that on the axis, along z.
    lateral_colour_um : float
        How far apart the wavelengths' chief rays land at full field.
    length_mm : float
        From the first glass to the image plane.
    room_behind_mm : float
        From the last glass to the image plane.
    transmission : list of float or None
        What glass and coatings pass at each wavelength (0 to 1); None where it is unknown.
    transmission_notes : list of str
    light_through : float
        The least share of a field's rays that reach the image (1: none is cut).
    smallest_air_mm : float or None
        The least air between two lenses, where they come closest; None for one lens.
    warnings : list of str
        The design summary's.
    as_built : AsBuilt or None
        None until it has been worked out.
    strehl_in_one_focus : list of float
        ``strehl`` with one focus for all wavelengths, where that is with a focus for each (#636);
        else empty.
    strehl_on_flat_plane : list of float
        With one flat image plane for the whole field, where ``strehl`` is with a focus for each
        place in it (``Light.flat_field``, #646); else empty.
    bow_mm : float or None
        How far the best foci of the places in the field lie from each other along the axis, at the
        middle wavelength: the field curvature, whether or not it counts as blur. None where it was
        not worked out.
    """

    focal_length_mm: float
    rms_spot_um: list[float]
    strehl: list[float]
    rms_wavefront_waves: list[float]
    airy_radius_um: float
    tangential_focus_mm: float | None
    sagittal_focus_mm: float | None
    lateral_colour_um: float
    length_mm: float
    room_behind_mm: float
    transmission: list[float | None]
    transmission_notes: list[str]
    light_through: float
    smallest_air_mm: float | None
    warnings: list[str] = field(default_factory=list)
    as_built: AsBuilt | None = None
    strehl_in_one_focus: list[float] = field(default_factory=list)
    strehl_on_flat_plane: list[float] = field(default_factory=list)
    bow_mm: float | None = None

    @property
    def in_which_focus(self) -> str:
        """Where ``strehl`` was worked out, in words."""
        if self.strehl_on_flat_plane:
            on_flat = min(self.strehl_on_flat_plane)
            return f"each in its own focus (on one flat plane the worst is {on_flat:.2f})"
        return "on one flat plane"

    def to_plain(self) -> dict:
        """As plain data, for JSON (NaN becomes None)."""
        return _plain(asdict(self))


def _plain(value):
    """A value for JSON: no NaN, no numpy types."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def reported_fields(light: Light) -> tuple[float, ...]:
    """The field angles a design is measured at, as shares of the largest: ``REPORTED_FIELDS``,
    or the axis alone if the light has no field."""
    return REPORTED_FIELDS if light.field_deg > 0.0 else REPORTED_FIELDS[:1]


def set_light(model: OpticalModel, light: Light, pupil_distance_mm: float) -> None:
    """Give a model the task's beams: one field per reported angle and wavelength, defined in
    the pupil, ``pupil_distance_mm`` in front of the first lens. A Gaussian beam is as wide as its
    light goes, with the 1/e^2 width as its fill factor."""
    model.set_source_gap_locked(False)
    model.set_source_gap(float(pupil_distance_mm))
    while len(model.state.fields) > 1:
        model.remove_fields([len(model.state.fields) - 1])
    for number, share in enumerate(reported_fields(light)):
        if number:
            model.add_field()
        model.set_field_values(
            number,
            {
                "diameter_mm": 2.0 * light.semi_diameter_mm,
                "angle_deg": share * light.field_deg,
                "wavelength_nm": float(light.wavelengths_nm[light.reference]),
                "vergence_dioptres": 0.0,
                "offset_mm": 0.0,
            },
        )
    if len(light.wavelengths_nm) > 1:
        model.set_field_wavelengths([float(w) for w in light.wavelengths_nm])
    model.select_field(0)
    is_even = light.fill_factor is None
    model.set_beam_profile(BeamProfile.UNIFORM if is_even else BeamProfile.GAUSSIAN)
    model.set_gaussian_fill_factor(1.0 if light.fill_factor is None else light.fill_factor)
    if not light.flat_field:  # its simulated builds are judged so too
        model.set_ignore_field_curvature(True)


def _last_glass_z(state: OpticalState) -> float:
    return max(element.back_z for element in state.elements)


def build_design(
    catalog: LensCatalog,
    parts: Sequence[PlacedPart],
    gaps_mm: Sequence[float],
    pupil_distance_mm: float,
    light: Light,
    image_behind_mm: float,
) -> OpticalState:
    """The design of catalogue parts as a bench.

    Parameters
    ----------
    catalog : LensCatalog
        Where the parts are.
    parts : sequence of PlacedPart
        Front to back.
    gaps_mm : sequence of float
        The gaps between them, vertex to vertex.
    pupil_distance_mm : float
        From the pupil (the source plane, where the beams are defined) to the first lens.
    light : Light
        The beam, its field and wavelengths.
    image_behind_mm : float
        Where the image plane goes, behind the last vertex; ``refocus`` then finds the best.

    Raises
    ------
    ValueError
        If a part is not in the catalogue, or the lenses cannot be placed like this.
    """
    model = OpticalModel(catalog, empty=True)
    for part in parts:
        lens = model.add_lens(part.part_number, part.vendor)
        if part.reversed:
            model.flip_lens(model.state.elements.index(lens))
    for index, gap_mm in enumerate(gaps_mm):
        model.set_gap(index, float(gap_mm))
    set_light(model, light, pupil_distance_mm)
    model.set_image_z(_last_glass_z(model.state) + float(image_behind_mm))
    return model.state


def build_bought_lens(
    catalog: LensCatalog, vendor: str, part_number: str, pupil_distance_mm: float, light: Light
) -> OpticalState:
    """A lens that is bought whole (a tube lens, a scan lens), set up for the same light, the
    way round its maker means it, and focused on the axis.

    Raises
    ------
    ValueError
        If it is not in the catalogue or cannot be focused.
    """
    model = OpticalModel(catalog, empty=True)
    # A black box is refused while a beam is at a wavelength it is not known at
    reference_nm = float(light.wavelengths_nm[light.reference])
    model.set_field_values(0, {"wavelength_nm": reference_nm})
    lens = model.add_lens(part_number, vendor)
    if lens.flipped:
        # A black-box tube lens is placed for light that comes from its image side
        # (``whitebox.is_usually_flipped``); here the light comes from the objective.
        model.flip_lens(0)
    set_light(model, light, pupil_distance_mm)
    model.autofocus(move_source=False, criterion=focusing.FOCUS_ON_WAVEFRONT)
    return model.state


def _each_field(state: OpticalState) -> list[OpticalState]:
    """The design with each of its fields selected in turn."""
    return [_selected(state, number) for number in range(len(state.fields))]


def _selected(state: OpticalState, field_index: int) -> OpticalState:
    return replace(state, selected_field_index=field_index)


def refocus(state: OpticalState, light: Light) -> float:
    """Put the image plane where the mean square wavefront error over all fields and
    wavelengths is least, and return its z. This is the one flat image plane the search ranks by,
    found with RayCrafter's own wavefronts: how each changes with the plane is known from its
    rays (``PupilWave.focus_parabola``), so they are traced once. The plane moves no further than
    ``FARTHEST_REFOCUS_DEPTHS_OF_FOCUS``."""
    summary = compute_design_summary(state)
    f_number = summary.f_number or 10.0
    wavelength_mm = light.wavelengths_nm[light.reference] * 1e-6
    reach_mm = FARTHEST_REFOCUS_DEPTHS_OF_FOCUS * wavelength_mm * f_number**2
    waves = judged_waves(state, list(state.fields), SEARCH_PUPIL_SAMPLES)
    _, slope, curve = np.mean([wave.focus_parabola() for wave in waves], axis=0)
    if math.isfinite(slope) and curve > 0.0:
        move_mm = float(np.clip(-slope / curve, -reach_mm, reach_mm))
        focusing.set_image_z(state, state.image_z + move_mm)
    return state.image_z


def _worst_by_field(values: Sequence[float], wavelength_count: int, worst: Callable) -> list[float]:
    """Per reported field, the worst of its wavelengths. The fields are ordered by position,
    then by wavelength (``set_light``)."""
    table = np.asarray(values, dtype=float).reshape(-1, wavelength_count)
    return [float(worst(row)) for row in table]


def shares_through(
    state: OpticalState, summary: DesignSummary, fractions: Sequence[float] | None = None
) -> list[float]:
    """The share of each field's light that gets through: of its rays in even light; of the power
    of a Gaussian beam, whose outer rays have little (#632). ``fractions``: the wavefronts'
    ``fraction_through`` of every field, if they are known."""
    if not is_gaussian(state):
        return [
            passed / launched if launched else 0.0
            for passed, launched in zip(
                summary.rays_transmitted, summary.rays_launched, strict=True
            )
        ]
    if fractions is None:
        waves = judged_waves(state, list(state.fields), SEARCH_PUPIL_SAMPLES)
        fractions = [wave.fraction_through for wave in waves]
    return [float(np.nan_to_num(each)) for each in fractions]


def measure(state: OpticalState, light: Light, catalog: LensCatalog) -> DesignMeasures:
    """What RayCrafter's analyses say of a design built by ``build_design`` or
    ``build_bought_lens`` (its fields must be those ``set_light`` gives)."""
    wavelength_count = len(light.wavelengths_nm)
    field_count = len(reported_fields(light))
    # The focal length is that of the selected beam's wavelength: the middle one
    summary = compute_design_summary(_selected(state, light.reference))
    psfs = [compute_psf(each, with_picture=False) for each in _each_field(state)]
    # Where the Strehl ratio is too low to work out, the most it can be says as much
    strehls = [
        psf.strehl
        if math.isfinite(psf.strehl)
        else psf.strehl_bound
        if math.isfinite(psf.strehl_bound)
        else 0.0
        for psf in psfs
    ]
    tangential = sagittal = None
    if field_count > 1:
        full_field = _selected(state, (field_count - 1) * wavelength_count + light.reference)
        curvature = compute_field_curvature(full_field)
        if len(curvature.tangential_shift):
            tangential = float(curvature.tangential_shift[-1] - curvature.tangential_shift[0])
            sagittal = float(curvature.sagittal_shift[-1] - curvature.sagittal_shift[0])
    chief_y_mm = np.array([chief[1] for chief in summary.chief_ray_image_mm]).reshape(
        field_count, wavelength_count
    )
    transmissions, notes = [], []
    for number in range(wavelength_count):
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
    through = shares_through(state, summary, [psf.fraction_through for psf in psfs])
    reference_field = light.reference
    return DesignMeasures(
        focal_length_mm=float(summary.effective_focal_length_mm or float("nan")),
        rms_spot_um=_worst_by_field(summary.rms_spot_radius_um, wavelength_count, np.max),
        strehl=_worst_by_field(strehls, wavelength_count, np.min),
        rms_wavefront_waves=_worst_by_field(
            [psf.rms_wavefront_waves for psf in psfs], wavelength_count, np.max
        ),
        airy_radius_um=float(psfs[reference_field].airy_radius_um),
        tangential_focus_mm=tangential,
        sagittal_focus_mm=sagittal,
        lateral_colour_um=float(np.ptp(chief_y_mm[-1]) * 1000.0),
        length_mm=float(state.image_z - min(lens.z for lens in lenses)),
        room_behind_mm=float(state.image_z - _last_glass_z(state)),
        transmission=transmissions,
        transmission_notes=notes,
        light_through=float(min(through)) if through else 0.0,
        smallest_air_mm=float(min(air)) if air else None,
        warnings=list(summary.warnings),
    )


def each_in_focus(state: OpticalState, light: Light) -> tuple[np.ndarray, np.ndarray]:
    """The Strehl ratios and the wavefront errors [wavelength, place in the field] of a design whose
    fields are those of ``set_light``, with the focus set for each wavelength by itself
    (``Light.own_focus``), for each place by itself (not ``Light.flat_field``), or for both.

    Raises
    ------
    ValueError
        If no light of a field gets through.
    """
    lights = list(state.fields)
    places = np.arange(len(lights)).reshape(-1, len(light.wavelengths_nm))  # as in ``set_light``
    if light.flat_field:
        groups = places.T if light.own_focus else places.reshape(1, -1)
    else:
        groups = places.reshape(-1, 1) if light.own_focus else places
    model = imaging_model(state, FieldGrid(lights, [], [], 0.0, 0), [], [], MANY_RAYS)
    found = model.strehl_in_groups(groups)
    strehl, waves = np.zeros(places.size), np.zeros(places.size)
    strehl[groups], waves[groups] = found[0], found[1]
    return strehl.reshape(places.shape).T, waves.reshape(places.shape).T


def bow_mm(state: OpticalState, light: Light) -> float | None:
    """How far the best foci of the places in the field lie from each other along the axis, at the
    middle wavelength; None if no light of one gets through. By the smallest RMS wavefront error,
    which has one place even where astigmatism gives the Strehl ratio two (``core.own_focus``)."""
    lights = list(state.fields)[light.reference :: len(light.wavelengths_nm)]
    try:
        model = imaging_model(state, FieldGrid(lights, [], [], 0.0, 0), [], [], MANY_RAYS)
        travel_mm = model.strehl_in_groups(np.arange(len(lights)).reshape(-1, 1))[2]
    except ValueError:
        return None
    return float(np.ptp(travel_mm)) if np.isfinite(travel_mm).all() else None


def judge_in_focus(measures: DesignMeasures, state: OpticalState, light: Light) -> None:
    """Make the Strehl ratio and the wavefront error of ``measure`` those with the focus set for each
    wavelength, each place in the field, or both by themselves, as ``light`` says; nothing where it
    asks for one focus for all."""
    measures.bow_mm = bow_mm(state, light)
    if light.flat_field and not light.own_focus:
        return
    try:
        strehl, waves = each_in_focus(state, light)
        for_all_colours = (
            each_in_focus(state, replace(light, own_focus=False))[0]
            if light.own_focus and not light.flat_field
            else None
        )
    except ValueError:  # no light of a field gets through: what was measured stands
        return
    if not light.flat_field:
        measures.strehl_on_flat_plane = measures.strehl
    if for_all_colours is not None:
        measures.strehl_in_one_focus = [float(each) for each in for_all_colours.min(axis=0)]
    elif light.own_focus:
        measures.strehl_in_one_focus = measures.strehl
    measures.strehl = [float(each) for each in strehl.min(axis=0)]
    measures.rms_wavefront_waves = [float(each) for each in waves.max(axis=0)]


def measure_as_asked(state: OpticalState, light: Light, catalog: LensCatalog) -> DesignMeasures:
    """``measure``, with the focus set for each wavelength by itself where one is used at a time
    (``Light.own_focus``), and for each place in the field where the focal plane may be curved
    (not ``Light.flat_field``)."""
    measures = measure(state, light, catalog)
    judge_in_focus(measures, state, light)
    return measures


class Stopped(Exception):
    """``as_built`` was told to stop, and has no result."""


def median_error(values: np.ndarray) -> float:
    """The standard error of the median of independent values, whatever their distribution: from
    the two values between which the true median lies 19 times in 20 (order statistics)."""
    reach_percent = 50.0 * LIKELY_ERRORS / math.sqrt(len(values))
    low, high = np.percentile(
        values, [max(50.0 - reach_percent, 0.0), min(50.0 + reach_percent, 100.0)]
    )
    return float(high - low) / (2.0 * LIKELY_ERRORS)


def _as_built_of(builds: Builds, wavelengths_nm: list[float]) -> AsBuilt:
    """What the builds so far say of a design."""
    worst = builds.strehl.min(axis=1)
    low, median, high = np.percentile(worst, (10, 50, 90))
    return AsBuilt(
        median_strehl=float(median),
        median_error=median_error(worst),
        low_strehl=float(low),
        high_strehl=float(high),
        share_good=float(np.mean(worst >= GOOD_STREHL)),
        design_strehl=builds.design_strehl,
        builds=len(worst),
        wavelengths_nm=wavelengths_nm,
        shimmed_gap=builds.adjusted_gap is not None,
        adjusted_gap=None if builds.adjusted_gap is None else builds.adjusted_gap + 1,
        by_place=_by_place(builds),
        each=[float(value) for value in worst],
        in_one_focus=[_in_one_focus(builds, use) for use in builds.in_use],
    )


def _in_one_focus(builds: Builds, use: Use) -> InOneFocus:
    """What the builds say of some wavelengths in one focus."""
    found = builds.in_use[use]
    share = np.round([math.hypot(*point) for point in builds.grid.points], 6)
    return InOneFocus(
        wavelengths_nm=list(use),
        design=[(float(at), float(found.design[share == at].min())) for at in np.unique(share)],
        by_place=[
            AsBuiltAt.of(at, found.strehl[:, share == at].min(axis=1)) for at in np.unique(share)
        ],
        each=[float(value) for value in found.strehl.min(axis=1)],
        focus_mm=found.focus_mm,
    )


def _by_place(builds: Builds) -> list[AsBuiltAt]:
    """The builds at each distance from the middle of the image, the worst way and wavelength."""
    share = np.round([math.hypot(*point) for point in builds.grid.points], 6)
    shares = np.tile(share, len(builds.grid.wavelengths_nm))
    return [
        AsBuiltAt.of(each, builds.strehl[:, shares == each].min(axis=1))
        for each in np.unique(share)
    ]


def as_built(
    state: OpticalState,
    wavelengths_nm: Sequence[float],
    builds: int = AS_BUILT_BUILDS,
    progress: Callable[[float, str], None] | None = None,
    stop: Callable[[], bool] | None = None,
    is_behind: Callable[[AsBuilt], bool] | None = None,
    setter: Setter | None = None,
    along_y: bool = False,
    uses: Sequence[Use] = (),
) -> AsBuilt:
    """The quality of a design as built: the builds of the tolerance analysis's Monte Carlo, with
    the design's default tolerances and mount, judged at ``wavelengths_nm``. They are traced with
    few rays (``quick_builds``), in a hundredth of the analysis's time.

    Parameters
    ----------
    state : OpticalState
        The design.
    wavelengths_nm : sequence of float
        Where each build is judged.
    builds : int
        How many builds.
    progress : callable, optional
        Called with the fraction done (0 to 1) and what is being done.
    stop : callable, optional
        Asked before every build; once it returns True, ``Stopped`` is raised.
    is_behind : callable, optional
        Asked of the numbers so far after every ``FEWEST_BUILDS`` builds; True ends it there, to
        save the time of a design that is clearly behind another.
    setter : Setter, optional
        As for ``quick_builds.simulated_builds``.
    along_y : bool
        As for ``tolerancing.field_grid``.
    uses : sequence of tuple of float
        As for ``quick_builds.simulated_builds``: with them each wavelength has a focus of its own.

    Raises
    ------
    ValueError
        If the design cannot be toleranced.
    Stopped
        See ``stop``.
    """
    wavelengths = [float(each) for each in wavelengths_nm]

    def tell(fraction: float, text: str) -> None:
        if stop is not None and stop():
            raise Stopped
        if progress is not None:
            progress(fraction, text)

    # Every build makes an Optiland optic, whose parts refer to each other. Python frees such
    # objects only now and then, and with their rays the analyses of one search, one after
    # another, came to 3 GB. So they are collected at the end of each batch. What exists already
    # (the catalogue: a million objects) is set aside meanwhile, or each collection takes a second.
    gc.freeze()
    try:
        for so_far in simulated_builds(
            state, wavelengths, builds, FEWEST_BUILDS, tell, setter, along_y, uses
        ):
            gc.collect()
            found = _as_built_of(so_far, wavelengths)
            if so_far.adjusted_gap is not None:  # parts are counted, not elements
                found.adjusted_gap = part_number(state, so_far.adjusted_gap)
            if is_behind is not None and is_behind(found):
                break
    finally:
        gc.unfreeze()
        gc.collect()
    return found

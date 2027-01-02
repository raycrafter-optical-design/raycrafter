"""The tolerance analysis of a design (#252): sensitivity, holder spec and Monte Carlo.

Each build is evaluated by ``tolerancing.evaluate_build`` (its criterion: the worst Strehl
ratio over a grid of fields, with the image plane refocused and any chosen gaps shimmed). The
errors come from the design's tolerance set, one ``ErrorTerm`` for each error a part can have
(``tolerance_terms``). A lens: decentre and tilt in x and in y, the gap behind it, focal
length, centre thickness and wedge in x and in y. A mirror (#613): decentre in x, in y and along
the axis, tilt, its turn about the axis, the gap behind it, and a curved one's focal length. The
source (the scanner, input beam or
object, #254) has its own: decentre and tilt in x and y and its distance to the first lens
(``tolerances.source_tolerances``), under ``perturbation.SOURCE_INDEX``; name a term's
element with ``ToleranceResult.name_of``, which knows it.

- **Sensitivity**: each error alone at + and - its tolerance; the worse of the two, as a
  change of the worst Strehl ratio from the design's, with the compensators and with refocus
  alone.
- **Holder spec** (inverse sensitivity): for each error, how large it may be, alone, before
  the worst Strehl ratio drops by ``ToleranceSet.strehl_drop`` (0.02) with the compensators.
  The loss of a small error grows as its square, so the search starts at the size that
  predicts from the loss at the tolerance and closes in on it by interpolating in log-log
  (``_limit``). On a round design an error in y does what the same error in x does, turned, so
  only x is searched (``is_round``).
- **Monte Carlo**: builds with every error drawn at once, independently and uniformly within
  its tolerance, from a seeded random generator, so the same seed gives the same builds. With
  shimmed gaps each build is also evaluated with refocus alone, for the same draws. Its gaps
  are then not adjusted, so they have their own errors too, drawn apart (``GAP_DRAWS_STREAM``).
- **Gap auto-pick**: with no gap chosen and ``auto_pick_gap`` on, each air gap that can be
  adjusted (none inside an assembly) is tried as a shim against the two focal-length errors that
  cost most with refocus alone; the one that keeps the worst of those builds best is used, if it
  gains at least ``AUTO_PICK_GAIN``.

``ToleranceResult.checked_parts`` says of every part on the bench what was tried on it, and what was
taken as perfect (``tolerance_coverage``, #614). Where builds lose much,
``ToleranceResult.adjustments`` says which parts to make adjustable and what builds then
reach (``tolerance_adjustments``, #642). Where the angles of mirrors cost ``WORTH_STREHL`` or more, the
same builds are simulated again as fine alignment leaves them (``ToleranceResult.fine_alignment``).

``run_tolerance_analysis`` runs them all and returns a ``ToleranceResult``, whose ``to_dict``
gives every number to scripts and agents. ``evaluate_errors`` is the "what if" of one build.

**The evaluation plane** (#245, #253). Where the design has a separate one, every build is
judged there, not at the image plane, and the plane refocused is that one (the detector or
whatever is at the image plane is not moved). Lenses behind the plane then change nothing
(their sensitivities are 0) unless a stop behind it sets the pupil. ``ToleranceResult`` says so
(``evaluation_z_mm``, ``notes``).

It has no Qt code.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core.assembly_errors import bodies_toleranced, body_name
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_z
from raycrafter.core.focal_bow import sample_scale
from raycrafter.core.gaps import air_gaps
from raycrafter.core.perturbation import SOURCE_INDEX, SOURCE_KEY, ElementErrors
from raycrafter.core.return_pass import layout
from raycrafter.core.state import (
    BeamField,
    OpticalState,
    is_beam_splitter_cube,
    is_fold_mirror,
)
from raycrafter.core.tolerance_adjustments import (
    TRACED_BUILDS,
    WORTH_STREHL,
    AdjustmentPlan,
    is_worth_asking,
    plan_adjustments,
)
from raycrafter.core.tolerance_coverage import CheckedPart, checked_parts
from raycrafter.core.tolerance_set import (
    SOURCE_KIND,
)
from raycrafter.core.tolerance_terms import ErrorTerm, build_name, error_terms, fine_terms_of
from raycrafter.core.tolerances import (
    compensator_gap_indices,
    source_name,
    tolerance_set_summary,
    with_tolerances,
)
from raycrafter.core.tolerancing import BuildResult, FieldGrid, evaluate_build, field_grid
from raycrafter.core.work_sharing import between_cores, in_order
from raycrafter.core.zmx_export_fields import is_round_about_axis

# How much better the worst of the focal-length builds must get for a gap to be shimmed.
AUTO_PICK_GAIN = 0.01
FOCAL_TERMS_FOR_PICK = 2
# The errors of the shimmed gaps in the builds with refocus alone come from a stream of random
# numbers of their own, so that every other draw is the same with and without them.
GAP_DRAWS_STREAM = 1
# The holder spec searches each error up to this many times its tolerance.
MOST_LIMIT_FACTOR = 16.0
LIMIT_PRECISION = 1.03  # it stops once the limit is known to within 3 %
MOST_LIMIT_STEPS = 8
HOLDER_SPEC_BUILDS = 10  # about how many builds one limit takes: its share of the progress bar
PERCENTILES = (10, 50, 90)
# While the Monte Carlo runs, the result so far is handed out every this many builds (a report
# that fills in as it goes, #252).
PARTIAL_EVERY_BUILDS = 100
EVALUATION_PLANE_NOTE = (
    "Every build is judged at the evaluation plane (z = {z_mm:.1f} mm), not at the image plane, "
    "and it is the evaluation plane that is refocused: lenses behind it change nothing"
)
RETURN_PASS_NOTE = (
    "The light is sent back through the same lenses: each has one set of errors, met on both "
    "passes. A tilt of the mirror that sends it back turns the light by twice as much"
)
OBJECT_TILT_NOTE = (
    "A tilt of the object is left out: it would bring points off the axis nearer to the lens or "
    "further from it, by their height times the tilt, and so defocus them"
)
STOP_FILLED_DECENTRE_NOTE = (
    "The fields fill the stop, which sets where each beam goes: a decentre of the source changes "
    "nothing"
)
CUBE_NOTE = (
    "Beam splitter cubes are taken as perfectly made and placed: only the "
    "gaps beside them have errors"
)
UNCONVERGED_NOTE = (
    "The refocus did not converge for {count} of the {total} builds judged (the plane is too "
    "far from a focus for the steps to settle on it): their numbers are not at their best focus"
)
# The x error whose limit a y error shares on a round design.
TWIN_OF = {
    "decentre_y_mm": "decentre_x_mm",
    "tilt_y_deg": "tilt_x_deg",
    "wedge_y_deg": "wedge_x_deg",
}
Progress = Callable[[float, str], None]


@dataclass
class SensitivityRow:
    """One error at ± its tolerance (the worse of the two for each number)."""

    term: ErrorTerm
    strehl_change: float  # of the worst Strehl ratio, with the compensators
    refocus_only_change: float  # ... with the image plane refocused alone
    focal_tilt_mrad: float
    focal_flatness_um: float
    axis_image_um: float  # how far the image of the axis moves
    axis_angle_deg: float
    scale_change_percent: float
    refocus_um: float  # focus travel: the image plane moved from where the build put it
    image_shift_um: float  # where the image plane ends up, from the design's
    gap_changes_mm: list[float] = field(default_factory=list)
    # Of the share of its light that the worst field gets past the rims, with the compensators
    light_change: float = 0.0

    def to_dict(self) -> dict:
        """The row in plain numbers."""
        return {
            **self.term.to_dict(),
            "strehl_change": self.strehl_change,
            "refocus_only_strehl_change": self.refocus_only_change,
            "focal_tilt_mrad": self.focal_tilt_mrad,
            "focal_flatness_um": self.focal_flatness_um,
            "axis_image_shift_um": self.axis_image_um,
            "axis_chief_ray_angle_deg": self.axis_angle_deg,
            "field_scale_change_percent": self.scale_change_percent,
            "refocus_um": self.refocus_um,
            "image_plane_shift_um": self.image_shift_um,
            "gap_changes_mm": list(self.gap_changes_mm),
            "light_change": self.light_change,
        }


@dataclass
class HolderLimit:
    """How large one error may be, alone, before the worst Strehl ratio drops by the allowed
    loss; None if it does not within MOST_LIMIT_FACTOR times the tolerance."""

    term: ErrorTerm
    limit: float | None
    from_twin: bool = False  # taken from the same error in x (``is_round``)

    @property
    def is_tight(self) -> bool:
        """True if the limit is below the tolerance: the tolerance is too loose."""
        return self.limit is not None and self.limit < self.term.tolerance

    def to_dict(self) -> dict:
        """The limit in plain numbers."""
        return {
            **self.term.to_dict(),
            "limit": self.limit,
            "no_limit_within": None if self.limit is not None else MOST_LIMIT_FACTOR,
            "tighter_than_tolerance": self.is_tight,
            "same_as_x": self.from_twin,
        }


@dataclass
class MonteCarloResult:
    """The simulated builds: one value of each quantity per build."""

    seed: int
    worst_strehl: np.ndarray
    refocus_only_worst_strehl: np.ndarray | None
    focal_tilt_mrad: np.ndarray
    focal_pv_um: np.ndarray
    focal_flatness_um: np.ndarray
    axis_image_um: np.ndarray
    axis_angle_deg: np.ndarray
    scale_change_percent: np.ndarray
    refocus_um: np.ndarray
    image_shift_um: np.ndarray
    gap_changes_mm: np.ndarray  # builds x compensator gaps
    vignetted: np.ndarray
    # How many builds the run asked for: more than ``builds`` in the results handed out while
    # it is still going (``run_tolerance_analysis``'s ``on_partial``).
    planned_builds: int = 0
    # Builds x compensator gaps: True where the gap ended at the end of its range.
    gaps_at_limit: np.ndarray | None = None
    # How many builds (with refocus alone too) did not converge to their focus (#281).
    unconverged_builds: int = 0
    # Builds x lights (``FieldGrid.lights``); 0 for a build that could not be judged.
    strehls: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    # Of each build, the share of its light that the worst field gets past the rims
    worst_through: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Of each build, how far the object was moved to focus it from where the build put it, less the
    # design's own (um), where every build is focused by it (``FieldGrid.sets_object``); empty where not.
    object_change_um: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Of each build, the worst Strehl ratio judged the other way (``BuildResult.other_way_strehl``)
    other_way_strehl: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def builds(self) -> int:
        """How many builds were simulated."""
        return int(self.worst_strehl.size)

    @property
    def is_complete(self) -> bool:
        """True once every build the run asked for has been simulated."""
        return self.builds >= self.planned_builds

    def percentiles(self, values: np.ndarray) -> list[float]:
        """The 10th, 50th and 90th percentiles of a quantity (NaN where there is none)."""
        values = values[np.isfinite(values)]
        if not values.size:
            return [float("nan")] * len(PERCENTILES)
        return [float(np.percentile(values, q)) for q in PERCENTILES]

    def share_at_least(self, strehl: float, refocus_only: bool = False) -> float:
        """The fraction of builds whose worst Strehl ratio is at least ``strehl``."""
        values = self.refocus_only_worst_strehl if refocus_only else self.worst_strehl
        return float(np.mean(values >= strehl)) if values is not None else float("nan")

    def to_dict(self) -> dict:
        """Percentiles, yields and every build's numbers, for scripts and agents."""
        quantities = {
            "worst_strehl": self.worst_strehl,
            "focal_tilt_mrad": self.focal_tilt_mrad,
            "focal_pv_um": self.focal_pv_um,
            "focal_flatness_um": self.focal_flatness_um,
            "axis_image_shift_um": self.axis_image_um,
            "axis_chief_ray_angle_deg": self.axis_angle_deg,
            "field_scale_change_percent": self.scale_change_percent,
            "refocus_um": self.refocus_um,
            "image_plane_shift_um": self.image_shift_um,
            "worst_light_through": self.worst_through,
            "worst_strehl_judged_the_other_way": self.other_way_strehl,
        }
        if self.object_change_um.size:
            quantities["object_change_um"] = self.object_change_um
        if self.refocus_only_worst_strehl is not None:
            quantities["refocus_only_worst_strehl"] = self.refocus_only_worst_strehl
        for number in range(self.gap_changes_mm.shape[1]):
            quantities[f"gap_change_mm_{number}"] = self.gap_changes_mm[:, number]
        unconverged = (
            {"refocus_not_converged_builds": self.unconverged_builds}
            if self.unconverged_builds
            else {}
        )
        return {
            "builds": self.builds,
            "planned_builds": self.planned_builds,
            "seed": self.seed,
            **unconverged,
            "percentiles": list(PERCENTILES),
            "summary": {
                name: {
                    "p10_p50_p90": self.percentiles(values),
                    "min": _finite_min(values),
                    "max": _finite_max(values),
                }
                for name, values in quantities.items()
            },
            "yield": {
                f"strehl_at_least_{threshold:g}": self.share_at_least(threshold)
                for threshold in (0.8, 0.9, 0.95)
            },
            "vignetted_share": float(np.mean(self.vignetted)),
            "per_build": {name: [_plain(v) for v in values] for name, values in quantities.items()},
        }


@dataclass
class ToleranceResult:
    """Everything a tolerance analysis found (see the module docstring)."""

    element_names: list[str]
    grid: FieldGrid
    tolerance_set: dict  # ``tolerances.tolerance_set_summary``, as used
    compensator_gaps: list[int]
    gap_lengths_mm: list[float]  # the design length of each compensator gap
    gap_was_picked: bool
    gap_pick_scores: dict[int, float]
    nominal: BuildResult  # refocus alone
    nominal_compensated: BuildResult
    sensitivity: list[SensitivityRow]
    holder_limits: list[HolderLimit]
    monte_carlo: MonteCarloResult | None
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    source_name: str = "Input beam"  # ``tolerances.source_name``
    # z of the design's evaluation plane (mm) while it is separate: the plane every build is
    # judged at and refocused (not the image plane); None while builds are judged at the image.
    evaluation_z_mm: float | None = None
    # Every part on the bench with what was tried on it, and what was taken as perfect (#614)
    checked_parts: list[CheckedPart] = field(default_factory=list)
    # Of the assemblies moved as one body, by the key of their errors (``assembly_errors``)
    body_names: dict[int, str] = field(default_factory=dict)
    # What to make adjustable (#642); None if it was not worked out (``plan_adjustments``), as while
    # the builds still run
    adjustments: AdjustmentPlan | None = None
    # The builds of ``monte_carlo`` again, their mirrors' angles as fine alignment leaves them (#642);
    # None where that would change little, and until the first of them are done
    fine_alignment: MonteCarloResult | None = None
    is_complete: bool = True  # False: builds are still being simulated
    # What 1 mm of focus at the image comes to in the sample (um, ``focal_bow.sample_scale``); NaN
    # where no mirror scans
    sample_um_per_mm: float = float("nan")

    @property
    def unchecked_optics(self) -> list[CheckedPart]:
        """The lenses and mirrors that were taken as perfect: the result says nothing of them."""
        return [part for part in self.checked_parts if part.is_unchecked_optic]

    def name_of(self, element_index: int) -> str:
        """The name of a lens, or of the source for ``perturbation.SOURCE_INDEX`` (never look
        the index up in ``element_names`` directly: -1 would give the last element's)."""
        if element_index == SOURCE_INDEX:
            return self.source_name
        if element_index in self.body_names:
            return self.body_names[element_index]
        return self.element_names[element_index]

    def ranked(self) -> list[SensitivityRow]:
        """The sensitivity rows, the costliest error (with the compensators) first."""
        return sorted(self.sensitivity, key=lambda row: row.strehl_change)

    def gap_name(self, gap_index: int) -> str:
        """A gap named by the elements either side, e.g. "ACT508-400-C → AC300-100-B"."""
        return f"{self.element_names[gap_index]} → {self.element_names[gap_index + 1]}"

    def to_dict(self) -> dict:
        """Every result in plain numbers (JSON-ready), for scripts and agents."""
        evaluation = (
            {} if self.evaluation_z_mm is None else {"evaluation_z_mm": self.evaluation_z_mm}
        )
        return {
            "elements": list(self.element_names),
            "source": self.source_name,
            **evaluation,
            "field_grid": {
                "points": [list(point) for point in self.grid.points],
                "max_angle_deg": self.grid.max_angle_deg,
                "wavelengths_nm": list(self.grid.wavelengths_nm),
                "from_field": self.grid.field_index,
            },
            "tolerance_set": self.tolerance_set,
            "checked_parts": [part.to_dict() for part in self.checked_parts],
            "compensator_gaps": [
                {"element": index, "name": self.gap_name(index), "design_length_mm": length_mm}
                for index, length_mm in zip(self.compensator_gaps, self.gap_lengths_mm, strict=True)
            ],
            "gap_was_picked": self.gap_was_picked,
            "gap_pick_scores": {str(index): score for index, score in self.gap_pick_scores.items()},
            "nominal": self.nominal.to_dict(self.grid),
            "nominal_with_compensators": self.nominal_compensated.to_dict(self.grid),
            "sensitivity": [row.to_dict() for row in self.ranked()],
            "holder_spec": [limit.to_dict() for limit in self.holder_limits],
            "monte_carlo": None if self.monte_carlo is None else self.monte_carlo.to_dict(),
            "fine_alignment": (
                None if self.fine_alignment is None else self.fine_alignment.to_dict()
            ),
            "adjustments": None if self.adjustments is None else self.adjustments.to_dict(),
            "seconds": self.seconds,
            "notes": list(self.notes),
        }


def is_round(state: OpticalState, grid: FieldGrid) -> bool:
    """True if the design is the same turned about its axis, so that an error in y does what
    the same error in x does: nothing on the bench tells x from y (``is_round_about_axis``:
    a tilted plate, an off-axis parabola or a rectangular aperture does), no fold mirror, and a
    field grid made from a beam centred on the axis (or object points)."""
    if not grid.is_symmetric:
        return False
    if not is_round_about_axis(state) or any(map(is_fold_mirror, state.elements)):
        return False
    light = grid.lights[0]
    if isinstance(light, BeamField):
        return light.offset_mm == 0.0 and light.offset_x_mm == 0.0 and light.pivot_z_mm is None
    return True


def evaluate_errors(
    state: OpticalState,
    errors: Mapping[int, ElementErrors],
    compensator_gaps: list[int] | None = None,
) -> dict:
    """What if: one build with the given errors, against the design (both with the same
    compensators), in plain numbers.

    Parameters
    ----------
    state : OpticalState
        The design.
    errors : mapping of int to ElementErrors
        The build's errors, by element index; the source's under ``SOURCE_INDEX``.
    compensator_gaps : list of int, optional
        Gaps to shim (element indices); by default those of the tolerance set ([] for refocus
        alone).

    Raises
    ------
    ValueError
        If the design cannot be toleranced, an error is impossible (e.g. no glass left), or a
        compensator is the gap behind the last element.
    """
    for index in errors:
        if index != SOURCE_INDEX and not 0 <= index < len(state.elements):
            raise ValueError(f"There is no element {index}")
    if compensator_gaps is None:
        gaps = compensator_gap_indices(state)
    else:  # checked as the set's own are; one of a way back is the first pass's (#588)
        chosen = with_tolerances(state, {"compensator_gaps": list(compensator_gaps)})
        gaps = compensator_gap_indices(chosen)
    grid = field_grid(state, state.tolerances.wavelengths_nm)
    design = evaluate_build(state, grid, {}, gaps)
    build = evaluate_build(state, grid, errors, gaps, with_other_way=True)
    notes = _source_notes(state, errors.get(SOURCE_INDEX, ElementErrors()))
    return {
        "errors": {
            SOURCE_KEY if index == SOURCE_INDEX else str(index): each.to_dict()
            for index, each in errors.items()
        },
        "compensator_gaps": gaps,
        "design": design.to_dict(grid),
        "build": build.to_dict(grid),
        "worst_strehl_change": build.worst_strehl - design.worst_strehl,
        "refocus_um": _travel_um(build, design),
        "object_change_um": (build.object_change_mm - design.object_change_mm) * 1e3,
        "image_plane_shift_um": (build.image_z_mm - design.image_z_mm) * 1e3,
        "axis_image_shift_um": _distance_um(build, design),
        "field_scale_change_percent": _scale_change_percent(build, design),
    } | ({"notes": notes} if notes else {})


def _source_notes(state: OpticalState, given: ElementErrors) -> list[str]:
    """What to say of errors ``given`` for the source that change nothing in this design."""
    if state.has_finite_object:
        tilted = given.tilt_x_deg != 0.0 or given.tilt_y_deg != 0.0
        return [OBJECT_TILT_NOTE] if tilted else []
    decentred = given.decentre_x_mm != 0.0 or given.decentre_y_mm != 0.0
    return [STOP_FILLED_DECENTRE_NOTE] if state.fields_fill_stop and decentred else []


@between_cores()
def run_tolerance_analysis(
    state: OpticalState,
    progress: Progress | None = None,
    monte_carlo: bool = True,
    on_partial: Callable[[ToleranceResult], None] | None = None,
    partial_every: int = PARTIAL_EVERY_BUILDS,
    builds_only: bool = False,
) -> ToleranceResult:
    """The whole tolerance analysis of a design, as its tolerance set asks (module docstring).

    Parameters
    ----------
    state : OpticalState
        The design; it is not changed.
    progress : callable, optional
        Called now and then with the fraction done (0 to 1) and what is being done.
    monte_carlo : bool
        False to leave the Monte Carlo out (``ToleranceResult.monte_carlo`` is then None).
    on_partial : callable, optional
        While the Monte Carlo runs, called every ``partial_every`` builds with the result so
        far (its ``monte_carlo.is_complete`` False), so that a report can be shown and
        updated before the end. Not called with the final result, which is returned.
    partial_every : int
        How many builds between the results handed to ``on_partial``.
    builds_only : bool
        True for the Monte Carlo alone, the same builds in some 15 % of the time, for a search that
        ranks many designs by them (``searched_design``, #593): no sensitivity, no holder spec
        and no builds with refocus alone (``ToleranceResult.sensitivity`` and ``holder_limits``
        are empty, ``MonteCarloResult.refocus_only_worst_strehl`` is None).

    Raises
    ------
    ValueError
        If the design cannot be toleranced (``tolerancing.field_grid`` says why).
    """
    started = time.monotonic()
    report = progress or (lambda fraction, text: None)
    settings = state.tolerances
    grid = field_grid(state, settings.wavelengths_nm)
    scale = sample_scale(evaluated_state(state))
    chosen_gaps = compensator_gap_indices(state)
    report(0.0, "The design as built")
    nominal = evaluate_build(state, grid, {})
    terms = error_terms(state, chosen_gaps)
    builds = settings.monte_carlo_builds if monte_carlo else 0
    # The errors looked at one at a time: all, or only those a gap to shim is picked by
    alone = terms
    if builds_only:
        picks = settings.auto_pick_gap and not chosen_gaps
        alone = [t for t in terms if picks and t.error == "focal_length_percent"]
    # Rough shares of the time: each error twice alone, twice again shimmed, the holder spec
    # about ten builds each, and the Monte Carlo.
    work = _Work(
        report,
        2 * len(alone) * (2 if not builds_only and (chosen_gaps or settings.auto_pick_gap) else 1)
        + (0 if builds_only else HOLDER_SPEC_BUILDS * len(terms))
        + 2 * builds
        + (0 if builds_only or not builds else 4 * min(TRACED_BUILDS, builds))
        + (0 if builds_only or not fine_terms_of(terms) else 2 * builds)
        + 1,
    )

    refocus_only = _both_signs(state, grid, alone, [], work)
    gaps, picked = chosen_gaps, False
    scores: dict[int, float] = {}
    if not gaps and settings.auto_pick_gap:
        work.say("Choosing a gap to shim")
        gaps, scores = _pick_gap(state, grid, alone, refocus_only, nominal)
        picked = bool(gaps)
        if gaps:  # the shimmed gap has no error of its own

            def is_shimmed(term: ErrorTerm) -> bool:
                return term.error == "gap_mm" and term.element_index in gaps

            pairs = zip(alone, refocus_only, strict=True)
            refocus_only = [pair for term, pair in pairs if not is_shimmed(term)]
            terms = [term for term in terms if not is_shimmed(term)]
    nominal_compensated = evaluate_build(state, grid, {}, gaps) if gaps else nominal
    compensated = refocus_only
    if gaps:
        compensated = [] if builds_only else _both_signs(state, grid, terms, gaps, work)
    sensitivity, limits = [], []
    if not builds_only:
        sensitivity = [
            _sensitivity_row(term, pair, pair_ro, nominal, nominal_compensated)
            for term, pair, pair_ro in zip(terms, compensated, refocus_only, strict=True)
        ]
        limits = _holder_spec(state, grid, terms, sensitivity, gaps, nominal_compensated, work)
    notes = []
    if not is_round(state, grid):
        notes.append("The design is not round, so errors in x and y were searched separately")
    if state.return_passes:
        notes.append(RETURN_PASS_NOTE)
    if any(map(is_beam_splitter_cube, state.elements)):
        notes.append(CUBE_NOTE)
    if state.has_finite_object and SOURCE_KIND in settings.included_tolerances:
        notes.append(OBJECT_TILT_NOTE)
    evaluation_z_mm = evaluation_z(state)
    if evaluation_z_mm is not None:
        notes.append(EVALUATION_PLANE_NOTE.format(z_mm=evaluation_z_mm))

    # Without a shimmed gap the compensated builds are the refocus-only ones: count them once.
    judged = [
        r
        for r in (
            nominal,
            *((nominal_compensated,) if gaps else ()),
            *(r for pair in (*(compensated if gaps else ()), *refocus_only) for r in pair),
        )
        if r is not None
    ]

    def result_with(
        mc: MonteCarloResult | None, fine: MonteCarloResult | None = None, is_complete: bool = True
    ) -> ToleranceResult:
        count = sum(not r.refocus_converged for r in judged)
        total = len(judged)
        if mc is not None:
            count += mc.unconverged_builds
            total += mc.builds * (1 if mc.refocus_only_worst_strehl is None else 2)
        if fine is not None:
            count += fine.unconverged_builds
            total += fine.builds
        return ToleranceResult(
            element_names=[build_name(state, index) for index in range(len(state.elements))],
            grid=grid,
            tolerance_set=tolerance_set_summary(state),
            compensator_gaps=gaps,
            gap_lengths_mm=[air_gaps(state)[index].width_mm for index in gaps],
            gap_was_picked=picked,
            gap_pick_scores=scores,
            nominal=nominal,
            nominal_compensated=nominal_compensated,
            sensitivity=sensitivity,
            holder_limits=limits,
            monte_carlo=mc,
            seconds=time.monotonic() - started,
            notes=[*notes, UNCONVERGED_NOTE.format(count=count, total=total)] if count else notes,
            source_name=source_name(state),
            evaluation_z_mm=evaluation_z_mm,
            checked_parts=checked_parts(state, terms, gaps),
            body_names={index: body_name(state, index) for index in bodies_toleranced(state)},
            fine_alignment=fine,
            is_complete=is_complete,
            sample_um_per_mm=float("nan") if scale is None else scale.um_per_mm,
        )

    def on_batch(so_far: MonteCarloResult) -> None:
        if on_partial is not None:
            on_partial(result_with(so_far, is_complete=False))

    mc = (
        _monte_carlo(
            state,
            grid,
            terms,
            gaps,
            nominal_compensated,
            builds,
            work,
            on_batch,
            partial_every,
            with_refocus_only=bool(gaps) and not builds_only,
            gap_terms=[
                term
                for term in error_terms(state, [])
                if term.error == "gap_mm" and term.element_index in gaps
            ],
        )
        if builds
        else None
    )
    fine = None
    fine_terms = fine_terms_of(terms)
    if mc is not None and not builds_only and fine_terms:
        loss = -sum(row.strehl_change for row in sensitivity if row.term.fine_tolerance is not None)
        if loss < WORTH_STREHL:
            work.total -= 2 * builds
        else:
            if on_partial is not None:
                on_partial(result_with(mc, is_complete=False))
            fine = _monte_carlo(
                state,
                grid,
                fine_terms,
                gaps,
                nominal_compensated,
                builds,
                work,
                lambda so_far: on_partial and on_partial(result_with(mc, so_far, False)),
                partial_every,
            )
    result = result_with(mc, fine)
    if mc is not None and not builds_only:
        low_strehl = mc.percentiles(mc.worst_strehl)[0]
        if is_worth_asking(nominal_compensated.worst_strehl, low_strehl):

            def adjusting(text: str) -> None:
                work.text = text
                work.count()

            result.adjustments = plan_adjustments(state, grid, adjusting)
            result.seconds = time.monotonic() - started
    work.done = work.total  # whatever was not needed
    work.say("Done")
    return result


class _Work:
    """Counts builds and reports the fraction done."""

    def __init__(self, report: Progress, total: int) -> None:
        self.report, self.total, self.done, self.text = report, max(total, 1), 0, ""

    def say(self, text: str) -> None:
        self.text = text
        self.report(min(1.0, self.done / self.total), text)

    def count(self, builds: int = 1) -> None:
        self.done = min(self.done + builds, self.total)
        self.report(min(1.0, self.done / self.total), self.text)


def _evaluate(state, grid, errors, gaps, with_other_way=False) -> BuildResult | None:
    """A build, or None if its errors are impossible (e.g. a lens with no glass left)."""
    try:
        return evaluate_build(state, grid, errors, gaps, with_other_way)
    except ValueError:
        return None


@dataclass(frozen=True)
class _Evaluating:
    """What builds worked on together have in common (``work_sharing.in_order``)."""

    state: OpticalState
    grid: FieldGrid


def _evaluated(shared: _Evaluating, build: tuple) -> BuildResult | None:
    """``_evaluate`` of a build: its errors, the gaps to shim, and perhaps ``with_other_way``."""
    return _evaluate(shared.state, shared.grid, *build)


def _both_signs(
    state, grid, terms, gaps, work
) -> list[tuple[BuildResult | None, BuildResult | None]]:
    """For each term, the builds with that one error at + and - its tolerance."""
    if not terms:
        return []
    work.say("Sensitivity: one error at a time")
    builds = [(term.errors(sign * term.tolerance), gaps) for term in terms for sign in (1, -1)]
    found = []
    for result in in_order(_evaluated, _Evaluating(state, grid), builds):
        found.append(result)
        work.count()
    return list(zip(found[::2], found[1::2], strict=True))


def _worst(result: BuildResult | None) -> float:
    return 0.0 if result is None else result.worst_strehl


def _through(result: BuildResult | None) -> float:
    return 0.0 if result is None else result.worst_through


def _sensitivity_row(term, pair, pair_refocus_only, nominal, nominal_compensated) -> SensitivityRow:
    """One row of the sensitivity table (the worse of + and - for each number)."""
    lit = [result for result in pair if result is not None]

    def largest(values) -> float:
        values = [value for value in values if math.isfinite(value)]
        return max(values, key=abs) if values else float("nan")

    return SensitivityRow(
        term=term,
        strehl_change=min(_worst(r) for r in pair) - nominal_compensated.worst_strehl,
        refocus_only_change=min(_worst(r) for r in pair_refocus_only) - nominal.worst_strehl,
        focal_tilt_mrad=largest(r.focal_tilt_mrad for r in lit),
        focal_flatness_um=largest(r.focal_flatness_um for r in lit),
        axis_image_um=largest(_distance_um(r, nominal_compensated) for r in lit),
        axis_angle_deg=largest(r.axis_angle_deg for r in lit),
        scale_change_percent=largest(_scale_change_percent(r, nominal_compensated) for r in lit),
        refocus_um=largest(_travel_um(r, nominal_compensated) for r in lit),
        image_shift_um=largest((r.image_z_mm - nominal_compensated.image_z_mm) * 1e3 for r in lit),
        light_change=min(_through(r) for r in pair) - nominal_compensated.worst_through,
        gap_changes_mm=[largest(changes) for changes in zip(*(r.gap_changes_mm for r in lit))],
    )


def _travel_um(build: BuildResult, design: BuildResult) -> float:
    """The focus travel of a build (um): how far its image plane was refocused from where the
    build put it, less the design's own refocus (``BuildResult.refocus_mm``)."""
    return (build.refocus_mm - design.refocus_mm) * 1e3


def _distance_um(build: BuildResult, design: BuildResult) -> float:
    """How far the image of the axis has moved (um)."""
    return float(np.hypot(*np.subtract(build.axis_image_um, design.axis_image_um)))


def _scale_change_percent(build: BuildResult, design: BuildResult) -> float:
    """The change of the image's half height at full field, in percent."""
    if not design.half_field_mm:
        return float("nan")
    return (build.half_field_mm / design.half_field_mm - 1.0) * 100.0


def _pick_gap(state, grid, terms, refocus_only, nominal) -> tuple[list[int], dict[int, float]]:
    """The gap that best takes up the costliest focal-length errors (module docstring), and
    each gap's score: the worst Strehl ratio of those builds with it shimmed."""
    focal = [
        (min(_worst(r) for r in pair), term)
        for term, pair in zip(terms, refocus_only, strict=True)
        if term.error == "focal_length_percent"
    ]
    if not focal or len(state.elements) < 2:
        return [], {}
    costliest = [
        term for _strehl, term in sorted(focal, key=lambda item: item[0])[:FOCAL_TERMS_FOR_PICK]
    ]
    before = min(strehl for strehl, _term in focal)
    could_be = []
    places = layout(state)
    for gap_index, gap in enumerate(air_gaps(state)[:-1]):
        if gap.in_assembly:
            continue  # a gap inside an assembly (or a cage cube) is fixed: it cannot be shimmed
        if places is not None and places.first_pass_gap(gap_index) != gap_index:
            continue  # a gap the light has passed before
        could_be.append(gap_index)
    if not could_be:
        return [], {}
    of_each = [term.errors(sign * term.tolerance) for term in costliest for sign in (1, -1)]
    builds = [(errors, [gap_index]) for gap_index in could_be for errors in of_each]
    worst = [_worst(each) for each in in_order(_evaluated, _Evaluating(state, grid), builds)]
    scores = {
        gap_index: min(worst[number * len(of_each) : (number + 1) * len(of_each)])
        for number, gap_index in enumerate(could_be)
    }
    best = max(scores, key=lambda gap_index: scores[gap_index])
    if scores[best] - min(before, nominal.worst_strehl) < AUTO_PICK_GAIN:
        return [], scores
    return [best], scores


def _holder_spec(state, grid, terms, sensitivity, gaps, nominal, work) -> list[HolderLimit]:
    """The holder spec: each error's limit (module docstring)."""
    work.say("Holder spec: how large each error may be")
    drop = state.tolerances.strehl_drop
    round_design = is_round(state, grid)
    found: dict[tuple[int, str], float | None] = {}
    limits = []
    known = {(term.element_index, term.error) for term in terms}

    def twin_of(term: ErrorTerm) -> tuple[int, str] | None:
        """The same error in the other direction, if it was looked at and a round design needs no more."""
        twin = (term.element_index, TWIN_OF.get(term.error, ""))
        return twin if round_design and twin in known else None

    wanted = [
        (term, -row.strehl_change)
        for term, row in zip(terms, sensitivity, strict=True)
        if twin_of(term) is None
    ]
    shared = (_Evaluating(state, grid), gaps, nominal.worst_strehl, drop)
    worked_out = in_order(_limit, shared, wanted)
    for term in terms:
        twin = twin_of(term)  # comes before this one
        if twin is None:
            found[(term.element_index, term.error)] = next(worked_out)
        limits.append(
            HolderLimit(
                term, found[twin or (term.element_index, term.error)], from_twin=twin is not None
            )
        )
        # Each error has its share of the bar, however many builds its limit takes
        work.count(HOLDER_SPEC_BUILDS)
    return limits


def _limit(
    shared: tuple[_Evaluating, list[int], float, float], error: tuple[ErrorTerm, float]
) -> float | None:
    """The size of one error at which the worst Strehl ratio (the worse of + and -) has
    dropped by ``drop``; None if not within MOST_LIMIT_FACTOR times the tolerance. ``shared``: the
    design, the shimmed gaps, its Strehl ratio and ``drop``; ``error``: the term, and what it
    loses at its tolerance."""
    design, gaps, nominal_strehl, drop = shared
    term, loss_at_tolerance = error
    tolerance = term.tolerance
    most = tolerance * MOST_LIMIT_FACTOR
    known = {tolerance: loss_at_tolerance}  # size -> loss of the worst Strehl ratio

    def measure(size: float) -> None:
        builds = [_evaluated(design, (term.errors(sign * size), gaps)) for sign in (1, -1)]
        known[size] = nominal_strehl - min(_worst(result) for result in builds)

    def bracket() -> tuple[float, float | None]:
        """The largest size known to lose less than ``drop`` below the smallest known to
        lose more (None if none does yet)."""
        above = [size for size, value in known.items() if value >= drop]
        high = min(above) if above else None
        low = max(
            (
                size
                for size, value in known.items()
                if value < drop and (high is None or size < high)
            ),
            default=0.0,
        )
        return low, high

    # The loss grows as the square of a small error: start where that puts the limit.
    guess = most if loss_at_tolerance <= 1e-6 else tolerance * math.sqrt(drop / loss_at_tolerance)
    guess = min(max(guess, tolerance / MOST_LIMIT_FACTOR), most)
    if guess != tolerance:
        measure(guess)
    for _step in range(MOST_LIMIT_STEPS):
        low, high = bracket()
        if high is None:
            if low >= most:
                return None
            measure(min(2.0 * low, most))
            continue
        if low > 0.0 and high / low < LIMIT_PRECISION:
            break
        measure(_between(low, known.get(low, 0.0), high, known[high], drop))
    low, high = bracket()
    if high is None:
        return None
    return math.sqrt(low * high) if low > 0.0 else high


def _between(low: float, low_loss: float, high: float, high_loss: float, drop: float) -> float:
    """Where the loss reaches ``drop`` between two sizes, taking it as a power of the size
    (a straight line in log-log); half way (geometrically) where that cannot be used."""
    if low <= 0.0 or low_loss <= 0.0 or high_loss <= low_loss:
        return math.sqrt(max(low, high / 4.0) * high)
    power = math.log(high_loss / low_loss) / math.log(high / low)
    size = low * (drop / low_loss) ** (1.0 / power)
    # Keep clear of the ends, so each step closes in.
    return min(max(size, low * (high / low) ** 0.1), low * (high / low) ** 0.9)


def _monte_carlo(
    state,
    grid,
    terms,
    gaps,
    nominal,
    builds,
    work,
    on_batch=None,
    every=PARTIAL_EVERY_BUILDS,
    with_refocus_only=False,
    gap_terms=(),
) -> MonteCarloResult:
    """The simulated builds (module docstring); ``on_batch`` is given those so far every
    ``every`` builds, before the last. ``with_refocus_only``: each also without the shims, those
    gaps then having their own errors, ``gap_terms``."""
    generator = np.random.default_rng(state.tolerances.seed)
    gap_generator = np.random.default_rng([state.tolerances.seed, GAP_DRAWS_STREAM])
    results: list[BuildResult | None] = []
    refocus_only: list[BuildResult | None] = []
    drawn: list[tuple] = []
    for _ in range(builds):
        errors = _drawn_errors(generator, terms)
        drawn.append((errors, gaps, on_batch is not None))
        if with_refocus_only:
            errors = dict(errors)
            for index, own in _drawn_errors(gap_generator, gap_terms).items():
                errors[index] = errors.get(index, ElementErrors()).plus(own)
            drawn.append((errors, []))
    found = in_order(_evaluated, _Evaluating(state, grid), drawn)
    for number in range(builds):
        work.say(f"Monte Carlo: build {number + 1} of {builds}")
        results.append(next(found))
        if with_refocus_only:
            refocus_only.append(next(found))
        work.count(2)
        done = number + 1
        if on_batch is not None and done < builds and done % every == 0:
            on_batch(_monte_carlo_result(state, grid, gaps, nominal, results, refocus_only, builds))
    return _monte_carlo_result(state, grid, gaps, nominal, results, refocus_only, builds)


def _drawn_errors(generator, terms) -> dict[int, ElementErrors]:
    """One build's errors, by element: each term's drawn uniformly within its tolerance."""
    errors: dict[int, dict[str, float]] = {}
    for term, draw in zip(terms, generator.uniform(-1.0, 1.0, len(terms)), strict=True):
        errors.setdefault(term.element_index, {})[term.error] = draw * term.tolerance
    return {index: ElementErrors(**values) for index, values in errors.items()}


def _monte_carlo_result(
    state, grid, gaps, nominal, results, refocus_only, planned
) -> MonteCarloResult:
    """The Monte Carlo's numbers from the builds simulated so far."""
    builds = len(results)

    def each(read) -> np.ndarray:
        return np.array([float("nan") if r is None else read(r) for r in results])

    gap_changes = np.array(
        [[np.nan] * len(gaps) if r is None else r.gap_changes_mm for r in results]
    ).reshape(builds, len(gaps))
    return MonteCarloResult(
        seed=state.tolerances.seed,
        worst_strehl=np.array([_worst(r) for r in results]),
        refocus_only_worst_strehl=(
            np.array([_worst(r) for r in refocus_only]) if refocus_only else None
        ),
        focal_tilt_mrad=each(lambda r: r.focal_tilt_mrad),
        focal_pv_um=each(lambda r: r.focal_pv_um),
        focal_flatness_um=each(lambda r: r.focal_flatness_um),
        axis_image_um=each(lambda r: _distance_um(r, nominal)),
        axis_angle_deg=each(lambda r: r.axis_angle_deg),
        scale_change_percent=each(lambda r: _scale_change_percent(r, nominal)),
        refocus_um=each(lambda r: _travel_um(r, nominal)),
        image_shift_um=each(lambda r: (r.image_z_mm - nominal.image_z_mm) * 1e3),
        gap_changes_mm=gap_changes,
        gaps_at_limit=np.array(
            [[False] * len(gaps) if r is None else r.gaps_at_limit for r in results], dtype=bool
        ).reshape(builds, len(gaps)),
        vignetted=np.array([True if r is None else r.vignetted for r in results]),
        worst_through=np.array([_through(r) for r in results]),
        other_way_strehl=np.array([0.0 if r is None else r.other_way_strehl for r in results]),
        object_change_um=(
            each(lambda r: (r.object_change_mm - nominal.object_change_mm) * 1e3)
            if grid.sets_object
            else np.empty(0)
        ),
        planned_builds=planned,
        unconverged_builds=sum(
            1 for r in [*results, *refocus_only] if r is not None and not r.refocus_converged
        ),
        strehls=np.array(
            [np.zeros_like(nominal.strehl) if r is None else r.strehl for r in results]
        ),
    )


def _finite_min(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite.min()) if finite.size else None


def _finite_max(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else None


def _plain(value: float) -> float | None:
    """A number for JSON: None for NaN."""
    return float(value) if math.isfinite(value) else None

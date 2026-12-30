"""The tolerance report of a design with no image to judge (#611): one that collects light, or a beam
expander (``core.bench_tolerances``). It is the page that compares the designs of a search
(``comparison``), for the one design on the bench."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

from raycrafter.core.bench_tolerances import left_out, scene_of_bench, with_axis_light
from raycrafter.core.build_limits import FROM_BEAM, BuildLimits
from raycrafter.core.collection_build_errors import BuildErrors
from raycrafter.core.expander_measures import adjusted_gap, expander_as_built
from raycrafter.core.image_scene import ImageScene
from raycrafter.core.own_design_phantom import path_judged
from raycrafter.core.search_forms import EXPANDER
from raycrafter.core.state import OpticalState
from raycrafter.report.comparison import ComparedDesign, build_comparison_html
from raycrafter.report.comparison_metrics import SearchFigures

Progress = Callable[[float, str], None]
UNNAMED = "Your design"
FEWEST_BUILDS = 10  # what nine builds in ten reach needs as many


def light_report(
    state: OpticalState, title: str, errors: BuildErrors, moves: str, progress: Progress
) -> tuple[str, dict]:
    """The page of a design that collects light, and its figures in plain numbers.

    Raises
    ------
    ValueError
        If its light cannot be followed, with the reason in words for the user.
    """
    scene = scene_of_bench(state, errors, moves)
    progress(0.05, "Simulating builds")
    design = path_judged(state, scene)
    assert design.state is not None and design.builds is not None
    progress(0.5, "Trying each error by itself")
    notes = [*design.notes, *left_out(state)]
    page = build_comparison_html(
        [ComparedDesign(title or UNNAMED, "", design.state)], "", scene, notes
    )
    builds = design.builds
    return page, {
        "judged_by": "light on the detector",
        "errors": asdict(errors),
        "detector_moves": moves,
        "perfect_alignment": builds.designed,
        "nine_builds_in_ten_reach": {
            way: builds.reaches(way) for way in ("none", "z", "xy", "xyz")
        },
        "notes": notes,
    }


def parallel_report(state: OpticalState, title: str, progress: Progress) -> tuple[str, dict]:
    """The page of a beam expander, and its figures in plain numbers; its limits and how many builds are
    those of its tolerance set.

    Raises
    ------
    ValueError
        If it cannot be judged, with the reason in words for the user.
    """
    tolerances = state.tolerances
    if tolerances.monte_carlo_builds < FEWEST_BUILDS:
        raise ValueError(
            f"A beam expander is judged by its simulated builds: ask for {FEWEST_BUILDS} or more"
        )
    judged = with_axis_light(state)
    spacing = adjusted_gap(judged, judged.fields)
    built, travel_mm = expander_as_built(
        judged,
        judged.fields,
        spacing,
        True,
        tolerances.monte_carlo_builds,
        lambda share, text: progress(0.7 * share, f"Simulating builds: {text}"),
    )
    progress(0.7, "Trying each error by itself")
    limits = BuildLimits(
        lens_mm=tolerances.decentre_mm,
        lens_along_mm=tolerances.gap_mm,
        tilt_arcmin=60.0 * tolerances.tilt_deg,
        source_mm=tolerances.source_decentre_mm,
        source_along_mm=tolerances.source_gap_mm,
        source_name=FROM_BEAM,
        source_tilt_arcmin=60.0 * tolerances.source_tilt_deg,
    )
    figures = SearchFigures(
        practice=built.median_strehl,
        low=built.low_strehl,
        high=built.high_strehl,
        colour_count=len(built.wavelengths_nm),
        builds=tuple(built.each),
        wavelengths_nm=tuple(built.wavelengths_nm),
        facts=(
            (
                "Spacing to be adjustable by",
                f"\u00b1 {travel_mm:.2f} mm",
                "in nine builds of ten, to set the light parallel",
            ),
        ),
    )
    scene = ImageScene(
        EXPANDER,
        "Parallel light on the axis. The design includes a compensator at the gap between "
        f"{judged.elements[spacing.gap].name} and {judged.elements[spacing.gap + 1].name}: it will need "
        "adjusting after assembly until the light leaves parallel",
        limits.words,
        FROM_BEAM,
    )
    page = build_comparison_html(
        [ComparedDesign(title or UNNAMED, "", state, figures, judged)], "", scene, []
    )
    return page, {
        "judged_by": "how parallel the light leaves, on the axis",
        "design_strehl": built.design_strehl,
        "median_strehl": built.median_strehl,
        "nine_builds_in_ten_reach": built.low_strehl,
        "builds": built.builds,
        "spacing_travel_mm": travel_mm,
    }

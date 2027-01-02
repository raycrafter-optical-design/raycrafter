"""What an agent is told about the tolerance report a user has open (#295).

The window (``raycrafter.gui.tolerance_actions``) and the MCP server's background jobs
(``raycrafter.control.tolerance_jobs``) each keep the numbers of their latest finished analysis
as an ``OpenToleranceReport``. ``DesignTools.get_open_tolerance_report`` turns it into the answer
with ``describe_open_report``: the analysis's numbers in the same format as
``run_tolerance_analysis`` and ``tolerance_result`` (``tolerance_advice.result_and_advice``; the
one place that drops every build's values is ``without_builds``), saying whether the design has
changed since (``stale``) or that there is no report. Nothing is recomputed: the answer is a
copy of what was kept, so it is cheap. No Qt, no MCP library.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from raycrafter.core.tolerance_set import (
    DEFAULT_MIRROR_COARSE_TILT_DEG,
    DEFAULT_MIRROR_FINE_TILT_DEG,
    DEFAULT_OBJECTIVE_DECENTRE_MM,
    DEFAULT_RETURN_MIRROR_TILT_DEG,
)

NO_REPORT_MESSAGE = (
    "No tolerance report to read: no tolerance analysis has finished in this session, and no "
    "saved report has been reopened. In the window, the user may reopen one with Analyse > "
    "Saved tolerance reports, or run Analyse > Tolerance analysis; or run "
    "run_tolerance_analysis or start_tolerance_analysis (then the result is yours, not the "
    "user's)."
)
NO_NUMBERS_MESSAGE = (
    "The report the user last reopened, {file}, holds no numbers that can be read: it was "
    "made by an earlier version of RayCrafter, or has been changed since. Run Analyse > "
    "Tolerance analysis again for numbers to read."
)

# What a change in each part of the design (a key of ``state_to_dict``) is called in a
# ``stale_reason``. A part not listed here changes no tolerance number (which field is
# selected, how many rays are drawn, the colours, the detector, names), so it is no reason.
_CHANGE_WORDS = {
    "elements": "the lenses, apertures or mirrors (what, where or how they are placed)",
    "fields": "the fields (beams or object points)",
    "image_z": "the image plane's distance",
    "image_tangential_radius_mm": "the image surface",
    "image_sagittal_radius_mm": "the image surface",
    "image_conic": "the image surface",
    "image_aspheric_coefficients": "the image surface",
    "image_semi_aperture_mm": "the image surface",
    "source_z": "the source plane",
    "source_medium": "the medium at the source",
    "beam_profile": "the beam profile",
    "gaussian_fill_factor": "the beam profile",
    "fields_fill_stop": "the fields filling the stop",
    "stop_fill_fraction": "the fields filling the stop",
    "evaluation_plane_separate": "the evaluation plane",
    "evaluation_z": "the evaluation plane",
    "ignore_field_curvature": "whether field curvature and tilt are ignored",
    "tolerances": "the tolerance set (get_tolerances)",
}
# What besides changes how much light a detector collects (``report.bench_tolerance``)
LIGHT_JUDGED = "light on the detector"
LIGHT_CHANGE_WORDS = {
    "detector": "the detector",
    "tissue_phantom": "the tissue phantom",
    "emitter": "the emitter",
    "light_guide": "the light guide",
}
# Of each element, its label and whether it is the back aperture change no number; nor does its
# id, which is new each time the design is opened (the tolerance set's own entries are matched
# to the elements by position instead, ``_comparable``). Of each field, its colour.
_ELEMENT_KEYS_THAT_CHANGE_NOTHING = ("label", "is_back_aperture", "element_id")
_FIELD_KEYS_THAT_CHANGE_NOTHING = ("colour",)


@dataclass(frozen=True)
class OpenToleranceReport:
    """The numbers of one finished tolerance analysis, and the design it was made for.

    Parameters
    ----------
    result : dict
        ``tolerance_advice.result_and_advice`` of the analysis, with every build's values.
    design : dict
        The design it ran on, as ``state_to_dict`` data (to tell if it has changed since).
    made_at : str
        When the run started, ISO 8601, local time.
    source : str
        Where it was made: "window" (Analyse > Tolerance analysis), "saved report" (one
        reopened from its page) or "background job <id>".
    file : str or None
        The HTML page written for the window's run; None for a job.
    title : str
        The design's name when it ran (empty if never saved).
    """

    result: dict
    design: dict
    made_at: str
    source: str
    file: str | None = None
    title: str = ""


@dataclass(frozen=True)
class ReportSnapshot:
    """What a front end holds: its latest finished or reopened report, if any, and a note on a
    run under way (for instance "37 % done: Monte Carlo builds"), if any.

    ``unreadable_file``: the page the user reopened since, if it holds no numbers; ``report``
    is then None."""

    report: OpenToleranceReport | None = None
    running: str | None = None
    unreadable_file: str | None = None


# How a ``DesignTools`` finds out what its front end holds.
ReportSource = Callable[[], ReportSnapshot]


def without_builds(result: dict) -> dict:
    """A tolerance result without every build's values (``monte_carlo["per_build"]``); the
    percentiles, yields, minima and maxima stay. The input is not changed."""
    shorter = {
        name: {key: value for key, value in builds.items() if key != "per_build"}
        for name in ("monte_carlo", "fine_alignment")
        if "per_build" in (builds := result.get(name) or {})
    }
    return {**result, **shorter} if shorter else result


def design_changes(then: dict, now: dict) -> list[str]:
    """The parts of a design (keys of ``state_to_dict``) that differ in a way that changes the
    tolerance numbers, in the order of ``_CHANGE_WORDS``; empty if there is none."""
    then, now = _comparable(then), _comparable(now)
    return [key for key in _CHANGE_WORDS if then.get(key) != now.get(key)]


def stale_reason(changed: list[str]) -> str:
    """Why a report is out of date, in words, from ``design_changes``."""
    parts = list(dict.fromkeys((_CHANGE_WORDS | LIGHT_CHANGE_WORDS)[key] for key in changed))
    return "Changed since the report was made: " + "; ".join(parts) + "."


def describe_open_report(
    snapshot: ReportSnapshot, design_now: dict, include_builds: bool = False
) -> dict:
    """The answer of ``get_open_tolerance_report``.

    Parameters
    ----------
    snapshot : ReportSnapshot
        What the front end holds.
    design_now : dict
        The design as it is now, ``state_to_dict`` data.
    include_builds : bool
        True to give every build's values (``monte_carlo["per_build"]``) too; it is a long
        list, so by default only the percentiles, yields, minima and maxima.

    Returns
    -------
    dict
        ``report_open`` (False: ``message`` says why; True: the rest). With a report: ``stale``
        (and ``stale_reason``, ``changed``), ``made_at``, ``source``, ``report_file``, ``title``,
        ``builds_included``, and ``result``, the numbers in the format of
        ``run_tolerance_analysis``. ``running``, when an analysis is under way.
    """
    report, running = snapshot.report, snapshot.running
    if report is None:
        message = NO_REPORT_MESSAGE
        if snapshot.unreadable_file is not None:
            message = NO_NUMBERS_MESSAGE.format(file=snapshot.unreadable_file)
        if running is not None:
            message = (
                f"An analysis is running ({running}); its report is not finished: ask again "
                "when it is."
            )
        return {"report_open": False, "message": message}
    changed = design_changes(report.design, design_now)
    if report.result.get("judged_by") == LIGHT_JUDGED:
        changed = [key for key in changed if key != "ignore_field_curvature"]  # it has no image
        changed += [
            key for key in LIGHT_CHANGE_WORDS if report.design.get(key) != design_now.get(key)
        ]
    has_builds = (report.result.get("monte_carlo") or {}).get("per_build") is not None
    answer: dict = {
        "report_open": True,
        "stale": bool(changed),
        "stale_reason": stale_reason(changed) if changed else None,
        "changed": changed,
        "made_at": report.made_at,
        "source": report.source,
        "report_file": report.file,
        "title": report.title,
        "builds_included": include_builds and has_builds,
        "result": report.result if include_builds else without_builds(report.result),
    }
    if include_builds and not has_builds:
        answer["note"] = (
            "This report has no per-build values (there was no Monte Carlo, or the background "
            "job was started without include_builds)."
        )
    if running is not None:
        answer["running"] = f"Another analysis is running ({running})."
    return answer


def _comparable(design: dict) -> dict:
    """A design as compared: without what changes no number (``_ELEMENT_KEYS_THAT_CHANGE_NOTHING``,
    ``_FIELD_KEYS_THAT_CHANGE_NOTHING``), and with the tolerance set's own entries for lenses and
    its compensator gaps keyed by the element's position, not its id. Entries for elements no
    longer on the bench, and empty ones, are dropped, as a project file drops them."""
    elements = design.get("elements") or []
    position = {element.get("element_id"): number for number, element in enumerate(elements)}
    comparable = {
        **design,
        "elements": [_without(element, _ELEMENT_KEYS_THAT_CHANGE_NOTHING) for element in elements],
        "fields": [
            _without(light, _FIELD_KEYS_THAT_CHANGE_NOTHING) for light in design.get("fields") or []
        ],
    }
    # As it is judged: chosen, or where a mirror scans; a report made before #646 was on a flat plane
    ignore = design.get("ignore_field_curvature", False)
    if ignore is None:
        ignore = any(element.get("scan") is not None for element in elements)
    comparable["ignore_field_curvature"] = ignore
    tolerances = design.get("tolerances")
    if isinstance(tolerances, dict):
        own = tolerances.get("element_tolerances") or {}
        comparable["tolerances"] = {
            # Missing from a report made before there was one (#588)
            "return_mirror_tilt_deg": DEFAULT_RETURN_MIRROR_TILT_DEG,
            "objective_decentre_mm": DEFAULT_OBJECTIVE_DECENTRE_MM,
            "assemblies_as_one": False,
            "mirror_coarse_tilt_deg": DEFAULT_MIRROR_COARSE_TILT_DEG,
            "mirror_fine_tilt_deg": DEFAULT_MIRROR_FINE_TILT_DEG,
            **tolerances,
            "element_tolerances": {
                position[element_id]: values
                for element_id, values in own.items()
                if element_id in position and any(v is not None for v in values.values())
            },
            "compensator_gaps": sorted(
                position[element_id]
                for element_id in tolerances.get("compensator_gaps") or []
                if element_id in position
            ),
        }
    return comparable


def _without(part: dict, keys: tuple[str, ...]) -> dict:
    """A copy of an element or field (``state_to_dict`` data) without ``keys``."""
    return {key: value for key, value in part.items() if key not in keys}

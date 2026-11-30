"""Which analyses have anything to say about a design, and if not, why (#114).

Some analyses mean nothing for some designs: with a collimated output there is no focus to
scan through and no diffraction image, and computing them anyway gives arbitrary numbers,
which mislead. The rules are here, one function each, returning "" if the analysis is
available and otherwise a one-line reason for the user. The ``compute_`` functions put the
reason in their result, and the window greys out the analysis's tab with it
(``unavailable_reasons``), so the window, the report, scripts and agents agree.

The wavefront error and Strehl ratio are given for a collimated output too, against a plane
wave (``wavefront.compute_wavefront_vs_field``).

It has no Qt code.
"""

from __future__ import annotations

from raycrafter.core import analysis, focusing, wavefront
from raycrafter.core.field_sweep import why_no_sweep
from raycrafter.core.fields import chief_ray_angle_deg, swung_to_angle
from raycrafter.core.state import OpticalState


def focus_reason(state: OpticalState, spot: analysis.SpotResult) -> str:
    """Why a spot's light has no focus to analyse ("" if it comes to a real one, the test
    autofocus uses: ``focusing.real_focus_z``)."""
    if not state.lenses:
        return "No lens on the bench"
    if not spot.has_light:
        return "No light reaches the image plane"
    if focusing.real_focus_z(state, spot) is not None:
        return ""
    if focusing.is_collimated(spot):
        return "No focus: the output is collimated"
    return "No focus: the light comes to none behind the last element"


def through_focus_reason(state: OpticalState, spot: analysis.SpotResult) -> str:
    """Why there is no through-focus curve for the selected field, whose spot is given."""
    return focus_reason(state, spot)


def field_curvature_reason(state: OpticalState) -> str:
    """Why there is no field curvature: it needs a field off the axis to curve over, and the
    selected field, put on the axis, to come to a focus."""
    if not state.lenses:
        return "No lens on the bench"
    reason = why_no_sweep(state)
    if reason:
        return reason
    if all(chief_ray_angle_deg(state, light) == 0.0 for light in state.fields):
        return "No field to curve over: every field is on the axis"
    on_axis = swung_to_angle(state, state.selected_field, 0.0)
    return focus_reason(state, analysis.trace_spot(state, on_axis))


def psf_reason(state: OpticalState) -> str:
    """Why there is no point spread function: it needs an image on the image plane."""
    return wavefront.psf_unavailable_reason(state)


def unavailable_reasons(state: OpticalState) -> dict[str, str]:
    """For each analysis that is not available for every design, why it is not now ("" if it
    is), by its plot name (see ``report.figures.PLOT_KINDS``). Traces rays: not for the fast
    path."""
    return {
        "through_focus": through_focus_reason(state, analysis.trace_spot(state)),
        "field_curvature": field_curvature_reason(state),
        "psf": psf_reason(state),
    }

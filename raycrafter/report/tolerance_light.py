"""Which light a tolerance report is about, in one line for the top of its page: the beam's width and
profile, how it fills the scanner, and the wavelengths."""

from __future__ import annotations

from raycrafter.core import scanners
from raycrafter.core.beam_profile import BeamProfile
from raycrafter.core.state import OpticalState
from raycrafter.core.state_fields import BeamField
from raycrafter.core.tolerance_analyses import ToleranceResult


def light_words(result: ToleranceResult, state: OpticalState | None) -> str:
    """Such as "Gaussian beam 4.29 mm wide at 1/e\u00b2 (78 % of the width of CRS 8 kHz), 900 nm"; the
    wavelengths alone without the design."""
    wavelengths = ", ".join(f"{each:g}" for each in result.grid.wavelengths_nm) + " nm"
    beams = [] if state is None else [each for each in state.fields if isinstance(each, BeamField)]
    if state is None or not beams:
        return wavelengths
    # A Gaussian beam's diameter is that of its edge, of which the 1/e^2 width is the fill factor's
    # share; in front of a scanner it is the 1/e^2 width itself (``core.beam_profile``)
    is_gaussian = state.beam_profile == BeamProfile.GAUSSIAN
    is_edge = is_gaussian and not scanners.has_scanners(state)
    share = state.gaussian_fill_factor if is_edge else 1.0
    widths = sorted({round(each.diameter_mm * share, 3) for each in beams})
    wide = f"{widths[0]:g}" if len(widths) == 1 else f"{widths[0]:g} to {widths[-1]:g}"
    if is_gaussian:
        beam = f"Gaussian beam {wide} mm wide at 1/e\u00b2"
    else:
        beam = f"evenly lit beam {wide} mm wide"
    fill = scanners.beam_fill(state)
    if fill is not None and len(widths) == 1:
        scanner = scanners.scanning_mirrors(state)[0].name
        beam += f" ({100.0 * fill.fraction:.0f} % of the width of {scanner})"
    return f"{beam}, {wavelengths}"

"""The diffraction MTF of the selected field at one wavelength, by Optiland's FFT method.

The MTF of all the wavelengths together is RayCrafter's own (``polychromatic``). This is not in
``analysis`` because it asks ``availability``, which uses ``analysis``, whether there is an
image. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from optiland.apodization import GaussianApodization
from optiland.mtf import FFTMTF
from optiland.optic import Optic

from raycrafter.core import availability
from raycrafter.core.analysis import transmitted_beam_diameter
from raycrafter.core.beam_profile import (
    GAUSSIAN_EDGE_SD,
    gaussian_diffraction_limit,
    is_gaussian,
)
from raycrafter.core.optic_builder import (
    build_optic,
    build_optic_for_beam,
    build_optic_for_object,
)
from raycrafter.core.ray_launch import beam_at_first_lens, unaimable_fields
from raycrafter.core.state import ObjectPoint, OpticalState
from raycrafter.core.stop import filled_stop

MTF_RAYS = 128


@dataclass
class MtfResult:
    """MTF for the selected field, with the diffraction limit for reference.

    The arrays are empty when there is no MTF: the beam is blocked, or (as
    ``unavailable_reason`` then says) the output is collimated (see ``compute_mtf``).
    """

    frequency: np.ndarray  # cycles/mm
    tangential: np.ndarray
    sagittal: np.ndarray
    diffraction_limit: np.ndarray
    unavailable_reason: str = ""


def compute_mtf(state: OpticalState) -> MtfResult:
    """Diffraction MTF (FFT method) of the selected field, up to the cutoff frequency.

    Returns tangential and sagittal curves plus the ideal diffraction-limited curve for the
    same cutoff, so the user can see how far the system is from perfect.

    This uses Optiland's own object and pupil model (``build_optic_for_beam``), which cannot
    describe a field's offset: the MTF is for the beam centred on the first lens. A source
    plane in front of the first lens is allowed for by carrying the beam forward to the lens
    (``ray_launch.beam_at_first_lens``). An object point is described exactly, by its height
    and object-space NA (``build_optic_for_object``); its chief ray is aimed at the centre of
    the first lens there too.

    When a lens rim or aperture cuts the beam, the MTF is computed for the part of the beam
    that gets through on axis (see "Optiland's FFT MTF" below). An object point's cone is not
    narrowed like this, so where a rim cuts it the cutoff frequency is too high (#142). The
    result is empty if no light gets through, or Optiland cannot trace the rays it needs. With
    a collimated output there is no image, and it says so (``availability.mtf_reason``).

    A fold mirror can clip the beam unevenly. Optiland's pupil is then the smallest circle
    holding what gets through (``transmitted_beam_diameter``) and the rays the mirror blocks
    are dark in it, so each curve is that of the true pupil along its own axis (tangential
    is along y, sagittal along x: they swap if the mirror turns the light the other way). The
    diffraction-limit curve is still that of the circle, so a narrower axis falls below it.
    """
    no_result = MtfResult(np.empty(0), np.empty(0), np.empty(0), np.empty(0))
    reason = availability.mtf_reason(state)
    if reason:
        return replace(no_result, unavailable_reason=reason)
    # A stop imaged to infinity (telecentric) makes Optiland's pupil position divide by
    # zero; such a result is not finite, and is dropped below.
    with np.errstate(divide="ignore", invalid="ignore"):
        optic = _optic_for_mtf(state)
        if optic is None:
            return no_result
        mtf = _fft_mtf(optic)
    if mtf is None:
        return no_result
    cutoff = float(mtf.max_freq)
    if not (np.isfinite(cutoff) and np.isfinite(np.asarray(mtf.mtf[0], dtype=float)).all()):
        return no_result
    frequency = np.asarray(mtf.freq_tang[0], dtype=float)
    keep = frequency <= cutoff

    # MTF of an aberration-free circular pupil, lit as the beam is.
    ratio = np.clip(frequency[keep] / cutoff, 0.0, 1.0)
    if isinstance(optic.apodization, GaussianApodization):
        pupil_over_edge = 1.0 / (GAUSSIAN_EDGE_SD * optic.apodization.sigma)
        ideal = gaussian_diffraction_limit(ratio, pupil_over_edge)
    else:
        ideal = (2 / np.pi) * (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2))
    return MtfResult(
        frequency=frequency[keep],
        tangential=np.asarray(mtf.mtf[0][0], dtype=float)[keep],
        sagittal=np.asarray(mtf.mtf[0][1], dtype=float)[keep],
        diffraction_limit=ideal,
    )


# --- Optiland's FFT MTF -----------------------------------------------------------------------
# Two workarounds (see optiland_fix.md). Optiland takes the cutoff frequency from the rays
# through the edge of the pupil, and if lens rims or apertures block them all it uses them
# anyway: the cutoff is then that of the whole pupil, not of the light that gets through. So
# the pupil is first shrunk to that light. And Optiland raises ValueError where rays it needs
# cannot be traced at all (they miss a surface, say), which for us means there is no MTF.
# Evaluation issue 12; upstream: https://github.com/optiland/optiland/issues/1258

# The starts of the messages of those errors. Any other ValueError is a real fault.
UNTRACEABLE_RAY_ERRORS = (
    "Working F/# could not be calculated due to raytrace errors",
    "No valid ray samples found for chief-ray wavefront",
)


def _fft_mtf(optic: Optic) -> FFTMTF | None:
    """Optiland's FFT MTF; None if it cannot trace the rays it needs."""
    try:
        return FFTMTF(optic, num_rays=MTF_RAYS)
    except ValueError as error:
        if not str(error).startswith(UNTRACEABLE_RAY_ERRORS):
            raise
        return None


def _optic_for_mtf(state: OpticalState) -> Optic | None:
    """The system with Optiland's object and pupil set for the selected field's MTF.

    None if no part of the selected beam gets through on axis (see ``compute_mtf``).
    """
    stop = filled_stop(state)
    if stop is not None:
        optic = build_optic(state)
        if state.selected_field_index in unaimable_fields(state, optic):
            state = replace(state, fields_fill_stop=False)  # it is launched as typed
    light = state.selected_field
    if isinstance(light, ObjectPoint):
        return build_optic_for_object(state, light)
    beam_at_lens = beam_at_first_lens(state, light)
    # Both diameters are at the source plane; the beam's width scales the same way to the lens.
    width_scale = beam_at_lens.diameter_mm / light.diameter_mm
    beam_diameter_mm = min(light.diameter_mm, transmitted_beam_diameter(state)) * width_scale
    if beam_diameter_mm <= 0.0:
        return None
    optic = build_optic_for_beam(state, beam_at_lens, beam_diameter_mm=beam_diameter_mm)
    if is_gaussian(state):
        # The beam's edge in radii of Optiland's pupil: 1 unless something cuts the beam
        # inside it. A filled stop is itself the edge, and Optiland's pupil is its image.
        edge = 1.0
        if filled_stop(state) is None:
            edge = beam_at_lens.diameter_mm / beam_diameter_mm
        optic.updater.set_apodization(GaussianApodization(sigma=edge / GAUSSIAN_EDGE_SD))
    return optic

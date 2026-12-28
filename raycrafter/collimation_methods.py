"""The ``Bench`` method for the light leaving the system: how well collimated it is.

``Bench`` (``raycrafter.api``) inherits it. It is kept apart from ``raycrafter.api`` to keep
that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)  # a 2x beam reducer
>>> _ = bench.add_paraxial_lens(100, 50), bench.add_paraxial_lens(50, 200)
>>> result = bench.collimation()
>>> result.is_collimated, round(result.diameter_ratio, 3)
(True, 0.5)
>>> round(result.angular_magnification, 3)
-2.0
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core import collimation

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class CollimationMethods:
    """The collimation readouts, for ``Bench`` to inherit; computed on a copy of the design."""

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

    def collimation(self, field_index: int | None = None) -> collimation.CollimationResult:
        """The light leaving the last lens, for one field (default: selected).

        The result has ``divergence_urad`` (RMS angle of the rays to their mean direction),
        ``diffraction_angle_urad`` (1.22 wavelength over the width of all the light),
        ``is_collimated`` (divergence below 1 mrad), ``output_diameter_mm``,
        ``input_diameter_mm`` and ``diameter_ratio`` (beams only) and
        ``angular_magnification`` (a beam with a collimated output). Values that do not
        apply are NaN, and ``unavailable_reason`` says why there is no output at all. With a
        cylindrical lens, ``x_section`` and ``y_section`` give each section's output and
        input widths, ``width_ratio`` and ``angular_magnification``, in place of the one
        diameter and magnification (NaN then).

        All widths are of the light that gets through, in front as behind, so the ratio is the
        lenses' own where a lens or an iris cuts the beam. A Gaussian beam's are its 1/e^2
        diameters, or, where it is cut closer in than that, go to the hard edge of the cut.
        ``width_is`` says which: "edge" (uniform light), "1/e^2", "1/e^2, partly cut" (on some
        sides only) or "cut edge". They are widths of rays, not of a waist near a focus.

        Raises
        ------
        ValueError
            If there is no such field.

        Example
        -------
        >>> Bench().collimation().is_collimated  # one lens focuses the beam
        False
        """
        return collimation.compute_collimation(self._state(field_index))

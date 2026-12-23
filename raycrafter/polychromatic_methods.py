"""The ``Bench`` methods for light of several wavelengths together: the combined spot, the
polychromatic MTF and the focus shift against wavelength.

``Bench`` (``raycrafter.api``) inherits them. They are kept apart from ``raycrafter.api`` to
keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()  # an ACT508-200-A achromat and three 25 mm beams
>>> _ = bench.add_field(wavelength_nm=486.1)
>>> _ = bench.add_field(wavelength_nm=656.3)
>>> _ = bench.autofocus()
>>> bench.focal_shift(field_index=0).spread_mm < 0.2  # an achromat
True
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.polychromatic import (
    FOCAL_SHIFT_POINTS,
    FocalShiftResult,
    PolychromaticMtfResult,
    PolychromaticSpotResult,
    compute_focal_shift,
    compute_polychromatic_mtf,
    compute_polychromatic_spot,
)

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class PolychromaticMethods:
    """Analyses at all the design's wavelengths, for ``Bench`` to inherit; computed on a copy
    of the design.

    Each takes one field's beam or object point (default: the selected field's) at every
    wavelength any field of the design has, with the same power in each. Give the design more
    wavelengths with ``add_field(wavelength_nm=...)``.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

        def _evaluated(self, field_index: int | None = None) -> OpticalState: ...

    def polychromatic_spot(self, field_index: int | None = None) -> PolychromaticSpotResult:
        """The spot on the image plane at every wavelength, together.

        The result has ``rms_radius_um`` (all rays about their common centroid),
        ``lateral_colour_um`` (the furthest apart two wavelengths' centroids are) and
        ``wavelengths``: for each its ``wavelength_nm``, ``x_um``, ``y_um``,
        ``rms_radius_um`` and ``centroid_um``.

        Raises
        ------
        ValueError
            If there is no such field.
        """
        return compute_polychromatic_spot(self._evaluated(field_index))

    def polychromatic_mtf(
        self, field_index: int | None = None, geometric: bool = False
    ) -> PolychromaticMtfResult:
        """The MTF for all the wavelengths together, on the current image plane.

        The result has ``frequency`` (cycles/mm), ``tangential``, ``sagittal`` and the
        diffraction limit of each, ``limit_tangential`` and ``limit_sagittal``. With nothing
        to give, ``unavailable_reason`` says why (see ``raycrafter.core.polychromatic``).
        ``geometric`` is as for ``mtf``.

        Raises
        ------
        ValueError
            If there is no such field.
        """
        return compute_polychromatic_mtf(self._evaluated(field_index), geometric=geometric)

    def focal_shift(
        self, field_index: int | None = None, points: int = FOCAL_SHIFT_POINTS
    ) -> FocalShiftResult:
        """Best focus against wavelength, in mm from the image plane.

        The result has the curve (``wavelengths_nm``, ``shift_mm``), the design's own
        wavelengths and foci (``design_wavelengths_nm``, ``design_shift_mm``) and
        ``spread_mm``, how far apart those foci are.

        Parameters
        ----------
        field_index : int, optional
            The field.
        points : int
            Wavelengths along the curve, from the design's shortest to its longest.

        Raises
        ------
        ValueError
            If there is no such field, or the number of points is out of range.
        """
        return compute_focal_shift(self._evaluated(field_index), points=points)

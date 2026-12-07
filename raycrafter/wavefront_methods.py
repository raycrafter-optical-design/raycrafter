"""The ``Bench`` methods for the wavefront: the point spread function, and the Strehl ratio
and wavefront error across the field.

``Bench`` (``raycrafter.api``) inherits them. They are kept apart from ``raycrafter.api`` to
keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()  # an ACT508-200-A achromat and three 25 mm beams
>>> _ = bench.autofocus()
>>> bench.psf().strehl > 0.8  # diffraction limited
True
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.wavefront import (
    WAVEFRONT_POINTS,
    PsfResult,
    WavefrontVsFieldResult,
    compute_psf,
    compute_wavefront_vs_field,
)

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class WavefrontMethods:
    """PSF, Strehl and wavefront error, for ``Bench`` to inherit; computed on a copy of the
    design."""

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

        def _evaluated(self, field_index: int | None = None) -> OpticalState: ...

    def psf(self, field_index: int | None = None, pixel_um: float | None = None) -> PsfResult:
        """The point spread function of one field (default: selected) on the image plane.

        The result has ``intensity`` (a row for each of ``y_um``, a column for each of
        ``x_um``, offsets from where the chief ray lands; 1 is the peak of a perfect
        wavefront), ``strehl``, ``rms_wavefront_waves`` (mean and tilt removed),
        ``airy_radius_um``, ``peak_um``, ``fraction_through`` and ``notes``. With no image
        to give, ``unavailable_reason`` says why (see ``raycrafter.core.wavefront``). An image
        plane far from any focus has its ``rms_wavefront_waves`` (the large defocus included, as
        in Zemax) but a PSF only where the rays can follow the wavefront (#218).

        With ``pixel_um`` the picture is on a grid of that pixel size with the chief ray's
        image in its middle pixel, as Zemax's Huygens PSF is, and ``strehl_on_grid`` is its
        brightest pixel (``strehl`` stays the PSF's own peak).

        Raises
        ------
        ValueError
            If there is no such field.
        """
        return compute_psf(self._evaluated(field_index), pixel_um)

    def wavefront_vs_field(
        self,
        field_index: int | None = None,
        max_angle_deg: float | None = None,
        points: int = WAVEFRONT_POINTS,
    ) -> WavefrontVsFieldResult:
        """Strehl ratio and RMS wavefront error for angles from 0 to ``max_angle_deg``.

        One field (default: selected) is swung as for ``footprint``, at every wavelength of
        the design's fields. Focus first (``autofocus``). The result has ``angles_deg``,
        ``wavelengths_nm``, ``strehl`` and ``rms_waves`` (one row per wavelength),
        ``vignetted`` and ``notes``. A Strehl ratio of 0.8 or more is diffraction limited.
        With a collimated output (``collimated`` is True, and nothing to focus) each
        wavefront is compared with a plane wave. On a plane far from any focus the RMS is that
        of the plane, large defocus included, and the Strehl ratio is NaN where the rays cannot
        follow the wavefront (``notes`` say so).

        Parameters
        ----------
        field_index : int, optional
            The field that is swung.
        max_angle_deg : float, optional
            As for ``footprint``.
        points : int
            Angles from 0 to the largest.

        Raises
        ------
        ValueError
            As ``footprint``.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.autofocus()
        >>> result = bench.wavefront_vs_field(max_angle_deg=5, points=3)
        >>> [bool(value > 0.8) for value in result.strehl[-1]]  # at 647 nm
        [True, False, False]
        """
        return compute_wavefront_vs_field(self._evaluated(field_index), max_angle_deg, points)

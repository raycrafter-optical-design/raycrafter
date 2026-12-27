"""The ``Bench`` methods for what the glass does (transmission and pulse dispersion), and for
how much of the light collected reaches the detector.

``Bench`` (``raycrafter.api``) inherits them. They are kept apart from ``raycrafter.api`` to
keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()  # an ACT508-200-A achromat and three 25 mm beams
>>> result = bench.transmission()
>>> 0.9 < result.total < 1.0, bench.dispersion().gdd_fs2 > 0
(True, True)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from raycrafter.core.collection import CollectionResult, compute_collection
from raycrafter.core.dispersion import (
    DispersionResult,
    DispersionSpectrum,
    compute_dispersion,
    compute_dispersion_spectrum,
)
from raycrafter.core.transmission import (
    TransmissionResult,
    TransmissionSpectrum,
    compute_transmission,
    compute_transmission_spectrum,
)

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState
    from raycrafter.lenscatalog.catalog import LensCatalog


class GlassMethods:
    """Transmission and GDD, for ``Bench`` to inherit; computed on a copy of the design."""

    if TYPE_CHECKING:  # provided by Bench

        def _state(self, field_index: int | None = None) -> OpticalState: ...

        @property
        def catalog(self) -> LensCatalog: ...

    def transmission(self, field_index: int | None = None) -> TransmissionResult:
        """The share of the light that gets through the glass and surfaces of the lenses,
        along the central ray of one field (default: selected), at its wavelength.

        The result has ``total`` (0 to 1), ``lenses`` (each one's share: ``surfaces``,
        ``glass`` and ``total``), ``surfaces`` (each ``reflectance`` and whether it is
        "coated", "uncoated" or "cemented"), ``pieces`` (each glass's path length and
        ``internal_transmission``) and ``notes``, the assumptions made. A coated surface is
        taken to reflect the vendor's published limit for its coating (see
        ``raycrafter.core.transmission``). A datasheet objective's own losses are not known:
        ``objectives_not_counted`` names it, ``notes`` says so, and ``total`` is without them.

        Raises
        ------
        ValueError
            If there is no such field.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_lens("LA1509")  # uncoated: two surfaces of about 4% each
        >>> round(bench.transmission().total, 2)
        0.92
        """
        return compute_transmission(self._state(field_index), catalog=self.catalog)

    def light_delivered(self) -> CollectionResult:
        """Of the light the objective collects from the object field, the share that reaches
        the detector (or the image plane where there is none), #301. With a light guide and no
        back aperture marked, the share is of all the light the guide sends
        (``is_of_all_light``): what misses the first lens is lost.

        The object is a disc as wide as the farthest object point, sampled evenly by area,
        each point emitting equally in all directions; the objective is the elements up to
        the back aperture where one is marked, else the first element. Every rim, aperture
        and black box behind it counts, and the glass and coating losses behind it where
        they are known, for each ray at its own angles and along its own path (see
        ``raycrafter.core.collection``). The result has ``delivered``
        (0 to 1, the mean over the fields' wavelengths), ``delivered_range`` (the least and most
        it can be, as how a maker's coating does at an angle is assumed; ``range_matters`` if
        it is wide enough to quote), ``geometric`` (without glass and
        coating losses), ``standard_error`` (of the sampling), ``collected_of_all`` (the share
        of all the light, 4 pi or a light guide's, that the objective or first lens lets
        through), ``wavelengths`` (each one's numbers,
        with ``losses``: where the rest is lost) and ``notes``. With beams for fields it is
        NaN and ``unavailable_reason`` says why.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> _ = bench.add_paraxial_lens(50.0, front_z_mm=100.0)
        >>> _ = bench.set_finite_object()
        >>> bench.light_delivered().delivered  # no detector or stop: all of it reaches the image
        1.0
        """
        return compute_collection(self._state(), self.catalog)

    def transmission_spectrum(
        self, field_index: int | None = None, wavelengths_nm: np.ndarray | None = None
    ) -> TransmissionSpectrum:
        """The transmission against wavelength: ``wavelengths_nm``, ``total``, ``surfaces``
        and ``glass``, along the path the field takes at its own wavelength.

        By default from 350 to 1700 nm.

        Raises
        ------
        ValueError
            If there is no such field.
        """
        return compute_transmission_spectrum(
            self._state(field_index), catalog=self.catalog, wavelengths_nm=wavelengths_nm
        )

    def dispersion(self, field_index: int | None = None) -> DispersionResult:
        """The group delay dispersion (GDD) the lenses' glass adds along the central ray of
        one field (default: selected), at its wavelength.

        The result has ``gdd_fs2`` (fs^2), ``lenses`` and ``pieces`` (each one's share),
        ``notes``, and ``pulse_duration_fs(input_fs)``: how long an unchirped Gaussian pulse
        is afterwards. A black box (Whitebox part) adds its GDD from its surrogate's optical
        path, within its wavelengths (``black_boxes``); it has no transmission. A datasheet
        objective's own GDD is not known: ``objectives_not_counted`` names it, ``notes`` says
        so, and ``gdd_fs2`` and the pulse duration are without it.

        Raises
        ------
        ValueError
            If there is no such field.

        Example
        -------
        >>> bench = Bench()
        >>> _ = bench.set_field(0, wavelength_nm=920)
        >>> result = bench.dispersion(field_index=0)
        >>> round(result.gdd_fs2), round(result.pulse_duration_fs(30))
        (915, 90)
        """
        return compute_dispersion(self._state(field_index))

    def dispersion_spectrum(
        self, field_index: int | None = None, wavelengths_nm: np.ndarray | None = None
    ) -> DispersionSpectrum:
        """The total GDD against wavelength: ``wavelengths_nm`` and ``gdd_fs2``. By default
        from 500 to 1600 nm.

        Raises
        ------
        ValueError
            If there is no such field.
        """
        return compute_dispersion_spectrum(self._state(field_index), None, wavelengths_nm)

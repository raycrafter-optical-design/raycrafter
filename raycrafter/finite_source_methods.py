"""The ``Bench`` methods that search the catalogue for lenses for light from a finite distance (#618):
lenses that make the light of a source parallel, and lenses that image an object.

``Bench`` (``raycrafter.api``) inherits them. As ``find_tube_lens`` (``tube_lens_methods``), they run here,
and neither use nor change the design on the bench; ``open_found_design`` opens what they find.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from raycrafter.core.build_limits import OBJECT_LIMITS, SOURCE_LIMITS, limits_given
from raycrafter.core.collimator_adapter import find_collimators
from raycrafter.core.collimator_request import CollimatorRequest
from raycrafter.core.imaging_request import ImagingRequest
from raycrafter.core.imaging_search import find_imaging_lenses
from raycrafter.core.tube_lens_request import SUPPLIERS, as_list
from raycrafter.core.tube_lens_result import TubeLensResult

if TYPE_CHECKING:
    from raycrafter.lenscatalog.catalog import LensCatalog


class FiniteSourceMethods:
    """Finding lenses for a source or an object at a finite distance, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench
        _catalog: LensCatalog

    def find_collimator(
        self,
        numerical_aperture: float,
        beam_diameter_mm: float,
        wavelengths_nm: Sequence[float],
        source_mm: float = 0.0,
        beam_tolerance_percent: float = 5.0,
        most_lenses: int = 2,
        longest_mm: float | None = None,
        least_room_at_source_mm: float | None = None,
        suppliers: Sequence[str] = SUPPLIERS,
        any_coating: bool = False,
        build_errors: Mapping[str, float] | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> TubeLensResult:
        """Find one to three catalogue lenses that make the light of a fibre or an LED parallel.

        It takes one to five minutes.

        Parameters
        ----------
        numerical_aperture : float
            Of the source's light.
        beam_diameter_mm : float
            Of the parallel beam. With the NA it sets the focal length.
        wavelengths_nm : sequence of float
            One or more, in use at the same time.
        source_mm : float
            The width of the source; 0 for a point or a single-mode fibre.
        beam_tolerance_percent : float
            How far from the beam diameter a design may be where no gap gives it.
        most_lenses : int
            1 to 3.
        longest_mm, least_room_at_source_mm : float, optional
            From the source to the last glass (default 1.5 x focal length), and from the source to the
            first glass (0.1 x).
        suppliers : sequence of str
            "Thorlabs", "Edmund Optics" or both.
        any_coating : bool
            False: only parts sold with a coating made for all the wavelengths.
        build_errors : dict, optional
            As for ``find_tube_lens``; ``source_mm`` and ``source_along_mm`` are the source's.
        progress, stop : callable, optional
            As for ``find_tube_lens``.

        Returns
        -------
        TubeLensResult
            Each design is as it stands on the bench, the source on the left. Its ``measures`` are those
            of the same lenses used backwards, focusing a parallel beam onto the source, which have the
            same errors. The designs for a source wider than about two diffraction spots are in
            the order of how little the lenses add to the spread of the beam, and have no
            quality as built.

        Raises
        ------
        ValueError
            If the request makes no sense, or no lens can be used for it.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> result = bench.find_collimator(0.13, 10.0, [1040.0])  # doctest: +SKIP
        >>> _ = bench.open_found_design(result.designs[0])  # doctest: +SKIP
        """
        request = CollimatorRequest(
            numerical_aperture=numerical_aperture,
            beam_diameter_mm=beam_diameter_mm,
            wavelengths_nm=tuple(as_list(wavelengths_nm)),
            source_mm=source_mm,
            beam_tolerance_percent=beam_tolerance_percent,
            most_lenses=most_lenses,
            longest_mm=longest_mm,
            least_room_at_source_mm=least_room_at_source_mm,
            suppliers=tuple(as_list(suppliers)),
            any_coating=any_coating,
            build_limits=limits_given(build_errors, SOURCE_LIMITS),
        )
        return find_collimators(request, self._catalog, progress, stop)

    def find_imaging_lenses(
        self,
        object_mm: float,
        numerical_aperture: float,
        magnification: float,
        wavelengths_nm: Sequence[float],
        longest_mm: float,
        least_room_object_mm: float = 10.0,
        least_room_image_mm: float = 10.0,
        fewest_lenses: int = 1,
        most_lenses: int = 2,
        suppliers: Sequence[str] = SUPPLIERS,
        preferred_supplier: str | None = None,
        any_coating: bool = False,
        leave_out: Sequence[str] = (),
        free_space_mm: float | None = None,
        largest_gdd_fs2: float | None = None,
        designs: int = 10,
        as_built: bool = True,
        adjustments: bool = True,
        build_errors: Mapping[str, float] | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> TubeLensResult:
        """Find one to three catalogue lenses that image an object, upside down, at a magnification.

        It takes one to four minutes.

        Parameters
        ----------
        object_mm : float
            The whole width of the object; 0 for a point.
        numerical_aperture : float
            Of the light taken in from the middle of the object.
        magnification : float
            The size of the image over that of the object, without its sign. It is held to first
            order, by the distance of the object.
        wavelengths_nm : sequence of float
            One or more, which form one image.
        longest_mm : float
            The greatest length from the object to the image.
        least_room_object_mm, least_room_image_mm : float
            From the object to the first glass, and from the last glass to the image.
        fewest_lenses, most_lenses : int
            1 to 3; with three it takes about twice as long.
        free_space_mm : float, optional
            A length kept free between two of the lenses.
        build_errors : dict, optional
            As for ``find_tube_lens``; ``source_mm`` and ``source_along_mm`` are the object's.
        suppliers, preferred_supplier, any_coating, leave_out, largest_gdd_fs2, designs, as_built, \
adjustments, progress, stop
            As for ``find_tube_lens``.

        Returns
        -------
        TubeLensResult
            As that of ``find_tube_lens``, with nothing to compare with. ``pupil_distance_mm`` of a
            design is the distance from the object to its first lens.

        Raises
        ------
        ValueError
            If the request makes no sense, or no lens can be used for it.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> result = bench.find_imaging_lenses(  # doctest: +SKIP
        ...     2.0, numerical_aperture=0.05, magnification=2.0, wavelengths_nm=[550], longest_mm=300.0
        ... )
        >>> print(result.table())  # doctest: +SKIP
        """
        request = ImagingRequest(
            object_mm=object_mm,
            numerical_aperture=numerical_aperture,
            magnification=magnification,
            wavelengths_nm=tuple(as_list(wavelengths_nm)),
            longest_mm=longest_mm,
            least_room_object_mm=least_room_object_mm,
            least_room_image_mm=least_room_image_mm,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            suppliers=tuple(as_list(suppliers)),
            preferred_supplier=preferred_supplier,
            any_coating=any_coating,
            leave_out=tuple(as_list(leave_out)),
            free_space_mm=free_space_mm,
            largest_gdd_fs2=largest_gdd_fs2,
            designs=designs,
            as_built=as_built,
            adjustments=adjustments,
            build_limits=limits_given(build_errors, OBJECT_LIMITS),
        )
        return find_imaging_lenses(request, self._catalog, progress, stop)

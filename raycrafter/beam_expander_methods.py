"""The ``Bench`` method that searches the catalogue for a beam expander (#593).

``Bench`` (``raycrafter.api``) inherits it. As ``find_tube_lens`` (``tube_lens_methods``), it
runs here, in this process, neither uses nor changes the design on the bench, and
``open_found_design`` puts one of the designs it found there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.build_limits import BuildLimits, limits_given
from raycrafter.core.expander_request import ExpanderRequest
from raycrafter.core.expander_result import BeamExpanderResult
from raycrafter.core.expander_search import find_beam_expanders
from raycrafter.core.tube_lens_request import SUPPLIERS, as_list
from raycrafter.core.tube_lens_result import made_folder

if TYPE_CHECKING:
    from raycrafter.lenscatalog.catalog import LensCatalog


class BeamExpanderMethods:
    """Finding a beam expander among catalogue lenses, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench
        _catalog: LensCatalog

    def find_beam_expander(
        self,
        beam_in_mm: float,
        beam_out_mm: float | None = None,
        ratio: float | None = None,
        wavelengths_nm: Sequence[float] = (920.0, 980.0, 1040.0),
        longest_mm: float | None = None,
        focus: str = "none",
        one_spacing: bool = True,
        ratio_tolerance_percent: float = 5.0,
        fewest_lenses: int = 2,
        most_lenses: int = 3,
        lens_width_factor: float = 1.5,
        suppliers: Sequence[str] = SUPPLIERS,
        preferred_supplier: str | None = None,
        preference_margin_percent: float = 5.0,
        smallest_diameter_mm: float | None = None,
        largest_diameter_mm: float | None = None,
        any_coating: bool = False,
        leave_out: Sequence[str] = (),
        free_space_mm: float | None = None,
        free_space_at: str = "between",
        largest_gdd_fs2: float | None = None,
        pulse_fs: float | None = None,
        longest_pulse_fs: float | None = None,
        pulse_wavelength_nm: float | None = None,
        designs: int = 10,
        as_built: bool = True,
        as_built_builds: int = 60,
        adjustments: bool = True,
        beam_profile: str = "gaussian",
        build_errors: Mapping[str, float] | None = None,
        save_folder: str | Path | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> BeamExpanderResult:
        """Find a beam expander (or reducer) made of two or three catalogue lenses.

        The light that comes in is parallel and leaves parallel. It takes 1 to 4 minutes, less with
        ``as_built=False``. The bench is neither used nor changed.

        Parameters
        ----------
        beam_in_mm : float
            The beam diameter in front: at 1/e^2 for a Gaussian beam.
        beam_out_mm, ratio : float, optional
            The width behind, or how many times that in front it is. Give one. Under the width in
            front (a ratio under 1) for a reducer.
        wavelengths_nm : sequence of float
            One or more.
        longest_mm : float, optional
            The greatest length from the first glass to the last (default 200 mm, or 20 times the
            wider beam if that is more).
        focus : str
            "none": no focus between the lenses, which is shorter, and a strong pulse can ionise
            the air at a focus. "allowed": both kinds. "only": one focus, as for a pinhole. Each
            design says which it is and how small its focus is.
        one_spacing : bool
            True: all the wavelengths are used at one spacing of the lenses. False: it is set
            again for each.
        ratio_tolerance_percent : float
            How far two lenses may be from the ratio, where the catalogue has none that give it.
            Three lenses always give it (measured at the edge of the beam).
        fewest_lenses, most_lenses : int
            2 or 3.
        lens_width_factor : float
            Every lens is clear over this many times the width of the light on it: 1.5 passes
            98.9 % of a Gaussian beam.
        suppliers : sequence of str
            "Thorlabs", "Edmund Optics" or both.
        preferred_supplier : str, optional
            A design with a lens of the other supplier is listed only if it beats the preferred
            one's best by more than ``preference_margin_percent`` of the Strehl ratio.
        smallest_diameter_mm, largest_diameter_mm : float, optional
            Of the lenses. By default up to twice the clear width that the wider beam needs, and
            one-inch lenses in any case.
        any_coating : bool
            False: only parts sold with a coating made for all the wavelengths. True: any part,
            which takes up to 5 minutes; the result's ``other_coatings`` says what they gain.
        leave_out : sequence of str
            Part numbers not to use.
        free_space_mm : float, optional
            A length that stays empty, for a dichroic, a cube or a mount, counted along the axis
            between the nearest glass, rims included. The search looks for the best design with it.
        free_space_at : str
            Where: "between" (any two lenses), or one gap: "gap 1", "gap 2". Before the first lens
            and behind the last the light is parallel, so any space there is free anyway.
        largest_gdd_fs2 : float, optional
            The most group delay dispersion that the glass may add, in fs^2: how much a short
            pulse is stretched. Each design's is in ``space_and_pulse``, limit or not.
        pulse_fs, longest_pulse_fs : float, optional
            The same limit as pulse lengths (FWHM, Gaussian): in front, and the longest behind.
        pulse_wavelength_nm : float, optional
            Where the dispersion counts. Default: the middle wavelength.
        designs : int
            How many designs to return.
        as_built : bool
            False to skip each design's simulated builds and rank on paper only.
        as_built_builds : int
            How many builds of each design; one clearly behind the best after 20 gets no more.
        adjustments : bool
            False to skip looking for compensators in each design (some 5 s each). It needs
            ``as_built``.
        beam_profile : str
            "gaussian" (a laser beam, its width at 1/e^2) or "uniform", evenly lit up to a sharp edge.
        build_errors : dict, optional
            How far parts may be off in the simulated builds, plus or minus: ``lens_mm`` (0.15, across the
            axis), ``lens_along_mm`` (0.5; 0.1 in a machined mount), ``tilt_arcmin`` (10), and of
            the beam ``source_mm`` and ``source_along_mm`` (0.1 and 0.5).
        save_folder : str or Path, optional
            Where to save every design as a project (``BeamExpanderResult.save_projects``).
        progress : callable, optional
            Called with the fraction done (0 to 1) and what is being done.
        stop : callable, optional
            Asked often; once it returns True the search ends soon with the best so far.

        Returns
        -------
        BeamExpanderResult
            ``designs``, best first by the median Strehl ratio as built, the spacing set again in
            each build (those with the same ``rank`` are a tie: choose by length, light or pulse
            stretching), each an ``ExpanderDesign``: its parts and gaps, ``measures`` (length,
            transmission, ``as_built``), ``expander`` (the ratio, the Strehl ratio at each
            wavelength, how far the spacing moves for each, the errors it bears, the inner
            focus), ``space_and_pulse``, and ``expander_sentence()``, the same in words.
            ``simple_pair``, the best two simple lenses, to compare with; ``covered``, the
            sentences that say what was searched (with no design: why); ``table()``, a line for
            each design, to print.

            Each design's ``adjustments`` (``AdjustmentAdvice``) says which gap or centring to make
            adjustable, how far and how finely, what that gains as built, and what can be fixed
            (``advice``: in words). ``by_lens_count`` and ``lens_count_advice``: the best design
            with one, two and three lenses, and whether another lens is worth it. To print:
            ``adjustments_table()`` and ``lens_count_table()``.

        Raises
        ------
        ValueError
            If the request makes no sense, ``save_folder`` cannot be made, or no lens of the
            catalogue can be used for it.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> result = bench.find_beam_expander(  # doctest: +SKIP
        ...     4.0, ratio=3.0, wavelengths_nm=[920, 980, 1040]
        ... )
        >>> print(result.table())  # doctest: +SKIP
        >>> _ = bench.open_found_design(result.designs[0])  # doctest: +SKIP
        """
        request = ExpanderRequest(
            beam_in_mm=beam_in_mm,
            beam_profile=beam_profile,
            beam_out_mm=beam_out_mm,
            ratio=ratio,
            wavelengths_nm=as_list(wavelengths_nm),
            longest_mm=longest_mm,
            focus=focus,
            one_spacing=one_spacing,
            ratio_tolerance_percent=ratio_tolerance_percent,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            lens_width_factor=lens_width_factor,
            suppliers=as_list(suppliers),
            preferred_supplier=preferred_supplier,
            preference_margin_percent=preference_margin_percent,
            smallest_diameter_mm=smallest_diameter_mm,
            largest_diameter_mm=largest_diameter_mm,
            any_coating=any_coating,
            leave_out=as_list(leave_out),
            free_space_mm=free_space_mm,
            free_space_at=free_space_at,
            largest_gdd_fs2=largest_gdd_fs2,
            pulse_fs=pulse_fs,
            longest_pulse_fs=longest_pulse_fs,
            pulse_wavelength_nm=pulse_wavelength_nm,
            designs=designs,
            as_built=as_built,
            as_built_builds=as_built_builds,
            adjustments=adjustments,
            build_limits=limits_given(build_errors, BuildLimits()),
        )
        if save_folder is not None:
            save_folder = made_folder(save_folder)  # said now if it cannot be, not minutes later
        result = find_beam_expanders(request, self._catalog, progress, stop)
        if save_folder is not None:
            result.save_projects(save_folder)
        return result

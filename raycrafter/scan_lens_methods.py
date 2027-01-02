"""The ``Bench`` method that searches the catalogue for a scan lens (#593, recipe C).

``Bench`` (``raycrafter.api``) inherits it. As ``find_tube_lens`` (``tube_lens_methods``), it
runs here, in this process, neither uses nor changes the design on the bench, and
``open_found_design`` puts one of the designs it found there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.build_limits import SCANNER_LIMITS, limits_given
from raycrafter.core.scan_lens_request import DEFAULT_SCANNER, ScanLensRequest
from raycrafter.core.scan_lens_result import ScanLensResult
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.core.tube_lens_request import SUPPLIERS, as_list
from raycrafter.core.tube_lens_result import made_folder

if TYPE_CHECKING:
    from raycrafter.lenscatalog.catalog import LensCatalog


class ScanLensMethods:
    """Finding a scan lens among catalogue lenses, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench
        _catalog: LensCatalog

    def find_scan_lens(
        self,
        focal_length_mm: float,
        scanner: str | None = DEFAULT_SCANNER,
        mirror_width_mm: float | None = None,
        field_deg: float | None = None,
        beam_diameter_mm: float = 4.0,
        wavelengths_nm: Sequence[float] = (920.0, 980.0, 1040.0),
        colours_together: bool = False,
        least_mirror_room_mm: float = 18.0,
        most_mirror_distance_mm: float | None = None,
        telecentric_limit_deg: float = 1.0,
        scan_law: str = "f-theta",
        scan_error_limit_percent: float = 3.0,
        focal_tolerance_percent: float = 1.0,
        longest_mm: float | None = None,
        least_room_behind_mm: float | None = None,
        fewest_lenses: int = 2,
        most_lenses: int = 3,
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
        build_errors: Mapping[str, float | str] | None = None,
        flat_field: bool = False,
        largest_bow_um: float | None = None,
        save_folder: str | Path | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> ScanLensResult:
        """Find a scan lens made of catalogue lenses: an even, flat, telecentric field.

        Only the focal length must be given; the rest starts at what an 8 kHz resonant scanner
        with a 4 mm beam needs for two-photon imaging. It takes 1 to 30 minutes, most of it the
        builds of the tolerance analysis for each design, and less with ``as_built=False``.
        The bench is neither used nor changed.

        Parameters
        ----------
        focal_length_mm : float
            Of the scan lens, at the middle wavelength. Every design has it, wherever a gap
            between its lenses can give it.
        scanner : str, optional
            A scanner's part number (``list_scanners``), for its largest scan angle. None: give
            ``field_deg``.
        mirror_width_mm : float, optional
            With ``scanner=None``: the width of its mirror as the beam sees it, at 45 degrees. It cuts
            the edge of a Gaussian beam. Left out, nothing is cut.
        field_deg : float, optional
            The largest angle of the beam to the axis: half the optical scan angle peak to peak.
            By default the scanner's largest (13 for the CRS 8 kHz).
        beam_diameter_mm : float
            Of the collimated beam at the scan mirror.
        wavelengths_nm : sequence of float
            One or more.
        colours_together : bool
            True if the wavelengths form one image at once, in one focus, so that
            lateral colour counts. False if they are used one at a time, the focus set for each:
            what two or all of them do on one plane is then given beside
            (``measures.as_built.in_one_focus``).
        least_mirror_room_mm, most_mirror_distance_mm : float
            How far the middle of the mirror may be from the first glass: the room for the
            scanner and the lens's mount, which is yours to check, and the greatest distance
            (default 1.5 x focal length). Each design says where it wants the mirror
            (``pupil_distance_mm``), and the best often want it as near as they may.
        telecentric_limit_deg : float
            The largest angle to the axis at which the middle of the beam may reach the image.
        scan_law : str
            "f-theta" (the spot moves in step with the mirror: the usual choice, for a resonant
            scanner too once its sine is corrected) or "f-tan-theta" (no distortion).
        scan_error_limit_percent : float
            How far the spot may be from that, in per cent of its height. It is the same in every
            image, so it can be corrected afterwards.
        focal_tolerance_percent : float
            How far from the focal length a design may be where no gap gives it. Its notes then
            say so.
        longest_mm, least_room_behind_mm : float, optional
            The greatest length from the first glass to the image (2.5 x focal length); the least
            distance from the last glass to the image (a quarter of the focal length, and at
            least 15 mm).
        fewest_lenses, most_lenses : int
            2 to 5. Four and five are grown from the best with fewer and take a little longer.
        suppliers : sequence of str
            "Thorlabs", "Edmund Optics" or both.
        preferred_supplier : str, optional
            A design with a lens of the other supplier is listed only if it beats the preferred
            one's best by more than ``preference_margin_percent`` of the Strehl ratio.
        smallest_diameter_mm, largest_diameter_mm : float, optional
            Of the lenses. By default from the width of the light at the first lens to 52 mm.
        any_coating : bool
            False: only parts sold with a coating made for all the wavelengths. True: any part,
            which takes up to 50 minutes; the result's ``other_coatings`` says what they gain.
        leave_out : sequence of str
            Part numbers not to use.
        free_space_mm : float, optional
            A length that stays empty, for a dichroic, a cube or a mount, counted along the axis
            between the nearest glass, rims included. The search looks for the best design with it.
        free_space_at : str
            Where: "before" the first lens, "between" (any two lenses), "behind" the last, or one
            gap: "gap 1", "gap 2".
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
            False to skip each design's tolerance analysis and rank on paper only.
        as_built_builds : int
            The builds of each design's Monte Carlo; a design clearly behind the best after 20
            gets no more.
        adjustments : bool
            False to skip looking for compensators in each design (some 5 s each). It needs
            ``as_built``.
        beam_profile : str
            "gaussian" (a laser beam, its width at 1/e^2) or "uniform", evenly lit up to a sharp edge.
        flat_field : bool
            False (a scanned image of thick tissue): each scan angle is judged in its own
            focus, so that field curvature and tilt do not count as blur, and the bow is said
            beside. True: all on one flat plane, for thin or flat samples.
        largest_bow_um : float, optional
            The most that the focal plane may be curved, in the sample (with an objective of 15 mm
            where yours is not given). Each design's is in ``bow_um``, limit or not.
        build_errors : dict, optional
            How far parts may be off in the simulated builds, plus or minus: ``lens_mm`` (0.15, across the
            axis), ``lens_along_mm`` (0.5; 0.1 in a machined mount), ``tilt_arcmin`` (10), and of
            the scanner ``source_mm`` and ``source_along_mm`` (1 and 1), and
            ``scanner_moves``, how it can be moved once built, by which the designs are ranked:
            "none", "xy" (the default) or "xyz".
        save_folder : str or Path, optional
            Where to save every design as a project (``ScanLensResult.save_projects``).
        progress : callable, optional
            Called with the fraction done (0 to 1) and what is being done.
        stop : callable, optional
            Asked often; once it returns True the search ends soon with the best so far.

        Returns
        -------
        ScanLensResult
            ``designs``, best first by the median Strehl ratio as built (those with the same
            ``rank`` are a tie), each a ``ScanDesign``: its parts, gaps and mirror distance,
            ``measures`` (RayCrafter's own analyses, ``as_built`` among them), ``scan`` (how
            even, flat and telecentric its field is) and ``field_sentence()``, the same in
            words. ``single_achromat``, ``achromat_pair``, ``bought_lens`` and
            ``others_to_buy`` (scan lenses to buy, each at its own focal length, the mirror
            moved from its maker's place only where that helps) to compare with;
            ``covered``, the sentences that say what was searched (with no design: why);
            ``table()``, a line for each design, to print.

            Each design's ``adjustments`` (``AdjustmentAdvice``) says which gap or centring to make
            adjustable, how far and how finely, what that gains as built, and what can be fixed
            (``advice``: in words). ``by_lens_count`` and ``lens_count_advice``: the best design
            with each number of lenses, and whether another lens is worth it. To print:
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
        >>> result = bench.find_scan_lens(50.0)  # doctest: +SKIP
        >>> print(result.table())  # doctest: +SKIP
        >>> _ = bench.open_found_design(result.designs[0])  # doctest: +SKIP
        """
        request = ScanLensRequest(
            focal_length_mm=focal_length_mm,
            scanner=scanner,
            mirror_width_mm=mirror_width_mm,
            field_deg=field_deg,
            beam_diameter_mm=beam_diameter_mm,
            beam_profile=beam_profile,
            wavelengths_nm=as_list(wavelengths_nm),
            colours_together=colours_together,
            least_mirror_room_mm=least_mirror_room_mm,
            most_mirror_distance_mm=most_mirror_distance_mm,
            telecentric_limit_deg=telecentric_limit_deg,
            scan_law=scan_law,
            scan_error_limit_percent=scan_error_limit_percent,
            focal_tolerance_percent=focal_tolerance_percent,
            longest_mm=longest_mm,
            least_room_behind_mm=least_room_behind_mm,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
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
            build_limits=limits_given(build_errors, SCANNER_LIMITS),
            flat_field=flat_field,
            largest_bow_um=largest_bow_um,
        )
        if save_folder is not None:
            save_folder = made_folder(save_folder)  # said now if it cannot be, not minutes later
        result = find_scan_lenses(request, self._catalog, progress, stop)
        if save_folder is not None:
            result.save_projects(save_folder)
        return result

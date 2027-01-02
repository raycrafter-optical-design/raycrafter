"""The ``Bench`` methods that search the catalogue for a tube lens (#593, recipe E).

``Bench`` (``raycrafter.api``) inherits them. The search runs here, in this process, with the
same core function as the agents' background job (``raycrafter.core.tube_lens_search``); it
neither uses nor changes the design on the bench. ``open_found_design`` puts one of the designs
it found on the bench, in a connected window too.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.build_limits import OBJECTIVE_LIMITS, limits_given
from raycrafter.core.tube_lens_request import SUPPLIERS, TubeLensRequest, as_list
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult, made_folder
from raycrafter.core.tube_lens_search import find_tube_lenses

if TYPE_CHECKING:
    from raycrafter.control.tools import DesignTools
    from raycrafter.core.collection_results import FoundDesign as FoundCollectionDesign
    from raycrafter.lenscatalog.catalog import LensCatalog


class TubeLensMethods:
    """Finding a tube lens among catalogue lenses, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench
        _catalog: LensCatalog

        _tools: DesignTools | None

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def find_tube_lens(
        self,
        focal_length_mm: float,
        beam_diameter_mm: float,
        field_deg: float,
        wavelengths_nm: Sequence[float],
        colours_together: bool = True,
        focal_tolerance_percent: float = 1.0,
        pupil_distance_mm: float | None = None,
        longest_mm: float | None = None,
        least_room_behind_mm: float | None = None,
        fewest_lenses: int = 1,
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
        build_errors: Mapping[str, float] | None = None,
        flat_field: bool = True,
        save_folder: str | Path | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> TubeLensResult:
        """Find a tube lens made of 1 to 3 catalogue lenses that is better than one achromat.

        It takes 1 to 11 minutes, most of it the builds of the tolerance analysis for each design,
        and less with ``as_built=False``. The bench is neither used nor changed.

        Parameters
        ----------
        focal_length_mm : float
            Of the tube lens, at the middle wavelength. Every design has it, wherever a gap
            between its lenses can give it.
        beam_diameter_mm : float
            Of the collimated beam at the pupil (the objective's back aperture).
        field_deg : float
            The largest angle of the beam to the axis (half the full field).
        wavelengths_nm : sequence of float
            One or more.
        colours_together : bool
            True if the wavelengths form one image at once, so that lateral colour counts;
            False if they are used one at a time.
        focal_tolerance_percent : float
            How far from the focal length a design may be where no gap gives it (one lens, or
            lenses as close as they go). Its notes then say so. 0 for none of those.
        pupil_distance_mm, longest_mm, least_room_behind_mm : float, optional
            From the pupil to the first lens (default 0.75 x focal length); the greatest length
            from the first glass to the image (1.5 x); the least distance from the last glass
            to the image (0.1 x).
        fewest_lenses, most_lenses : int
            1 to 3.
        suppliers : sequence of str
            "Thorlabs", "Edmund Optics" or both.
        preferred_supplier : str, optional
            A design with a lens of the other supplier is listed only if it beats the preferred
            one's best by more than ``preference_margin_percent`` of the Strehl ratio.
        smallest_diameter_mm, largest_diameter_mm : float, optional
            Of the lenses. By default every lens wide enough for the whole light at the first
            lens, up to 2.2 times that width.
        any_coating : bool
            False: only parts sold with a coating made for all the wavelengths. True: any part,
            which takes up to 15 minutes; the result's ``other_coatings`` says what they gain.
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
        flat_field : bool
            True (a camera): the whole field is judged on one flat plane. False (scanning in thick
            tissue): each angle in its own focus, so that field curvature is not blur.
        build_errors : dict, optional
            How far parts may be off in the simulated builds, plus or minus: ``lens_mm`` (0.15, across the
            axis), ``lens_along_mm`` (0.5; 0.1 in a machined mount), ``tilt_arcmin`` (10), and of
            the objective ``source_mm`` and ``source_along_mm`` (1 and 0.5).
        save_folder : str or Path, optional
            Where to save every design as a project (``TubeLensResult.save_projects``).
        progress : callable, optional
            Called with the fraction done (0 to 1) and what is being done.
        stop : callable, optional
            Asked often; once it returns True the search ends within seconds with the best so
            far.

        Returns
        -------
        TubeLensResult
            ``designs``, best first by the median Strehl ratio as built (those with the same
            ``rank`` are a tie), each a
            ``FoundDesign`` with its parts, gaps and ``measures`` (RayCrafter's own analyses:
            spot, Strehl ratio, field curvature, lateral colour, lengths, transmission,
            ``as_built``); ``single_achromat`` and ``bought_lens`` to compare with; ``covered``,
            the sentences that say what was searched and what was left out (with no design:
            why); ``table()``, a line for each design, to print. ``open_found_design`` puts one on the
            bench.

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
        >>> result = bench.find_tube_lens(  # doctest: +SKIP
        ...     200.0, beam_diameter_mm=20.0, field_deg=3.0, wavelengths_nm=[920, 980, 1040]
        ... )
        >>> print(result.table())  # doctest: +SKIP
        >>> best = result.designs[0]  # doctest: +SKIP
        >>> _ = bench.open_found_design(best)  # doctest: +SKIP
        """
        request = TubeLensRequest(
            focal_length_mm=focal_length_mm,
            beam_diameter_mm=beam_diameter_mm,
            field_deg=field_deg,
            wavelengths_nm=as_list(wavelengths_nm),
            colours_together=colours_together,
            focal_tolerance_percent=focal_tolerance_percent,
            pupil_distance_mm=pupil_distance_mm,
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
            build_limits=limits_given(build_errors, OBJECTIVE_LIMITS),
            flat_field=flat_field,
        )
        if save_folder is not None:
            save_folder = made_folder(save_folder)  # said now if it cannot be, not minutes later
        result = find_tube_lenses(request, self._catalog, progress, stop)
        if save_folder is not None:
            result.save_projects(save_folder)
        return result

    def open_found_design(
        self, design: FoundDesign | FoundCollectionDesign, discard_unsaved: bool = False
    ) -> dict:
        """Put a design that ``find_tube_lens`` or ``find_collection_lenses`` found on
        the bench, in place of what is there, as ``load_project`` does. Returns the design.

        A scan lens, alone or with its tube lens, has its scan mirror on the bench, at the middle
        wavelength; the same with fixed beams at every angle and wavelength, as judged, is a named
        design beside it (``choose_design``).

        A design that has not been saved (``FoundDesign.save_project``) has no project file on
        the bench either. In a connected window it has one, in a temporary folder: save it
        somewhere else to keep it.

        Raises
        ------
        ValueError
            If the bench has unsaved changes and ``discard_unsaved`` is False.
        """
        if design.project_file:
            return self._call(
                "load_project", file_path=design.project_file, discard_unsaved=discard_unsaved
            )
        folder = Path(tempfile.mkdtemp(prefix="raycrafter_found_design_"))
        try:
            file_path = design.save_project(folder / f"{design.safe_name}.raycrafter")
            opened = self._call(
                "load_project", file_path=str(file_path), discard_unsaved=discard_unsaved
            )
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        finally:
            design.project_file = ""  # that one was only to open it
        if self._tools is not None:  # a window's own Save would write to the file, so it stays
            shutil.rmtree(folder, ignore_errors=True)
            self._tools.model.project_path = None
        return opened

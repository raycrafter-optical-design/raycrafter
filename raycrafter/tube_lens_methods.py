"""The ``Bench`` methods that search the catalogue for a tube lens (#593, recipe E).

``Bench`` (``raycrafter.api``) inherits them. The search runs here, in this process, with the
same core function as the agents' background job (``raycrafter.core.tube_lens_search``); it
neither uses nor changes the design on the bench. ``open_found_design`` puts one of the designs
it found on the bench, in a connected window too.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.tube_lens_request import SUPPLIERS, TubeLensRequest
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult
from raycrafter.core.tube_lens_search import find_tube_lenses

if TYPE_CHECKING:
    from raycrafter.lenscatalog.catalog import LensCatalog


class TubeLensMethods:
    """Finding a tube lens among catalogue lenses, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench
        _catalog: LensCatalog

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
        designs: int = 10,
        as_built: bool = True,
        as_built_builds: int = 60,
        save_folder: str | Path | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> TubeLensResult:
        """Find a tube lens made of 1 to 3 catalogue lenses that is better than one achromat.

        It takes 10 to 25 minutes, most of it the tolerance analysis of each design (some 100 s
        for three lenses at three wavelengths), and 2 or 3 minutes with ``as_built=False``. The
        bench is neither used nor changed.

        Parameters
        ----------
        focal_length_mm : float
            Of the tube lens, at the middle wavelength.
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
            How far from the focal length a design may be.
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
            False: only parts sold with a coating made for all the wavelengths.
        leave_out : sequence of str
            Part numbers not to use.
        designs : int
            How many designs to return.
        as_built : bool
            False to skip each design's tolerance analysis and rank on paper only.
        as_built_builds : int
            The builds of each design's Monte Carlo.
        save_folder : str or Path, optional
            Where to save every design as a project (``TubeLensResult.save_projects``).
        progress : callable, optional
            Called with the fraction done (0 to 1) and what is being done.
        stop : callable, optional
            Asked often; once it returns True the search ends soon with the best so far.

        Returns
        -------
        TubeLensResult
            ``designs``, best first by the median Strehl ratio as built, each a
            ``FoundDesign`` with its parts, gaps and ``measures`` (RayCrafter's own analyses:
            spot, Strehl ratio, field curvature, lateral colour, lengths, transmission,
            ``as_built``); ``single_achromat`` and ``bought_lens`` to compare with; ``covered``,
            the sentences that say what was searched and what was left out (with no design:
            why). ``open_found_design`` puts one on the bench.

        Raises
        ------
        ValueError
            If the request makes no sense, or no lens of the catalogue can be used for it.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> result = bench.find_tube_lens(  # doctest: +SKIP
        ...     200.0, beam_diameter_mm=20.0, field_deg=3.0, wavelengths_nm=[920, 980, 1040]
        ... )
        >>> best = result.designs[0]  # doctest: +SKIP
        >>> _ = bench.open_found_design(best)  # doctest: +SKIP
        """
        request = TubeLensRequest(
            focal_length_mm=focal_length_mm,
            beam_diameter_mm=beam_diameter_mm,
            field_deg=field_deg,
            wavelengths_nm=tuple(wavelengths_nm),
            colours_together=colours_together,
            focal_tolerance_percent=focal_tolerance_percent,
            pupil_distance_mm=pupil_distance_mm,
            longest_mm=longest_mm,
            least_room_behind_mm=least_room_behind_mm,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            suppliers=tuple(suppliers),
            preferred_supplier=preferred_supplier,
            preference_margin_percent=preference_margin_percent,
            smallest_diameter_mm=smallest_diameter_mm,
            largest_diameter_mm=largest_diameter_mm,
            any_coating=any_coating,
            leave_out=tuple(leave_out),
            designs=designs,
            as_built=as_built,
            as_built_builds=as_built_builds,
        )
        result = find_tube_lenses(request, self._catalog, progress, stop)
        if save_folder is not None:
            result.save_projects(save_folder)
        return result

    def open_found_design(self, design: FoundDesign, discard_unsaved: bool = False) -> dict:
        """Put a design that ``find_tube_lens`` found on the bench, in place of what is there,
        as ``load_project`` does with its project file (saved to a temporary folder first if
        the design has none yet). Returns the design.

        Raises
        ------
        ValueError
            If the bench has unsaved changes and ``discard_unsaved`` is False.
        """
        if not design.project_file:
            folder = Path(tempfile.mkdtemp(prefix="raycrafter_found_design_"))
            design.save_project(folder / design.safe_name)
        return self._call(
            "load_project", file_path=design.project_file, discard_unsaved=discard_unsaved
        )

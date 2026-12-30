"""The ``Bench`` methods that swap a lens for a better one from the catalogue (#593).

``Bench`` (``raycrafter.api``) inherits them. The search runs here, on a copy of the design, with the
same core function as the agents' background job (``raycrafter.core.lens_swap``); putting a lens
on the bench goes through ``Bench._call``, so it is one undo step in a connected window.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from raycrafter.control.lens_swap_tools import swap_request_for, swap_result_to_plain
from raycrafter.core.design_request import MAGNIFICATION_TOLERANCE_PERCENT, SMALLEST_GAP_MM
from raycrafter.core.lens_swap import find_better_lenses
from raycrafter.core.lens_swap_request import (
    DESIGNS_LISTED,
    PREFERENCE_MARGIN_PERCENT,
    SWAP_BUILDS,
)
from raycrafter.core.lens_swap_result import LensAlternative, LensSwapResult

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class LensSwapMethods:
    """Swapping a lens for a better one, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        def _state(self, field_index: int | None = None) -> OpticalState: ...

    def find_better_lenses(
        self,
        element: int | str,
        task: str | None = None,
        gaps: Sequence[int | str] | None = None,
        magnification: float | None = None,
        longest_mm: float | None = None,
        suppliers: Sequence[str] | None = None,
        preferred_supplier: str | None = None,
        same_kind: bool = False,
        focal_lengths_mm: tuple[float, float] | None = None,
        largest_diameter_mm: float | None = None,
        known_coatings_only: bool = True,
        allow_discontinued: bool = False,
        designs: int = DESIGNS_LISTED,
        builds: int = SWAP_BUILDS,
        magnification_tolerance_percent: float = MAGNIFICATION_TOLERANCE_PERCENT,
        smallest_gap_mm: float = SMALLEST_GAP_MM,
        preference_margin_percent: float = PREFERENCE_MARGIN_PERCENT,
        free_space_mm: float | None = None,
        free_space_at: int | str = "between",
        largest_gdd_fs2: float | None = None,
        pulse_fs: float | None = None,
        longest_pulse_fs: float | None = None,
        pulse_wavelength_nm: float | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> LensSwapResult:
        """Find the catalogue lenses that do best in the place of one lens, either way round, with
        the gaps set again for each. It changes nothing, and takes from half a minute to
        about ten minutes; ``apply_lens_swap`` puts one of them on the bench. Near the
        diffraction limit they are put in order by simulated builds, else by the spot or angle of
        the perfect design.

        Parameters
        ----------
        element : int or str
            The lens: its index or id. One in an assembly, a cylinder, a black box and an
            objective are refused and, where the fields fill the stop, one that is the stop or
            stands in front of it.
        task : str, optional
            "expand", "relay", "focus" or "collimate", as in ``optimise_gaps``; read off the design
            if left out, where that is safe.
        gaps : sequence of int or str, optional
            The gaps that may change, each by the element in front; -1 for the one from the source
            plane. By default the two beside the lens and, to relay or focus, the one to the image
            plane. Every other gap keeps its length.
        magnification, magnification_tolerance_percent, longest_mm, smallest_gap_mm
            As in ``optimise_gaps``; the magnification is by default the one the design has now, if
            it is in focus or collimated.
        suppliers : sequence of str, optional
            Only these suppliers' lenses, by their full names.
        preferred_supplier : str, optional
            Another supplier's lens comes before this one's only if it is better by more than
            ``preference_margin_percent``.
        same_kind : bool
            True for the present lens's kind only, e.g. achromats; that is faster.
        focal_lengths_mm : (float, float), optional
            The shortest and longest focal length, without the sign. By default any where one gap
            changes and there is a magnification to reach, half to twice the present one where more
            do, and within 10 % where there is none to reach.
        largest_diameter_mm : float, optional
            Of the glass.
        known_coatings_only : bool
            True (the default) to leave out parts whose coating's range is not known; they are
            marked otherwise.
        allow_discontinued : bool
            True to try parts that are no longer sold too; they are marked.
        designs : int
            How many lenses to list.
        builds : int
            How many builds of each to simulate, near the diffraction limit; 0 for none: the lenses
            are then in the order of their spots.
        free_space_mm : float, optional
            A length that stays empty, for a dichroic, a cube or a mount, counted along the axis
            between the nearest glass, rims included. The search looks for the best lens with it.
        free_space_at : str
            Where: "before" or "behind" the lens that is swapped, "between" (any two lenses), in one
            gap ("gap 1" is behind the first lens of the design, "gap 2" behind the second), or an
            element's id for the gap behind it. A gap that is not one of ``gaps`` keeps its
            length: too short a one is refused.
        largest_gdd_fs2 : float, optional
            The most group delay dispersion that the glass of the whole design may add, in fs^2:
            how much a short pulse is stretched. Each design's is listed, limit or not. Refused
            where it is not known, as for some black boxes and light guides. A datasheet objective's
            own, or an ideal lens's, is not known and not counted: the result says so, and the limit
            is for the rest alone.
        pulse_fs, longest_pulse_fs : float, optional
            The same limit as pulse lengths (FWHM, Gaussian): in front, and the longest behind.
        pulse_wavelength_nm : float, optional
            Where the dispersion counts. Default: the middle one of the design's wavelengths.
        progress : callable, optional
            Called with the fraction done (0 to 1) and what is being done.
        stop : callable, optional
            Asked before every trial; once it returns True the search ends with the best so far.

        Returns
        -------
        LensSwapResult
            ``designs``, best first, the present lens always among them; ``print(found.table())``
            lists them, ``in_words(design)`` says what one gains and costs, and ``notes()`` what to
            know about them and what was left out.

        Raises
        ------
        ValueError
            If the lens cannot be swapped, or what is asked makes no sense, with the reason.

        Examples
        --------
        >>> bench = Bench()  # doctest: +SKIP
        >>> found = bench.find_better_lenses(1, preferred_supplier="Thorlabs")  # doctest: +SKIP
        >>> found.designs[0].name  # doctest: +SKIP
        'AC254-150-A, turned round'
        >>> bench.apply_lens_swap(found, found.designs[0])  # doctest: +SKIP
        """
        state = copy.deepcopy(self._state())
        request = swap_request_for(
            state,
            element,
            task=task,
            gaps=gaps,
            magnification=magnification,
            magnification_tolerance_percent=magnification_tolerance_percent,
            longest_mm=longest_mm,
            smallest_gap_mm=smallest_gap_mm,
            suppliers=suppliers,
            preferred_supplier=preferred_supplier,
            preference_margin_percent=preference_margin_percent,
            same_kind=same_kind,
            focal_lengths_mm=focal_lengths_mm,
            largest_diameter_mm=largest_diameter_mm,
            known_coatings_only=known_coatings_only,
            allow_discontinued=allow_discontinued,
            designs=designs,
            builds=builds,
            free_space_mm=free_space_mm,
            free_space_at=free_space_at,
            largest_gdd_fs2=largest_gdd_fs2,
            pulse_fs=pulse_fs,
            longest_pulse_fs=longest_pulse_fs,
            pulse_wavelength_nm=pulse_wavelength_nm,
        )
        return find_better_lenses(state, request, progress, stop)

    def apply_lens_swap(self, result: LensSwapResult, found_design: LensAlternative) -> None:
        """Put one of the lenses that ``find_better_lenses`` found on the bench, with its gaps, in
        one step. It takes over the old lens's name, lock, stop, tolerances and medium.

        Parameters
        ----------
        result : LensSwapResult
            The result.
        found_design : LensAlternative
            One of its ``designs``.

        Raises
        ------
        ValueError
            If the design has changed since the search; nothing is changed then.
        """
        plain = swap_result_to_plain(result)
        chosen = plain["designs"][result.designs.index(found_design)]
        self._call(
            "apply_lens_swap",
            element=result.request.element_index,
            found_design=chosen,
            task=plain["task"],
            design=plain["design"],
        )

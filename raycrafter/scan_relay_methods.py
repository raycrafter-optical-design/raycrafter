"""The ``Bench`` method that searches the catalogue for a scan lens and a tube lens together (#593).

``Bench`` (``raycrafter.api``) inherits it. As ``find_tube_lens`` (``tube_lens_methods``), it
runs here, in this process, neither uses nor changes the design on the bench, and
``open_found_design`` puts one of the designs it found there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.build_limits import SCANNER_LIMITS, limits_given
from raycrafter.core.relay_request import RelayRequest
from raycrafter.core.relay_result import RelayResult
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.core.scan_lens_request import DEFAULT_SCANNER
from raycrafter.core.tube_lens_request import SUPPLIERS, as_list
from raycrafter.core.tube_lens_result import made_folder

if TYPE_CHECKING:
    from raycrafter.lenscatalog.catalog import LensCatalog


class ScanRelayMethods:
    """Finding a scan lens and a tube lens together, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench
        _catalog: LensCatalog

    def find_scan_relay(
        self,
        back_aperture_mm: float | None = None,
        objective_focal_mm: float | None = None,
        objective_na: float | None = None,
        objective_angle_deg: float | None = None,
        next_mirror: str | None = None,
        scanner: str | None = DEFAULT_SCANNER,
        mirror_width_mm: float | None = None,
        field_deg: float | None = None,
        beam_diameter_mm: float | None = None,
        magnification: float | None = None,
        wavelengths_nm: Sequence[float] = (920.0, 980.0, 1040.0),
        colours_together: bool = False,
        scan_focal_mm: float | tuple[float, float] | None = None,
        tube_focal_mm: float | tuple[float, float] | None = None,
        least_mirror_room_mm: float = 18.0,
        most_mirror_distance_mm: float | None = None,
        free_space_mm: float | None = None,
        longest_mm: float | None = None,
        wander_limit_percent: float = 3.0,
        fewest_lenses: int = 4,
        most_lenses: int = 6,
        suppliers: Sequence[str] = SUPPLIERS,
        preferred_supplier: str | None = None,
        preference_margin_percent: float = 5.0,
        smallest_diameter_mm: float | None = None,
        largest_diameter_mm: float | None = None,
        any_coating: bool = False,
        leave_out: Sequence[str] = (),
        largest_gdd_fs2: float | None = None,
        pulse_fs: float | None = None,
        longest_pulse_fs: float | None = None,
        pulse_wavelength_nm: float | None = None,
        designs: int = 5,
        as_built: bool = True,
        as_built_builds: int = 30,
        adjustments: bool = True,
        beam_profile: str = "gaussian",
        build_errors: Mapping[str, float | str] | None = None,
        flat_field: bool = False,
        largest_bow_um: float | None = None,
        save_folder: str | Path | None = None,
        progress: Callable[[float, str], None] | None = None,
        stop: Callable[[], bool] | None = None,
    ) -> RelayResult:
        """Find a scan lens and a tube lens TOGETHER, of catalogue lenses, for a laser scanning
        microscope: scan mirror, scan lens, tube lens, objective.

        What one lens does wrong the other can undo, so only the light that arrives at the
        objective is judged, and the result says what that gains at most over a scan lens and a
        tube lens found apart, each by a quicker search than ``find_scan_lens`` and
        ``find_tube_lens``. It takes 6 to 40 minutes, up to 70 with ``any_coating``, nearly all of it
        the search: ``as_built=False`` saves a few. The bench is neither used nor changed.

        Parameters
        ----------
        back_aperture_mm : float, optional
            The diameter of the objective's back aperture. Give this, or ``objective_focal_mm`` and
            ``objective_na``: it is then 2 x focal length x NA.
        objective_angle_deg : float, optional
            The largest angle to the axis at which the objective takes light: half its field
            number over the focal length of its maker's tube lens. A scan beyond it is refused.
        next_mirror : str, optional
            To image the scanner onto the next scanning mirror and not into an objective, as a
            resonant scanner onto a galvo: its part number (``list_scanners()``), or "plain" for
            any other. ``back_aperture_mm`` is then the beam's width on it, and ``free_space_mm``
            the room in front of its middle (18 mm if left out).
        scanner : str or None
            Of ``list_scanners()``, for its largest scan angle. None: give ``field_deg``.
        mirror_width_mm : float, optional
            With ``scanner=None``: the width of its mirror as the beam sees it, at 45 degrees. It cuts
            the edge of a Gaussian beam. Left out, nothing is cut.
        field_deg : float, optional
            The largest angle of the beam to the axis at the mirror: half the optical angle peak
            to peak.
        beam_diameter_mm : float, optional
            At the scan mirror: 4 mm, or the back aperture over ``magnification`` if that is given.
        magnification : float, optional
            The beam at the back aperture over that at the mirror, 1 or more. It fixes the ratio of
            the two focal lengths, not each. If left out, the beam fills the back aperture.
        wavelengths_nm : sequence of float
            One is used at a time, its focus set for it: designs are ranked by the worst. What
            two or all of them do in ONE focus is worked out from the same builds
            (``measures.as_built.in_one_focus``).
        colours_together : bool
            True if they are used at the same time: ranked with ONE focus, and lateral colour counts.
        scan_focal_mm, tube_focal_mm : float or (float, float), optional
            The ranges of the two focal lengths. By default a scan lens of 40 to 60 mm, less where
            the tube lens would be longer than 250 mm; onto a next mirror 60 to 100 mm, less where
            ``longest_mm`` is too short for that.
        least_mirror_room_mm, most_mirror_distance_mm : float
            From the middle of the mirror to the nearest glass (check that the scanner has room),
            and to the first lens (1.6 x the scan lens's focal length).
        free_space_mm : float, optional
            Kept free between the tube lens and the objective's back aperture, for a dichroic: 50 mm.
        longest_mm : float, optional
            From the mirror to the back aperture: a quarter more than two thin lenses need.
        wander_limit_percent : float
            How far the middle of the beam may move on the back aperture over the scan, in per cent
            of its diameter.
        fewest_lenses, most_lenses : int
            Of the two together, 3 to 6: the scan lens has 2 or 3 and the tube lens 1 to 3.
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
        suppliers, preferred_supplier, preference_margin_percent, smallest_diameter_mm,
        largest_diameter_mm, any_coating, leave_out, largest_gdd_fs2, pulse_fs, longest_pulse_fs,
        pulse_wavelength_nm, designs, as_built, as_built_builds, adjustments, save_folder,
        progress, stop
            As for ``find_scan_lens``. ``stop`` ends it soon with the best so far.

        Returns
        -------
        RelayResult
            ``gain``: what searching for both together gains at most, in a sentence. ``designs``: best
            first, each with ``relay`` (magnification, wander, lateral colour, lengths) and
            ``light_sentence()``. Where the beam keeps its width the best relay whose second half is
            the first turned round is one of them, as one more than ``designs`` asks for if need be:
            ``symmetric`` is that design, and ``symmetry`` says what symmetry costs;
            ``apart``, the best two found apart; ``bought_lens`` and
            ``others_to_buy``, pairs to buy, each at its own magnification; ``plossls``, the best two
            Plossl pairs of achromats; ``scan_lens_twice`` and ``other_scan_lenses_twice``, where the
            beam keeps its width, a scan lens to buy and the same turned round behind it, and
            ``bought_twice``, how that compares, in a sentence; ``covered``, what was
            searched and what was not. To print: ``table()`` (scan lens / tube lens),
            ``lens_count_table()``, ``adjustments_table()``. ``open_found_design`` puts one on the
            bench: the source plane is the middle of the scan mirror, and an ideal lens stands at
            the back aperture for the objective, or the next mirror stands there, at rest.

        Raises
        ------
        ValueError
            If the request makes no sense, ``save_folder`` cannot be made, or no lens of the
            catalogue can be used for it.

        Example
        -------
        >>> from raycrafter import Bench
        >>> bench = Bench(empty=True)
        >>> result = bench.find_scan_relay(back_aperture_mm=20.0)  # doctest: +SKIP
        >>> print(result.table())  # doctest: +SKIP
        >>> _ = bench.open_found_design(result.designs[0])  # doctest: +SKIP

        A resonant scanner onto a galvo, 1 : 1:

        >>> result = bench.find_scan_relay(  # doctest: +SKIP
        ...     back_aperture_mm=4.0, beam_diameter_mm=4.0, next_mirror="GVS001", most_lenses=4
        ... )
        """
        request = RelayRequest(
            back_aperture_mm=back_aperture_mm,
            objective_focal_mm=objective_focal_mm,
            objective_na=objective_na,
            objective_angle_deg=objective_angle_deg,
            next_mirror=next_mirror,
            scanner=scanner,
            mirror_width_mm=mirror_width_mm,
            field_deg=field_deg,
            beam_diameter_mm=beam_diameter_mm,
            beam_profile=beam_profile,
            magnification=magnification,
            wavelengths_nm=as_list(wavelengths_nm),
            colours_together=colours_together,
            scan_focal_mm=None if scan_focal_mm is None else as_list(scan_focal_mm),
            tube_focal_mm=None if tube_focal_mm is None else as_list(tube_focal_mm),
            least_mirror_room_mm=least_mirror_room_mm,
            most_mirror_distance_mm=most_mirror_distance_mm,
            free_space_mm=free_space_mm,
            longest_mm=longest_mm,
            wander_limit_percent=wander_limit_percent,
            fewest_lenses=fewest_lenses,
            most_lenses=most_lenses,
            suppliers=as_list(suppliers),
            preferred_supplier=preferred_supplier,
            preference_margin_percent=preference_margin_percent,
            smallest_diameter_mm=smallest_diameter_mm,
            largest_diameter_mm=largest_diameter_mm,
            any_coating=any_coating,
            leave_out=as_list(leave_out),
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
        result = find_scan_relays(request, self._catalog, progress, stop)
        if save_folder is not None:
            result.save_projects(save_folder)
        return result

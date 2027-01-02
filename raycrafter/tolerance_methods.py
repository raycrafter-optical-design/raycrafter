"""The ``Bench`` methods for tolerancing (#252): the design's tolerance set, the tolerance
analysis, "what if" builds and the report.

``Bench`` (``raycrafter.api``) inherits them. The tolerance set is read and changed through
``Bench._call``, so it is the window's when connected. The analyses run here, on a copy of
the design, with the same core functions as the window's report and the agents' tools
(``raycrafter.core.tolerance_analyses``, ``raycrafter.core.tolerance_advice``).

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> _ = bench.add_lens("AC254-100-A")
>>> _ = bench.set_field(0, diameter_mm=8.0, wavelength_nm=633.0)
>>> _ = bench.add_field(angle_deg=2.0)
>>> _ = bench.autofocus()
>>> result = bench.tolerance_analysis(monte_carlo_builds=20)  # doctest: +SKIP
>>> bench.tolerance_advice(result).quality  # doctest: +SKIP
'excellent'
>>> what_if = bench.what_if({0: {"decentre_y_mm": 0.08, "tilt_x_deg": 2.0}})
>>> what_if["worst_strehl_change"] < 0.0, round(what_if["axis_image_shift_um"])
(True, ...)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.perturbation import errors_from_plain
from raycrafter.core.tolerance_advice import ToleranceAdvice, advise
from raycrafter.core.tolerance_analyses import (
    ToleranceResult,
    evaluate_errors,
    run_tolerance_analysis,
)
from raycrafter.core.tolerances import with_tolerances
from raycrafter.report.tolerance_report import build_tolerance_report

if TYPE_CHECKING:
    from raycrafter.core.state import OpticalState


class ToleranceMethods:
    """The tolerance set, analysis and report, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        def _state(self, field_index: int | None = None) -> OpticalState: ...

    def tolerances(self) -> dict:
        """The design's tolerance set, every lens's and mirror's tolerances resolved with their basis
        (see the agent tool ``get_tolerances``)."""
        return self._call("get_tolerances")

    def set_tolerances(self, **settings) -> dict:
        """Change the design's saved tolerance set: ``mount`` ("thorlabs_parts", the default,
        or "custom_machined": ``raycrafter.core.mount_presets``) or
        ``decentre_mm``, ``tilt_deg``, ``gap_mm`` (the mounting tolerances),
        ``compensator_gaps`` (element indices), ``auto_pick_gap``,
        ``included_tolerances``, ``monte_carlo_builds``, ``seed``, ``wavelengths_nm``,
        ``strehl_drop``, how far mirrors' angles are left off after coarse and after fine
        alignment (``mirror_coarse_tilt_deg``, ``mirror_fine_tilt_deg``), the source's
        placing, ``source_decentre_mm``, ``source_tilt_deg``
        and ``source_gap_mm``, and the tilt of a mirror that sends the light back,
        ``return_mirror_tilt_deg`` (see ``raycrafter.core.tolerances.set_tolerances``). Returns
        ``tolerances()``.

        Raises
        ------
        ValueError
            For a value out of range or an unknown mount; nothing is changed then.
        """
        return self._call("set_tolerances", **settings)

    def set_element_tolerances(self, element: int | str, reset: bool = False, **values) -> dict:
        """Give one lens (index or id) its own tolerances: ``decentre_mm``, ``tilt_deg``,
        ``gap_mm``, ``focal_length_percent``, ``centre_thickness_mm``, ``wedge_deg``,
        ``turn_deg`` (a cylindrical or rectangular lens's, about the axis). With ``reset`` its
        own values are cleared first. The mirror that sends the light back
        (``send_light_back``) has ``tilt_deg`` alone. Returns ``tolerances()``."""
        return self._call("set_element_tolerances", element=element, reset=reset, **values)

    def open_tolerance_report(self, include_builds: bool = False) -> dict:
        """The tolerance report open in the window, as the agent tool
        ``get_open_tolerance_report`` gives it: ``report_open``, ``stale`` (the design has
        changed since) and ``result`` (the numbers of ``run_tolerance_analysis``). Connected
        only: a headless ``Bench`` has no window, so ``report_open`` is False (keep the
        ``tolerance_analysis`` result you made yourself). ``include_builds`` adds every
        build's values."""
        return self._call("get_open_tolerance_report", include_builds=include_builds)

    def tolerance_analysis(
        self,
        monte_carlo: bool = True,
        progress: Callable[[float, str], None] | None = None,
        element_tolerances: Mapping[int, Mapping[str, float | None]] | None = None,
        **settings,
    ) -> ToleranceResult:
        """Run the tolerance analysis of the design (``raycrafter.core.tolerance_analyses``).

        It uses the design's saved tolerance set, changed for this run only by ``settings``
        (keywords of ``set_tolerances``) and ``element_tolerances`` (by element index,
        keywords of ``set_element_tolerances``). The result has ``sensitivity`` (``ranked()``
        for the costliest first), ``holder_limits``, ``monte_carlo``, ``nominal`` and more;
        ``to_dict()`` gives it all in plain numbers, and ``tolerance_advice`` the verdict.

        Parameters
        ----------
        monte_carlo : bool
            False to leave out the Monte Carlo, which takes most of the time.
        progress : callable, optional
            Called with the fraction done (0 to 1) and what is being done.

        Raises
        ------
        ValueError
            If the design cannot be toleranced, or a setting is out of range.
        """
        state = with_tolerances(self._state(), settings, element_tolerances)
        return run_tolerance_analysis(state, progress, monte_carlo)

    def tolerance_advice(self, result: ToleranceResult) -> ToleranceAdvice:
        """The verdict of a tolerance analysis: quality of a build, what each holder needs,
        how much to shim (``raycrafter.core.tolerance_advice``)."""
        return advise(result)

    def what_if(
        self,
        errors: Mapping[int, Mapping[str, float]],
        compensator_gaps: list[int] | None = None,
    ) -> dict:
        """One build with the given errors (by element index, the names of
        ``raycrafter.core.perturbation.ERROR_KINDS``), against the design, both with the same
        compensators (by default those of the saved set; [] for refocus alone). See the agent
        tool ``evaluate_errors`` for the result."""
        return evaluate_errors(self._state(), errors_from_plain(errors), compensator_gaps)

    def write_tolerance_report(
        self, path: str | Path, result: ToleranceResult | None = None, title: str = ""
    ) -> Path:
        """Write the tolerance report (a self-contained HTML page) of ``result``, or of a new
        analysis with the saved set if none is given; returns the path."""
        target = Path(path).expanduser()
        if result is None:
            result = self.tolerance_analysis()
        target.write_text(build_tolerance_report(result, title, self._state()), encoding="utf-8")
        return target

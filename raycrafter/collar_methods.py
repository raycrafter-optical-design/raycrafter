"""The ``Bench`` method for a microscope objective's correction collar.

``Bench`` (``raycrafter.api``) inherits it, so a script calls it on a bench. It is kept apart
from ``raycrafter.api`` to keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> objective = bench.add_lens("Cousa (published lenses)")
>>> bench.set_correction_collar(0, cover_glass_mm=0.5)
>>> bench.elements[0].correction_collar["gap_mm"]
5.7703
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference


class CollarMethods:
    """Turning a correction collar, for ``Bench`` to inherit.

    It goes through ``Bench._call``, so it works the same on a headless bench and on one
    connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def set_correction_collar(
        self,
        element: int | str,
        cover_glass_mm: float | None = None,
        gap_mm: float | None = None,
        for_bench: bool = False,
    ) -> dict | None:
        """Turn the correction collar of an objective that has one (``ElementInfo.correction_collar``).
        Give one of the three settings.

        Parameters
        ----------
        element : int or str
            The objective's index or id.
        cover_glass_mm : float, optional
            Turn it to its mark for this much glass, 0 to 1 mm: the best gap with 0.35 mm of water
            behind the glass at 920 nm.
        gap_mm : float, optional
            The gap inside the objective, 5.4 to 6.0 mm.
        for_bench : bool
            Find the best gap for the glass and water on the bench, and focus again by moving
            everything behind the objective.

        Returns
        -------
        dict or None
            With ``for_bench``, what was found: ``gap_mm``, ``cover_glass_mm``, ``sample_moved_mm``,
            ``rms_waves``, ``rms_waves_before``, ``is_at_end_of_range`` and ``text``.

        Raises
        ------
        ValueError
            If the element has no collar, the setting is out of range, there is no room, or no best
            setting can be found. Nothing changes then.
        """
        numbers = {"cover_glass_mm": cover_glass_mm, "gap_mm": gap_mm}
        answer = self._call(
            "set_correction_collar",
            element=plain_reference(element),
            for_bench=bool(for_bench),
            **{name: float(value) for name, value in numbers.items() if value is not None},
        )
        return answer.get("collar_result")

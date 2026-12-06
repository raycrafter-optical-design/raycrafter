"""The ``Bench`` methods for the aperture stop.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> iris = bench.add_aperture(diameter_mm=4.0)
>>> bench.set_stop(iris.index)
>>> bench.set_fields_fill_stop(True)
>>> bench.stop_index
1
>>> info = bench.stop_info()
>>> info.warnings, info.fields[0]["diameter_mm"] > 4.0
([], True)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference


@dataclass(frozen=True)
class StopInfo:
    """A snapshot of the aperture stop and what filling it does.

    Attributes
    ----------
    element_index : int or None
        The element that is the stop.
    fields_fill_stop : bool
        Whether the fields are aimed to fill it.
    stop_fill_fraction : float
        The fraction of its radius they fill.
    fields : list of dict
        While they are: per field, ``fills_stop`` and what the stop sets (``diameter_mm``
        and ``offset_mm`` for a beam, ``numerical_aperture`` for an object point).
    clipped_by_element : int or None
        The element that cuts the on-axis light before the stop does.
    warnings : list of str
        The troubles in words; empty if there are none.
    """

    element_index: int | None
    fields_fill_stop: bool
    stop_fill_fraction: float
    fields: list[dict]
    clipped_by_element: int | None
    warnings: list[str]


class StopMethods:
    """Choosing the aperture stop and filling it, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    @property
    def stop_index(self) -> int | None:
        """The index of the element that is the aperture stop, or None."""
        return self._call("get_design")["stop"]["element_index"]

    def stop_info(self) -> StopInfo:
        """The stop, and what filling it does to each field."""
        return StopInfo(**self._call("get_stop"))

    def set_stop(self, element: int | str | None = None) -> None:
        """Make a lens or aperture the aperture stop; with None, have none.

        An open aperture is set to its present size as it becomes the stop. Nothing changes
        in the results until the fields are made to fill the stop.

        Raises
        ------
        ValueError
            If there is no such element.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_stop(0)
        >>> bench.stop_index
        0
        """
        if element is None:
            self._call("set_stop")
        else:
            self._call("set_stop", element=plain_reference(element))

    def set_fields_fill_stop(self, fill: bool = True) -> None:
        """Aim every field's rays to fill the stop, or launch them as typed.

        Raises
        ------
        ValueError
            If ``fill`` is True and no stop has been chosen.
        """
        self._call("set_fields_fill_stop", fill=bool(fill))

    def set_stop_fill_fraction(self, fraction: float) -> None:
        """Make the fields' rays fill this fraction of the stop's radius, from 0.05 to 1.

        It takes effect while the fields fill the stop (``set_fields_fill_stop``): beams
        are that fraction as wide there as filling it gives, and the f-number
        grows as 1 / fraction (it follows the beam that gets through).

        Raises
        ------
        ValueError
            If the fraction is out of range.

        Example
        -------
        >>> bench = Bench()
        >>> bench.set_stop_fill_fraction(0.5)
        >>> bench.stop_info().stop_fill_fraction
        0.5
        """
        self._call("set_stop_fill_fraction", fraction=float(fraction))

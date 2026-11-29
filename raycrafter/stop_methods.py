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
>>> info.warnings, round(info.fields[0]["diameter_mm"], 0) > 4.0
([], True)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


@dataclass(frozen=True)
class StopInfo:
    """A snapshot of the aperture stop and what filling it does.

    Attributes
    ----------
    element_index : int or None
        The element that is the stop.
    fields_fill_stop : bool
        Whether the fields are aimed to fill it.
    fields : list of dict
        While they are: per field, ``fills_stop`` and what the stop sets (``diameter_mm``
        and ``offset_mm`` for a beam, ``numerical_aperture`` for an object point).
    clipped_by_element : int or None
        The element that cuts the on-axis light before the stop does.
    clipped_by_mount : int or None
        The mount whose bore does, if it is a mount that cuts it.
    warnings : list of str
        The troubles in words; empty if there are none.
    """

    element_index: int | None
    fields_fill_stop: bool
    fields: list[dict]
    clipped_by_element: int | None
    clipped_by_mount: int | None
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

    def set_stop(self, element_index: int | None = None) -> None:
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
        if element_index is None:
            self._call("set_stop")
        else:
            self._call("set_stop", element_index=int(element_index))

    def set_fields_fill_stop(self, fill: bool = True) -> None:
        """Aim every field's rays to fill the stop, or launch them as typed.

        Raises
        ------
        ValueError
            If ``fill`` is True and no stop has been chosen.
        """
        self._call("set_fields_fill_stop", fill=bool(fill))

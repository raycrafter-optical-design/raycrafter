"""The ``Bench`` method that reads what the window's searches for lenses have found (#608).

``Bench`` (``raycrafter.api``) inherits it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


class SearchResultsMethods:
    """Reading the window's search results, for ``Bench`` to inherit."""

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    def open_search_results(
        self,
        search: str | None = None,
        include_curves: bool = False,
        include_past: bool = False,
    ) -> dict:
        """What the window's lens optimiser and "Optimise several gaps" have found, as the agent tool
        ``get_open_search_results`` gives it. Nothing is run. A ``Bench`` that is not connected has no
        window, so only the past searches can be read there.

        Parameters
        ----------
        search : str, optional
            Which one's result to give: the ``search`` or the ``id`` of an entry of ``available``. By
            default what is on the screen, or else the newest.
        include_curves : bool
            True to give each design's figure by angle or wavelength too.
        include_past : bool
            True to list also the searches saved on this computer.

        Returns
        -------
        dict
            ``results_open``, ``running``, ``failed`` and ``available``; with a result also
            ``values``, ``stale`` and ``report``.
        """
        return self._call(
            "get_open_search_results",
            search=search,
            include_curves=include_curves,
            include_past=include_past,
        )

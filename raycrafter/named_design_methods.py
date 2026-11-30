"""The ``Bench`` methods for named designs: variants kept with the design, to switch between
and compare (#81).

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> bench.save_design("Achromat")
>>> bench.replace_lens(0, "LA1131-A")  # doctest: +SKIP
>>> bench.save_design("Singlet", note="plano-convex")  # doctest: +SKIP
>>> bench.write_comparison("compare.html", open_in_browser=True)  # doctest: +SKIP
"""

from __future__ import annotations

import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from raycrafter.core.state import state_from_dict
from raycrafter.report.comparison import ComparedDesign, build_comparison_html


@dataclass(frozen=True)
class DesignInfo:
    """A named design: its name and note, and whether it is the current one: the one the bench
    is, or came from and has been edited since."""

    name: str
    note: str
    is_current: bool


class NamedDesignMethods:
    """Named designs, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    @property
    def designs(self) -> list[DesignInfo]:
        """The named designs kept with the design, in order."""
        listing = self._call("list_designs")
        return [
            DesignInfo(each["name"], each["note"], each["name"] == listing["current"])
            for each in listing["designs"]
        ]

    @property
    def design_is_edited(self) -> bool:
        """True if the bench has changed since it was last kept as, or taken from, a design."""
        return bool(self._call("list_designs")["edited"])

    def save_design(self, name: str, note: str | None = None, overwrite: bool = False) -> None:
        """Keep the bench as a named design, saved with the project.

        Raises
        ------
        ValueError
            If the name is empty or taken (unless ``overwrite``, which replaces that design).
        """
        self._call("save_design", name=name, note=note, overwrite=overwrite)

    def choose_design(self, name: str) -> None:
        """Put a named design on the bench; unkept changes to the bench are lost.

        Raises
        ------
        ValueError
            If there is no such design.
        """
        self._call("choose_design", name=name)

    def edit_design(self, name: str, new_name: str | None = None, note: str | None = None) -> None:
        """Rename a named design, or change its note."""
        self._call("edit_design", name=name, new_name=new_name, note=note)

    def remove_design(self, name: str) -> None:
        """Forget a named design; the bench is not changed."""
        self._call("remove_design", name=name)

    def write_comparison(self, file_path: str | Path, open_in_browser: bool = False) -> Path:
        """Write a page comparing every named design side by side, and return where it went.

        One column per design; plots in a row share their scales. See
        ``raycrafter.report.comparison``.

        Raises
        ------
        ValueError
            If there are no named designs.
        """
        designs = [
            ComparedDesign(each["name"], each["note"], state_from_dict(each["state"]))
            for each in self._call("get_named_design_states")["designs"]
        ]
        page_path = Path(file_path).expanduser().resolve()
        page_path.write_text(build_comparison_html(designs), encoding="utf-8")
        if open_in_browser:
            webbrowser.open(page_path.as_uri())
        return page_path

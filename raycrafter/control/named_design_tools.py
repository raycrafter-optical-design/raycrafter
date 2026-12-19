"""The agent tools for named designs: variants of the design kept with it, to switch between
and compare (#81).

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.model import OpticalModel
from raycrafter.core.state import state_to_dict
from raycrafter.report.comparison import summary_rows


class NamedDesignTools:
    """Keeping, choosing and comparing named designs, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def list_designs(self) -> dict:
        """The named designs kept with this one, in order, and which the bench is.

        ``current`` is the named design on the bench (null if none); ``edited`` is true if the
        bench has changes that no design has yet. ``current`` takes them when another design
        is chosen or the project is saved.
        """
        return {
            "designs": [
                {"name": design.name, "note": design.note} for design in self.model.named_designs
            ],
            "current": self.model.current_design(),
            "edited": self.model.design_is_edited(),
        }

    def save_design(self, name: str, note: str | None = None, overwrite: bool = False) -> dict:
        """Keep the bench as a named design. With overwrite, a design of that name is
        replaced by the bench (its note too, if one is given); without, the name must be
        new. Kept in the project file when it is saved."""
        names = [design.name for design in self.model.named_designs]
        if name.strip() in names:
            if not overwrite:
                raise ValueError(f"There is already a design called {name!r}: set overwrite")
            self.model.update_named_design(name.strip())
            if note is not None:
                self.model.edit_named_design(name.strip(), name, note)
        else:
            self.model.add_named_design(name, note or "")
        return self.list_designs()

    def choose_design(self, name: str) -> dict:
        """Put a named design on the bench. The design left keeps its changes; a bench that
        is no design's is replaced (keep it first with save_design)."""
        self.model.choose_named_design(name)
        return self.get_design()

    def edit_design(self, name: str, new_name: str | None = None, note: str | None = None) -> dict:
        """Rename a named design, or change its note."""
        design = next((each for each in self.model.named_designs if each.name == name), None)
        if design is None:
            raise ValueError(f"There is no design called {name!r}")
        self.model.edit_named_design(
            name, name if new_name is None else new_name, design.note if note is None else note
        )
        return self.list_designs()

    def remove_design(self, name: str) -> dict:
        """Forget a named design. The bench is not changed."""
        self.model.remove_named_design(name)
        return self.list_designs()

    def compare_designs(self) -> dict:
        """The main readouts of every named design side by side (focal lengths, f-number,
        the selected field's RMS spot radius, ...), as text. get_plot draws one design: choose
        it first. A person can open the comparison page from the window."""
        return {
            "designs": [
                {"name": design.name, "readouts": summary_rows(design.state)}
                for design in self.model.designs_as_shown()
            ]
        }

    def get_named_design_states(self) -> dict:
        """Every named design in full, for the Python API to compare (not offered to agents)."""
        return {
            "designs": [
                {"name": design.name, "note": design.note, "state": state_to_dict(design.state)}
                for design in self.model.designs_as_shown()
            ]
        }

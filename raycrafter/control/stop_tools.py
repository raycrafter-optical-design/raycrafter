"""The agent tools for the aperture stop.

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import stop_warnings
from raycrafter.core.state import OpticalState
from raycrafter.core.stop import stop_index


def stop_properties(state: OpticalState) -> dict:
    """Which element is the stop (null if none) and whether the fields fill it."""
    return {
        "element_index": stop_index(state),
        "fields_fill_stop": state.fields_fill_stop,
        "stop_fill_fraction": state.stop_fill_fraction,
    }


class StopTools:
    """Choosing the aperture stop and filling it, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def get_stop(self) -> dict:
        """The aperture stop, and what filling it does to each field.

        While the fields fill the stop, each entry of ``fields`` has what the stop sets: a
        beam's ``diameter_mm`` and ``offset_mm`` at the source plane, or an object point's
        ``numerical_aperture``; ``fills_stop`` is false for a field that cannot, which is
        launched as typed. ``clipped_by_element`` is the element that cuts the on-axis light
        before the stop does (null if none), and ``warnings`` says both in words.
        """
        state = self.model.state
        values = self.model.trace_fast().stop_values
        clipped_by = self.model.stop_clipped_by()
        fields = []
        for index, each in enumerate(values):
            entry: dict = {"field_index": index, "fills_stop": each is not None}
            if each is not None:
                for name in ("diameter_mm", "offset_mm", "numerical_aperture"):
                    value = getattr(each, name)
                    if value is not None:
                        entry[name] = round(value, 5)
            fields.append(entry)
        return {
            **stop_properties(state),
            "fields": fields,
            "clipped_by_element": clipped_by,
            "warnings": stop_warnings(state, values, clipped_by),
        }

    def set_stop(self, element: int | str | None = None) -> dict:
        """Make a lens or aperture the aperture stop; without ``element``, have none.

        There is one stop at most. An open aperture is set to its present size as it becomes
        the stop, and cannot be opened while it is. Choosing a stop changes no results until
        the fields are made to fill it (``set_fields_fill_stop``).
        """
        self.model.set_stop(None if element is None else self.model.state.element_index(element))
        return self.get_design()

    def set_fields_fill_stop(self, fill: bool = True) -> dict:
        """Aim every field's rays to fill the stop (or, with false, launch them as typed).

        A beam keeps its angle and vergence, and the stop sets its offset and diameter; an
        object point keeps its position, and the stop sets its cone. The chief ray passes
        through the centre of the stop. A stop must have been chosen (``set_stop``).
        """
        self.model.set_fields_fill_stop(bool(fill))
        return self.get_design()

    def set_stop_fill_fraction(self, fraction: float) -> dict:
        """Make the fields' rays fill this fraction of the stop's radius (0.05 to 1; 1 is all).

        It takes effect while the fields fill the stop (``set_fields_fill_stop``): a beam's
        diameter at the source plane, or an object point's cone, is then that fraction of
        what filling the stop gives, and the f-number grows as 1 / fraction (it follows the
        beam that gets through). Zemax's pupil for an imported file may be smaller than the stop
        it is aimed at: this matches it.
        """
        self.model.set_stop_fill_fraction(float(fraction))
        return self.get_design()

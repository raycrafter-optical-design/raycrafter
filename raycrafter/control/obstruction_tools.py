"""The agent tools for obstructions (#374): an opaque body across the beam, such as the
secondary mirror of a reflecting telescope, held by spider vanes.

``DesignTools`` (``raycrafter.control.tools``) inherits it. It is kept apart from that
module to keep it a manageable size. The rules and limits are those of
``raycrafter.core.obstructions``; a refused request raises its ``ValueError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core.model import OpticalModel


class ObstructionTools:
    """Adding and setting obstructions, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

        def _place(self, new_element, front_z_mm: float, no_room_message: str) -> dict: ...

    @says_where_medium_ends
    def add_obstruction(
        self,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
        centre_x_mm: float | None = None,
        centre_y_mm: float | None = None,
        vane_count: int | None = None,
        vane_width_mm: float | None = None,
        vane_angle_deg: float | None = None,
        label: str | None = None,
    ) -> dict:
        """Put an obstruction after the last element; see insert_obstruction.

        An obstruction is an opaque body across the beam, such as a telescope's secondary
        mirror seen from the front, held by spider vanes. It blocks the light that meets it and
        nothing else. ``shape`` is "round" (the default), "ellipse" or "rectangle";
        ``diameter_mm`` sizes a round body, ``width_mm`` (along x) and ``height_mm`` (along y)
        an ellipse or a rectangle; each is 0 to 1000 mm (0: no body, vanes only; defaults 3,
        3 and 3). ``centre_x_mm`` and ``centre_y_mm`` put the body off the axis (default 0).
        ``vane_count`` vanes (0 to 12, default 4) of ``vane_width_mm`` (default 1) run outwards
        from the body's centre without end, evenly spaced, the first at ``vane_angle_deg`` from
        +x towards +y (default 45, an "x", so that the ray fans along x and y run between
        them). Settings left out keep their defaults. ``label`` names it.

        An obstruction is never the aperture stop or the back aperture. Like an aperture it
        has no thickness, so it may go into a locked gap or inside an assembly. Chief rays and
        the other reference rays (field curvature, distortion, the f-number) pass it, as in
        Zemax; the light is blocked. The result includes ``new_element_index``.
        """
        settings = _given(
            shape=shape,
            diameter_mm=diameter_mm,
            width_mm=width_mm,
            height_mm=height_mm,
            centre_x_mm=centre_x_mm,
            centre_y_mm=centre_y_mm,
            vane_count=vane_count,
            vane_width_mm=vane_width_mm,
            vane_angle_deg=vane_angle_deg,
            label=label,
        )
        self.model.add_obstruction(**settings)
        return {**self.get_design(), "new_element_index": len(self.model.state.elements) - 1}

    @says_where_medium_ends
    def insert_obstruction(
        self,
        z_mm: float,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
        centre_x_mm: float | None = None,
        centre_y_mm: float | None = None,
        vane_count: int | None = None,
        vane_width_mm: float | None = None,
        vane_angle_deg: float | None = None,
        label: str | None = None,
    ) -> dict:
        """Put an obstruction at ``z_mm``, into the free position nearest it (it may be in
        front of or between lenses, and in a locked gap or an assembly, moving nothing). The
        settings are as for ``add_obstruction``, which see. The result includes
        ``new_element_index``.
        """
        settings = _given(
            shape=shape,
            diameter_mm=diameter_mm,
            width_mm=width_mm,
            height_mm=height_mm,
            centre_x_mm=centre_x_mm,
            centre_y_mm=centre_y_mm,
            vane_count=vane_count,
            vane_width_mm=vane_width_mm,
            vane_angle_deg=vane_angle_deg,
            label=label,
        )
        new_obstruction = self.model.make_obstruction(z_mm, **settings)
        return self._place(new_obstruction, float(z_mm), "An obstruction does not fit anywhere")

    def set_obstruction(
        self,
        element: int | str,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
        centre_x_mm: float | None = None,
        centre_y_mm: float | None = None,
        vane_count: int | None = None,
        vane_width_mm: float | None = None,
        vane_angle_deg: float | None = None,
        label: str | None = None,
    ) -> dict:
        """Change an obstruction's settings; the ones left out (null) stay as they are.

        ``element`` is the obstruction's index or id. The settings, and their limits, are
        those of ``add_obstruction``. The sizes of the shapes not in use are kept, so changing
        the shape back restores them. ``label`` "" removes the name. Nothing changes if a
        setting is refused.
        """
        element_index = self._element_index(element)
        settings = _given(
            shape=shape,
            diameter_mm=diameter_mm,
            width_mm=width_mm,
            height_mm=height_mm,
            centre_x_mm=centre_x_mm,
            centre_y_mm=centre_y_mm,
            vane_count=vane_count,
            vane_width_mm=vane_width_mm,
            vane_angle_deg=vane_angle_deg,
            label=label,
        )
        self.model.set_obstruction(element_index, **settings)
        return self.get_design()


def _given(**settings: object) -> dict:
    """The settings that were given: those that are not None (None means "leave as it is")."""
    return {name: value for name, value in settings.items() if value is not None}

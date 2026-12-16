"""The ``Bench`` methods for obstructions (#374): an opaque body across the beam, such as a
telescope's secondary mirror seen from the front, held by spider vanes.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. An
obstruction is an element of the bench like an aperture, so the methods for moving, deleting,
gaps and assemblies work on it too. The rules and limits are those of
``raycrafter.core.obstructions``.

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> _ = bench.add_paraxial_lens(100.0)
>>> shadow = bench.insert_obstruction(10.0, diameter_mm=4.0, vane_count=3)
>>> shadow.kind, shadow.index, shadow.diameter_mm, shadow.vane_count
('obstruction', 0, 4.0, 3)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.state import plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo


class ObstructionMethods:
    """Adding and setting obstructions, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

        def element(self, element: int | str) -> ElementInfo: ...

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
    ) -> ElementInfo:
        """Put an obstruction just behind the last element and return its snapshot.

        It blocks the light that meets its body or its vanes, and nothing else. It is never
        the aperture stop or the back aperture; like an aperture it has no thickness, so it may
        go into a locked gap or an assembly. Chief rays and the other reference rays (field
        curvature, distortion, the f-number) pass it, as in Zemax.

        Parameters
        ----------
        shape : str, optional
            "round" (the default), "ellipse" or "rectangle".
        diameter_mm : float, optional
            Of a round body, 0 to 1000 mm (0: no body, vanes only); 3 by default.
        width_mm, height_mm : float, optional
            Of an ellipse or a rectangle, along x and along y (3 and 3 by default).
        centre_x_mm, centre_y_mm : float, optional
            Where the body's centre is, off the axis (0 by default).
        vane_count : int, optional
            Spider vanes, 0 to 12 (4 by default), evenly spaced, running outwards from the
            body's centre without end.
        vane_width_mm : float, optional
            Their width (1 mm by default).
        vane_angle_deg : float, optional
            The first vane's direction, from +x towards +y (45 by default: an "x", so that the
            ray fans along x and y run between the vanes).
        label : str, optional
            A name for it.

        Raises
        ------
        ValueError
            If a setting is outside its limits or the shape is unknown.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> bench.add_obstruction(shape="rectangle", width_mm=6.0, vane_count=0).shape
        'rectangle'
        """
        settings = _settings(
            shape, diameter_mm, width_mm, height_mm, centre_x_mm, centre_y_mm,
            vane_count, vane_width_mm, vane_angle_deg, label,
        )  # fmt: skip
        result = self._call("add_obstruction", **settings)
        return self.elements[result["new_element_index"]]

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
    ) -> ElementInfo:
        """Put an obstruction into the free position nearest ``z_mm`` and return its snapshot.

        The settings are those of ``add_obstruction``.

        Example
        -------
        >>> bench = Bench()
        >>> bench.insert_obstruction(40.0, vane_count=0).front_z_mm
        40.0
        """
        settings = _settings(
            shape, diameter_mm, width_mm, height_mm, centre_x_mm, centre_y_mm,
            vane_count, vane_width_mm, vane_angle_deg, label,
        )  # fmt: skip
        result = self._call("insert_obstruction", z_mm=float(z_mm), **settings)
        return self.elements[result["new_element_index"]]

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
    ) -> ElementInfo:
        """Change an obstruction's settings and return its snapshot.

        The settings left out (None) stay as they are; those are described in
        ``add_obstruction``. A label of "" removes the name.

        Raises
        ------
        ValueError
            If the element is not an obstruction, or a setting is outside its limits. Nothing
            changes then.

        Example
        -------
        >>> bench = Bench()
        >>> index = bench.insert_obstruction(40.0).index
        >>> bench.set_obstruction(index, vane_count=3, vane_angle_deg=90.0).vane_count
        3
        """
        settings = _settings(
            shape, diameter_mm, width_mm, height_mm, centre_x_mm, centre_y_mm,
            vane_count, vane_width_mm, vane_angle_deg, label,
        )  # fmt: skip
        self._call("set_obstruction", element=plain_reference(element), **settings)
        return self.element(element)


def _settings(
    shape: str | None,
    diameter_mm: float | None,
    width_mm: float | None,
    height_mm: float | None,
    centre_x_mm: float | None,
    centre_y_mm: float | None,
    vane_count: int | None,
    vane_width_mm: float | None,
    vane_angle_deg: float | None,
    label: str | None,
) -> dict:
    """The obstruction settings that were given, in plain Python (None means leave as it is)."""
    numbers = {
        "diameter_mm": diameter_mm,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "centre_x_mm": centre_x_mm,
        "centre_y_mm": centre_y_mm,
        "vane_width_mm": vane_width_mm,
        "vane_angle_deg": vane_angle_deg,
    }
    settings: dict = {name: float(value) for name, value in numbers.items() if value is not None}
    if vane_count is not None:
        settings["vane_count"] = vane_count  # checked as a whole number by the core
    if shape is not None:
        settings["shape"] = str(shape)
    if label is not None:
        settings["label"] = str(label)
    return settings

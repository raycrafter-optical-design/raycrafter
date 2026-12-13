"""The ``Bench`` methods for the detector, the sensor on the image plane.

``Bench`` (``raycrafter.api``) inherits these, so a script calls them on a bench. They are
kept apart from ``raycrafter.api`` to keep that file a manageable size.

>>> from raycrafter import Bench
>>> bench = Bench()
>>> bench.detector is None
True
>>> bench.set_detector(width_mm=13.3, height_mm=8.0).shape
'rectangle'
>>> _ = bench.autofocus()
>>> bench.detector_fractions()  # per field, the share of its light that lands on it
[1.0, 1.0, 1.0]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING


@dataclass(frozen=True)
class DetectorInfo:
    """A snapshot of the detector.

    Attributes
    ----------
    shape : str
        "round" or "rectangle".
    diameter_mm : float or None
        Of a round detector.
    width_mm, height_mm : float or None
        Of a rectangular one: along x and along y.
    acceptance_na : float or None
        The largest NA it takes light at; None for any angle.
    acceptance_half_angle_deg : float or None
        The largest angle to the detector's normal it takes light at; None for any angle.
    """

    shape: str
    diameter_mm: float | None = None
    width_mm: float | None = None
    height_mm: float | None = None
    acceptance_na: float | None = None
    acceptance_half_angle_deg: float | None = None


class DetectorMethods:
    """Adding, sizing and reading the detector, for ``Bench`` to inherit.

    Every method goes through ``Bench._call``, so it works the same on a headless bench and
    on one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

    @property
    def detector(self) -> DetectorInfo | None:
        """The sensor on the image plane, or None if there is none."""
        properties = self._call("get_design")["detector"]
        return None if properties is None else DetectorInfo(**properties)

    def set_detector(
        self,
        shape: str | None = None,
        diameter_mm: float | None = None,
        width_mm: float | None = None,
        height_mm: float | None = None,
        acceptance_na: float | None = None,
        acceptance_half_angle_deg: float | None = None,
    ) -> DetectorInfo:
        """Put a detector on the image plane, or change the one there, and return it.

        It is centred on the axis and moves with the image plane. What is not given keeps its
        value; a new detector is round, 10 mm across.

        Parameters
        ----------
        shape : {"round", "rectangle"}, optional
            Can be left out if the sizes given say which.
        diameter_mm : float, optional
            Of a round detector.
        width_mm, height_mm : float, optional
            Of a rectangular one: along x and along y.
        acceptance_na : float, optional
            Take light only up to this NA, n sin(theta) with theta a ray's angle to the axis
            in the image medium, as a fibre's face at the image does; 0 for any angle (a new
            detector's).
        acceptance_half_angle_deg : float, optional
            Take light only within this angle of the detector's normal (the axis), as a
            recessed photocathode does, more than 0 and at most 90; 0 for any angle (a new
            detector's). Combines with ``acceptance_na``.

        Raises
        ------
        ValueError
            If the shape is unknown, a size is not positive, or the NA is out of range.

        Example
        -------
        >>> Bench().set_detector(diameter_mm=5.0).acceptance_half_angle_deg is None
        True
        >>> Bench().set_detector(diameter_mm=0.2, acceptance_na=0.22).acceptance_na
        0.22
        """
        sizes = {
            "diameter_mm": diameter_mm,
            "width_mm": width_mm,
            "height_mm": height_mm,
            "acceptance_na": acceptance_na,
            "acceptance_half_angle_deg": acceptance_half_angle_deg,
        }
        arguments: dict = {name: float(value) for name, value in sizes.items() if value is not None}
        if shape is not None:
            arguments["shape"] = str(shape)
        result = self._call("set_detector", **arguments)
        return DetectorInfo(**result["detector"])

    def remove_detector(self) -> None:
        """Take the detector off the image plane.

        Raises
        ------
        ValueError
            If there is none.
        """
        self._call("remove_detector")

    def detector_fractions(self) -> list[float]:
        """Per field, the share (0 to 1) of the light launched that lands on the detector.

        Light cut off by a lens rim or an aperture counts as lost. The light is taken to be
        uniform across each beam or cone; the share is good to about 0.005.

        Raises
        ------
        ValueError
            If there is no detector.
        """
        result = self._call("get_detector")
        if result["detector"] is None:
            raise ValueError("There is no detector")
        return [each["fraction_on_detector"] for each in result["fields"]]

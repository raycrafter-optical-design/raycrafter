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
    part_number : str or None
        The maker's detector it is (one of ``list_detectors``); None for a custom one.
    name : str
        What it is called.
    housing : dict or None
        Its housing, as ``set_detector`` takes one; None if it has none.
    housing_front_mm : float or None
        How far in front of the image plane a named detector's housing begins.
    housing_front_is_known : bool or None
        False if the maker does not state that and it was derived (``list_detectors`` says
        how); None for a custom detector.
    """

    shape: str
    diameter_mm: float | None = None
    width_mm: float | None = None
    height_mm: float | None = None
    acceptance_na: float | None = None
    acceptance_half_angle_deg: float | None = None
    part_number: str | None = None
    name: str = ""
    housing: dict | None = None
    housing_front_mm: float | None = None
    housing_front_is_known: bool | None = None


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
        part_number: str | None = None,
        housing: dict | None = None,
        name: str | None = None,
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
        part_number : str, optional
            A maker's detector, one of ``list_detectors``. Its shape and size are then fixed,
            and the openings of its housing clip the light on it. "custom" frees them again.
        housing : dict, optional
            Of a custom detector: ``active_depth_mm`` (its active area behind the housing's
            front), ``front_width_mm``, and ``openings``, front to back, each a dict of
            ``from_mm``, ``to_mm`` (behind the front) and ``diameter_mm``. They clip the light.
        name : str, optional
            What a custom detector is called; "" for its usual name.

        Raises
        ------
        ValueError
            If the shape is unknown, a size is not positive, the NA is out of range, there is no
            detector of that name, or a size is given for a named one.

        Example
        -------
        >>> Bench().set_detector(diameter_mm=5.0).acceptance_half_angle_deg is None
        True
        >>> Bench().set_detector(diameter_mm=0.2, acceptance_na=0.22).acceptance_na
        0.22
        >>> Bench().set_detector(part_number="PMT5101/M").diameter_mm
        5.0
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
        if part_number is not None:
            arguments["part_number"] = part_number
        if housing is not None:
            arguments["housing"] = housing
        if name is not None:
            arguments["name"] = name
        result = self._call("set_detector", **arguments)
        return DetectorInfo(**result["detector"])

    def list_detectors(self) -> list[dict]:
        """The makers' detectors ``set_detector`` can place by ``part_number``, each a dict.

        Returns
        -------
        list of dict
            Each has ``maker``, ``part_number``, ``description``, ``shape``, its size,
            ``active_depth_mm`` (behind the housing's front) and whether it is known,
            ``acceptance_angle_deg`` (the maker's, in full; None: not stated), ``openings``,
            ``wavelength_range_nm``, ``notes`` (what is not known) and ``sources``.

        Example
        -------
        >>> [each["part_number"] for each in Bench().list_detectors()]
        ['PMT5101/M', 'PDA45']
        """
        return self._call("list_detectors")["detectors"]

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

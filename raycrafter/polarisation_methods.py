"""The ``Bench`` methods for polarisation (#592): wave plates, polarisers and the light's state.

``Bench`` (``raycrafter.api``) inherits these. A plate is a round window with an axis, so what moves,
locks and deletes a window works on it too. The rules are those of
``raycrafter.core.polarisation_plates`` and ``raycrafter.core.polarisation``.

Linear light through a quarter-wave plate at 45 degrees is circular:

>>> from raycrafter import Bench
>>> bench = Bench(empty=True)
>>> bench.set_source_polarisation("linear", 90.0)
>>> plate = bench.add_polarisation_plate("quarter_wave_plate", axis_deg=45.0)
>>> bench.polarisation()[0].final.text
'circular, left-handed'
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.light_on_target import LightOnTarget, compute_light_on_target
from raycrafter.core.polarisation import PolarisationResult, compute_all_wavelengths
from raycrafter.core.state import SourcePolarisation, plain_reference

if TYPE_CHECKING:
    from raycrafter.api import ElementInfo
    from raycrafter.core.state import OpticalState
    from raycrafter.lenscatalog.catalog import LensCatalog


def _given(words: dict[str, str | None], numbers: dict[str, float | None]) -> dict:
    """The settings that were given, in plain Python (None means leave as it is)."""
    settings: dict = {name: str(value) for name, value in words.items() if value is not None}
    settings |= {name: float(value) for name, value in numbers.items() if value is not None}
    return settings


class PolarisationMethods:
    """Wave plates, polarisers and the light's polarisation, for ``Bench`` to inherit.

    Every edit goes through ``Bench._call``, so it works the same on a headless bench and on
    one connected to a RayCrafter window.
    """

    if TYPE_CHECKING:  # provided by Bench

        def _call(self, tool_name: str, **arguments) -> dict: ...

        def _state(self, field_index: int | None = None) -> OpticalState: ...

        @property
        def catalog(self) -> LensCatalog: ...

        @property
        def elements(self) -> list[ElementInfo]: ...

        def element(self, element: int | str) -> ElementInfo: ...

    def add_polarisation_plate(
        self,
        kind: str,
        axis_deg: float | None = None,
        front_z_mm: float | None = None,
        design_wavelength_nm: float | None = None,
        extinction_ratio: float | None = None,
        diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
    ) -> ElementInfo:
        """Put a wave plate or a linear polariser on the bench and return its snapshot.

        It goes just after the last element, or, with ``front_z_mm``, into the free position
        nearest that z.

        Parameters
        ----------
        kind : str
            "half_wave_plate", "quarter_wave_plate" or "linear_polariser".
        axis_deg : float, optional
            A wave plate's fast axis, or the direction a polariser passes: from +x (0) towards +y
            (90, up in the side view); 45 by default. Light coming back meets the same number.
        front_z_mm : float, optional
            Where its front face goes, along the light.
        design_wavelength_nm : float, optional
            Where a wave plate is exactly a half or a quarter of a wave; the selected field's by
            default. Elsewhere its retardance goes as design wavelength / wavelength.
        extinction_ratio : float, optional
            What a polariser passes along its axis over what it passes across it; 1000 by default.
        diameter_mm, thickness_mm : float, optional
            25.4 and 2 by default.
        material, coating : str, optional
            As a window's (``add_window``); "SILICA" and "Uncoated" by default.

        Raises
        ------
        ValueError
            If a setting is not allowed, or the plate fits nowhere.
        """
        settings = _given(
            {"kind": kind, "material": material, "coating": coating},
            {
                "axis_deg": axis_deg,
                "front_z_mm": front_z_mm,
                "design_wavelength_nm": design_wavelength_nm,
                "extinction_ratio": extinction_ratio,
                "diameter_mm": diameter_mm,
                "thickness_mm": thickness_mm,
            },
        )
        result = self._call("add_polarisation_plate", **settings)
        return self.elements[result["new_element_index"]]

    def set_polarisation_plate(
        self,
        element: int | str,
        axis_deg: float | None = None,
        kind: str | None = None,
        design_wavelength_nm: float | None = None,
        extinction_ratio: float | None = None,
        diameter_mm: float | None = None,
        thickness_mm: float | None = None,
        material: str | None = None,
        coating: str | None = None,
    ) -> ElementInfo:
        """Turn a wave plate or polariser, or change what it is or its glass, and return its
        snapshot. Settings left out stay as they are (``add_polarisation_plate`` describes them). A
        plate met twice in a return pass is one part: either of its places changes both.

        Raises
        ------
        ValueError
            If the element is not one, a setting is not allowed, or it would overlap a
            neighbour. Nothing changes then.

        Example
        -------
        >>> bench = Bench(empty=True)
        >>> index = bench.add_polarisation_plate("half_wave_plate").index
        >>> bench.set_polarisation_plate(index, axis_deg=22.5).polarisation_plate["axis_deg"]
        22.5
        """
        settings = _given(
            {"kind": kind, "material": material, "coating": coating},
            {
                "axis_deg": axis_deg,
                "design_wavelength_nm": design_wavelength_nm,
                "extinction_ratio": extinction_ratio,
                "diameter_mm": diameter_mm,
                "thickness_mm": thickness_mm,
            },
        )
        self._call("set_polarisation_plate", element=plain_reference(element), **settings)
        return self.element(element)

    @property
    def source_polarisation(self) -> SourcePolarisation:
        """The polarisation of the light: its ``kind`` and, if linear, ``angle_deg``."""
        return self._state().source_polarisation

    def set_source_polarisation(self, kind: str, angle_deg: float | None = None) -> None:
        """Set the polarisation of the light of every field.

        Parameters
        ----------
        kind : str
            "unpolarised" (the default of every design), "linear", "right_circular" or
            "left_circular". Right-handed light turns clockwise as seen looking back at the source.
        angle_deg : float, optional
            Of linear light: the direction of its field, from +x (0) towards +y (90, the default).

        Raises
        ------
        ValueError
            If it is none of these, or an angle is given for light that has none.
        """
        arguments = _given({"kind": kind}, {"angle_deg": angle_deg})
        self._call("set_source_polarisation", **arguments)

    @property
    def source_power_mw(self) -> float | None:
        """The power of each beam as it leaves the source plane, in mW; None if it is not given."""
        return self._state().source_power_mw

    def set_source_power(self, power_mw: float | None) -> None:
        """Give the power of each beam as it leaves the source plane, or None for none.

        It changes no ray and no share: ``light_on_target`` then also says how many mW land.

        Raises
        ------
        ValueError
            If it is not more than 0, or more than a million mW.
        """
        self._call("set_source_power", power_mw=None if power_mw is None else float(power_mw))

    def light_on_target(self, field_index: int | None = None) -> LightOnTarget:
        """How much of a beam's light lands on the detector, or on the image plane without one.

        The result's ``share`` (0 to 1, of the light sent in) is the product of ``arrives`` (what no
        rim, aperture or obstruction stops and is on the detector, weighed by the beam's
        profile), ``glass`` (what glass and coatings pass of it) and ``polarisation`` (what wave
        plates, polarisers and beam splitter cubes leave). ``lost`` says where the other rays
        end, ``share_range`` is the least and the most the share can be, and ``power_mw`` what
        lands if ``set_source_power`` gave a power. With object points or a light guide
        ``share`` is NaN and ``unavailable_reason`` points to ``light_delivered``.

        Parameters
        ----------
        field_index : int, optional
            The beam; the selected one if left out.

        Example
        -------
        A half-wave plate at 22.5 degrees from linear light turns it by 45 degrees, and a perfect
        polarising cube then lets half of it through:

        >>> bench = Bench(empty=True)
        >>> bench.set_source_polarisation("linear", 90.0)
        >>> _ = bench.add_polarisation_plate("half_wave_plate", axis_deg=67.5, front_z_mm=40.0)
        >>> _ = bench.add_beam_splitter_cube(front_z_mm=80.0, p_transmitted=1.0, s_turned=1.0)
        >>> landed = bench.light_on_target()
        >>> round(landed.polarisation, 6), landed.arrives, 0.4 < landed.share < 0.5
        (0.5, 1.0, True)
        """
        return compute_light_on_target(self._state(), field_index, self.catalog)

    def polarisation(self) -> list[PolarisationResult]:
        """The light's polarisation behind each part along the central ray, and how much of it goes
        which way: one result for each wavelength of the fields, the selected field's first.

        A result has ``source`` and ``final`` (states, with their ``text``), ``steps`` (each part's
        ``name``, ``state`` behind it, ``share`` of the light left, and of a cube the share that
        ``leaves`` the other way), ``share`` (what is left at the end), ``warnings`` and ``notes``.
        ``share_range``, of a step and of the result, is the least and the most the share can be, as
        the phase a mirror's or cube's coating adds between s and p is unknown.
        Glass and coating losses are not in the shares: ``transmission().total`` has both.

        Example
        -------
        The share a quarter-wave plate at an angle sends out of a perfect polarising cube's
        side, on the way back from a mirror, is sin^2(2 angle):

        >>> bench = Bench(empty=True)
        >>> bench.set_source_polarisation("linear", 90.0)
        >>> _ = bench.add_beam_splitter_cube(front_z_mm=50.0, p_transmitted=1.0, s_turned=1.0)
        >>> _ = bench.add_polarisation_plate("quarter_wave_plate", axis_deg=15.0)
        >>> mirror = bench.add_mirror(z_mm=120.0, incidence_deg=0.0, diameter_mm=25.4)
        >>> _ = bench.send_light_back(mirror.index)
        >>> round(bench.polarisation()[0].share, 6)
        0.25
        """
        return compute_all_wavelengths(self._state())

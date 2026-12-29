"""The agent tools for polarisation (#592): wave plates and polarisers, the polarisation of the light,
and what becomes of it.

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from that module
to keep it a manageable size. The rules are those of ``raycrafter.core.polarisation_plates`` and
``raycrafter.core.polarisation``, and a refused request raises its ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import TYPE_CHECKING

from raycrafter.control.medium_tools import says_where_medium_ends
from raycrafter.core import windows
from raycrafter.core.materials import resolve_material
from raycrafter.core.model import OpticalModel
from raycrafter.core.polarisation import PolarisationResult, PolarisationState
from raycrafter.core.state import AnyElement, PlacedLens


def plate_properties(element: AnyElement) -> dict | None:
    """What makes an element a wave plate or polariser, for ``get_design``; None for any other."""
    if not isinstance(element, PlacedLens) or element.polarisation is None:
        return None
    return {**asdict(element.polarisation), "kind": str(element.polarisation.kind)}


def _state_values(state: PolarisationState) -> dict:
    """A state of polarisation, rounded for an agent to read."""
    return {
        "text": state.text,
        "degree": round(state.degree, 5),
        "angle_deg": None if state.angle_deg is None else round(state.angle_deg, 3),
        "axis_ratio": round(state.axis_ratio, 5),
        "hand": state.hand,
    }


def _rounded_range(limits: tuple[float, float] | None) -> list[float] | None:
    """The least and the most a share can be, rounded for an agent to read."""
    return None if limits is None else [round(limit, 6) for limit in limits]


def _result_values(result: PolarisationResult) -> dict:
    """The polarisation at one wavelength, for ``get_polarisation``."""
    return {
        "wavelength_nm": result.wavelength_nm,
        "source": _state_values(result.source),
        "parts": [
            {
                "element": step.element_index,
                "name": step.name,
                "on_the_way_back": step.is_return,
                "action": step.action,
                "state_behind": _state_values(step.state),
                "share_left": round(step.share, 6),
                "share_left_range": _rounded_range(step.share_range),
                "share_leaving_the_other_way": None
                if step.leaves is None
                else round(step.leaves, 6),
                "share_leaving_range": _rounded_range(step.leaves_range),
                "leaves_to": step.leaves_to,
                "state_leaving": None if step.leaves_state is None else step.leaves_state.text,
                "share_absorbed": round(step.absorbed, 6),
            }
            for step in result.steps
        ],
        "share_at_the_end": round(result.share, 6),
        "share_at_the_end_range": _rounded_range(result.share_range),
        "warnings": result.warnings,
        "notes": result.notes,
    }


class PolarisationTools:
    """Wave plates, polarisers and the light's polarisation, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

        def _element_index(self, element: int | str) -> int: ...

        def _place(self, new_element, front_z_mm: float, no_room_message: str) -> dict: ...

        def _append(self, new_element) -> dict: ...

    @says_where_medium_ends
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
    ) -> dict:
        """Put a wave plate or a linear polariser on the bench.

        ``kind`` is "half_wave_plate", "quarter_wave_plate" or "linear_polariser". ``axis_deg`` (45 by
        default) is a wave plate's fast axis or the direction a polariser passes, from +x (0)
        towards +y (90, up in the side view); light coming back through the plate meets the same
        number. ``design_wavelength_nm`` (the selected field's by default) is where a wave plate is
        exactly a half or a quarter of a wave: at another wavelength its retardance is that times
        design wavelength / wavelength (a zero-order plate). ``extinction_ratio`` (1000) is what a
        polariser passes along its axis over what it passes across it.

        It is a thin round plate of glass, as a window is (25.4 mm across, 2 mm thick, "SILICA",
        "Uncoated" by default): its glass bends light as any window's, and its polarisation changes
        only how much light goes where (``get_polarisation``), no spot, wavefront or MTF. With no
        ``front_z_mm`` it goes just after the last element; otherwise into the free position
        nearest that z. ``get_design`` lists it as a window with its ``polarisation_plate``
        settings. The result includes ``new_element_index``.
        """
        if design_wavelength_nm is None:
            design_wavelength_nm = self.model.state.selected_field.wavelength_nm
        new_plate = self.model.make_polarisation_plate(
            **_plate_settings(
                kind,
                axis_deg,
                design_wavelength_nm,
                extinction_ratio,
                diameter_mm,
                thickness_mm,
                material,
                coating,
            )
        )
        if front_z_mm is None:
            return self._append(new_plate)
        return self._place(new_plate, front_z_mm, "The plate does not fit anywhere")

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
    ) -> dict:
        """Turn a wave plate or polariser (``axis_deg``), or change what it is or its glass; null
        keeps a setting.

        ``element`` is its index or id; the settings are those of ``add_polarisation_plate``. A
        plate met twice in a return pass is one part: either of its places changes both. It keeps
        its place as a window does, and is refused if it would overlap a neighbour.
        """
        settings = _plate_settings(
            kind,
            axis_deg,
            design_wavelength_nm,
            extinction_ratio,
            diameter_mm,
            thickness_mm,
            material,
            coating,
        )
        self.model.set_polarisation_plate(self._element_index(element), settings)
        return self.get_design()

    def set_source_polarisation(self, kind: str, angle_deg: float | None = None) -> dict:
        """Set the polarisation of the light of every field.

        ``kind`` is "unpolarised" (every design's default), "linear" (its field along
        ``angle_deg``, from +x (0) towards +y (90, the default: up in the side view)),
        "right_circular" or "left_circular" (right-handed: clockwise as seen looking back at the
        source). It changes how much light goes where (``get_polarisation``, ``get_transmission``,
        ``get_light_delivered``), not where the rays go.
        """
        self.model.set_source_polarisation(kind, angle_deg)
        return self.get_design()

    def set_source_power(self, power_mw: float | None = None) -> dict:
        """Give the power of each beam as it leaves the source plane, in mW, e.g. a laser's; null to
        give none. ``get_light_on_target`` then says how many mW land on the detector."""
        self.model.set_source_power(power_mw)
        return self.get_design()

    def get_light_on_target(self) -> dict:
        """How much of the selected beam's light lands on the detector, or on the image plane without
        one. For object points and a light guide use ``get_light_delivered``.

        ``share`` (0 to 1, of the light the source sends in) is ``arrives`` x
        ``glass_and_coatings`` x ``polarisation``, each loss counted once: what no rim, aperture or
        obstruction stops and lands inside the detector's active area, weighed by the beam's
        profile; what glass and coatings pass of it (null, and not counted, if it is not known); and what
        wave plates, polarisers and beam splitter cubes leave. ``lost_at`` says where the rays that do
        not arrive end. ``share_range`` is the least and the most, by coatings that are not fully
        known: quote it if its ends are apart. ``power_mw`` is what lands if the power of the source is
        given (``set_source_power``), else null.
        """
        result = self.model.compute_light_on_target()

        def number(value: float) -> float | None:
            return round(value, 5) if math.isfinite(value) else None

        available = not result.unavailable_reason
        return {
            "field_index": result.field_index,
            "wavelength_nm": number(result.wavelength_nm),
            "target": result.target,
            "share": number(result.share),
            "share_range": [number(limit) for limit in result.share_range],
            "arrives": number(result.arrives),
            "glass_and_coatings": number(result.glass),
            "polarisation": number(result.polarisation) if available else None,
            "lost_at": {place: round(share, 5) for place, share in result.lost},
            "source_power_mw": result.source_power_mw,
            "power_mw": None if result.power_mw is None else float(f"{result.power_mw:.5g}"),
            "notes": list(result.notes),
            "note": result.unavailable_reason,
        }

    def get_polarisation(self) -> dict:
        """The light's polarisation behind each wave plate, polariser, beam splitter cube and
        mirror along the central ray, and how much of it goes which way at each cube, for
        each wavelength of the fields (the selected field's first).

        Shares are of the light that leaves the source, 0 to 1, glass and coating losses apart
        (``get_transmission``'s total has both). ``share_left`` goes on along the design;
        ``share_leaving_the_other_way`` leaves a cube where the design has nothing, to
        ``leaves_to`` (light sent back "straight on" through a cube goes back to the source).
        Together with ``share_absorbed`` (by polarisers and catalogue cubes) they add up to 1. A state has its
        ``degree`` of polarisation, the ``angle_deg`` of its long axis, its ``axis_ratio`` (0 linear,
        1 circular) and its ``hand``. A mirror's or cube's coating adds a phase between s and p that
        is unknown: each ``..._range`` is the least and the most a share can be for any phase, and
        ``warnings`` say where it matters. Give the user the range, not the share alone, where the
        two ends are apart. ``wavelengths`` is empty, with a ``note``, if the light
        is unpolarised and meets none of these parts.
        """
        results = self.model.compute_polarisation()
        return {
            "wavelengths": [_result_values(result) for result in results],
            "note": ""
            if results
            else "The light is unpolarised and meets no wave plate, polariser or beam splitter cube",
        }


def _plate_settings(
    kind: str | None,
    axis_deg: float | None,
    design_wavelength_nm: float | None,
    extinction_ratio: float | None,
    diameter_mm: float | None,
    thickness_mm: float | None,
    material: str | None,
    coating: str | None,
) -> dict:
    """The settings that were given, as ``OpticalModel.make_polarisation_plate`` takes them."""
    settings = {
        "kind": kind,
        "axis_deg": axis_deg,
        "design_wavelength_nm": design_wavelength_nm,
        "extinction_ratio": extinction_ratio,
        "diameter_mm": diameter_mm,
        "thickness_mm": thickness_mm,
        "material": resolve_material(material, None, None, None),
        "coating": None if coating is None else windows.named_coating(coating),
    }
    return {name: value for name, value in settings.items() if value is not None}

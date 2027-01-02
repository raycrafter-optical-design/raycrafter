"""The agent tools for the whole field of view: the footprint on the image plane, and spot
size against field angle.

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from raycrafter.control.analysis_tools import orientation_key
from raycrafter.core import field_sweep, vignetting
from raycrafter.core.beam_profile import airy_name
from raycrafter.core.footprint_diagram import footprint_surfaces
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import unaimable_sweep_text, vignetting_notes
from raycrafter.core.spots import SpotResult


def _rounded(values, digits: int = 5) -> list[float | None]:
    """Numbers rounded for sending, with NaN turned into None (not valid JSON)."""
    return [round(float(value), digits) if np.isfinite(value) else None for value in values]


def _rectangle(half_sides_mm: tuple[float, float] | None) -> dict:
    """A rectangular lens's clear opening (#365), its full width along x and height along y,
    as the bench has it; nothing for a round one (``clear_radius_mm`` is then the opening)."""
    if half_sides_mm is None:
        return {}
    return {"clear_rectangle_mm": _rounded([2.0 * half for half in half_sides_mm])}


def _landing(spot: SpotResult, chief_ray_point: np.ndarray) -> dict:
    """Where one field lands on the image plane: its chief ray and the extent of its spot."""
    extent = {}
    for name, positions in (("x", spot.position_x), ("y", spot.position_y)):
        ends = (positions.min(), positions.max()) if spot.has_light else (np.nan, np.nan)
        extent[f"spot_{name}_range_mm"] = _rounded(ends)
    return {"chief_ray_image_mm": _rounded(chief_ray_point), **extent}


class SweepTools:
    """Footprints, the back aperture and RMS against field angle, for ``DesignTools``."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def set_back_aperture(self, element: int | str | None = None) -> dict:
        """Mark the lens or aperture the beams are looked at on (get_back_aperture), or none
        (leave element out). It changes no optics. A mirror or an obstruction is refused."""
        self.model.set_back_aperture(
            None if element is None else self.model.state.element_index(element)
        )
        return self.get_design()

    def get_back_aperture(
        self,
        element: int | str | None = None,
        max_angle_deg: float | None = None,
        points: int = field_sweep.FOOTPRINT_POINTS,
    ) -> dict:
        """The beams on the back aperture, and how far the beam moves as it is scanned (mm).

        element is the one to look at (default: the one marked with
        set_back_aperture). ``fields`` has each field's beam centre, extent and the share of
        its light inside the clear aperture (for an open aperture, reaching it). ``scan``
        swings the selected field from -max_angle_deg to +max_angle_deg (an odd number of
        points): walk_mm is how far the beam's centre is from where it is at 0 degrees, zero
        if the scanner is imaged onto this plane. With a Gaussian beam the shares count each
        part of the beam by its brightness (see ``set_beam_profile``). ``mirror_power`` is,
        with scanners and a Gaussian beam, the share of the whole laser's power that
        comes off the mirror at each angle (empty otherwise; it needs no back aperture);
        multiply it by ``fraction_inside`` for the share of the laser inside the aperture.
        """
        element_index = None if element is None else self.model.state.element_index(element)
        result = self.model.compute_back_aperture(element_index, max_angle_deg, points)

        def beam(footprint: field_sweep.PlaneFootprint) -> dict:
            extent = {}
            for name, positions in (("x", footprint.rim_x), ("y", footprint.rim_y)):
                arrived = positions[np.isfinite(positions)]
                ends = (arrived.min(), arrived.max()) if arrived.size else (np.nan, np.nan)
                extent[f"rim_{name}_range_mm"] = _rounded(ends)
            return {
                "centre_mm": _rounded(footprint.centre),
                "fraction_inside": round(footprint.fraction_inside, 4),
                **extent,
            }

        radius = np.nan if result.radius_mm is None else result.radius_mm
        return {
            "element_index": result.element_index,
            "clear_radius_mm": _rounded([radius])[0],
            **_rectangle(result.rectangle_half_sides_mm),
            "field_index": result.field_index,
            "scan_line": result.scan_line,
            "fields": [
                {"field_index": index, **beam(footprint)}
                for index, footprint in enumerate(result.field_footprints)
            ],
            "scan": [
                {"angle_deg": angle, "walk_mm": walk, **beam(footprint)}
                for angle, walk, footprint in zip(
                    _rounded(result.angles_deg, 4),
                    _rounded(result.walk_mm),
                    result.scan_footprints,
                )
            ],
            "max_walk_mm": _rounded([result.max_walk_mm])[0],
            **orientation_key(self.model.state),
            "mirror_power": [
                {"angle_deg": angle, "fraction_of_laser": share}
                for angle, share in zip(
                    _rounded(result.mirror_angles_deg, 4), _rounded(result.mirror_share, 4)
                )
            ],
            "note": result.unavailable_reason
            or unaimable_sweep_text(result.unaimable_angles_deg)
            or "null means no light got there.",
        }

    def get_footprint_diagram(
        self,
        element: int | str | None = None,
        surface: int | None = None,
        fields: list[int] | None = None,
        wavelengths_nm: list[float] | None = None,
    ) -> dict:
        """Where every field's rays cross one surface, as Zemax's Footprint Diagram (mm).

        element is the one to look at, by index, id or name, or "image" for the image plane
        (default: the one marked with set_back_aperture, else the stop, else the front of the
        first lens). For a lens, surface counts from 0 at its front. ``surfaces`` lists every
        choice, with the label the window's drop-down gives it. ``summary`` is what Zemax
        prints: the least and greatest x and y of any ray, the largest radius, the clear
        aperture's diameter (null if it has none) and the share of the light inside it; a
        rectangular lens's opening is ``clear_rectangle_mm`` (width along x, height along y).
        ``fields``
        has, for each field (and wavelength), the ray extent, beam centre
        (the chief ray) and the share of its light inside the clear aperture. Rays the surface
        cuts off count in the extent. fields and wavelengths_nm choose which fields to show
        and trace every one at each wavelength (default: each at its own).
        """
        result = self.model.compute_footprint_diagram(element, surface, fields, wavelengths_nm)

        return {
            "surface": result.label,
            "z_mm": _rounded([result.z_mm])[0],
            "clear_radius_mm": None
            if result.radius_mm is None
            else _rounded([result.radius_mm])[0],
            **_rectangle(result.rectangle_half_sides_mm),
            "summary": {
                "ray_x_range_mm": _rounded(result.ray_x_range_mm),
                "ray_y_range_mm": _rounded(result.ray_y_range_mm),
                "max_radius_mm": _rounded([result.max_radius_mm])[0],
                "aperture_diameter_mm": None
                if result.radius_mm is None
                else _rounded([result.aperture_diameter_mm])[0],
                "fraction_inside": None
                if not result.footprints
                else round(result.fraction_inside, 4),
                "wavelengths_nm": result.wavelengths_nm,
            },
            "fields": [
                {
                    "field_index": each.field_index,
                    "wavelength_nm": each.wavelength_nm,
                    "ray_x_range_mm": _rounded(each.x_range_mm),
                    "ray_y_range_mm": _rounded(each.y_range_mm),
                    "centre_mm": _rounded(each.plane.centre),
                    "chief_ray_mm": _rounded(each.chief_ray_point),
                    "fraction_inside": round(each.fraction_inside, 4),
                }
                for each in result.footprints
            ],
            "surfaces": [
                {
                    "label": each.label,
                    "element_index": each.element_index,
                    "surface": each.surface_number,
                }
                for each in footprint_surfaces(self.model.state)
            ],
            **orientation_key(self.model.state),
            "note": result.unavailable_reason
            or (
                "These fields could not fill the stop: launched as typed"
                if result.unaimable_fields
                else "Every ray that reaches the surface is in the extent, those it cuts off too."
            ),
        }

    def get_footprint(
        self,
        max_angle_deg: float | None = None,
        points: int = field_sweep.FOOTPRINT_POINTS,
    ) -> dict:
        """Where the light lands on the image plane, and the field of view there (mm).

        This is the window's "Field of view" tab; get_footprint_diagram gives every field's
        rays on any one surface.

        The selected field is swung up and down from -max_angle_deg to +max_angle_deg
        (default: the largest angle of the design's fields, or 10 degrees if all are on the
        axis): a beam about the point where it crosses the source plane (put the source plane
        at a scanner), or about the aperture stop while the fields fill it. For a scan relay
        and objective, put the image plane at the objective's focal plane (move_element_to or
        set_image_z) to get the microscope's field of view.

        field_of_view_y_mm is the length of the chief ray's path over that scan, and
        field_of_view_x_mm that of the same scan sideways (null if blocked at either end); with
        scanning mirrors each is that of the mirror that moves the light in that direction (null
        if none does);
        max_radius_mm the farthest from the axis any ray of the y scan lands. ``grid`` is the
        chief ray over every pair of x and y angles (a two-mirror scanner), indexed
        [y angle][x angle], or with scanning mirrors [fast mirror's angle][slow mirror's angle],
        whichever way they move the light. ``fields`` says where the design's own fields land.
        """
        result = self.model.compute_footprint(max_angle_deg, points)
        view_x, view_y, max_radius = _rounded(
            [result.field_of_view_x_mm, result.field_of_view_y_mm, result.max_radius_mm]
        )
        return {
            "field_index": result.field_index,
            "image_z_mm": round(float(self.model.state.image_z), 4),
            "field_of_view_x_mm": view_x,
            "field_of_view_y_mm": view_y,
            "max_radius_mm": max_radius,
            **orientation_key(self.model.state),
            "grid": {
                "angle_deg": _rounded(result.grid_angles_deg, 4),
                "chief_ray_image_mm": [
                    [_rounded(point) for point in row] for row in result.grid_chief_ray_points
                ],
            },
            "scan": [
                {"angle_deg": round(float(angle), 4), **_landing(spot, point)}
                for angle, spot, point in zip(
                    result.angles_deg, result.scan_spots, result.scan_chief_ray_points
                )
            ],
            "fields": [
                {"field_index": index, **_landing(spot, point)}
                for index, (spot, point) in enumerate(
                    zip(result.field_spots, result.field_chief_ray_points)
                )
            ],
            "note": result.unavailable_reason
            or unaimable_sweep_text(result.unaimable_angles_deg)
            or "null means the light was blocked.",
        }

    def get_vignetting(
        self,
        max_angle_deg: float | None = None,
        points: int = vignetting.VIGNETTING_POINTS,
    ) -> dict:
        """The share of the light transmitted, and the relative illumination, against field
        angle.

        The selected field is swung from 0 to max_angle_deg (as for get_footprint).
        transmitted_percent is the share of its light that reaches the image plane, and
        blockers say what stops the rest. relative_illumination_percent is how bright the
        image of an evenly bright scene is compared with on the axis, with the aperture
        filled (null where there is none: see notes); with scanning mirrors, that of a scan at
        an even rate with the beam as it is set. outside_clear_aperture says how much of the
        light passes a lens outside the clear aperture its vendor states: counted as transmitted,
        but a mount may block it (only lenses where it is 1 % or more). Glass and surface losses are not included
        (get_transmission). With scanners scan_line says which line of the scan it follows.
        """
        result = self.model.compute_vignetting(max_angle_deg, points)
        return {
            "field_index": result.field_index,
            "scan_line": result.scan_line,
            "angle_deg": _rounded(result.angles_deg, 4),
            "transmitted_percent": _rounded(100.0 * result.transmitted, 2),
            "relative_illumination_percent": _rounded(100.0 * result.relative_illumination, 2),
            "blockers": [
                {
                    "name": blocker.name,
                    "element_index": blocker.element_index,
                    "lost_percent": _rounded(100.0 * blocker.fraction, 2),
                }
                for blocker in result.blockers
            ],
            "outside_clear_aperture": [
                {
                    "name": light.name,
                    "element_index": light.element_index,
                    "clear_aperture_mm": _rounded(light.clear_mm, 4),
                    "light_percent": _rounded(100.0 * light.fraction, 2),
                }
                for light in result.outside_clear
            ],
            "notes": vignetting_notes(result),
            "note": result.unavailable_reason,
        }

    def get_rms_vs_field(
        self,
        max_angle_deg: float | None = None,
        points: int = field_sweep.RMS_VS_FIELD_POINTS,
    ) -> dict:
        """RMS spot radius (um) on the image plane against field angle, for each wavelength.

        The selected field is swung from 0 to max_angle_deg (as for get_footprint) at every
        wavelength of the design's fields. Each spot is measured about its own centroid.
        airy_radius_um is that on the axis (null for a parallel beam, or with a cylindrical lens,
        whose Airy ring is an ellipse: see get_summary; the equivalent Airy radius with Gaussian
        light, named by airy_radius_name). vignetted_angles_deg
        are those where some of the light is cut off, which can make a spot smaller. Focus
        first (autofocus) to compare designs. Light that leaves parallel has no spot: note says so
        (get_wavefront_vs_field judges it). at_own_focus is not empty where each angle is judged at
        its own best focus (set_ignore_field_curvature), and says how far those spread; large_bow
        says so where a scan's spread is over 10 um at the sample, however it is judged. With
        scanners scan_line says which line of the scan
        it follows.
        """
        result = self.model.compute_rms_vs_field(max_angle_deg, points)
        return {
            "field_index": result.field_index,
            "scan_line": result.scan_line,
            "image_z_mm": round(float(self.model.state.image_z), 4),
            "airy_radius_name": airy_name(result.airy_note),
            "angle_deg": _rounded(result.angles_deg, 4),
            "curves": [
                {
                    "wavelength_nm": wavelength,
                    "rms_radius_um": _rounded(radius * 1000.0, 3),
                    "airy_radius_um": _rounded([airy * 1000.0], 3)[0],
                    "vignetted_angles_deg": _rounded(result.angles_deg[cut], 4),
                }
                for wavelength, radius, cut, airy in zip(
                    result.wavelengths_nm,
                    result.rms_radius,
                    result.vignetted,
                    result.airy_radius,
                )
            ],
            "at_own_focus": (
                "" if result.sheet is None or result.sheet.is_counted else result.sheet.text
            ),
            "large_bow": result.sheet.text if result.sheet and result.sheet.is_large else "",
            "note": result.unavailable_reason
            or unaimable_sweep_text(result.unaimable_angles_deg)
            or "null means no light got through.",
        }

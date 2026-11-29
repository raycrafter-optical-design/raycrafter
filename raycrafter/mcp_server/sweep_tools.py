"""The agent tools for the whole field of view: the footprint on the image plane, and spot
size against field angle.

``DesignTools`` (``raycrafter.mcp_server.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core import field_sweep
from raycrafter.core.analysis import SpotResult
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import unaimable_sweep_text


def _rounded(values, digits: int = 5) -> list[float | None]:
    """Numbers rounded for sending, with NaN turned into None (not valid JSON)."""
    return [round(float(value), digits) if np.isfinite(value) else None for value in values]


def _landing(spot: SpotResult, chief_ray_point: np.ndarray) -> dict:
    """Where one field lands on the image plane: its chief ray and the extent of its spot."""
    extent = {}
    for name, positions in (("x", spot.position_x), ("y", spot.position_y)):
        ends = (positions.min(), positions.max()) if spot.has_light else (np.nan, np.nan)
        extent[f"spot_{name}_range_mm"] = _rounded(ends)
    return {"chief_ray_image_mm": _rounded(chief_ray_point), **extent}


class SweepTools:
    """The footprint and RMS against field angle, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_footprint(
        self,
        max_angle_deg: float | None = None,
        points: int = field_sweep.FOOTPRINT_POINTS,
    ) -> dict:
        """Where the light lands on the image plane, and the field of view there (mm).

        The selected field is swung up and down from -max_angle_deg to +max_angle_deg
        (default: the largest angle of the design's fields, or 10 degrees if all are on the
        axis): a beam about the point where it crosses the source plane (put the source plane
        at a scanner), or about the aperture stop while the fields fill it. For a scan relay
        and objective, put the image plane at the objective's focal plane (move_element_to or
        set_image_z) to get the microscope's field of view.

        field_of_view_y_mm is the length of the chief ray's path over that scan, and
        field_of_view_x_mm that of the same scan sideways (null if blocked at either end);
        max_radius_mm the farthest from the axis any ray of the y scan lands. ``grid`` is the
        chief ray over every pair of x and y angles (a two-mirror scanner), indexed
        [y angle][x angle]. ``fields`` says where the design's own fields land.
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

    def get_rms_vs_field(
        self,
        max_angle_deg: float | None = None,
        points: int = field_sweep.RMS_VS_FIELD_POINTS,
    ) -> dict:
        """RMS spot radius (um) on the image plane against field angle, for each wavelength.

        The selected field is swung from 0 to max_angle_deg (as for get_footprint) at every
        wavelength of the design's fields. Each spot is measured about its own centroid.
        airy_radius_um is that on the axis (null for a parallel beam). vignetted_angles_deg
        are those where some of the light is cut off, which can make a spot smaller. Focus
        first (autofocus) to compare designs.
        """
        result = self.model.compute_rms_vs_field(max_angle_deg, points)
        return {
            "field_index": result.field_index,
            "image_z_mm": round(float(self.model.state.image_z), 4),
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
            "note": result.unavailable_reason
            or unaimable_sweep_text(result.unaimable_angles_deg)
            or "null means no light got through.",
        }

"""The agent tools that give an analysis of the selected field as numbers: MTF, ray fan,
through-focus, field curvature and distortion.

``DesignTools`` (``raycrafter.control.tools``) inherits these. They are kept apart from
that module to keep it a manageable size.
"""

from __future__ import annotations

import numpy as np

from raycrafter.core.beam_profile import airy_name
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.model import OpticalModel
from raycrafter.core.mtf_points import points_to_send
from raycrafter.core.state import OpticalState

MAX_CURVE_POINTS = 25  # curves sent to the agent are thinned to about this many points


def json_number(value: float, digits: int = 4) -> float | None:
    """A float rounded for sending, with NaN and infinity turned into None (not valid JSON)."""
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def orientation_key(state: OpticalState) -> dict:
    """``{"image_orientation": sentence}`` for a result that is a picture of the image, if the
    folds of the design make the real image a mirror image of it; else nothing."""
    note = image_orientation_text(state)
    return {"image_orientation": note} if note else {}


def _thinned(values: np.ndarray, indices: np.ndarray, digits: int = 5) -> list[float | None]:
    """The chosen entries of an array, rounded and made JSON-safe."""
    return [json_number(values[index], digits) for index in indices]


def _thinning_indices(point_count: int) -> np.ndarray:
    """Evenly spaced indices, at most MAX_CURVE_POINTS of them, always including the last."""
    if point_count <= MAX_CURVE_POINTS:
        return np.arange(point_count)
    return np.unique(np.linspace(0, point_count - 1, MAX_CURVE_POINTS).round().astype(int))


class AnalysisTools:
    """The curves of the analyses, for ``DesignTools`` to inherit."""

    model: OpticalModel

    def get_mtf(
        self, geometric: bool = False, frequencies_cycles_per_mm: list[float] | None = None
    ) -> dict:
        """MTF of the selected field against spatial frequency, with the diffraction limits.

        With geometric true, the geometric MTF: from where the rays land, times the diffraction
        limit (too high for a lens near the diffraction limit). Where the aberrations are too
        large for a diffraction MTF it is given anyway; geometric then says so, and notes why.
        frequencies_cycles_per_mm (increasing): the MTF at exactly these, all of them returned
        (0 beyond the cutoff); by default about 25 from 0 to the cutoff, or for a large spot to
        where the curves have faded, closer together where the curves bend. null: not worked out there, as notes say.
        notes also name a part whose edge cuts the light far from the pupil: the MTF leaves out
        the diffraction there, and they say about how far off it can be.
        """
        result = self.model.compute_mtf(geometric, frequencies_cycles_per_mm)
        indices = (
            np.arange(len(result.frequency))
            if frequencies_cycles_per_mm is not None
            else points_to_send(
                result.frequency,
                [
                    result.tangential,
                    result.sagittal,
                    result.limit_tangential,
                    result.limit_sagittal,
                ],
                MAX_CURVE_POINTS,
            )
        )
        return {
            "field_index": self.model.state.selected_field_index,
            "frequency_cycles_per_mm": _thinned(result.frequency, indices, 4),
            "tangential": _thinned(result.tangential, indices),
            "sagittal": _thinned(result.sagittal, indices),
            "limit_tangential": _thinned(result.limit_tangential, indices),
            "limit_sagittal": _thinned(result.limit_sagittal, indices),
            "geometric": result.geometric,
            "note": result.unavailable_reason,
            "notes": result.notes,
        }

    def get_ray_fan(self) -> dict:
        """Transverse ray aberration (um) against pupil position, selected field. The pupil
        positions are -1 to 1 unless the field has vignetting factors (a ZMX import), which
        take its rays from a window of the pupil, as Zemax's plot shows. Where a scanner's face
        cuts the beam, 1 is the edge of the face along each fan."""
        result = self.model.compute_ray_fan()
        indices = _thinning_indices(len(result.pupil))
        return {
            "field_index": self.model.state.selected_field_index,
            "pupil_position": _thinned(result.pupil, indices, 3),
            "sagittal_pupil_position": _thinned(
                result.pupil if result.sagittal_pupil is None else result.sagittal_pupil,
                indices,
                3,
            ),
            "tangential_error_um": _thinned(result.tangential_error * 1000.0, indices, 3),
            "sagittal_error_um": _thinned(result.sagittal_error * 1000.0, indices, 3),
            "note": result.unavailable_reason or "null means the ray was blocked.",
        }

    def get_through_focus(self) -> dict:
        """RMS spot radius (um) of the selected field against image plane offset (mm).

        Where the light comes to no focus (e.g. a collimated output) the lists are empty and
        note says why.
        """
        result = self.model.compute_through_focus()
        indices = _thinning_indices(len(result.offsets))
        return {
            "field_index": self.model.state.selected_field_index,
            "offset_from_image_plane_mm": _thinned(result.offsets, indices, 3),
            "rms_radius_um": _thinned(result.rms_current * 1000.0, indices, 3),
            "best_offset_mm": json_number(result.best_offset),
            "airy_radius_name": airy_name(result.airy_note),
            "airy_radius_um": None
            if result.airy_radius is None
            else json_number(result.airy_radius * 1000.0),
            "note": result.unavailable_reason,
        }

    def get_field_curvature(self) -> dict:
        """Tangential and sagittal focus (mm along z from the image plane) against field angle,
        as Zemax defines them: of rays very close to the chief ray, not of a whole fan.

        It needs a field off the axis and light that comes to a focus; otherwise the lists are
        empty and note says why.
        """
        result = self.model.compute_field_curvature()
        indices = _thinning_indices(len(result.angles))
        return {
            "angle_deg": _thinned(result.angles, indices, 3),
            "tangential_shift_mm": _thinned(result.tangential_shift, indices, 3),
            "sagittal_shift_mm": _thinned(result.sagittal_shift, indices, 3),
            "note": result.unavailable_reason
            or (result.note + " (that section's rays never cross). " if result.note else "")
            + "null means the chief ray is blocked at that angle.",
        }

    def get_distortion(self, reference: str = "chief_ray", mapping: str = "f-tan") -> dict:
        """Distortion (%) against object height, or for beams against field angle, and the
        largest value over a grid.

        reference is "chief_ray" or "centroid" (how each image point is located). Positive is
        pincushion, negative barrel. Needs a field off the axis; the farthest object point or
        most oblique beam sets the field of view. For beams the curve is given against f-tan
        and f-theta, and mapping ("f-tan" or "f-theta") chooses the rule of the grid behind
        max_distortion_percent. If the output is collimated (a relay, a beam expander), there
        is no image to measure: the distortion is that of the angles the rays leave at
        (measured_on_output_angles is true, and angular_magnification replaces
        focal_length_mm), as in Zemax's afocal image space. The same holds for a finite object
        imaged at infinity (an infinity-corrected objective): the slopes of the leaving chief
        rays are compared with the object heights, and output_slope_per_mm (1/f) replaces
        magnification. With a cylindrical lens the scale is the y-z section's, along the curve,
        and x_scale is the x-z section's, which the grid's ideal points take along x.
        """
        result = self.model.compute_distortion(reference, mapping)
        indices = _thinning_indices(len(result.curve_values))
        if result.is_angle_field:
            # With a collimated output the scale is the angular magnification, with no unit.
            scale = {"angular_magnification": json_number(result.magnification)}
            if not result.output_angles:
                scale = {"focal_length_mm": json_number(result.magnification)}
            curve = {
                "mapping": result.mapping,
                **scale,
                "measured_on_output_angles": result.output_angles,
                "field_angle_deg": _thinned(result.angles_deg, indices),
                "f_tan_percent": _thinned(result.f_tan_percent, indices),
                "f_theta_percent": _thinned(result.f_theta_percent, indices),
            }
        else:
            # With a collimated output the scale is the output slope per mm of object height.
            scale = {"output_slope_per_mm": json_number(result.magnification)}
            if not result.output_angles:
                scale = {"magnification": json_number(result.magnification)}
            curve = {
                **scale,
                "measured_on_output_angles": result.output_angles,
                "object_height_mm": _thinned(result.heights, indices),
                "distortion_percent": _thinned(result.height_distortion_percent, indices),
            }
        return {
            "field_index": self.model.state.selected_field_index,
            "reference": result.reference,
            "max_distortion_percent": json_number(result.max_distortion_percent),
            **curve,
            "blocked_grid_points": result.blocked_point_count,
            **(
                {}
                if result.magnification_x is None
                else {"x_scale": json_number(result.magnification_x)}
            ),
            **orientation_key(self.model.state),
            "note": result.unavailable_reason or "null means the light of that point was blocked.",
        }

    def get_focal_rays(self) -> dict:
        """The selected field near the image plane, at every wavelength of the design: each
        wavelength's best focus (mm from the image plane, positive beyond it) and the heights
        (um) its fan of rays spans there and at the image plane. get_plot("focal_rays") draws
        them. The fan is in the y-z section; with a cylindrical lens each best focus is still
        that of the whole beam, as autofocus finds it, which need not be where the y fan
        crosses (#365)."""
        result = self.model.compute_focal_rays()
        start, end = result.z_range_mm
        wavelengths = []
        for rays in result.wavelengths:
            spans = {}
            for name, offset in (("image_plane", 0.0), ("best_focus", rays.best_focus_mm)):
                share = (offset - start) / (end - start)
                heights = rays.start_y_um + share * (rays.end_y_um - rays.start_y_um)
                lit = np.isfinite(heights).all() and heights.size > 0
                ends = (heights.min(), heights.max()) if lit else (np.nan, np.nan)
                spans[f"fan_y_range_at_{name}_um"] = [json_number(value, 3) for value in ends]
            wavelengths.append(
                {
                    "wavelength_nm": rays.wavelength_nm,
                    "best_focus_mm": json_number(rays.best_focus_mm),
                    **spans,
                }
            )
        return {
            "field_index": result.field_index,
            "wavelengths": wavelengths,
            "note": result.unavailable_reason or "null means there is no real focus.",
        }

    def get_teaching_overlays(self) -> dict:
        """What the teaching overlays show for the selected field: the aperture stop and the
        entrance and exit pupils (z and radius in mm; virtual if the light only seems to pass
        there), the focal (F, F′), principal (P, P′) and nodal (N, N′) points, and the EFL,
        front and back focal distances and working distance. Pupils and cardinal points are
        paraxial. With no stop chosen a datasheet objective's back aperture, or else the first
        lens, stands in; for a scanned beam, the fast scanner, as wide as the beam on it.
        get_plot("teaching") draws them."""
        result = self.model.compute_annotations()
        return {
            "field_index": result.field_index,
            "stop_chosen": result.stop_chosen,
            "planes": [
                {
                    "kind": plane.kind,
                    "z_mm": json_number(plane.z_mm),
                    "radius_mm": None if plane.radius_mm is None else json_number(plane.radius_mm),
                    "virtual": plane.virtual,
                }
                for plane in result.planes
            ],
            "points": [
                {"kind": point.kind, "label": point.label, "z_mm": json_number(point.z_mm)}
                for point in result.points
            ],
            "lengths": [
                {
                    "kind": length.kind,
                    "mm": json_number(length.end_z_mm - length.start_z_mm),
                    "from_z_mm": json_number(length.start_z_mm),
                    "to_z_mm": json_number(length.end_z_mm),
                }
                for length in result.lengths
            ],
            "notes": result.notes,
            "note": result.unavailable_reason,
        }

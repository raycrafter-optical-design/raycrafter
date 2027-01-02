"""The agent tools for fields: their properties, wavelengths, colours and ray count.

``DesignTools`` (``raycrafter.control.tools``) inherits these, kept apart to keep that module a
manageable size. ``field_properties`` is how ``get_design`` describes a field.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import TYPE_CHECKING

from raycrafter.core import media
from raycrafter.core.fields import check_wavelength
from raycrafter.core.model import OpticalModel
from raycrafter.core.scanners import check_may_set
from raycrafter.core.state import (
    AnyField,
    ObjectPoint,
)
from raycrafter.palette import is_hex_colour

WAVELENGTH_COLOUR = "wavelength"  # set_field(colour=...) value meaning "colour of its wavelength"


def field_properties(light: AnyField) -> dict:
    """A field's kind ("beam" or "object_point") and the properties of that kind."""
    if isinstance(light, ObjectPoint):
        return {
            "kind": "object_point",
            "height_x_mm": light.height_x_mm,
            "height_y_mm": light.height_y_mm,
            "numerical_aperture": light.numerical_aperture,
            "wavelength_nm": light.wavelength_nm,
            "scan_angles_deg": list(light.scan_angles_deg),
            "depth_in_tissue_mm": 0.0 if light.in_tissue is None else light.in_tissue.depth_mm,
        }
    properties = {
        "kind": "beam",
        "diameter_mm": light.diameter_mm,
        "angle_deg": light.angle_deg,
        "angle_x_deg": light.angle_x_deg,
        "vergence_dioptres": light.vergence_dioptres,
        "offset_mm": light.offset_mm,
        "offset_x_mm": light.offset_x_mm,
        "wavelength_nm": light.wavelength_nm,
        "round_across_beam": light.round_across_beam,
        "scan_angles_deg": list(light.scan_angles_deg),  # one per scanning mirror (#375)
    }
    if not light.vignetting.is_default:  # Zemax's factors, from a ZMX import: read only
        properties["vignetting"] = asdict(light.vignetting)
    return properties


# The properties ``set_field`` may change on each kind of field (besides the colour).
FIELD_PROPERTY_NAMES = {
    "beam": [
        "diameter_mm",
        "angle_deg",
        "angle_x_deg",
        "vergence_dioptres",
        "offset_mm",
        "offset_x_mm",
        "wavelength_nm",
        "round_across_beam",
    ],
    "object_point": ["height_x_mm", "height_y_mm", "numerical_aperture", "wavelength_nm"],
}


class FieldTools:
    """Editing the fields, for ``DesignTools`` to inherit."""

    model: OpticalModel

    if TYPE_CHECKING:  # provided by DesignTools

        def get_design(self) -> dict: ...

    def set_field(
        self,
        field_index: int,
        diameter_mm: float | None = None,
        angle_deg: float | None = None,
        vergence_dioptres: float | None = None,
        offset_mm: float | None = None,
        wavelength_nm: float | None = None,
        colour: str | None = None,
        height_x_mm: float | None = None,
        height_y_mm: float | None = None,
        numerical_aperture: float | None = None,
        round_across_beam: bool | None = None,
        angle_x_deg: float | None = None,
        offset_x_mm: float | None = None,
    ) -> dict:
        """Change any of a field's properties; the ones left out stay as they are.

        A beam (kind "beam") has a diameter, angle, vergence and offset, all at the source
        plane (see ``set_source_gap``), which by default is at the first lens. ``angle_deg``
        and ``offset_mm`` are in y (the side view); ``angle_x_deg`` and ``offset_x_mm`` the
        same out of it (x), as the beams of a tilted galvo from a ZMX file have (0 otherwise).
        The beam's direction is then (tan(angle_x), tan(angle), 1), as Zemax's field angles
        are; many analyses use only its angle to the axis. With
        ``round_across_beam`` true, the diameter is across the beam itself (a laser beam kept
        round by a mirror): a tilted beam is then diameter / cos(angle) tall in the source
        plane. False (default): round in the source plane, as Zemax has it. No effect while
        the fields fill the stop.

        An object point (kind "object_point", see ``set_finite_object``) has heights on the source
        plane and an object-space numerical aperture. Only a field's own kind of property
        can be set. Both have a wavelength and colour.

        ``colour`` is a hex colour such as ``"#ff8800"``, or ``"wavelength"`` for the colour
        of its wavelength. Giving one field a colour switches the design's colour rule to
        "custom" (see ``set_colour_rule``), in which the other fields keep their colours.
        """
        self._check_field_index(field_index)
        numbers = {
            "diameter_mm": diameter_mm,
            "angle_deg": angle_deg,
            "vergence_dioptres": vergence_dioptres,
            "offset_mm": offset_mm,
            "angle_x_deg": angle_x_deg,
            "offset_x_mm": offset_x_mm,
            "wavelength_nm": wavelength_nm,
            "height_x_mm": height_x_mm,
            "height_y_mm": height_y_mm,
            "numerical_aperture": numerical_aperture,
            "round_across_beam": None if round_across_beam is None else bool(round_across_beam),
        }
        light = self.model.state.fields[field_index]
        kind = field_properties(light)["kind"]
        for name, value in numbers.items():
            if value is None:
                continue
            if name not in FIELD_PROPERTY_NAMES[kind]:
                raise ValueError(
                    f"Field {field_index} is of kind {kind!r}, which has no {name}; "
                    "use set_finite_object to change the kind of every field"
                )
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if diameter_mm is not None and diameter_mm <= 0:
            raise ValueError("diameter_mm must be positive")
        if wavelength_nm is not None:
            check_wavelength(wavelength_nm)
        if numerical_aperture is not None:
            # NA = n sin(theta) in the medium the object is in (``media``).
            state = self.model.state
            wavelength = light.wavelength_nm if wavelength_nm is None else wavelength_nm
            index = media.medium_index(state.medium_at_source(), wavelength)
            if not 0 < numerical_aperture < index:
                raise ValueError(
                    f"numerical_aperture must be above 0 and below {index:.4f}, the index of "
                    "the medium the object is in"
                )
        if colour is not None and colour != WAVELENGTH_COLOUR and not is_hex_colour(colour):
            raise ValueError(
                f"colour must be a hex colour such as '#ff8800', or {WAVELENGTH_COLOUR!r}"
            )

        given = {name: value for name, value in numbers.items() if value is not None}
        for name, value in given.items():  # before anything changes
            check_may_set(self.model.state, name, value)
        self.model.set_field_values(field_index, given)  # all or none
        if colour is not None:
            chosen = None if colour == WAVELENGTH_COLOUR else colour
            self.model.set_field_colour(field_index, chosen)
        return self.get_design()

    def set_finite_object(self, finite: bool = True) -> dict:
        """Make every field a point of a finite object (``finite``), or a beam.

        Beams are light from an object at infinity: each field is an angle and a width. A
        finite object sits on the source plane (the object plane): each field is a point at
        a height there, sending a cone of numerical aperture ``numerical_aperture`` towards
        the first lens, as the sample of a microscope does. Each field keeps its chief-ray
        angle, wavelength and colour. If the source plane is on the first lens, it is
        unlocked and moved to that lens's front focal plane (or as far as there is room).
        """
        self.model.set_finite_object(finite)
        return self.get_design()

    def add_field(self) -> dict:
        """Add a field (a copy of the selected one) and select it."""
        self.model.add_field()
        return self.get_design()

    def remove_fields(self, field_indices: list[int]) -> dict:
        """Remove fields by index. At least one field always remains."""
        for field_index in field_indices:
            self._check_field_index(field_index)
        self.model.remove_fields(field_indices)
        return self.get_design()

    def set_field_wavelengths(self, wavelengths_nm: list[float]) -> dict:
        """Give every angle (or object point) every one of these wavelengths, in nm.

        Fields that differ only in wavelength are one position: each position becomes one field
        per wavelength given (ordered by position, then by wavelength), so every combination is
        traced. A field at a kept wavelength keeps its values; a new one is a copy of its
        position's first field. With several angles and several wavelengths the colour rule
        becomes "wavelength". Refused if none is given, one is not positive or repeats, or a black
        box or medium has no data there; nothing changes then. One undo step.
        """
        self.model.set_field_wavelengths(wavelengths_nm)
        return self.get_design()

    def select_field(self, field_index: int) -> dict:
        """Choose the field that autofocus, MTF, ray fan and through-focus analyse."""
        self._check_field_index(field_index)
        self.model.select_field(field_index)
        return self.get_design()

    def set_colour_rule(self, rule: str) -> dict:
        """Choose how all the fields are coloured.

        "auto" (the default of a new design): the rule follows the fields, by angle (by
        position for object points) while there is one wavelength and several angles, by
        wavelength otherwise. It colours by wavelength and stops following for good once the
        design has several wavelengths and several angles, and stops when you choose any other rule
        or give a field a colour; ``get_design`` says if it is on (``colour_rule_automatic``).
        "wavelength": by wavelength. "angle": by beam angle, or by position
        for object points; equal ones share a colour. "offset": by beam offset (beams
        only). "custom": each field's own colour (``set_field(colour=...)``); switching to
        it keeps the colours shown, and choosing another rule discards them.
        """
        self.model.set_colour_rule(rule)
        return self.get_design()

    def set_ignore_field_curvature(self, ignore: bool | None = None) -> dict:
        """Choose whether field curvature and tilt of the focal plane count as blur.

        True: every point of the field is judged at its own best focus, which is right for
        scanning thick tissue: the image is then taken from a curved or tilted sheet, as sharp
        everywhere. False: all on one flat plane, as for a camera or a thin sample. None: by
        itself, True where a mirror scans and False otherwise, as in a new design.
        Astigmatism counts either way. It decides what the tolerance analysis judges by, and is
        saved with the design. ``get_design`` says what holds (``ignores_field_curvature``) and
        whether by itself (``ignores_field_curvature_automatic``).
        """
        self.model.set_ignore_field_curvature(ignore)
        return self.get_design()

    def set_rays_per_field(self, ray_count: int) -> dict:
        """Set how many rays are drawn across every field: an odd number from 3 to 31.

        This changes the ray drawing only (the side view and the report's ray diagram),
        not the spot diagram or any analysis. The default is 5.
        """
        self.model.set_rays_per_field(ray_count)
        return self.get_design()

    def _check_field_index(self, field_index: int) -> None:
        field_count = len(self.model.state.fields)
        if not 0 <= field_index < field_count:
            raise ValueError(f"There is no field {field_index}; there are {field_count} field(s)")
